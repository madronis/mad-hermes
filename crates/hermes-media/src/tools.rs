//! Four model-facing media tools: speech synthesis, transcription, image
//! generation, and video generation.
//!
//! Every tool resolves credentials through the session
//! [`hermes_core::SecretScope`] and confines every filesystem path through the
//! session [`hermes_security::PathPolicy`]. Tool metadata never contains API keys or
//! raw image bytes, and transcript/revised-prompt text is redacted before it reaches
//! the model.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesHome, HermesResult, SecretScope};
use hermes_security::{OutboundSafetyPolicy, PathPolicy, Redactor, check_raw_path};
use hermes_tools::{Tool, ToolContext, ToolResult};
use serde_json::{Value, json};
use zeroize::Zeroizing;

use crate::audio::{AudioFormat, MAX_AUDIO_BYTES, ensure_audio_size, sniff_audio_format};
use crate::generation::{
    FalImageProvider, FalVideoProvider, ImageGenProvider, ImageGenRequest, ImageGenResponse,
    OpenAiImageProvider, PollConfig, VideoGenProvider, VideoGenRequest,
    default_media_safety_policy, media_path_security_error, media_safety_policy,
    validate_media_read_path, validate_media_write_path, write_generated_image_with_policy,
};
use crate::http::{truncate_chars, validate_media_endpoint};
use crate::process::read_open_file_bounded;
use crate::stt::{
    CommandSttProvider, OpenAiSttProvider, SttProvider, SttRequest, SttResponse, TinyAsrProvider,
    find_ffmpeg_binary, tinyasr_second_opinion,
};
use crate::tts::{
    CommandTtsProvider, ElevenLabsTtsProvider, GEMINI_DEFAULT_TTS_BASE_URL,
    GEMINI_DEFAULT_TTS_MODEL, GEMINI_DEFAULT_TTS_VOICE, GeminiTtsProvider, OpenAiTtsProvider,
    TtsProvider, TtsRequest, TtsResponse, join_paced_clips, pace_edge_audio,
    synthesize_paced_sentences,
};
use crate::video_controls::{
    GenerationModality, ReferenceInputs, VideoJobSettings, ensure_text_resolution,
    normalize_video_family, validate_video_job, video_family,
};
use crate::voice::{
    DEFAULT_TTS_CHUNK_CHARS, VoiceModeController, empty_transcript_notice, split_tts_sentences,
};

/// Maximum bytes of a transcript exposed in one tool result.
const MAX_TOOL_TRANSCRIPT_BYTES: usize = 256 * 1024;

/// Maximum Unicode scalar values retained for a provider-revised image prompt.
const MAX_REVISED_PROMPT_CHARS: usize = 4_096;

/// Session handles required by the media tools.
///
/// This narrow view keeps tool logic testable without constructing the much larger
/// [`ToolContext`], while preserving the two security-critical dependencies: path
/// confinement and secret resolution.
pub struct MediaToolContext<'a> {
    /// Fail-closed workspace path policy supplied by the session.
    pub path_policy: &'a PathPolicy,
    /// Session secret scope used to resolve provider keys and redact output.
    pub secrets: &'a SecretScope,
}

impl<'a> MediaToolContext<'a> {
    /// Build a media context from explicit security handles.
    #[must_use]
    pub fn new(path_policy: &'a PathPolicy, secrets: &'a SecretScope) -> Self {
        Self {
            path_policy,
            secrets,
        }
    }

    /// File-safety policy enforced on media reads and writes made through this
    /// context, derived from the workspace root: the workspace, `<root>/.hermes`,
    /// and the operator home directory are the only permitted roots. The struct
    /// keeps its original two-field shape so downstream struct literals keep
    /// compiling; tool entry points built from a [`ToolContext`] pass the
    /// session-scoped policy, which also covers the profile Hermes home,
    /// explicitly instead.
    #[must_use]
    pub fn safety_policy(&self) -> OutboundSafetyPolicy {
        default_media_safety_policy(self.path_policy.root())
    }

    /// Read an audio file confined to the workspace and bounded by [`MAX_AUDIO_BYTES`].
    pub fn read_audio(&self, raw_path: &str) -> HermesResult<(PathBuf, Vec<u8>)> {
        if raw_path.trim().is_empty() {
            return Err(HermesError::Validation(
                "audio path must not be empty".to_owned(),
            ));
        }
        let raw = Path::new(raw_path);
        let safety_policy = self.safety_policy();
        validate_media_read_path(self.path_policy, &safety_policy, raw)?;
        let (file, target) = self.path_policy.open_read_resolved(raw)?;
        safety_policy
            .check_read_path(&target)
            .map_err(media_path_security_error)?;
        let bytes = read_open_file_bounded(file, &target, MAX_AUDIO_BYTES, "audio input")?;
        ensure_audio_size(bytes.len())?;
        Ok((target, bytes))
    }

    /// Write generated media to a path confined to the workspace.
    pub fn write_media(&self, raw_path: &str, bytes: &[u8]) -> HermesResult<PathBuf> {
        if raw_path.trim().is_empty() {
            return Err(HermesError::Validation(
                "output path must not be empty".to_owned(),
            ));
        }
        if bytes.is_empty() {
            return Err(HermesError::Validation(
                "generated media must not be empty".to_owned(),
            ));
        }
        let raw = Path::new(raw_path);
        let safety_policy = self.safety_policy();
        validate_media_write_path(self.path_policy, &safety_policy, raw)?;
        let outcome = self
            .path_policy
            .write_atomic_with_status(raw, bytes, true)?;
        Ok(outcome.path)
    }
}

impl<'a> From<&'a ToolContext> for MediaToolContext<'a> {
    fn from(context: &'a ToolContext) -> Self {
        Self {
            path_policy: &context.path_policy,
            secrets: context.secrets.as_ref(),
        }
    }
}

/// Resolve a configured API key without ever logging its value.
fn resolve_secret(context: &MediaToolContext<'_>, key: &str) -> HermesResult<Zeroizing<String>> {
    if key.trim().is_empty() {
        return Err(HermesError::Config(
            "media tool API key environment name is empty".to_owned(),
        ));
    }
    context
        .secrets
        .get(key)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            HermesError::Config(format!("media provider API key '{key}' is not configured"))
        })
}

/// Read a required, non-empty string argument.
fn required_string(args: &Value, key: &str) -> HermesResult<String> {
    match args.get(key) {
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(value.trim().to_owned()),
        Some(Value::String(_)) => Err(invalid_arguments(format!("'{key}' must not be empty"))),
        Some(_) => Err(invalid_arguments(format!("'{key}' must be a string"))),
        None => Err(invalid_arguments(format!("missing required field '{key}'"))),
    }
}

/// Read an optional string argument.
///
/// A missing key or JSON null means omitted. Any other present value must be
/// a non-blank string: a blank or non-string value is refused with a
/// validation error rather than read as omitted, so an explicit argument can
/// never silently turn the request into a different job (for example a blank
/// `image_url` billing a text-to-video job instead of image-to-video).
fn optional_string(args: &Value, key: &str) -> HermesResult<Option<String>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(value)) if !value.trim().is_empty() => Ok(Some(value.trim().to_owned())),
        Some(Value::String(_)) => Err(invalid_arguments(format!(
            "'{key}' must be a non-empty string"
        ))),
        Some(_) => Err(invalid_arguments(format!("'{key}' must be a string"))),
    }
}

/// Read an optional unsigned integer argument.
fn optional_u64(args: &Value, key: &str) -> HermesResult<Option<u64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| invalid_arguments(format!("'{key}' must be an unsigned integer"))),
    }
}

/// Read an optional floating point argument.
fn optional_f64(args: &Value, key: &str) -> HermesResult<Option<f64>> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .map(Some)
            .ok_or_else(|| invalid_arguments(format!("'{key}' must be a number"))),
    }
}

/// Read an optional boolean argument.
///
/// A missing key or JSON null means omitted. Any other present value must be a
/// boolean, so an explicit argument can never be read as something else.
fn optional_flag(args: &Value, key: &str) -> HermesResult<bool> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(false),
        Some(Value::Bool(value)) => Ok(*value),
        Some(_) => Err(invalid_arguments(format!("'{key}' must be a boolean"))),
    }
}

/// Build a stable argument-validation error.
fn invalid_arguments(message: impl std::fmt::Display) -> HermesError {
    HermesError::Tool(format!("invalid tool arguments: {message}"))
}

/// Parse a requested format argument.
fn parse_format(args: &Value, key: &str) -> HermesResult<Option<AudioFormat>> {
    optional_string(args, key)?
        .map(|raw| {
            AudioFormat::from_name(&raw).ok_or_else(|| {
                invalid_arguments(format!(
                    "'{key}' must be one of wav, mp3, ogg, flac, webm, m4a, pcm16"
                ))
            })
        })
        .transpose()
}

/// Whether `path` carries an explicit raw-PCM extension.
fn has_raw_pcm_extension(path: &Path) -> bool {
    path.extension()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("pcm")
                || extension.eq_ignore_ascii_case("pcm16")
                || extension.eq_ignore_ascii_case("raw")
        })
}

/// Require container magic matching the declared or sniffed audio format.
///
/// Raw PCM16 is accepted only for an explicit `pcm16` request on a `.pcm`, `.pcm16`,
/// or `.raw` file with a non-empty even byte length.
fn resolve_transcribe_audio_format(
    explicit: Option<AudioFormat>,
    target: &Path,
    audio: &[u8],
) -> HermesResult<AudioFormat> {
    let sniffed = sniff_audio_format(audio);
    match explicit {
        Some(AudioFormat::Pcm16) => {
            if !has_raw_pcm_extension(target) {
                return Err(HermesError::Validation(
                    "raw PCM16 transcription requires a .pcm, .pcm16, or .raw extension"
                        .to_owned(),
                ));
            }
            if audio.is_empty() || !audio.len().is_multiple_of(2) {
                return Err(HermesError::Validation(
                    "raw PCM16 transcription requires a non-empty even byte length".to_owned(),
                ));
            }
            Ok(AudioFormat::Pcm16)
        }
        Some(format) => match sniffed {
            Some(detected) if detected == format => Ok(format),
            Some(detected) => Err(HermesError::Validation(format!(
                "audio file contents are {} but 'format' declared {}",
                detected.as_str(),
                format.as_str()
            ))),
            None => Err(HermesError::Validation(format!(
                "audio file contents do not match declared format '{}'",
                format.as_str()
            ))),
        },
        None => sniffed.ok_or_else(|| {
            HermesError::Validation(
                "audio file is not a recognized container; supply 'format': 'pcm16' only for raw .pcm, .pcm16, or .raw files"
                    .to_owned(),
            )
        }),
    }
}

/// Convert text for a tool result while redacting session secrets.
fn redact_for_tool(text: &str, context: &MediaToolContext<'_>) -> String {
    Redactor::redact_text(text, Some(context.secrets))
}

/// Validate a provider-returned video URL and redact secrets before exposure.
fn sanitize_video_url(
    url: &str,
    allow_loopback: bool,
    context: &MediaToolContext<'_>,
) -> HermesResult<String> {
    validate_media_endpoint(url, allow_loopback)?;
    Ok(redact_for_tool(url, context))
}

/// Render a confined path relative to the workspace root with forward slashes.
fn workspace_relative_path(path: &Path, root: &Path) -> String {
    path.strip_prefix(root)
        .unwrap_or(path)
        .to_string_lossy()
        .replace('\\', "/")
}

/// Build a tool result from structured metadata and an error flag.
fn tool_result(metadata: Value, is_error: bool) -> ToolResult {
    ToolResult {
        output: metadata.to_string(),
        is_error,
        metadata,
    }
}

/// Build a successful tool result from structured metadata.
fn tool_success(metadata: Value) -> ToolResult {
    tool_result(metadata, false)
}

/// TTS runtime selected by [`SpeakTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsBackend {
    /// OpenAI-compatible `/v1/audio/speech` endpoint.
    OpenAi,
    /// ElevenLabs `/v1/text-to-speech/{voice_id}` endpoint.
    ElevenLabs,
    /// Gemini `generateContent` speech endpoint.
    Gemini,
    /// Edge TTS through an argv-only `edge-tts` command.
    Edge,
}

/// Default Edge TTS command and voice.
const EDGE_TTS_PROGRAM: &str = "edge-tts";
const EDGE_TTS_VOICE: &str = "en-US-AvaNeural";

/// Default Edge TTS argv template: the command writes the clip to `{output}`.
fn edge_tts_args() -> Vec<String> {
    [
        "--text",
        "{text}",
        "--voice",
        "{voice}",
        "--write-media",
        "{output}",
    ]
    .into_iter()
    .map(str::to_owned)
    .collect()
}

/// The text the listener actually heard, recorded by the voice playback
/// pipeline.
///
/// The streaming/playback pipeline owns this record: it appends one entry
/// through [`PlaybackHistory::record_played`] when a spoken answer has
/// actually been played to the listener, and every [`SpeakTool`] sharing the
/// handle reads it back through [`PlaybackHistory::last_played`] as the
/// continuity hint for the next synthesis. Clones share one record through
/// the inner [`Arc`], so the sink and the tools see the same history. This is
/// played history, never merely synthesized text: only the pipeline knows
/// what the listener actually heard.
#[derive(Debug, Clone, Default)]
pub struct PlaybackHistory(Arc<std::sync::Mutex<Option<String>>>);

impl PlaybackHistory {
    /// Record `text` as audio the listener has actually heard.
    ///
    /// A poisoned guard is recovered: playback history is a hint, never worth
    /// failing a playback over.
    pub fn record_played(&self, text: &str) {
        let mut guard = match self.0.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(text.to_owned());
    }

    /// The last text the playback pipeline played to the listener, if any.
    ///
    /// A poisoned guard still reports its last value: playback history is a
    /// hint, never worth failing a synthesis over.
    #[must_use]
    pub fn last_played(&self) -> Option<String> {
        match self.0.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }
}

/// `speak` tool: synthesize text into a workspace audio file.
#[derive(Debug, Clone)]
pub struct SpeakTool {
    backend: TtsBackend,
    base_url: String,
    api_key_env: String,
    model: String,
    voice: String,
    format: AudioFormat,
    command_program: String,
    command_args: Vec<String>,
    allow_loopback: bool,
    /// What the listener actually heard, recorded by the voice playback
    /// pipeline when it plays spoken audio. Empty until a sink records: this
    /// is the trusted source of playback history.
    playback_history: PlaybackHistory,
    /// Text this tool last synthesized, kept only as the continuity fallback
    /// for when no external playback sink has recorded played audio yet. It
    /// is a synthesis-time hint and never proof the listener heard it; it is
    /// superseded by [`SpeakTool::playback_history`] the moment a sink
    /// records a played line.
    last_synthesized: Arc<std::sync::Mutex<Option<String>>>,
    /// The live voice session, when one is attached. It synthesizes each
    /// sentence of an Edge reply itself.
    voice_controller: Option<Arc<std::sync::Mutex<VoiceModeController>>>,
    /// The ffmpeg pinned to decode a compressed Edge clip for pacing. Without
    /// one the decoder is located at each run.
    ffmpeg: Option<PathBuf>,
}

impl SpeakTool {
    /// Build an OpenAI-backed synthesis tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: TtsBackend::OpenAi,
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: "OPENAI_API_KEY".to_owned(),
            model: "tts-1".to_owned(),
            voice: "alloy".to_owned(),
            format: AudioFormat::Mp3,
            command_program: EDGE_TTS_PROGRAM.to_owned(),
            command_args: edge_tts_args(),
            allow_loopback: false,
            playback_history: PlaybackHistory::default(),
            last_synthesized: Arc::new(std::sync::Mutex::new(None)),
            voice_controller: None,
            ffmpeg: None,
        }
    }

    /// Build an ElevenLabs-backed synthesis tool.
    #[must_use]
    pub fn elevenlabs() -> Self {
        Self {
            backend: TtsBackend::ElevenLabs,
            base_url: "https://api.elevenlabs.io".to_owned(),
            api_key_env: "ELEVENLABS_API_KEY".to_owned(),
            model: "eleven_multilingual_v2".to_owned(),
            voice: "21m00Tcm4TlvDq8ikWAM".to_owned(),
            format: AudioFormat::Mp3,
            command_program: EDGE_TTS_PROGRAM.to_owned(),
            command_args: edge_tts_args(),
            allow_loopback: false,
            playback_history: PlaybackHistory::default(),
            last_synthesized: Arc::new(std::sync::Mutex::new(None)),
            voice_controller: None,
            ffmpeg: None,
        }
    }

    /// Build a Gemini 3.8 Flash TTS-backed synthesis tool.
    #[must_use]
    pub fn gemini() -> Self {
        Self {
            backend: TtsBackend::Gemini,
            base_url: GEMINI_DEFAULT_TTS_BASE_URL.to_owned(),
            api_key_env: "GEMINI_API_KEY".to_owned(),
            model: GEMINI_DEFAULT_TTS_MODEL.to_owned(),
            voice: GEMINI_DEFAULT_TTS_VOICE.to_owned(),
            format: AudioFormat::Wav,
            command_program: EDGE_TTS_PROGRAM.to_owned(),
            command_args: edge_tts_args(),
            allow_loopback: false,
            playback_history: PlaybackHistory::default(),
            last_synthesized: Arc::new(std::sync::Mutex::new(None)),
            voice_controller: None,
            ffmpeg: None,
        }
    }

    /// Build an Edge TTS-backed synthesis tool.
    ///
    /// The command writes the clip to `{output}`. Its emitted codec must match
    /// [`SpeakTool::with_format`]. A reply is synthesized one sentence at a
    /// time and every clip is paced: a WAV or raw PCM16 clip as it is, and a
    /// compressed clip, such as the MP3 `edge-tts` writes, decoded through
    /// ffmpeg into a paced WAV when ffmpeg is available.
    #[must_use]
    pub fn edge() -> Self {
        Self {
            backend: TtsBackend::Edge,
            base_url: String::new(),
            api_key_env: String::new(),
            model: "edge-tts".to_owned(),
            voice: EDGE_TTS_VOICE.to_owned(),
            format: AudioFormat::Mp3,
            command_program: EDGE_TTS_PROGRAM.to_owned(),
            command_args: edge_tts_args(),
            allow_loopback: false,
            playback_history: PlaybackHistory::default(),
            last_synthesized: Arc::new(std::sync::Mutex::new(None)),
            voice_controller: None,
            ffmpeg: None,
        }
    }

    /// Override the command program and argv template used by the Edge backend.
    ///
    /// Placeholders are substituted literally, and the command never runs
    /// through a shell.
    #[must_use]
    pub fn with_command(mut self, program: impl Into<String>, args: Vec<String>) -> Self {
        self.command_program = program.into();
        self.command_args = args;
        self
    }

    /// Pin the ffmpeg that decodes a compressed Edge clip for pacing.
    ///
    /// Without a pin the decoder is located through [`find_ffmpeg_binary`] at
    /// each run.
    #[must_use]
    pub fn with_ffmpeg(mut self, ffmpeg: Option<PathBuf>) -> Self {
        self.ffmpeg = ffmpeg;
        self
    }

    /// The ffmpeg one run decodes a compressed Edge clip through: the pinned
    /// decoder, else whatever [`find_ffmpeg_binary`] locates.
    fn decoder(&self) -> Option<PathBuf> {
        self.ffmpeg.clone().or_else(find_ffmpeg_binary)
    }

    /// Share the voice playback pipeline's record of played audio.
    ///
    /// The pipeline appends every line it actually plays through
    /// [`PlaybackHistory::record_played`], and this tool reads the last one
    /// as the continuity hint for the next synthesis. Once a sink is attached
    /// and has recorded a played line, that played history supersedes this
    /// tool's own synthesis fallback.
    #[must_use]
    pub fn with_playback_history(mut self, playback_history: PlaybackHistory) -> Self {
        self.playback_history = playback_history;
        self
    }

    /// Attach the live voice session that multi-sentence Edge replies are
    /// synthesized through.
    ///
    /// The session synthesizes each sentence of an Edge reply itself and paces
    /// every clip, and its record of played audio becomes this tool's
    /// continuity hint, as it would through [`SpeakTool::with_playback_history`].
    #[must_use]
    pub fn with_voice_controller(
        mut self,
        controller: Arc<std::sync::Mutex<VoiceModeController>>,
    ) -> Self {
        let played = match controller.lock() {
            Ok(guard) => guard.playback_history().clone(),
            Err(poisoned) => poisoned.into_inner().playback_history().clone(),
        };
        self.playback_history = played;
        self.voice_controller = Some(controller);
        self
    }

    /// The attached voice session, copied out from under its lock.
    ///
    /// Synthesis awaits the network, and holding the session across that wait
    /// would keep a live voice loop from answering. The copy shares the played
    /// history, which is all synthesis reads from the session.
    fn attached_session(&self) -> Option<VoiceModeController> {
        let controller = self.voice_controller.as_ref()?;
        Some(match controller.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        })
    }

    /// Sentence clips of one Edge utterance, synthesized by the attached
    /// voice session when there is one and by this tool otherwise.
    async fn synthesize_sentences(
        &self,
        chunks: &[String],
        request: &TtsRequest,
        provider: &dyn TtsProvider,
        previous_text: &str,
        ffmpeg: Option<&Path>,
    ) -> HermesResult<Vec<TtsResponse>> {
        if let Some(session) = self.attached_session() {
            session
                .synthesize_speech(
                    chunks,
                    provider,
                    request.voice.as_deref(),
                    request.model.as_deref(),
                    request.format,
                    ffmpeg,
                )
                .await
        } else {
            synthesize_paced_sentences(chunks, request, provider, previous_text, ffmpeg).await
        }
    }

    /// Synthesize one Edge utterance as sentence clips, paced and joined.
    ///
    /// Edge lays long silence around every clip it synthesizes alone. A reply
    /// is therefore synthesized a sentence at a time, each clip is paced, and
    /// the clips are joined, so the reply keeps a short pause at every sentence
    /// join instead of standing still there. Only a format this host can pace
    /// is split, since clips that stay compressed cannot be joined: the
    /// utterance is then synthesized whole, as every other backend does.
    async fn synthesize_edge(
        &self,
        request: &TtsRequest,
        provider: &dyn TtsProvider,
        previous_text: &str,
        ffmpeg: Option<&Path>,
    ) -> HermesResult<TtsResponse> {
        // The whole utterance keeps the one-request bounds it always had.
        request.validate()?;
        let chunks = split_tts_sentences(&request.text, DEFAULT_TTS_CHUNK_CHARS);
        let paceable =
            matches!(request.format, AudioFormat::Wav | AudioFormat::Pcm16) || ffmpeg.is_some();
        if !paceable || chunks.len() < 2 {
            let response = provider
                .synthesize_with_previous(request, previous_text)
                .await?;
            return Ok(pace_edge_audio(response, ffmpeg).await);
        }
        let clips = self
            .synthesize_sentences(&chunks, request, provider, previous_text, ffmpeg)
            .await?;
        if let Some(joined) = join_paced_clips(&clips) {
            return Ok(joined);
        }
        // A clip that stayed compressed, because its decode failed, cannot be
        // joined to the others: the utterance is synthesized whole instead.
        let response = provider
            .synthesize_with_previous(request, previous_text)
            .await?;
        Ok(pace_edge_audio(response, ffmpeg).await)
    }

    /// The continuity hint for the next synthesis.
    ///
    /// Played history recorded by the playback pipeline wins: it is what the
    /// listener actually heard. Only when no external playback sink has
    /// recorded played audio does this tool fall back to the utterance it
    /// last synthesized, which keeps sequential calls one voice but is a
    /// synthesis-time hint, never proof of playback.
    fn previous_utterance(&self) -> Option<String> {
        self.playback_history
            .last_played()
            .or_else(|| self.stored_synthesized_utterance())
    }

    /// The text this tool last synthesized, for continuity across calls.
    ///
    /// A poisoned guard still reports its last value: synthesis history is a
    /// hint, never worth failing a synthesis over.
    fn stored_synthesized_utterance(&self) -> Option<String> {
        match self.last_synthesized.lock() {
            Ok(guard) => guard.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        }
    }

    /// Record a successfully synthesized utterance as the fallback history.
    fn remember_utterance(&self, text: &str) {
        let mut guard = match self.last_synthesized.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        *guard = Some(text.to_owned());
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the default voice.
    #[must_use]
    pub fn with_voice(mut self, voice: impl Into<String>) -> Self {
        self.voice = voice.into();
        self
    }

    /// Override the default output format.
    #[must_use]
    pub const fn with_format(mut self, format: AudioFormat) -> Self {
        self.format = format;
        self
    }

    /// Execute synthesis with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        let ffmpeg = self.decoder();
        self.speak_with(args, context, &context.safety_policy(), ffmpeg.as_deref())
            .await
    }

    /// The part of [`Tool::execute`] that needs only the media context.
    ///
    /// `ffmpeg` decodes a compressed Edge clip so that it can be paced; without
    /// one such a clip is kept as it is.
    async fn speak_with(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
        safety_policy: &OutboundSafetyPolicy,
        ffmpeg: Option<&Path>,
    ) -> HermesResult<ToolResult> {
        let text = required_string(&args, "text")?;
        let path = required_string(&args, "path")?;
        // Best-effort preflight before spending money on a remote request; workspace
        // confinement and file-safety checks are re-enforced immediately before the
        // atomic write.
        validate_media_write_path(context.path_policy, safety_policy, Path::new(&path))?;
        context.path_policy.check_write(Path::new(&path))?;
        let voice = optional_string(&args, "voice")?.unwrap_or_else(|| self.voice.clone());
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let format = parse_format(&args, "format")?.unwrap_or(self.format);
        let speed = optional_f64(&args, "speed")?
            .map(validate_speed)
            .transpose()?;
        let request = TtsRequest {
            text,
            voice: Some(voice),
            model: Some(model),
            format,
            speed,
            instructions: optional_string(&args, "instructions")?,
        };
        // The continuity hint comes from trusted runtime state, never from
        // the model: the playback pipeline records what it actually played
        // through `PlaybackHistory`, and only when nothing has been played
        // yet does this tool fall back to the utterance it last synthesized.
        // It is a hint, never spoken, and backends without one ignore it.
        let previous_text = self.previous_utterance().unwrap_or_default();
        // A local command runtime carries no API key, unlike the remote
        // providers that share this tool.
        let api_key = if self.backend == TtsBackend::Edge {
            Zeroizing::new(String::new())
        } else {
            resolve_secret(context, &self.api_key_env)?
        };
        let provider: Box<dyn TtsProvider> = match self.backend {
            TtsBackend::OpenAi => Box::new(if self.allow_loopback {
                OpenAiTtsProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
            } else {
                OpenAiTtsProvider::new(api_key.as_str(), &self.base_url)?
            }),
            TtsBackend::ElevenLabs => Box::new(if self.allow_loopback {
                ElevenLabsTtsProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
            } else {
                ElevenLabsTtsProvider::new(api_key.as_str(), &self.base_url)?
            }),
            TtsBackend::Gemini => Box::new(if self.allow_loopback {
                GeminiTtsProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
            } else {
                GeminiTtsProvider::new(api_key.as_str(), &self.base_url)?
            }),
            TtsBackend::Edge => Box::new(
                CommandTtsProvider::new(
                    self.command_program.clone(),
                    self.command_args.clone(),
                    format,
                )
                .with_provider_name("edge"),
            ),
        };
        let response = match self.backend {
            TtsBackend::Edge => {
                self.synthesize_edge(&request, provider.as_ref(), &previous_text, ffmpeg)
                    .await?
            }
            TtsBackend::OpenAi | TtsBackend::ElevenLabs | TtsBackend::Gemini => {
                provider
                    .synthesize_with_previous(&request, &previous_text)
                    .await?
            }
        };
        self.remember_utterance(&request.text);
        ensure_audio_size(response.audio.len())?;
        let path_policy = context.path_policy.clone();
        let safety_policy = safety_policy.clone();
        let audio = response.audio.clone();
        let target = tokio::task::spawn_blocking(move || -> HermesResult<PathBuf> {
            let raw = Path::new(&path);
            validate_media_write_path(&path_policy, &safety_policy, raw)?;
            let outcome = path_policy.write_atomic_with_status(raw, &audio, true)?;
            Ok(outcome.path)
        })
        .await
        .map_err(|error| {
            HermesError::Io(std::io::Error::other(format!(
                "speech media write task failed: {error}"
            )))
        })??;
        let relative_path = workspace_relative_path(&target, context.path_policy.root());
        let content_type = response
            .content_type
            .as_deref()
            .map(|value| redact_for_tool(value, context));
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "format": response.format.as_str(),
            "bytes": response.audio.len(),
            "path": relative_path,
            "content_type": content_type,
        });
        Ok(tool_success(metadata))
    }
}

impl Default for SpeakTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for SpeakTool {
    fn name(&self) -> &str {
        "speak"
    }

    fn description(&self) -> &str {
        "Synthesize text to speech and save the audio inside the workspace."
    }

    fn toolset(&self) -> &str {
        "speech"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to synthesize."},
                "path": {"type": "string", "description": "Workspace-relative output audio path."},
                "voice": {"type": "string", "description": "Optional provider voice id."},
                "model": {"type": "string", "description": "Optional provider model id."},
                "format": {
                    "type": "string",
                    "enum": ["wav", "mp3", "ogg", "flac", "webm", "m4a", "pcm16"]
                },
                "speed": {"type": "number", "minimum": 0.25, "maximum": 4.0},
                "instructions": {"type": "string", "description": "Optional voice-design guidance: tone, emotion, pacing, accent, whispering, impressions. Forwarded to OpenAI voice-design backends and Gemini 3.8 TTS. Silently ignored by backends that don't support it."}
            },
            "required": ["text", "path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        let safety_policy =
            media_safety_policy(context.path_policy.root(), Some(context.hermes_home.root()));
        let media_context = MediaToolContext::from(context);
        let ffmpeg = self.decoder();
        self.speak_with(args, &media_context, &safety_policy, ffmpeg.as_deref())
            .await
    }
}

/// Which local engine answers a transcript the configured engine left empty.
#[derive(Debug, Clone)]
enum TinyAsrFallback {
    /// The TinyASR engine installed for the session home, consulted without
    /// downloading anything.
    Installed,
    /// Exactly this engine.
    Engine(Box<TinyAsrProvider>),
    /// No second opinion is asked.
    Disabled,
}

/// `transcribe` tool: transcribe a workspace audio file.
#[derive(Debug, Clone)]
pub struct TranscribeTool {
    base_url: String,
    api_key_env: String,
    model: String,
    allow_loopback: bool,
    /// Which TinyASR engine gives an empty transcript a second opinion.
    tinyasr_fallback: TinyAsrFallback,
    /// The live voice session a voice note is committed to, when one is
    /// attached.
    voice_controller: Option<Arc<std::sync::Mutex<VoiceModeController>>>,
}

impl TranscribeTool {
    /// Build an OpenAI Whisper-backed transcription tool.
    ///
    /// A transcript the configured engine leaves empty is offered to the
    /// TinyASR engine already installed for the session home, without
    /// downloading anything; see [`TranscribeTool::without_tinyasr_fallback`].
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: "OPENAI_API_KEY".to_owned(),
            model: "whisper-1".to_owned(),
            allow_loopback: false,
            tinyasr_fallback: TinyAsrFallback::Installed,
            voice_controller: None,
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Consult exactly this TinyASR engine when the configured engine returns
    /// no words. The fallback runs through a downloads-off preview.
    #[must_use]
    pub fn with_tinyasr_fallback(mut self, tinyasr: TinyAsrProvider) -> Self {
        self.tinyasr_fallback = TinyAsrFallback::Engine(Box::new(tinyasr));
        self
    }

    /// Never ask a second engine about an empty transcript.
    #[must_use]
    pub fn without_tinyasr_fallback(mut self) -> Self {
        self.tinyasr_fallback = TinyAsrFallback::Disabled;
        self
    }

    /// Attach the live voice session that voice notes are committed to.
    #[must_use]
    pub fn with_voice_controller(
        mut self,
        controller: Arc<std::sync::Mutex<VoiceModeController>>,
    ) -> Self {
        self.voice_controller = Some(controller);
        self
    }

    /// Execute transcription with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        self.transcribe_with(
            args,
            context,
            &context.safety_policy(),
            None,
            TinyAsrProvider::installed_for,
        )
        .await
    }

    /// Transcribe a voice note and commit it to the shared voice session.
    ///
    /// The saved recording is passed to
    /// [`VoiceModeController::accept_voice_note`] even when no words came
    /// back, so the session surfaces the recording name instead of silently
    /// dropping the note. The session is locked for that commit alone:
    /// transcription awaits the network, and a session held across that wait
    /// would keep a live voice loop from answering.
    pub async fn run_voice_note(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
        safety_policy: &OutboundSafetyPolicy,
        home: Option<&HermesHome>,
        controller: &Arc<std::sync::Mutex<VoiceModeController>>,
    ) -> HermesResult<ToolResult> {
        let result = self
            .transcribe_with(
                args,
                context,
                safety_policy,
                home,
                TinyAsrProvider::installed_for,
            )
            .await?;
        let mut session = match controller.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        commit_voice_note(&mut session, result)
    }

    /// The engine this tool asks about an empty transcript, if any.
    ///
    /// `installed` locates the engine already installed for one home, and is
    /// asked about the session home. Without a session home the process
    /// default home is asked instead, so a tool run outside a session still
    /// finds an engine the operator installed.
    fn second_opinion(
        &self,
        home: Option<&HermesHome>,
        installed: impl FnOnce(&HermesHome) -> Option<TinyAsrProvider>,
    ) -> Option<TinyAsrProvider> {
        match &self.tinyasr_fallback {
            TinyAsrFallback::Installed => home
                .cloned()
                .or_else(|| HermesHome::resolve(None, None).ok())
                .as_ref()
                .and_then(installed),
            TinyAsrFallback::Engine(provider) => Some((**provider).clone()),
            TinyAsrFallback::Disabled => None,
        }
    }

    async fn transcribe_with(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
        safety_policy: &OutboundSafetyPolicy,
        home: Option<&HermesHome>,
        installed: impl FnOnce(&HermesHome) -> Option<TinyAsrProvider>,
    ) -> HermesResult<ToolResult> {
        let path = required_string(&args, "path")?;
        check_raw_path(Path::new(&path)).map_err(media_path_security_error)?;
        let path_policy = context.path_policy.clone();
        let safety_policy = safety_policy.clone();
        let (target, audio) =
            tokio::task::spawn_blocking(move || -> HermesResult<(PathBuf, Vec<u8>)> {
                let raw = Path::new(&path);
                validate_media_read_path(&path_policy, &safety_policy, raw)?;
                let (file, target) = path_policy.open_read_resolved(raw)?;
                safety_policy
                    .check_read_path(&target)
                    .map_err(media_path_security_error)?;
                let bytes = read_open_file_bounded(file, &target, MAX_AUDIO_BYTES, "audio input")?;
                ensure_audio_size(bytes.len())?;
                Ok((target, bytes))
            })
            .await
            .map_err(|error| {
                HermesError::Io(std::io::Error::other(format!(
                    "audio read task failed: {error}"
                )))
            })??;
        let explicit_format = parse_format(&args, "format")?;
        let format = resolve_transcribe_audio_format(explicit_format, &target, &audio)?;
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let request = SttRequest {
            audio,
            format,
            model: Some(model),
            language: optional_string(&args, "language")?,
            prompt: optional_string(&args, "prompt")?,
            filename: None,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider: Box<dyn SttProvider> = Box::new(if self.allow_loopback {
            OpenAiSttProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
        } else {
            OpenAiSttProvider::new(api_key.as_str(), &self.base_url)?
        });
        let mut response: SttResponse = provider.transcribe(&request).await?;
        if response.text.trim().is_empty()
            && let Some(recovered) = tinyasr_second_opinion(
                &request,
                &response,
                self.second_opinion(home, installed).as_ref(),
            )
            .await
        {
            response = recovered;
        }
        let transcript = redact_for_tool(&response.text, context);
        let transcript = truncate_transcript(&transcript);
        let no_speech = transcript.trim().is_empty();
        let notice = no_speech.then(|| empty_transcript_notice(Some(&target)));
        let relative_path = workspace_relative_path(&target, context.path_policy.root());
        let language = response
            .language
            .as_deref()
            .map(|value| redact_for_tool(value, context));
        let metadata = json!({
            "status": "ok",
            "provider": response.provider,
            "text": transcript,
            "language": language,
            "duration_secs": response.duration_secs,
            "path": relative_path,
            "format": format.as_str(),
            "bytes": request.audio.len(),
            "no_speech": no_speech,
            "notice": notice,
        });
        Ok(tool_success(metadata))
    }

    /// The part of [`Tool::execute`] that needs only the media context.
    ///
    /// A `voice_note` transcription goes through [`Self::run_voice_note`],
    /// which commits it to the attached voice session through
    /// [`VoiceModeController::accept_voice_note`]. Without a session the note
    /// is returned uncommitted.
    async fn transcribe_in(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
        safety_policy: &OutboundSafetyPolicy,
        home: Option<&HermesHome>,
        installed: impl FnOnce(&HermesHome) -> Option<TinyAsrProvider>,
    ) -> HermesResult<ToolResult> {
        let voice_note = optional_flag(&args, "voice_note")?;
        if voice_note && let Some(controller) = self.voice_controller.as_ref() {
            return self
                .run_voice_note(args, context, safety_policy, home, controller)
                .await;
        }
        let result = self
            .transcribe_with(args, context, safety_policy, home, installed)
            .await?;
        Ok(if voice_note {
            uncommitted_voice_note(result)
        } else {
            result
        })
    }
}

/// Commit a transcribed voice note to `controller`'s session.
///
/// The saved recording is passed to [`VoiceModeController::accept_voice_note`]
/// even when no words came back, so the session surfaces the recording name
/// instead of silently dropping the note.
fn commit_voice_note(
    controller: &mut VoiceModeController,
    mut result: ToolResult,
) -> HermesResult<ToolResult> {
    let transcript = result
        .metadata
        .get("text")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let recording = result
        .metadata
        .get("path")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let (turn, notice) = controller.accept_voice_note(transcript, recording.as_deref())?;
    if let Some(object) = result.metadata.as_object_mut() {
        object.insert("accepted".to_owned(), json!(turn.is_some()));
        if let Some(notice) = notice {
            object.insert("notice".to_owned(), json!(notice));
        }
    }
    Ok(result)
}

/// `result` marked as committed to no voice session.
fn uncommitted_voice_note(mut result: ToolResult) -> ToolResult {
    if let Some(object) = result.metadata.as_object_mut() {
        object.insert("accepted".to_owned(), Value::Bool(false));
    }
    result
}

impl Default for TranscribeTool {
    fn default() -> Self {
        Self::new()
    }
}

/// Validate a requested TTS speed and convert it to the provider's `f32` field.
fn validate_speed(value: f64) -> HermesResult<f32> {
    if !value.is_finite() || !(0.25..=4.0).contains(&value) {
        return Err(invalid_arguments(
            "'speed' must be a finite number between 0.25 and 4.0".to_owned(),
        ));
    }
    Ok(truncate_f64_to_f32(value))
}

/// Convert a validated JSON speed value to the provider's `f32` field.
#[allow(clippy::cast_possible_truncation)]
fn truncate_f64_to_f32(value: f64) -> f32 {
    value as f32
}

/// Trim a transcript to the tool-result byte budget on a character boundary.
fn truncate_transcript(text: &str) -> String {
    if text.len() <= MAX_TOOL_TRANSCRIPT_BYTES {
        return text.to_owned();
    }
    let mut cutoff = MAX_TOOL_TRANSCRIPT_BYTES - "...".len();
    while cutoff > 0 && !text.is_char_boundary(cutoff) {
        cutoff -= 1;
    }
    format!("{}...", &text[..cutoff])
}

#[async_trait]
impl Tool for TranscribeTool {
    fn name(&self) -> &str {
        "transcribe"
    }

    fn description(&self) -> &str {
        "Transcribe a workspace audio file to text."
    }

    fn toolset(&self) -> &str {
        "speech"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Workspace-relative audio path."},
                "model": {"type": "string", "description": "Optional transcription model."},
                "language": {"type": "string", "description": "Optional language hint."},
                "prompt": {"type": "string", "description": "Optional vocabulary hint."},
                "format": {
                    "type": "string",
                    "enum": ["wav", "mp3", "ogg", "flac", "webm", "m4a", "pcm16"]
                },
                "voice_note": {
                    "type": "boolean",
                    "description": "Treat the file as a voice note: commit its transcript to the voice session, and name the saved recording when no words were recognized."
                }
            },
            "required": ["path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        let safety_policy =
            media_safety_policy(context.path_policy.root(), Some(context.hermes_home.root()));
        let media_context = MediaToolContext::from(context);
        self.transcribe_in(
            args,
            &media_context,
            &safety_policy,
            Some(&context.hermes_home),
            TinyAsrProvider::installed_for,
        )
        .await
    }
}

/// Total source images accepted by xAI's image-edit endpoint.
pub const XAI_MAX_SOURCE_IMAGES: usize = 5;

/// Maximum decoded size of one inline generated image (100 MiB).
pub const MAX_XAI_INLINE_IMAGE_BYTES: usize = 100 * 1024 * 1024;

/// Validate xAI's total source-image bound and reject empty or control-laden
/// references before an edit request is sent.
pub fn validate_xai_source_images(source_images: &[String]) -> HermesResult<()> {
    if source_images.len() > XAI_MAX_SOURCE_IMAGES {
        return Err(HermesError::Validation(format!(
            "xAI image editing supports at most {XAI_MAX_SOURCE_IMAGES} source images"
        )));
    }
    if source_images
        .iter()
        .any(|source| source.trim().is_empty() || source.chars().any(char::is_control))
    {
        return Err(HermesError::Validation(
            "xAI source images must be nonempty and contain no control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Apply xAI's storage response policy to an image request payload. With no
/// storage options, inline `b64_json` bytes are requested explicitly, avoiding
/// a short-lived URL fetch and supporting zero-data-retention deployments.
pub fn apply_xai_response_policy(
    payload: &mut Value,
    source_images: &[String],
    storage_options: Option<Value>,
) -> HermesResult<()> {
    validate_xai_source_images(source_images)?;
    let object = payload.as_object_mut().ok_or_else(|| {
        HermesError::Validation("xAI image payload must be a JSON object".to_owned())
    })?;
    if !source_images.is_empty() {
        object.insert("images".to_owned(), json!(source_images));
    }
    match storage_options {
        Some(options) => {
            object.insert("storage_options".to_owned(), options);
            object.remove("response_format");
        }
        None => {
            object.insert("response_format".to_owned(), json!("b64_json"));
        }
    }
    Ok(())
}

/// Inline generated image bytes with a MIME-derived safe file name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct XaiInlineImage {
    /// Decoded image bytes.
    pub bytes: Vec<u8>,
    /// MIME type detected from the bytes, with `image/png` as the fallback.
    pub mime_type: String,
    /// Sanitized file name whose extension matches `mime_type`.
    pub file_name: String,
}

fn detected_inline_image_type(bytes: &[u8]) -> (&'static str, &'static str) {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        ("image/png", "png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        ("image/jpeg", "jpg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        ("image/gif", "gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        ("image/webp", "webp")
    } else if bytes.starts_with(b"BM") {
        ("image/bmp", "bmp")
    } else if bytes.len() >= 12 && (&bytes[4..12] == b"ftypavif" || &bytes[4..12] == b"ftypavis") {
        ("image/avif", "avif")
    } else {
        ("image/png", "png")
    }
}

fn sanitize_inline_image_prefix(raw: &str) -> String {
    let without_extension = raw.rsplit_once('.').map_or(raw, |(stem, _extension)| stem);
    let mut prefix = String::with_capacity(without_extension.len().min(80));
    for character in without_extension.chars().take(80) {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
            prefix.push(character);
        } else {
            prefix.push('-');
        }
    }
    let trimmed = prefix.trim_matches(['-', '_']);
    let mut safe = if trimmed.is_empty() {
        "image".to_owned()
    } else {
        trimmed.to_owned()
    };
    let upper = safe.to_ascii_uppercase();
    let windows_reserved = matches!(upper.as_str(), "CON" | "PRN" | "AUX" | "NUL")
        || (upper.len() == 4
            && (upper.starts_with("COM") || upper.starts_with("LPT"))
            && upper.ends_with(|character: char| character.is_ascii_digit()));
    if windows_reserved {
        safe.insert_str(0, "image-");
    }
    safe
}

/// Decode inline image bytes and derive an accurate, cross-platform-safe file
/// name. Encoded size is checked before allocation; malformed or oversized
/// base64 fails closed without being exposed in the error.
pub fn decode_xai_inline_image(base64_data: &str, prefix: &str) -> HermesResult<XaiInlineImage> {
    use base64::Engine as _;

    let encoded_bound = base64_data
        .len()
        .saturating_add(3)
        .saturating_div(4)
        .saturating_mul(3);
    if encoded_bound > MAX_XAI_INLINE_IMAGE_BYTES.saturating_add(2) {
        return Err(HermesError::Validation(format!(
            "inline image exceeds the {MAX_XAI_INLINE_IMAGE_BYTES}-byte limit"
        )));
    }
    let bytes = base64::engine::general_purpose::STANDARD
        .decode(base64_data)
        .map_err(|_| HermesError::Validation("inline image base64 is malformed".to_owned()))?;
    if bytes.is_empty() || bytes.len() > MAX_XAI_INLINE_IMAGE_BYTES {
        return Err(HermesError::Validation(format!(
            "inline image must contain 1..={MAX_XAI_INLINE_IMAGE_BYTES} bytes"
        )));
    }
    let (mime_type, extension) = detected_inline_image_type(&bytes);
    let file_name = format!("{}.{}", sanitize_inline_image_prefix(prefix), extension);
    Ok(XaiInlineImage {
        bytes,
        mime_type: mime_type.to_owned(),
        file_name,
    })
}

/// Image backend selected by [`ImageGenerationTool`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageBackend {
    /// OpenAI `/v1/images/generations` endpoint.
    OpenAi,
    /// FAL queue API.
    Fal,
}

/// `image_generation` tool: generate an image and save it inside the workspace.
#[derive(Debug, Clone)]
pub struct ImageGenerationTool {
    backend: ImageBackend,
    base_url: String,
    api_key_env: String,
    model: String,
    size: Option<String>,
    allow_loopback: bool,
    poll: PollConfig,
}

impl ImageGenerationTool {
    /// Build an OpenAI image tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            backend: ImageBackend::OpenAi,
            base_url: "https://api.openai.com".to_owned(),
            api_key_env: "OPENAI_API_KEY".to_owned(),
            model: "dall-e-3".to_owned(),
            size: None,
            allow_loopback: false,
            poll: PollConfig::default(),
        }
    }

    /// Build a FAL queue image tool.
    #[must_use]
    pub fn fal() -> Self {
        Self {
            backend: ImageBackend::Fal,
            base_url: "https://queue.fal.run".to_owned(),
            api_key_env: "FAL_KEY".to_owned(),
            model: "fal-ai/flux/schnell".to_owned(),
            size: None,
            allow_loopback: false,
            poll: PollConfig::default(),
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the default image size.
    #[must_use]
    pub fn with_size(mut self, size: impl Into<String>) -> Self {
        self.size = Some(size.into());
        self
    }

    /// Override the polling policy used by the FAL backend.
    #[must_use]
    pub const fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Execute generation with an explicit media context.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        self.run_with_safety_policy(args, context, &context.safety_policy())
            .await
    }

    async fn run_with_safety_policy(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
        safety_policy: &OutboundSafetyPolicy,
    ) -> HermesResult<ToolResult> {
        let prompt = required_string(&args, "prompt")?;
        let path = required_string(&args, "path")?;
        // Best-effort preflight before spending money on a remote request; workspace
        // confinement and file-safety checks are re-enforced immediately before every
        // atomic write.
        validate_media_write_path(context.path_policy, safety_policy, Path::new(&path))?;
        context.path_policy.check_write(Path::new(&path))?;
        let model = optional_string(&args, "model")?.unwrap_or_else(|| self.model.clone());
        let size = optional_string(&args, "size")?.or_else(|| self.size.clone());
        let quality = optional_string(&args, "quality")?;
        let count = optional_u64(&args, "count")?
            .map(|value| {
                if !(1..=8).contains(&value) {
                    return Err(invalid_arguments("'count' must be between 1 and 8"));
                }
                u8::try_from(value)
                    .map_err(|_| invalid_arguments("'count' must be between 1 and 8"))
            })
            .transpose()?
            .unwrap_or(1);
        for index in 1..usize::from(count) {
            let numbered = numbered_image_path(Path::new(&path), index);
            validate_media_write_path(context.path_policy, safety_policy, &numbered)?;
            context.path_policy.check_write(&numbered)?;
        }
        let request = ImageGenRequest {
            prompt,
            model: Some(model),
            size,
            quality,
            count,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider: Box<dyn ImageGenProvider> = match self.backend {
            ImageBackend::OpenAi => Box::new(if self.allow_loopback {
                OpenAiImageProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
            } else {
                OpenAiImageProvider::new(api_key.as_str(), &self.base_url)?
            }),
            ImageBackend::Fal => Box::new(
                (if self.allow_loopback {
                    FalImageProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
                } else {
                    FalImageProvider::new(api_key.as_str(), &self.base_url)?
                })
                .with_poll_config(self.poll),
            ),
        };
        let response = provider.generate(&request).await?;
        if response.images.is_empty() {
            return Err(HermesError::Provider(
                "image provider returned no images".to_owned(),
            ));
        }
        let ImageGenResponse {
            images,
            provider: provider_name,
            model: response_model,
        } = response;
        let count = images.len();
        let total_bytes = images.iter().fold(0_usize, |total, image| {
            total.saturating_add(image.bytes.len())
        });
        let first_mime = images[0].mime_type.clone();
        let first_bytes = images[0].bytes.len();
        let revised = images[0]
            .revised_prompt
            .as_deref()
            .map(|text| truncate_chars(&redact_for_tool(text, context), MAX_REVISED_PROMPT_CHARS));

        // Every returned image is written: a multi-image response whose extras
        // were dropped would leave the caller believing it received only the
        // first one. Paths derive from the requested name (`cat.png`,
        // `cat-2.png`, ...) and each write is confined atomically.
        let path_policy = context.path_policy.clone();
        let safety_policy = safety_policy.clone();
        let base_path = Path::new(&path).to_path_buf();
        let targets = tokio::task::spawn_blocking(move || {
            let numbered = (0..images.len())
                .map(|index| numbered_image_path(&base_path, index))
                .collect::<Vec<_>>();
            for target in &numbered {
                validate_media_write_path(&path_policy, &safety_policy, target)?;
                path_policy.check_write(target)?;
            }
            let mut written = Vec::with_capacity(images.len());
            for (target, image) in numbered.iter().zip(images.iter()) {
                let written_path =
                    write_generated_image_with_policy(&path_policy, &safety_policy, target, image)?;
                written.push(written_path);
            }
            Ok::<_, HermesError>(written)
        })
        .await
        .map_err(|error| {
            HermesError::Io(std::io::Error::other(format!(
                "generated image write task failed: {error}"
            )))
        })??;
        let root = context.path_policy.root();
        let written = targets
            .iter()
            .map(|target| workspace_relative_path(target, root))
            .collect::<Vec<_>>();
        let relative_path = written.first().cloned().unwrap_or_else(|| path.clone());
        let metadata = json!({
            "status": "ok",
            "provider": provider_name,
            "model": response_model,
            "path": relative_path,
            "paths": written,
            "count": count,
            "mime_type": first_mime,
            "bytes": first_bytes,
            "total_bytes": total_bytes,
            "revised_prompt": revised,
        });
        Ok(tool_success(metadata))
    }
}

/// Derive the output path for the `index`-th image of one response.
///
/// The first image keeps the requested path exactly; later images gain a
/// `-<n>` suffix before the extension so a batch never overwrites its own
/// earlier files.
fn numbered_image_path(base: &Path, index: usize) -> PathBuf {
    if index == 0 {
        return base.to_path_buf();
    }
    let extension = base.extension().and_then(|value| value.to_str());
    let stem = base
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("image");
    let file_name = match extension {
        Some(extension) if !extension.is_empty() => format!("{stem}-{}.{extension}", index + 1),
        _ => format!("{stem}-{}", index + 1),
    };
    match base.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.join(file_name),
        _ => PathBuf::from(file_name),
    }
}

impl Default for ImageGenerationTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for ImageGenerationTool {
    fn name(&self) -> &str {
        "image_generation"
    }

    fn description(&self) -> &str {
        "Generate an image from a prompt and save it inside the workspace."
    }

    fn toolset(&self) -> &str {
        "media"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Image description."},
                "path": {"type": "string", "description": "Workspace-relative output image path."},
                "model": {"type": "string", "description": "Optional provider model."},
                "size": {"type": "string", "description": "Optional size hint."},
                "quality": {"type": "string", "description": "Optional quality hint."},
                "count": {"type": "integer", "minimum": 1, "maximum": 8}
            },
            "required": ["prompt", "path"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        let safety_policy =
            media_safety_policy(context.path_policy.root(), Some(context.hermes_home.root()));
        let media_context = MediaToolContext::from(context);
        self.run_with_safety_policy(args, &media_context, &safety_policy)
            .await
    }
}

/// One video job's arguments, judged before any provider call.
struct VideoJobPlan {
    /// Provider model path to submit.
    model: String,
    /// Whole-second duration to submit, when one was requested.
    duration_seconds: Option<u32>,
    /// Aspect ratio to submit, when one was requested.
    aspect_ratio: Option<String>,
}

/// Settings this client recognizes but cannot put in a submission.
///
/// They are refused instead of dropped, so a job never bills a setting it did
/// not run.
const UNSUBMITTED_VIDEO_ARGUMENTS: &[&str] = &[
    "audio",
    "model_options",
    "negative_prompt",
    "reference_audio_urls",
    "reference_image_urls",
    "reference_video_urls",
    "resolution",
    "seed",
    "task",
    "upscale",
];

/// Whether a supplied argument asks for nothing.
///
/// A blank negative prompt requests no exclusion, so it passes like an omitted
/// one; every other supplied setting has to be carried by the submission.
fn asks_for_nothing(name: &str, value: &Value) -> bool {
    name == "negative_prompt" && value.as_str().is_some_and(str::is_empty)
}

/// Read and bound the legacy one-to-sixty second duration argument.
fn legacy_duration(args: &Value, key: &str) -> HermesResult<Option<u32>> {
    optional_u64(args, key)?
        .map(|value| {
            if !(1..=60).contains(&value) {
                return Err(invalid_arguments(format!(
                    "'{key}' must be between 1 and 60"
                )));
            }
            u32::try_from(value)
                .map_err(|_| invalid_arguments(format!("'{key}' must be between 1 and 60")))
        })
        .transpose()
}

/// Judge one video job from raw arguments before any secret is resolved, any
/// media is read, or any request is sent.
///
/// A catalogued family is judged by the single strict-settings path: the
/// duration must be a whole number the endpoint offers, the aspect ratio and
/// resolution must be ones it runs, and a start image keeps its framing. A
/// selection outside the catalog keeps the legacy duration bounds, so other
/// models are unchanged.
fn plan_video_job(
    args: &Value,
    default_model: &str,
    prompt: &str,
    image_url: Option<&str>,
    resolution: Option<&str>,
) -> HermesResult<VideoJobPlan> {
    let selection = optional_string(args, "model")?.unwrap_or_else(|| default_model.to_owned());
    let aspect_ratio = optional_string(args, "aspect_ratio")?;
    let modality = if image_url.is_some() {
        GenerationModality::Image
    } else {
        GenerationModality::Text
    };
    let family = normalize_video_family(&selection).and_then(video_family);
    // A catalogued family runs on the endpoint its modality names; any other
    // selection is submitted as it was given.
    let model = family
        .and_then(|family| match modality {
            GenerationModality::Image => family.image_endpoint,
            _ => family.text_endpoint,
        })
        .map_or(selection, str::to_owned);
    let duration_seconds = match family {
        Some(family) => {
            let references = ReferenceInputs::default();
            let outcome = validate_video_job(&VideoJobSettings {
                family_id: family.id,
                modality,
                prompt,
                aspect_ratio: aspect_ratio.as_deref(),
                resolution,
                negative_prompt: None,
                audio: None,
                seed: None,
                upscale: None,
                duration: args.get("duration_seconds"),
                model_options: None,
                references: &references,
            })
            .map_err(invalid_arguments)?;
            if family.strict_duration {
                outcome
                    .duration
                    .map(|seconds| {
                        u32::try_from(seconds).map_err(|_| {
                            invalid_arguments("'duration_seconds' must be between 1 and 60")
                        })
                    })
                    .transpose()?
            } else {
                legacy_duration(args, "duration_seconds")?
            }
        }
        None => legacy_duration(args, "duration_seconds")?,
    };
    for name in UNSUBMITTED_VIDEO_ARGUMENTS {
        if args
            .get(*name)
            .is_some_and(|value| !value.is_null() && !asks_for_nothing(name, value))
        {
            return Err(invalid_arguments(format!(
                "'{name}' cannot be submitted by this video provider; omit it"
            )));
        }
    }
    Ok(VideoJobPlan {
        model,
        duration_seconds,
        aspect_ratio,
    })
}

/// `video_generation` tool: submit and poll a FAL-compatible video job.
#[derive(Debug, Clone)]
pub struct VideoGenerationTool {
    base_url: String,
    api_key_env: String,
    model: String,
    allow_loopback: bool,
    poll: PollConfig,
}

impl VideoGenerationTool {
    /// Build a FAL-compatible video tool.
    #[must_use]
    pub fn new() -> Self {
        Self {
            base_url: "https://queue.fal.run".to_owned(),
            api_key_env: "FAL_KEY".to_owned(),
            model: "fal-ai/veo3".to_owned(),
            allow_loopback: false,
            poll: PollConfig::default(),
        }
    }

    /// Override the provider base URL and loopback policy.
    #[must_use]
    pub fn with_base_url(mut self, base_url: impl Into<String>, allow_loopback: bool) -> Self {
        self.base_url = base_url.into();
        self.allow_loopback = allow_loopback;
        self
    }

    /// Override the secret key used to resolve the provider API key.
    #[must_use]
    pub fn with_api_key_env(mut self, key_env: impl Into<String>) -> Self {
        self.api_key_env = key_env.into();
        self
    }

    /// Override the default model.
    #[must_use]
    pub fn with_model(mut self, model: impl Into<String>) -> Self {
        self.model = model.into();
        self
    }

    /// Override the polling policy.
    #[must_use]
    pub const fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Execute video generation with an explicit media context.
    ///
    /// Every argument is judged before a credential is resolved, before any
    /// media is fetched, and before a job is submitted. A resolution that is
    /// not text is refused first of all, and a catalogued family's duration,
    /// aspect ratio, and resolution are refused rather than adjusted.
    pub async fn run(
        &self,
        args: Value,
        context: &MediaToolContext<'_>,
    ) -> HermesResult<ToolResult> {
        // Refused before any other argument is read.
        let resolution =
            ensure_text_resolution(args.get("resolution")).map_err(invalid_arguments)?;
        let prompt = required_string(&args, "prompt")?;
        let image_url = optional_string(&args, "image_url")?;
        let plan = plan_video_job(
            &args,
            &self.model,
            &prompt,
            image_url.as_deref(),
            resolution.as_deref(),
        )?;
        if let Some(url) = image_url.as_deref() {
            validate_media_endpoint(url, self.allow_loopback)?;
        }
        let request = VideoGenRequest {
            prompt,
            model: Some(plan.model),
            image_url,
            duration_seconds: plan.duration_seconds,
            aspect_ratio: plan.aspect_ratio,
        };
        let api_key = resolve_secret(context, &self.api_key_env)?;
        let provider = (if self.allow_loopback {
            FalVideoProvider::new_with_loopback(api_key.as_str(), &self.base_url)?
        } else {
            FalVideoProvider::new(api_key.as_str(), &self.base_url)?
        })
        .with_poll_config(self.poll);
        let job = provider.submit(&request).await?;
        let polled = provider.wait(&job).await?;
        let status = match polled.status {
            crate::generation::VideoJobStatus::Queued => "queued",
            crate::generation::VideoJobStatus::Running => "running",
            crate::generation::VideoJobStatus::Completed => "completed",
            crate::generation::VideoJobStatus::Failed => "failed",
        };
        let failed = polled.status == crate::generation::VideoJobStatus::Failed;
        let error = polled
            .error
            .as_deref()
            .map(|text| redact_for_tool(text, context));
        let video_url = polled
            .video_url
            .as_deref()
            .map(|url| sanitize_video_url(url, self.allow_loopback, context))
            .transpose()?;
        let request_id = redact_for_tool(&polled.request_id, context);
        let metadata = json!({
            "status": status,
            "provider": job.provider,
            "request_id": request_id,
            "model": job.model,
            "video_url": video_url,
            "error": error,
        });
        Ok(tool_result(metadata, failed))
    }
}

impl Default for VideoGenerationTool {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait]
impl Tool for VideoGenerationTool {
    fn name(&self) -> &str {
        "video_generation"
    }

    fn description(&self) -> &str {
        "Generate a video from a prompt, polling the provider until completion."
    }

    fn toolset(&self) -> &str {
        "media"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Video description."},
                "model": {"type": "string", "description": "Optional provider model."},
                "image_url": {"type": "string", "description": "Optional reference image URL."},
                "duration_seconds": {"type": "integer", "minimum": 1, "maximum": 60},
                "aspect_ratio": {
                    "type": "string",
                    "description": "Optional output aspect ratio such as 16:9. Omit beside image_url: the start image sets the framing."
                }
            },
            "required": ["prompt"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, context: &ToolContext) -> HermesResult<ToolResult> {
        self.run(args, &MediaToolContext::from(context)).await
    }
}

/// Convenience constructor for the local command TTS provider.
#[must_use]
pub fn command_tts_provider(
    program: impl Into<String>,
    args: Vec<String>,
    format: AudioFormat,
) -> CommandTtsProvider {
    CommandTtsProvider::new(program, args, format)
}

/// Convenience constructor for the local command STT provider.
#[must_use]
pub fn command_stt_provider(program: impl Into<String>, args: Vec<String>) -> CommandSttProvider {
    CommandSttProvider::new(program, args)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    /// Base64 of a minimal PNG header whose `IHDR` declares bounded dimensions.
    fn bounded_png_base64() -> String {
        use base64::Engine as _;

        let length = 13_u32.to_be_bytes();
        let width = 64_u32.to_be_bytes();
        let height = 32_u32.to_be_bytes();
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&length);
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&width);
        png.extend_from_slice(&height);
        base64::engine::general_purpose::STANDARD.encode(png)
    }

    #[test]
    fn numbered_image_paths_suffix_every_extra_image() {
        assert_eq!(
            numbered_image_path(Path::new("dir/cat.png"), 0),
            PathBuf::from("dir/cat.png")
        );
        assert_eq!(
            numbered_image_path(Path::new("dir/cat.png"), 1),
            PathBuf::from("dir/cat-2.png")
        );
        assert_eq!(
            numbered_image_path(Path::new("cat"), 2),
            PathBuf::from("cat-3")
        );
        assert_eq!(
            numbered_image_path(Path::new("cat.tar.gz"), 1),
            PathBuf::from("cat.tar-2.gz")
        );
    }

    #[tokio::test]
    async fn image_generation_writes_every_returned_image() {
        use axum::Router;
        use axum::routing::post;

        let png_b64 = bounded_png_base64();
        let app = Router::new().route(
            "/v1/images/generations",
            post(move || {
                let png_b64 = png_b64.clone();
                async move {
                    axum::Json(json!({
                        "data": [
                            {"b64_json": png_b64},
                            {"b64_json": png_b64},
                            {"b64_json": png_b64}
                        ]
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-test-openai-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);

        let tool = ImageGenerationTool::new().with_base_url(format!("http://{addr}"), true);
        let result = tool
            .run(json!({"prompt": "cat", "path": "images/cat.png"}), &context)
            .await
            .unwrap();
        handle.abort();

        assert_eq!(result.metadata["count"], 3);
        assert_eq!(result.metadata["path"], "images/cat.png");
        // Each returned image is the same 24-byte header.
        assert_eq!(result.metadata["total_bytes"], 3 * 24);
        let paths = result.metadata["paths"].as_array().unwrap();
        assert_eq!(paths.len(), 3);
        assert_eq!(paths[0], json!("images/cat.png"));
        assert_eq!(paths[1], json!("images/cat-2.png"));
        assert_eq!(paths[2], json!("images/cat-3.png"));
        for relative in ["images/cat.png", "images/cat-2.png", "images/cat-3.png"] {
            assert!(
                directory.path().join(relative).is_file(),
                "{relative} was not written"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn read_audio_rejects_symlinks_and_directories() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::create_dir(directory.path().join("real")).unwrap();
        std::fs::write(directory.path().join("real/input.wav"), b"audio").unwrap();
        std::fs::create_dir(directory.path().join("directory.wav")).unwrap();
        symlink("real/input.wav", directory.path().join("linked.wav")).unwrap();
        symlink("real", directory.path().join("linked-parent")).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);

        for path in ["linked.wav", "linked-parent/input.wav", "directory.wav"] {
            let error = context.read_audio(path).unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
    }

    #[test]
    fn write_media_creates_nested_parents() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);

        let target = context
            .write_media("nested/media/output.wav", b"audio")
            .unwrap();
        assert_eq!(target, policy.root().join("nested/media/output.wav"));
        assert_eq!(std::fs::read(target).unwrap(), b"audio");
    }

    #[cfg(unix)]
    #[test]
    fn write_media_rejects_symlink_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        std::fs::write(directory.path().join("original.wav"), b"original").unwrap();
        symlink("original.wav", directory.path().join("linked.wav")).unwrap();
        symlink("missing.wav", directory.path().join("dangling.wav")).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);

        for path in ["linked.wav", "dangling.wav"] {
            let error = context.write_media(path, b"replacement").unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
        assert_eq!(
            std::fs::read(directory.path().join("original.wav")).unwrap(),
            b"original"
        );
        assert!(!directory.path().join("missing.wav").exists());
    }

    #[test]
    fn truncate_transcript_reserves_ellipsis_inside_byte_cap() {
        let ascii = "a".repeat(MAX_TOOL_TRANSCRIPT_BYTES + 64);
        let truncated = truncate_transcript(&ascii);
        assert!(truncated.len() <= MAX_TOOL_TRANSCRIPT_BYTES);
        assert_eq!(truncated.len(), MAX_TOOL_TRANSCRIPT_BYTES);
        assert!(truncated.ends_with("..."));

        let multibyte = "é".repeat(MAX_TOOL_TRANSCRIPT_BYTES);
        let truncated = truncate_transcript(&multibyte);
        assert!(truncated.len() <= MAX_TOOL_TRANSCRIPT_BYTES);
        assert!(truncated.ends_with("..."));
        assert!(truncated.is_char_boundary(truncated.len()));
    }

    #[test]
    fn optional_string_refuses_present_blank_and_non_string_values() {
        // Absent and null both mean omitted.
        assert_eq!(optional_string(&json!({}), "voice").unwrap(), None);
        assert_eq!(
            optional_string(&json!({"voice": null}), "voice").unwrap(),
            None
        );

        // A present blank is refused, not read as omitted.
        for blank in ["", " ", "\t\n "] {
            let error = optional_string(&json!({"voice": blank}), "voice").unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("'voice' must be a non-empty string"),
                "{blank}: {error}"
            );
        }

        // A present non-string is refused rather than coerced.
        for malformed in [json!(7), json!(true), json!([]), json!({}), json!(1.5)] {
            let error = optional_string(&json!({"voice": malformed}), "voice").unwrap_err();
            assert!(
                error.to_string().contains("'voice' must be a string"),
                "{malformed}: {error}"
            );
        }

        assert_eq!(
            optional_string(&json!({"voice": "  alloy "}), "voice").unwrap(),
            Some("alloy".to_owned())
        );
    }

    #[tokio::test]
    async fn image_generation_tool_redacts_and_truncates_revised_prompt() {
        use axum::Router;
        use axum::routing::post;

        let secret = "top_secret_revised_prompt_token_42";
        // Place the secret directly across the 4,096-char truncation boundary.
        let revised = format!("{}{secret}{}", "p".repeat(4_085), "q".repeat(500));
        let png_b64 = bounded_png_base64();
        let app = Router::new().route(
            "/v1/images/generations",
            post(move || {
                let revised = revised.clone();
                let png_b64 = png_b64.clone();
                async move {
                    axum::Json(json!({
                        "data": [{"b64_json": png_b64, "revised_prompt": revised}]
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-test-openai-key").unwrap();
        secrets.set("EXTRA_SECRET", secret).unwrap();
        let context = MediaToolContext::new(&policy, &secrets);

        let tool = ImageGenerationTool::new().with_base_url(format!("http://{addr}"), true);
        let result = tool
            .run(json!({"prompt": "cat", "path": "cat.png"}), &context)
            .await
            .unwrap();
        handle.abort();

        let returned = result.metadata["revised_prompt"].as_str().unwrap();
        assert_eq!(returned.chars().count(), MAX_REVISED_PROMPT_CHARS);
        assert!(!returned.contains("top_secret"), "{returned}");
        assert!(returned.ends_with("..."), "{returned}");
        assert_eq!(result.metadata["path"], "cat.png");
    }

    #[tokio::test]
    async fn image_generation_tool_rejects_out_of_range_count() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = ImageGenerationTool::new();
        for count in [0_u64, 9, 255] {
            let error = tool
                .run(
                    json!({"prompt": "cat", "path": "cat.png", "count": count}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
            assert!(error.to_string().contains("1 and 8"), "{error}");
        }
    }

    #[tokio::test]
    async fn video_generation_tool_rejects_out_of_range_duration() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        for duration in [0_u64, 61, u64::from(u32::MAX)] {
            let error = tool
                .run(
                    json!({"prompt": "paper boat", "duration_seconds": duration}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
            assert!(error.to_string().contains("1 and 60"), "{error}");
        }
    }

    #[tokio::test]
    async fn video_generation_refuses_a_non_text_resolution_before_any_network_io() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let submissions = Arc::new(AtomicUsize::new(0));
        let counter = submissions.clone();
        let app = Router::new().route(
            "/bytedance/seedance-2.6/text-to-video",
            post(move || {
                let counter = counter.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    axum::Json(json!({
                        "request_id": "never-submitted",
                        "status_url": "https://status.example.invalid/status",
                        "response_url": "https://status.example.invalid/result"
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAL_KEY", "tool-fal-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new().with_base_url(format!("http://{addr}"), true);

        // A resolution that is not text is refused before a credential is
        // resolved or a job is submitted, and a blank one is not omitted.
        for resolution in [
            json!(720),
            json!(720.0),
            json!(true),
            json!([]),
            json!({}),
            json!(""),
            json!("  "),
        ] {
            let error = tool
                .run(
                    json!({
                        "prompt": "a heron",
                        "model": "seedance-2.6",
                        "resolution": resolution,
                    }),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Tool(_)),
                "{resolution}: {error:?}"
            );
            assert!(
                error.to_string().contains("resolution"),
                "{resolution}: {error}"
            );
        }
        // A blank resolution is not read as omitted for either generation tier.
        for model in ["seedance-2.5", "seedance-2.6"] {
            let error = tool
                .run(
                    json!({"prompt": "a heron", "model": model, "resolution": ""}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{model}: {error:?}");
            assert!(error.to_string().contains("resolution"), "{model}: {error}");
        }
        assert_eq!(submissions.load(Ordering::SeqCst), 0);
        handle.abort();
    }

    #[tokio::test]
    async fn video_generation_runs_seedance_2_6_with_a_strict_duration() {
        use std::sync::{Arc, Mutex};
        use std::time::Duration;

        use axum::Router;
        use axum::routing::{get, post};

        let bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let submit_base = base.clone();
        let status_base = base.clone();
        let recorder = bodies.clone();
        let app = Router::new()
            .route(
                "/bytedance/seedance-2.6/text-to-video",
                post(move |body: axum::Json<Value>| {
                    let recorder = recorder.clone();
                    let submit_base = submit_base.clone();
                    async move {
                        recorder.lock().unwrap().push(body.0);
                        axum::Json(json!({
                            "request_id": "video-strict-duration",
                            "status_url": format!("{submit_base}/status"),
                            "response_url": format!("{submit_base}/result")
                        }))
                    }
                }),
            )
            .route(
                "/status",
                get(move || {
                    let status_base = status_base.clone();
                    async move {
                        axum::Json(json!({
                            "status": "COMPLETED",
                            "video": {"url": format!("{status_base}/clip.mp4")}
                        }))
                    }
                }),
            );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAL_KEY", "tool-fal-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new()
            .with_base_url(&base, true)
            .with_poll_config(PollConfig {
                max_attempts: 2,
                interval: Duration::from_millis(1),
            });

        // Whole numbers reach the endpoint unchanged, including the spellings
        // a plain integer reader would have refused.
        for duration in [json!(8), json!("8"), json!(8.0)] {
            let result = tool
                .run(
                    json!({
                        "prompt": "a heron",
                        "model": "seedance-2.6",
                        "duration_seconds": duration,
                        "aspect_ratio": "16:9",
                    }),
                    &context,
                )
                .await
                .unwrap_or_else(|error| panic!("{duration}: {error}"));
            assert!(!result.is_error, "{}", result.output);
        }
        handle.abort();

        let submitted = bodies.lock().unwrap();
        assert_eq!(submitted.len(), 3);
        for body in submitted.iter() {
            assert_eq!(body["duration"], json!(8));
            assert_eq!(body["aspect_ratio"], json!("16:9"));
            assert_eq!(body["prompt"], "a heron");
        }
    }

    #[tokio::test]
    async fn video_generation_refuses_an_unreadable_duration() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        // An unreadable or out-of-bounds duration is never rounded or clamped.
        for duration in [json!(45), json!(4.5), json!("4.5"), json!(3)] {
            let error = tool
                .run(
                    json!({
                        "prompt": "a heron",
                        "model": "seedance-2.6",
                        "duration_seconds": duration,
                    }),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Tool(_)),
                "{duration}: {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn video_generation_refuses_a_fixed_aspect_beside_a_start_image() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        // No key is configured, so any argument set that passes validation
        // fails next at credential resolution: a refactor that skipped the
        // gate would surface as a configuration error instead.
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        let error = tool
            .run(
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "image_url": "https://cdn.example.com/start.png",
                    "aspect_ratio": "16:9",
                }),
                &context,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
        assert!(error.to_string().contains("aspect_ratio"), "{error}");

        // `auto` is still a start-image job, so it passes the gate and stops at
        // the missing credential.
        let error = tool
            .run(
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "image_url": "https://cdn.example.com/start.png",
                    "aspect_ratio": "auto",
                }),
                &context,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Config(_)), "{error:?}");
    }

    #[tokio::test]
    async fn video_generation_refuses_settings_this_client_cannot_submit() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        for (name, args) in [
            (
                "resolution",
                json!({"prompt": "a heron", "model": "seedance-2.6", "resolution": "1080p"}),
            ),
            (
                "resolution",
                json!({"prompt": "a heron", "model": "muse-video-2", "resolution": "720p"}),
            ),
            (
                "model_options",
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "model_options": {"task": "reference", "seed": 4}
                }),
            ),
            (
                "seed",
                json!({"prompt": "a heron", "model": "seedance-2.6", "seed": 4}),
            ),
            (
                "reference_video_urls",
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "reference_video_urls": ["https://cdn.example.com/source.mp4"]
                }),
            ),
            (
                "negative_prompt",
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "negative_prompt": "blurry"
                }),
            ),
        ] {
            let error = tool.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{name}: {error:?}");
            assert!(error.to_string().contains(name), "{name}: {error}");
        }

        // A blank negative prompt asks for nothing, so it passes like an
        // omitted one and the job stops at the missing credential instead.
        let error = tool
            .run(
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "negative_prompt": "",
                }),
                &context,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Config(_)), "{error:?}");

        // Explicit nulls are omitted, never judged as supplied settings.
        let error = tool
            .run(
                json!({
                    "prompt": "a heron",
                    "model": "seedance-2.6",
                    "resolution": null,
                    "seed": null,
                }),
                &context,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Config(_)), "{error:?}");
    }

    #[tokio::test]
    async fn video_generation_bounds_muse_video_2_before_any_provider_call() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        for (args, expected) in [
            (
                json!({"prompt": "a violin", "model": "muse-video-2", "duration_seconds": 45}),
                "4 to 30",
            ),
            (
                json!({"prompt": "a violin", "model": "muse-video-2", "duration_seconds": 4.5}),
                "whole number",
            ),
            (
                json!({
                    "prompt": "a violin",
                    "model": "muse-video-2",
                    "duration_seconds": 8,
                    "resolution": "4k"
                }),
                "720p",
            ),
        ] {
            let error = tool.run(args, &context).await.unwrap_err();
            assert!(
                matches!(&error, HermesError::Tool(_)),
                "{expected}: {error:?}"
            );
            assert!(error.to_string().contains(expected), "{expected}: {error}");
        }

        // The per-modality prompt bound is enforced before the credential is
        // resolved, and an ordinary request stops at that credential.
        let long = "p".repeat(31_965);
        let error = tool
            .run(
                json!({
                    "prompt": long,
                    "model": "meta/muse-video-2/image-to-video",
                    "image_url": "https://cdn.example.com/start.png"
                }),
                &context,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
        assert!(error.to_string().contains("at most 31964"), "{error}");
        let error = tool
            .run(
                json!({"prompt": "a violin", "model": "muse-video-2"}),
                &context,
            )
            .await
            .unwrap_err();
        assert!(matches!(&error, HermesError::Config(_)), "{error:?}");
    }

    #[tokio::test]
    async fn speak_tool_rejects_invalid_speed_before_provider_call() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::new();
        for speed in [1e308_f64, 0.0, -1.0, 5.0] {
            let error = tool
                .run(
                    json!({"text": "hello", "path": "out.mp3", "speed": speed}),
                    &context,
                )
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
            assert!(error.to_string().contains("speed"), "{error}");
        }
        for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(validate_speed(value).is_err());
        }
        assert!(validate_speed(0.25).is_ok());
        assert!(validate_speed(4.0).is_ok());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn edge_speak_tool_reports_edge_and_trims_clip_padding() {
        let rate = 24_000_usize;
        let mut samples = vec![0_i16; rate / 5];
        samples.extend(vec![3_000_i16; rate / 2]);
        samples.extend(vec![0_i16; rate * 9 / 10]);
        let fixture = crate::audio::build_wav_pcm16(&samples, 24_000, 1).unwrap();
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("edge-padded.wav");
        std::fs::write(&source, &fixture).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::edge()
            .with_command(
                "/bin/cp",
                vec![source.to_string_lossy().into_owned(), "{output}".to_owned()],
            )
            .with_format(AudioFormat::Wav);
        let result = tool
            .run(
                json!({"text": "one sentence", "path": "edge/out.wav", "format": "wav"}),
                &context,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["provider"], "edge");
        let written = std::fs::read(directory.path().join("edge/out.wav")).unwrap();
        assert!(written.len() < fixture.len(), "{}", written.len());
    }

    /// A stub ffmpeg that keeps what it is given on standard input and
    /// answers with `answer`, an executable script.
    #[cfg(unix)]
    fn stub_ffmpeg(directory: &Path, answer: &Path) -> (PathBuf, PathBuf) {
        use std::os::unix::fs::PermissionsExt as _;

        let received = directory.join("received.bin");
        let decoder = directory.join("ffmpeg");
        std::fs::write(
            &decoder,
            format!(
                "#!/bin/sh\ncat > \"{}\"\ncat \"{}\"\n",
                received.display(),
                answer.display()
            ),
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&decoder).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&decoder, permissions).unwrap();
        (decoder, received)
    }

    /// Two sentences too long to share one playback chunk.
    fn two_sentence_reply() -> String {
        let long = "word ".repeat(20);
        format!("First sentence {long}ends here. Second sentence {long}ends here too.")
    }

    /// The padded Edge clip every stub answers with: 200 ms of silence, half a
    /// second of sound, then 900 ms of silence, at 24 kHz.
    fn padded_edge_clip() -> Vec<u8> {
        let rate = 24_000_usize;
        let mut samples = vec![0_i16; rate / 5];
        samples.extend(vec![3_000_i16; rate / 2]);
        samples.extend(vec![0_i16; rate * 9 / 10]);
        crate::audio::build_wav_pcm16(&samples, 24_000, 1).unwrap()
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_multi_sentence_default_edge_reply_is_paced_per_sentence_and_joined() {
        let padded = padded_edge_clip();
        let clip = vec![0xff, 0xfb, 0x90, 0x64];
        let directory = tempfile::tempdir().unwrap();
        let mp3 = directory.path().join("edge-clip.mp3");
        let padded_path = directory.path().join("padded.wav");
        std::fs::write(&mp3, &clip).unwrap();
        std::fs::write(&padded_path, &padded).unwrap();
        let (decoder, received) = stub_ffmpeg(directory.path(), &padded_path);
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let safety = context.safety_policy();
        let edge = || {
            SpeakTool::edge().with_command(
                "/bin/cp",
                vec![mp3.to_string_lossy().into_owned(), "{output}".to_owned()],
            )
        };

        // The default Edge tool synthesizes MP3; its sentences are decoded
        // and paced, and the paced WAV clips are joined into the one file.
        let result = edge()
            .speak_with(
                json!({"text": two_sentence_reply(), "path": "reply.mp3"}),
                &context,
                &safety,
                Some(&decoder),
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.metadata["provider"], "edge");
        assert_eq!(result.metadata["format"], "wav");
        assert_eq!(result.metadata["content_type"], "audio/wav");
        assert_eq!(result.metadata["path"], "reply.mp3");
        let written = std::fs::read(directory.path().join("reply.mp3")).unwrap();
        // 50 ms of lead, half a second of sound, and 350 ms of tail: 21_600
        // samples at 24 kHz, twice.
        assert_eq!(written.len(), 44 + 2 * 2 * 21_600, "{}", written.len());
        assert_eq!(std::fs::read(&received).unwrap(), clip);

        // Without ffmpeg the compressed clip cannot be paced, so the
        // utterance is synthesized whole and written as it came back.
        let result = edge()
            .speak_with(
                json!({"text": two_sentence_reply(), "path": "reply.mp3"}),
                &context,
                &safety,
                None,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["format"], "mp3");
        assert_eq!(
            std::fs::read(directory.path().join("reply.mp3")).unwrap(),
            clip
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_attached_voice_session_synthesizes_each_edge_sentence() {
        let padded = padded_edge_clip();
        let directory = tempfile::tempdir().unwrap();
        let source = directory.path().join("edge-padded.wav");
        std::fs::write(&source, &padded).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let safety = context.safety_policy();
        let history = PlaybackHistory::default();
        history.record_played("Heard before.");
        let session = VoiceModeController::new(crate::voice::VoiceMode::PushToTalk)
            .with_playback_history(history);
        let controller = Arc::new(std::sync::Mutex::new(session));
        let tool = SpeakTool::edge()
            .with_command(
                "/bin/cp",
                vec![source.to_string_lossy().into_owned(), "{output}".to_owned()],
            )
            .with_format(AudioFormat::Wav)
            .with_voice_controller(Arc::clone(&controller));

        // The attached session's played history is the tool's continuity hint.
        assert_eq!(tool.previous_utterance().as_deref(), Some("Heard before."));
        tool.speak_with(
            json!({"text": two_sentence_reply(), "path": "edge/joined.wav"}),
            &context,
            &safety,
            None,
        )
        .await
        .unwrap();
        let written = std::fs::read(directory.path().join("edge/joined.wav")).unwrap();
        assert_eq!(written.len(), 44 + 2 * 21_600 * 2, "{}", written.len());
        // Speaking to a file is not a played reply: the session's history is
        // left to the playback pipeline.
        assert_eq!(
            controller.lock().unwrap().playback_history().last_played(),
            Some("Heard before.".to_owned())
        );
        assert_eq!(controller.lock().unwrap().turn_count(), 0);
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_pinned_decoder_paces_a_multi_sentence_edge_reply_through_run() {
        let padded = padded_edge_clip();
        let clip = vec![0xff, 0xfb, 0x90, 0x64];
        let directory = tempfile::tempdir().unwrap();
        let mp3 = directory.path().join("edge-clip.mp3");
        let padded_path = directory.path().join("padded.wav");
        std::fs::write(&mp3, &clip).unwrap();
        std::fs::write(&padded_path, &padded).unwrap();
        let (decoder, received) = stub_ffmpeg(directory.path(), &padded_path);
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::edge()
            .with_command(
                "/bin/cp",
                vec![mp3.to_string_lossy().into_owned(), "{output}".to_owned()],
            )
            .with_ffmpeg(Some(decoder));

        // The pinned decoder, not whatever the host has, paces the reply
        // `run` synthesizes.
        let result = tool
            .run(
                json!({"text": two_sentence_reply(), "path": "reply.mp3"}),
                &context,
            )
            .await
            .unwrap();
        assert_eq!(result.metadata["format"], "wav");
        let written = std::fs::read(directory.path().join("reply.mp3")).unwrap();
        assert_eq!(written.len(), 44 + 2 * 2 * 21_600, "{}", written.len());
        assert_eq!(std::fs::read(&received).unwrap(), clip);
    }

    #[tokio::test]
    async fn media_tools_refuse_blank_optional_strings_before_secret_resolution() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        // No provider API key is configured: an argument set that passed
        // validation would fail next at secret resolution, so an argument
        // validation error proves the refusal happens first.
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let wav = crate::audio::build_wav_pcm16(&[0, 1, 2, 3], 16_000, 1).unwrap();
        std::fs::write(directory.path().join("voice.wav"), wav).unwrap();

        let speak = SpeakTool::new();
        let speak_cases = [
            (
                "voice",
                json!({"text": "hello", "path": "out.mp3", "voice": " "}),
            ),
            (
                "model",
                json!({"text": "hello", "path": "out.mp3", "model": ""}),
            ),
            (
                "format",
                json!({"text": "hello", "path": "out.mp3", "format": " "}),
            ),
            (
                "instructions",
                json!({"text": "hello", "path": "out.mp3", "instructions": ""}),
            ),
        ];
        for (field, args) in speak_cases {
            let error = speak.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{field}: {error:?}");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }

        let transcribe = TranscribeTool::new();
        let transcribe_cases = [
            ("model", json!({"path": "voice.wav", "model": " "})),
            ("language", json!({"path": "voice.wav", "language": ""})),
            ("prompt", json!({"path": "voice.wav", "prompt": " "})),
            ("format", json!({"path": "voice.wav", "format": ""})),
        ];
        for (field, args) in transcribe_cases {
            let error = transcribe.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{field}: {error:?}");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }

        let image = ImageGenerationTool::new();
        let image_cases = [
            (
                "model",
                json!({"prompt": "a cat", "path": "cat.png", "model": " "}),
            ),
            (
                "size",
                json!({"prompt": "a cat", "path": "cat.png", "size": ""}),
            ),
            (
                "quality",
                json!({"prompt": "a cat", "path": "cat.png", "quality": " "}),
            ),
        ];
        for (field, args) in image_cases {
            let error = image.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{field}: {error:?}");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }

        let video = VideoGenerationTool::new();
        let video_cases = [
            ("model", json!({"prompt": "a dog", "model": " "})),
            (
                "aspect_ratio",
                json!({"prompt": "a dog", "aspect_ratio": ""}),
            ),
        ];
        for (field, args) in video_cases {
            let error = video.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{field}: {error:?}");
            assert!(error.to_string().contains(field), "{field}: {error}");
        }
    }

    #[test]
    fn transcribe_format_validation_requires_magic_or_explicit_raw_pcm() {
        let wav = crate::audio::build_wav_pcm16(&[0, 1, 2, 3], 16_000, 1).unwrap();
        let pcm = [0_u8, 1, 2, 3];

        assert_eq!(
            resolve_transcribe_audio_format(None, Path::new("input.wav"), &wav).unwrap(),
            AudioFormat::Wav
        );
        assert_eq!(
            resolve_transcribe_audio_format(Some(AudioFormat::Wav), Path::new("input.wav"), &wav)
                .unwrap(),
            AudioFormat::Wav
        );
        for name in ["voice.pcm", "voice.pcm16", "voice.raw", "voice.PCM"] {
            assert_eq!(
                resolve_transcribe_audio_format(Some(AudioFormat::Pcm16), Path::new(name), &pcm)
                    .unwrap(),
                AudioFormat::Pcm16
            );
        }
        assert!(
            resolve_transcribe_audio_format(Some(AudioFormat::Mp3), Path::new("input.mp3"), &wav)
                .is_err()
        );
        assert!(resolve_transcribe_audio_format(None, Path::new("voice.pcm"), &pcm).is_err());
        assert!(
            resolve_transcribe_audio_format(
                Some(AudioFormat::Pcm16),
                Path::new("voice.pcm"),
                b"odd"
            )
            .is_err()
        );
        assert!(
            resolve_transcribe_audio_format(Some(AudioFormat::Pcm16), Path::new("voice.pcm"), b"")
                .is_err()
        );

        for name in [
            ".env",
            "secret.pem",
            "key.key",
            "conf.json",
            "conf.toml",
            "notes.txt",
            "src.rs",
            "no-extension",
        ] {
            for explicit in [None, Some(AudioFormat::Wav), Some(AudioFormat::Pcm16)] {
                assert!(
                    resolve_transcribe_audio_format(explicit, Path::new(name), b"ab").is_err(),
                    "{name} {explicit:?}"
                );
            }
        }
    }

    #[tokio::test]
    async fn transcribe_tool_accepts_audio_and_rejects_non_audio_files() {
        use axum::Router;
        use axum::routing::post;

        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(|| async { axum::Json(json!({"text": "spoken"})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let wav = crate::audio::build_wav_pcm16(&[0, 1, 2, 3], 16_000, 1).unwrap();
        std::fs::write(directory.path().join("voice.wav"), wav).unwrap();
        std::fs::write(directory.path().join("raw.pcm"), b"\x00\x01\x02\x03").unwrap();
        std::fs::write(directory.path().join(".env"), b"API_KEY=abcdefghijklmnop").unwrap();
        std::fs::write(directory.path().join("notes.txt"), b"plain text").unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "tool-stt-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = TranscribeTool::new().with_base_url(format!("http://{addr}"), true);

        for args in [
            json!({"path": ".env"}),
            json!({"path": ".env", "format": "wav"}),
            json!({"path": ".env", "format": "pcm16"}),
        ] {
            let error = tool.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
        for args in [
            json!({"path": "notes.txt"}),
            json!({"path": "notes.txt", "format": "wav"}),
            json!({"path": "notes.txt", "format": "pcm16"}),
        ] {
            let error = tool.run(args, &context).await.unwrap_err();
            assert!(matches!(&error, HermesError::Validation(_)), "{error:?}");
        }

        let container_result = tool
            .run(json!({"path": "voice.wav"}), &context)
            .await
            .unwrap();
        assert_eq!(container_result.metadata["format"], "wav");
        assert_eq!(container_result.metadata["path"], "voice.wav");

        let raw_pcm_result = tool
            .run(json!({"path": "raw.pcm", "format": "pcm16"}), &context)
            .await
            .unwrap();
        assert_eq!(raw_pcm_result.metadata["format"], "pcm16");
        assert_eq!(raw_pcm_result.metadata["path"], "raw.pcm");
        assert_eq!(raw_pcm_result.metadata["text"], "spoken");
        handle.abort();
    }

    /// A stub TinyASR engine under `directory` that hears "recovered words",
    /// with the model files it needs written into `models`. Answers the
    /// engine's path.
    #[cfg(unix)]
    fn stub_tinyasr(directory: &Path, models: &Path) -> PathBuf {
        use std::os::unix::fs::PermissionsExt as _;

        use crate::stt::{TINYASR_LID_FILE, TINYASR_VAD_FILE};

        std::fs::create_dir_all(models).unwrap();
        for name in [TINYASR_LID_FILE, TINYASR_VAD_FILE, "en-ru-uk.tzf"] {
            std::fs::write(models.join(name), b"model").unwrap();
        }
        let engine = directory.join("hermes-asr");
        std::fs::write(
            &engine,
            r#"#!/bin/sh
cat >/dev/null
if [ "$1" = "detect" ]; then
  printf '%s' '{"language":"en","speech":6.0,"p":0.95}'
else
  printf '%s' '{"text":"recovered words"}'
fi
"#,
        )
        .unwrap();
        let mut permissions = std::fs::metadata(&engine).unwrap().permissions();
        permissions.set_mode(0o700);
        std::fs::set_permissions(&engine, permissions).unwrap();
        engine
    }

    /// A local transcription endpoint that hears nothing, so an empty
    /// transcript is all the configured engine ever returns. Answers its base
    /// URL and the task serving it.
    async fn silent_transcription_endpoint() -> (String, tokio::task::JoinHandle<()>) {
        use axum::Router;
        use axum::routing::post;

        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(|| async { axum::Json(json!({"text": ""})) }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        (base, handle)
    }

    /// Run `tool` over `args` for the session `home`, asking the engine
    /// installed for that home about an empty transcript.
    async fn transcribe_for_session(
        tool: &TranscribeTool,
        args: Value,
        context: &MediaToolContext<'_>,
        safety: &OutboundSafetyPolicy,
        home: &HermesHome,
    ) -> HermesResult<ToolResult> {
        tool.transcribe_in(
            args,
            context,
            safety,
            Some(home),
            TinyAsrProvider::installed_for,
        )
        .await
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn voice_note_empty_remote_transcript_uses_tinyasr_and_names_the_recording() {
        use crate::voice::VoiceMode;

        let (base, handle) = silent_transcription_endpoint().await;
        let directory = tempfile::tempdir().unwrap();
        let engine = stub_tinyasr(directory.path(), directory.path());
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        std::fs::write(directory.path().join("voice.wav"), wav).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("OPENAI_API_KEY", "tool-stt-fallback-key")
            .unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let fallback = TinyAsrProvider::new(&engine, directory.path())
            .with_language("en")
            .with_system_language("en");
        let tool = TranscribeTool::new()
            .with_base_url(&base, true)
            .with_tinyasr_fallback(fallback);
        let mut session = VoiceModeController::new(VoiceMode::PushToTalk);
        assert!(session.press_push_to_talk());
        let controller = Arc::new(std::sync::Mutex::new(session));
        let safety = context.safety_policy();
        let recovered = tool
            .run_voice_note(
                json!({"path": "voice.wav"}),
                &context,
                &safety,
                None,
                &controller,
            )
            .await
            .unwrap();
        assert_eq!(recovered.metadata["provider"], "tinyasr");
        assert_eq!(recovered.metadata["text"], "recovered words");
        assert_eq!(recovered.metadata["no_speech"], false);
        assert_eq!(recovered.metadata["accepted"], true);
        assert_eq!(
            controller
                .lock()
                .unwrap()
                .turns()
                .last()
                .map(|turn| turn.text.as_str()),
            Some("recovered words")
        );

        // An empty transcript is left empty only when the second opinion is
        // switched off: otherwise the engine installed on this host would be
        // asked.
        let plain = TranscribeTool::new()
            .with_base_url(&base, true)
            .without_tinyasr_fallback();
        let empty = plain
            .run_voice_note(
                json!({"path": "voice.wav"}),
                &context,
                &safety,
                None,
                &controller,
            )
            .await
            .unwrap();
        assert_eq!(empty.metadata["no_speech"], true);
        assert_eq!(empty.metadata["accepted"], false);
        let notice = empty.metadata["notice"].as_str().unwrap();
        assert!(notice.contains("voice.wav"), "{notice}");
        assert_eq!(controller.lock().unwrap().turn_count(), 1);
        handle.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn an_empty_transcript_goes_to_the_engine_installed_for_the_session_home() {
        use crate::stt::tinyasr_models_dir;

        let (base, handle) = silent_transcription_endpoint().await;
        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let engine = stub_tinyasr(directory.path(), &tinyasr_models_dir(home.root()));
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        std::fs::write(directory.path().join("voice.wav"), wav).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("OPENAI_API_KEY", "tool-stt-fallback-key")
            .unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let safety = context.safety_policy();
        let asked = Arc::new(std::sync::Mutex::new(Vec::new()));
        let asked_home = Arc::clone(&asked);
        // The tool itself asks this about the session home, as the installed
        // engine lookup would.
        let installed = |home: &HermesHome| {
            asked_home.lock().unwrap().push(home.root().to_path_buf());
            Some(
                TinyAsrProvider::new(&engine, tinyasr_models_dir(home.root()))
                    .with_language("en")
                    .with_downloads(false),
            )
        };
        let tool = || TranscribeTool::new().with_base_url(&base, true);

        // The default asks about the session home, and the answer wins.
        let recovered = tool()
            .transcribe_in(
                json!({"path": "voice.wav"}),
                &context,
                &safety,
                Some(&home),
                installed,
            )
            .await
            .unwrap();
        assert_eq!(recovered.metadata["provider"], "tinyasr");
        assert_eq!(recovered.metadata["text"], "recovered words");
        assert_eq!(recovered.metadata["no_speech"], false);
        assert!(
            !recovered
                .metadata
                .as_object()
                .unwrap()
                .contains_key("accepted")
        );
        assert_eq!(
            asked.lock().unwrap().as_slice(),
            [home.root().to_path_buf()].as_slice()
        );

        // Switched off, the engine is not asked at all.
        let unasked = Arc::new(std::sync::Mutex::new(Vec::new()));
        let unasked_home = Arc::clone(&unasked);
        let empty = tool()
            .without_tinyasr_fallback()
            .transcribe_in(
                json!({"path": "voice.wav"}),
                &context,
                &safety,
                Some(&home),
                |home: &HermesHome| {
                    unasked_home.lock().unwrap().push(home.root().to_path_buf());
                    Some(TinyAsrProvider::new(
                        &engine,
                        tinyasr_models_dir(home.root()),
                    ))
                },
            )
            .await
            .unwrap();
        assert_eq!(empty.metadata["provider"], "openai-stt");
        assert_eq!(empty.metadata["no_speech"], true);
        assert!(unasked.lock().unwrap().is_empty());
        handle.abort();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn a_voice_note_is_committed_through_the_attached_session() {
        use crate::stt::tinyasr_models_dir;
        use crate::voice::VoiceMode;

        let (base, handle) = silent_transcription_endpoint().await;
        let directory = tempfile::tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        let engine = stub_tinyasr(directory.path(), &tinyasr_models_dir(home.root()));
        let wav = crate::audio::build_wav_pcm16(&[0_i16; 320], 16_000, 1).unwrap();
        std::fs::write(directory.path().join("voice.wav"), wav).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("OPENAI_API_KEY", "tool-stt-fallback-key")
            .unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let safety = context.safety_policy();
        let tool = || TranscribeTool::new().with_base_url(&base, true);
        let session = VoiceModeController::new(VoiceMode::PushToTalk);
        let controller = Arc::new(std::sync::Mutex::new(session));
        assert!(controller.lock().unwrap().press_push_to_talk());
        let note = json!({"path": "voice.wav", "voice_note": true});

        // A voice note goes through the attached session. Its route asks the
        // engine installed for the session home itself, which this host does
        // not have, so the engine is pinned to stand in for it.
        let recovered = tool()
            .with_tinyasr_fallback(TinyAsrProvider::new(
                &engine,
                tinyasr_models_dir(home.root()),
            ))
            .with_voice_controller(Arc::clone(&controller));
        let committed = transcribe_for_session(&recovered, note.clone(), &context, &safety, &home)
            .await
            .unwrap();
        assert_eq!(committed.metadata["accepted"], true);
        assert_eq!(committed.metadata["provider"], "tinyasr");
        assert_eq!(
            controller
                .lock()
                .unwrap()
                .turns()
                .last()
                .map(|turn| turn.text.as_str()),
            Some("recovered words")
        );

        // A voice note nobody heard a word in names the recording instead.
        let silent = tool()
            .without_tinyasr_fallback()
            .with_voice_controller(Arc::clone(&controller));
        let empty = transcribe_for_session(&silent, note, &context, &safety, &home)
            .await
            .unwrap();
        assert_eq!(empty.metadata["no_speech"], true);
        assert_eq!(empty.metadata["accepted"], false);
        let notice = empty.metadata["notice"].as_str().unwrap();
        assert!(notice.contains("voice.wav"), "{notice}");
        assert_eq!(controller.lock().unwrap().turn_count(), 1);

        // Without a session to commit to, the note is reported uncommitted.
        let orphan = tool().without_tinyasr_fallback();
        let uncommitted = transcribe_for_session(
            &orphan,
            json!({"path": "voice.wav", "voice_note": true}),
            &context,
            &safety,
            &home,
        )
        .await
        .unwrap();
        assert_eq!(uncommitted.metadata["accepted"], false);
        assert!(uncommitted.metadata["notice"].is_string());

        // The flag is a boolean, nothing else.
        let error = transcribe_for_session(
            &tool(),
            json!({"path": "voice.wav", "voice_note": "yes"}),
            &context,
            &safety,
            &home,
        )
        .await
        .unwrap_err();
        assert!(matches!(&error, HermesError::Tool(_)), "{error:?}");
        handle.abort();
    }

    #[tokio::test]
    async fn video_generation_tool_rejects_unsafe_image_urls() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new();
        for url in [
            "http://169.254.169.254/latest/meta-data",
            "file:///etc/passwd",
            "javascript:alert(1)",
            concat!("https://user:pass@", "example.com/reference.png"),
            "http://127.0.0.1/reference.png",
        ] {
            let error = tool
                .run(json!({"prompt": "paper boat", "image_url": url}), &context)
                .await
                .unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{url}: {error:?}"
            );
        }
    }

    #[tokio::test]
    async fn video_generation_refuses_a_blank_start_image_before_billing_a_text_job() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let submissions = Arc::new(AtomicUsize::new(0));
        let counter = submissions.clone();
        let app = Router::new().route(
            "/fal-ai/veo3",
            post(move || {
                let counter = counter.clone();
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    axum::Json(json!({
                        "request_id": "never-submitted",
                        "status_url": "https://status.example.invalid/status",
                        "response_url": "https://status.example.invalid/result"
                    }))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAL_KEY", "tool-fal-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new().with_base_url(format!("http://{addr}"), true);

        // A present but blank or malformed start image is a lost start frame:
        // refused with a validation error, never dropped into a billed
        // text-to-video submission.
        let cases = [
            (json!(""), "must be a non-empty string"),
            (json!("   "), "must be a non-empty string"),
            (json!(" \n\t "), "must be a non-empty string"),
            (json!(123), "must be a string"),
            (json!(true), "must be a string"),
            (json!([]), "must be a string"),
            (json!({}), "must be a string"),
        ];
        for (bad, expected) in cases {
            let error = tool
                .run(json!({"prompt": "a dog", "image_url": bad}), &context)
                .await
                .unwrap_err();
            assert!(matches!(&error, HermesError::Tool(_)), "{bad}: {error:?}");
            let message = error.to_string();
            assert!(
                message.contains("image_url") && message.contains(expected),
                "{bad}: {message}"
            );
        }
        assert_eq!(submissions.load(Ordering::SeqCst), 0);
        handle.abort();
    }

    #[tokio::test]
    async fn video_generation_only_an_omitted_start_image_means_text_to_video() {
        use std::sync::Arc;
        use std::sync::Mutex;

        use axum::Router;
        use axum::routing::{get, post};

        let bodies: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let submit_base = base.clone();
        let status_base = base.clone();
        let recorder = bodies.clone();
        let app = Router::new()
            .route(
                "/fal-ai/veo3",
                post(move |body: axum::Json<Value>| {
                    let recorder = recorder.clone();
                    let submit_base = submit_base.clone();
                    async move {
                        recorder.lock().unwrap().push(body.0);
                        axum::Json(json!({
                            "request_id": "video-start-image",
                            "status_url": format!("{submit_base}/status"),
                            "response_url": format!("{submit_base}/result")
                        }))
                    }
                }),
            )
            .route(
                "/status",
                get(move || {
                    let status_base = status_base.clone();
                    async move {
                        axum::Json(json!({
                            "status": "COMPLETED",
                            "video": {"url": format!("{status_base}/clip.mp4")}
                        }))
                    }
                }),
            );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAL_KEY", "tool-fal-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new()
            .with_base_url(&base, true)
            .with_poll_config(PollConfig {
                max_attempts: 2,
                interval: std::time::Duration::from_millis(1),
            });

        // Absent and null both mean text-to-video: the submitted job carries
        // no image_url at all.
        for args in [
            json!({"prompt": "a dog"}),
            json!({"prompt": "a dog", "image_url": null}),
        ] {
            let result = tool.run(args, &context).await.unwrap();
            assert!(!result.is_error, "{}", result.output);
        }
        // A real start image keeps its job: trimmed and submitted as image_url.
        let result = tool
            .run(
                json!({"prompt": "a dog", "image_url": format!(" {base}/reference.png ")}),
                &context,
            )
            .await
            .unwrap();
        assert!(!result.is_error, "{}", result.output);
        handle.abort();

        let submitted = bodies.lock().unwrap();
        assert_eq!(submitted.len(), 3);
        for body in &submitted[..2] {
            assert!(body.get("image_url").is_none(), "{body}");
            assert_eq!(body["prompt"], "a dog");
        }
        assert_eq!(
            submitted[2]["image_url"],
            json!(format!("{base}/reference.png"))
        );
    }

    #[test]
    fn returned_video_urls_are_validated_and_redacted() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        let context = MediaToolContext::new(&policy, &secrets);
        for url in [
            "http://169.254.169.254/video.mp4",
            "http://10.0.0.1/video.mp4",
            "file:///etc/passwd",
            "javascript:alert(1)",
            "http://127.0.0.1/video.mp4",
        ] {
            let error = sanitize_video_url(url, false, &context).unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{url}: {error:?}"
            );
        }
        let redacted = sanitize_video_url(
            "https://cdn.example.com/clip.mp4?token=video-query-secret-123",
            false,
            &context,
        )
        .unwrap();
        assert!(redacted.contains("[REDACTED]"), "{redacted}");
        assert!(!redacted.contains("video-query-secret-123"), "{redacted}");
        assert!(sanitize_video_url("http://127.0.0.1/video.mp4", true, &context).is_ok());
    }

    #[tokio::test]
    async fn video_generation_tool_redacts_returned_video_url() {
        use axum::Router;
        use axum::routing::{get, post};

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let base = format!("http://{addr}");
        let submit_base = base.clone();
        let route_base = base.clone();
        let app = Router::new()
            .route(
                "/fal-ai/veo3",
                post(move || {
                    let base = submit_base.clone();
                    async move {
                        axum::Json(json!({
                            "request_id": "video-tool-redact",
                            "status_url": format!("{base}/status"),
                            "response_url": format!("{base}/result")
                        }))
                    }
                }),
            )
            .route(
                "/status",
                get(move || {
                    let base = route_base.clone();
                    async move {
                        axum::Json(json!({
                            "status": "COMPLETED",
                            "video": {
                                "url": format!("{base}/clip.mp4?token=video-query-secret-123")
                            }
                        }))
                    }
                }),
            );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAL_KEY", "tool-fal-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = VideoGenerationTool::new()
            .with_base_url(&base, true)
            .with_poll_config(PollConfig {
                max_attempts: 2,
                interval: std::time::Duration::from_millis(1),
            });
        let outcome = tool
            .run(
                json!({
                    "prompt": "a paper boat",
                    "image_url": format!("{base}/reference.png")
                }),
                &context,
            )
            .await;
        handle.abort();
        let result = outcome.unwrap();
        assert!(!result.is_error);
        let video_url = result.metadata["video_url"].as_str().unwrap();
        assert!(video_url.contains("[REDACTED]"), "{video_url}");
        assert!(!video_url.contains("video-query-secret-123"), "{video_url}");
    }

    #[tokio::test]
    async fn speak_tool_returns_workspace_relative_path() {
        use axum::Router;
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::Response;
        use axum::routing::post;

        let app = Router::new().route(
            "/v1/audio/speech",
            post(|| async {
                Response::builder()
                    .status(StatusCode::OK)
                    .header("content-type", "audio/mpeg")
                    .body(Body::from(b"ID3fake-mp3".to_vec()))
                    .unwrap()
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "tool-tts-test-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::new().with_base_url(format!("http://{addr}"), true);
        let result = tool
            .run(
                json!({"text": "hello", "path": "voice/out.mp3", "format": "mp3"}),
                &context,
            )
            .await
            .unwrap();
        handle.abort();
        assert_eq!(result.metadata["path"], "voice/out.mp3");
        assert_eq!(result.metadata["format"], "mp3");
        assert_eq!(result.metadata["content_type"], "audio/mpeg");
        assert_eq!(
            std::fs::read(directory.path().join("voice/out.mp3")).unwrap(),
            b"ID3fake-mp3"
        );
    }

    #[tokio::test]
    async fn speak_and_image_tools_reject_sensitive_and_verbatim_paths_before_provider_call() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let calls = Arc::new(AtomicUsize::new(0));
        let (speak_calls, image_calls) = (Arc::clone(&calls), Arc::clone(&calls));
        let app = Router::new()
            .route(
                "/v1/audio/speech",
                post(move || {
                    let counter = Arc::clone(&speak_calls);
                    async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        b"ID3fake-mp3".to_vec()
                    }
                }),
            )
            .route(
                "/v1/images/generations",
                post(move || {
                    let counter = Arc::clone(&image_calls);
                    async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        axum::Json(json!({"data": []}))
                    }
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-test-safety-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let speak = SpeakTool::new().with_base_url(&base, true);
        let image = ImageGenerationTool::new().with_base_url(&base, true);

        for path in [
            ".env",
            ".bashrc",
            ".ssh/id_rsa",
            ".hermes/auth.json",
            "secret.pem",
            r"\\?\C:\tmp\out.wav",
            r"\\.\pipe\media",
        ] {
            let errs = [
                context.write_media(path, b"audio").unwrap_err(),
                speak
                    .run(json!({"text": "hello", "path": path}), &context)
                    .await
                    .unwrap_err(),
                image
                    .run(json!({"prompt": "cat", "path": path}), &context)
                    .await
                    .unwrap_err(),
            ];
            for err in errs {
                assert!(matches!(&err, HermesError::Security(_)), "{path}: {err:?}");
            }
        }
        handle.abort();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn transcribe_and_read_audio_reject_sensitive_and_verbatim_paths_before_provider_call() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let calls = Arc::new(AtomicUsize::new(0));
        let stt_calls = Arc::clone(&calls);
        let app = Router::new().route(
            "/v1/audio/transcriptions",
            post(move || {
                let counter = Arc::clone(&stt_calls);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    axum::Json(json!({"text": "never"}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let wav = crate::audio::build_wav_pcm16(&[0, 1, 2, 3], 16_000, 1).unwrap();
        for relative in [
            ".env",
            ".bashrc",
            ".ssh/id_rsa",
            ".hermes/auth.json",
            "secret.pem",
        ] {
            let full = directory.path().join(relative);
            if let Some(parent) = full.parent() {
                std::fs::create_dir_all(parent).unwrap();
            }
            std::fs::write(full, &wav).unwrap();
        }
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-test-safety-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = TranscribeTool::new().with_base_url(&base, true);

        let blocked = [
            ".env",
            ".bashrc",
            ".ssh/id_rsa",
            ".hermes/auth.json",
            "secret.pem",
            r"\\?\C:\tmp\in.wav",
            r"\\.\pipe\audio",
        ];
        for path in blocked {
            let read_err = context.read_audio(path).unwrap_err();
            assert!(
                matches!(&read_err, HermesError::Security(_)),
                "read_audio {path}: {read_err:?}"
            );
            let run_err = tool.run(json!({"path": path}), &context).await.unwrap_err();
            assert!(
                matches!(&run_err, HermesError::Security(_)),
                "transcribe {path}: {run_err:?}"
            );
        }
        handle.abort();
        assert_eq!(calls.load(Ordering::SeqCst), 0);
    }

    #[tokio::test]
    async fn image_generation_rejects_sensitive_numbered_target_before_provider_call() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let calls = Arc::new(AtomicUsize::new(0));
        let counter = Arc::clone(&calls);
        let app = Router::new().route(
            "/v1/images/generations",
            post(move || {
                let counter = Arc::clone(&counter);
                async move {
                    counter.fetch_add(1, Ordering::SeqCst);
                    axum::Json(json!({"data": []}))
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("OPENAI_API_KEY", "sk-test-safety-key").unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = ImageGenerationTool::new().with_base_url(&base, true);

        // `.env.example` is a safe template basename, but `count: 2` derives
        // `.env-2.example`, which matches the `.env*` credential glob and must
        // be rejected before any outbound provider call.
        let error = tool
            .run(
                json!({"prompt": "cat", "path": ".env.example", "count": 2}),
                &context,
            )
            .await
            .unwrap_err();
        handle.abort();
        assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        assert!(!directory.path().join(".env.example").exists());
    }

    #[test]
    fn media_safety_policy_guards_profile_and_base_hermes_homes() {
        let directory = tempfile::tempdir().unwrap();
        let base_hermes = directory.path().join("custom-hermes");
        let profile_hermes = base_hermes.join("profiles/work");
        std::fs::create_dir_all(&profile_hermes).unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let secrets = SecretScope::in_memory();
        // The session-scoped policy (what each tool entry point passes from
        // the `ToolContext`) covers the profile Hermes home and its base
        // home, so credential files beneath either home stay refused.
        let safety = media_safety_policy(policy.root(), Some(&profile_hermes));
        for relative in [
            "custom-hermes/auth.json",
            "custom-hermes/profiles/work/auth.json",
        ] {
            let anchored = policy.root().join(relative);
            assert!(
                safety.check_write_path(&anchored).is_err(),
                "{relative} must stay refused"
            );
        }

        // The context-derived default policy still refuses credential files
        // under the standard `<root>/.hermes` location.
        let derived = MediaToolContext::new(&policy, &secrets).safety_policy();
        assert!(
            derived
                .check_write_path(&policy.root().join(".hermes/auth.json"))
                .is_err()
        );
    }

    #[test]
    fn xai_accepts_five_sources_and_requests_inline_bytes_without_storage() {
        let five = (0..5)
            .map(|index| format!("source-{index}.png"))
            .collect::<Vec<_>>();
        let mut payload = json!({"prompt": "combine them"});
        apply_xai_response_policy(&mut payload, &five, None).unwrap();
        assert_eq!(payload["images"].as_array().unwrap().len(), 5);
        assert_eq!(payload["response_format"], "b64_json");
        assert!(payload.get("storage_options").is_none());

        apply_xai_response_policy(&mut payload, &five, Some(json!({"retention": "30d"}))).unwrap();
        assert_eq!(payload["storage_options"]["retention"], "30d");
        assert!(payload.get("response_format").is_none());

        let six = (0..6)
            .map(|index| format!("source-{index}.png"))
            .collect::<Vec<_>>();
        let error = validate_xai_source_images(&six).unwrap_err();
        assert!(error.to_string().contains("at most 5"));
        assert!(validate_xai_source_images(&[String::new()]).is_err());
        assert!(validate_xai_source_images(&["bad\nsource".to_owned()]).is_err());
    }

    #[test]
    fn inline_images_are_named_by_bytes_with_safe_cross_platform_prefixes() {
        use base64::Engine as _;

        let jpeg = decode_xai_inline_image("/9j/", "../../result.png").unwrap();
        assert_eq!(jpeg.mime_type, "image/jpeg");
        assert_eq!(jpeg.file_name, "result.jpg");
        assert_eq!(jpeg.bytes, vec![0xff, 0xd8, 0xff]);

        let gif =
            decode_xai_inline_image("R0lGODlhAQABAIAAAAUEBAAAACwAAAAAAQABAAACAkQBADs=", "CON")
                .unwrap();
        assert_eq!(gif.mime_type, "image/gif");
        assert_eq!(gif.file_name, "image-CON.gif");
        assert!(!gif.file_name.contains('/'));
        assert!(!gif.file_name.contains('\\'));

        let unknown = decode_xai_inline_image(
            &base64::engine::general_purpose::STANDARD.encode(b"unknown bytes"),
            "image",
        )
        .unwrap();
        assert_eq!(unknown.file_name, "image.png");
        assert!(decode_xai_inline_image("not base64", "image").is_err());
        assert!(decode_xai_inline_image("", "image").is_err());
    }

    #[tokio::test]
    async fn speak_tool_forwards_the_played_history_the_pipeline_recorded() {
        use std::sync::Arc;

        use axum::Router;
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::Response;
        use axum::routing::post;

        let captured = Arc::new(tokio::sync::Mutex::new(Value::Null));
        let handler_capture = Arc::clone(&captured);
        let app = Router::new().route(
            "/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM",
            post(move |body: String| {
                let captured = Arc::clone(&handler_capture);
                async move {
                    if let Ok(value) = serde_json::from_str::<Value>(&body) {
                        *captured.lock().await = value;
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "audio/mpeg")
                        .body(Body::from(b"ID3fake-mp3".to_vec()))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ELEVENLABS_API_KEY", "tool-tts-history-key")
            .unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        // The playback pipeline owns the record of what the listener heard:
        // the tool shares its handle and never accepts a model-supplied
        // `previous_text` argument.
        let history = PlaybackHistory::default();
        let tool = SpeakTool::elevenlabs()
            .with_base_url(format!("http://{addr}"), true)
            .with_playback_history(history.clone());
        let result = tool
            .run(
                json!({
                    "text": "and that is the second half.",
                    "path": "voice/out.mp3",
                    "format": "mp3"
                }),
                &context,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        // The first call had nothing played yet, so it carried no hint.
        let body = captured.lock().await.clone();
        assert!(body.get("previous_text").is_none());
        assert_eq!(body["text"], "and that is the second half.");
        // The pipeline records the line it actually played; the next
        // synthesis forwards that played line, not the model's words and not
        // merely the tool's last synthesized text.
        history.record_played("Here is the first half of the answer.");
        let result = tool
            .run(
                json!({
                    "text": "and that is the third half.",
                    "path": "voice/out2.mp3",
                    "format": "mp3"
                }),
                &context,
            )
            .await
            .unwrap();
        handle.abort();
        assert!(!result.is_error);
        let body = captured.lock().await.clone();
        assert_eq!(
            body["previous_text"],
            "Here is the first half of the answer."
        );
        assert_eq!(body["text"], "and that is the third half.");
        assert_eq!(body["model_id"], "eleven_multilingual_v2");
    }

    #[test]
    fn playback_history_is_shared_across_clones_and_beats_synthesis() {
        let history = PlaybackHistory::default();
        assert_eq!(history.last_played(), None);
        history.record_played("the line the listener heard");
        // Clones share one record through the inner Arc.
        let cloned = history.clone();
        assert_eq!(
            cloned.last_played().as_deref(),
            Some("the line the listener heard")
        );
        cloned.record_played("the next line");
        assert_eq!(history.last_played().as_deref(), Some("the next line"));
    }

    #[tokio::test]
    async fn speak_tool_tracks_listener_history_across_consecutive_calls() {
        use std::sync::Arc;

        use axum::Router;
        use axum::body::Body;
        use axum::http::StatusCode;
        use axum::response::Response;
        use axum::routing::post;

        let captured = Arc::new(tokio::sync::Mutex::new(Vec::<Value>::new()));
        let handler_capture = Arc::clone(&captured);
        let app = Router::new().route(
            "/v1/text-to-speech/21m00Tcm4TlvDq8ikWAM",
            post(move |body: String| {
                let captured = Arc::clone(&handler_capture);
                async move {
                    if let Ok(value) = serde_json::from_str::<Value>(&body) {
                        captured.lock().await.push(value);
                    }
                    Response::builder()
                        .status(StatusCode::OK)
                        .header("content-type", "audio/mpeg")
                        .body(Body::from(b"ID3fake-mp3".to_vec()))
                        .unwrap()
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("ELEVENLABS_API_KEY", "tool-tts-history-key")
            .unwrap();
        let context = MediaToolContext::new(&policy, &secrets);
        let tool = SpeakTool::elevenlabs().with_base_url(format!("http://{addr}"), true);
        // No playback sink is attached and no line was ever played, so the
        // synthesis fallback carries the utterance the tool itself last
        // synthesized into the second request. Neither call passes a
        // model-supplied argument: the hint is runtime state, never model
        // input.
        for (path, text) in [
            ("voice/first.mp3", "Here is the first half of the answer."),
            ("voice/second.mp3", "and that is the second half."),
        ] {
            let result = tool
                .run(
                    json!({"text": text, "path": path, "format": "mp3"}),
                    &context,
                )
                .await
                .unwrap();
            assert!(!result.is_error);
        }
        handle.abort();
        let bodies = captured.lock().await.clone();
        assert_eq!(bodies.len(), 2);
        assert!(bodies[0].get("previous_text").is_none());
        assert_eq!(bodies[0]["text"], "Here is the first half of the answer.");
        assert_eq!(
            bodies[1]["previous_text"],
            "Here is the first half of the answer."
        );
        assert_eq!(bodies[1]["text"], "and that is the second half.");
    }
}
