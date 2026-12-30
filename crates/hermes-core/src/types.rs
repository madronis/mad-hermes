//! Canonical message, session, tool, and event types shared across all Hermes crates.

use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use uuid::Uuid;

use crate::error::{HermesError, HermesResult};

/// Maximum decoded size of one image attachment (10 MiB).
pub const MAX_IMAGE_BYTES: usize = 10 * 1024 * 1024;

/// Maximum encoded size of one image attachment (14 MiB).
pub const MAX_IMAGE_BASE64_BYTES: usize = 14 * 1024 * 1024;

/// Maximum decoded size of one video attachment (37 MiB).
///
/// Base64 inflates by exactly four thirds, so 37 MiB of raw video stays
/// below the 50 MiB encoded ceiling accepted by video-capable endpoints.
pub const MAX_VIDEO_BYTES: usize = 37 * 1024 * 1024;

/// Maximum encoded size of one video attachment (50 MiB).
pub const MAX_VIDEO_BASE64_BYTES: usize = 50 * 1024 * 1024;

/// Maximum decoded size of one audio attachment (36 MiB).
///
/// Base64 inflates by exactly four thirds, so 36 MiB of raw audio stays
/// below the 48 MiB encoded ceiling accepted by audio-capable endpoints.
pub const MAX_AUDIO_BYTES: usize = 36 * 1024 * 1024;

/// Maximum encoded size of one audio attachment (48 MiB).
pub const MAX_AUDIO_BASE64_BYTES: usize = 48 * 1024 * 1024;

/// Supported visual themes for the terminal UI and CLI output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ThemeName {
    /// Dark palette (`#0D0A12` canvas, `#8B5CF6` accent).
    #[default]
    Dark,
    /// Light palette (`#FAFAFB` canvas, `#6D28D9` accent).
    Light,
    /// WCAG AAA High-Contrast Dark palette.
    HighContrastDark,
    /// WCAG AAA High-Contrast Light palette.
    HighContrastLight,
}

impl ThemeName {
    /// Parse a theme name from CLI/slash-command text.
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "dark" | "obsidian" | "default" => Some(Self::Dark),
            "light" => Some(Self::Light),
            "hc-dark" | "high-contrast-dark" => Some(Self::HighContrastDark),
            "hc-light" | "high-contrast-light" => Some(Self::HighContrastLight),
            _ => None,
        }
    }

    /// Canonical kebab-case identifier.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dark => "dark",
            Self::Light => "light",
            Self::HighContrastDark => "high-contrast-dark",
            Self::HighContrastLight => "high-contrast-light",
        }
    }

    /// Cycle through available themes in order.
    pub fn next(self) -> Self {
        match self {
            Self::Dark => Self::Light,
            Self::Light => Self::HighContrastDark,
            Self::HighContrastDark => Self::HighContrastLight,
            Self::HighContrastLight => Self::Dark,
        }
    }
}

/// Conversation message role adhering to OpenAI/Anthropic canonical role alternation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    /// Byte-stable system prompt (position 0 only).
    System,
    /// Human input, slash skill injection, or `/steer` redirection.
    User,
    /// Model turn response and/or tool calls.
    Assistant,
    /// Tool execution output matched by `tool_call_id`.
    Tool,
}

/// A structured tool invocation requested by the model.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    /// Provider-assigned unique call identifier.
    pub id: String,
    /// Registered tool name.
    pub name: String,
    /// JSON object arguments string or structured value.
    pub arguments: serde_json::Value,
}

/// One raster image attached to a message as padded standard base64.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ImageInput {
    /// Canonical MIME type (`image/png`, `image/jpeg`, `image/gif`, or `image/webp`).
    pub media_type: String,
    /// Base64-encoded image bytes.
    pub data_base64: String,
    /// Optional provider detail hint (`auto`, `low`, or `high`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
}

struct RedactedBase64(usize);

impl std::fmt::Debug for RedactedBase64 {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "<redacted {} base64 bytes>", self.0)
    }
}

impl std::fmt::Debug for ImageInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ImageInput")
            .field("media_type", &self.media_type)
            .field("data_base64", &RedactedBase64(self.data_base64.len()))
            .field("detail", &self.detail)
            .finish()
    }
}

impl ImageInput {
    /// Validate and construct an image from its encoded representation.
    pub fn new(
        media_type: impl AsRef<str>,
        data_base64: impl AsRef<str>,
        detail: Option<String>,
    ) -> HermesResult<Self> {
        let media_type = canonical_image_media_type(media_type.as_ref())
            .ok_or_else(unsupported_image_media_type)?;
        let data_base64 = data_base64.as_ref();
        let decoded = decode_base64(data_base64, &IMAGE_BASE64_LIMITS)?;
        validate_image_bytes(media_type, &decoded)?;
        validate_image_detail(detail.as_deref())?;
        Ok(Self {
            media_type: media_type.to_owned(),
            data_base64: data_base64.to_owned(),
            detail,
        })
    }

    /// Validate and encode raw raster image bytes.
    pub fn from_bytes(
        media_type: impl AsRef<str>,
        bytes: &[u8],
        detail: Option<String>,
    ) -> HermesResult<Self> {
        let media_type = canonical_image_media_type(media_type.as_ref())
            .ok_or_else(unsupported_image_media_type)?;
        validate_image_bytes(media_type, bytes)?;
        validate_image_detail(detail.as_deref())?;
        Ok(Self {
            media_type: media_type.to_owned(),
            data_base64: encode_base64(bytes),
            detail,
        })
    }

    /// Enforce MIME, detail, encoded-size, decoded-size, and magic-byte invariants.
    pub fn validate(&self) -> HermesResult<()> {
        let media_type = canonical_image_media_type(&self.media_type)
            .ok_or_else(unsupported_image_media_type)?;
        if self.media_type != media_type {
            return Err(HermesError::Validation(
                "image media type must use its canonical spelling".to_owned(),
            ));
        }
        validate_image_detail(self.detail.as_deref())?;
        let decoded = decode_base64(&self.data_base64, &IMAGE_BASE64_LIMITS)?;
        validate_image_bytes(media_type, &decoded)
    }

    /// Enforce the declared label, detail, and payload-size invariants without
    /// requiring the payload's magic bytes to agree with the label.
    ///
    /// A non-Claude provider route intentionally resends a stored label
    /// unchanged: another model has already accepted the message, and rewriting
    /// it would only invalidate that model's prompt cache. The route still
    /// refuses an unsupported media type, a malformed or oversized payload, and
    /// an invalid detail hint.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the label is unsupported, the detail
    /// hint is invalid, or the base64 payload is malformed or too large.
    pub fn validate_declared_label(&self) -> HermesResult<()> {
        canonical_image_media_type(&self.media_type).ok_or_else(unsupported_image_media_type)?;
        validate_image_detail(self.detail.as_deref())?;
        decode_base64(&self.data_base64, &IMAGE_BASE64_LIMITS)?;
        Ok(())
    }

    /// Return the decoded byte length without exposing the encoded payload in diagnostics.
    #[must_use]
    pub fn decoded_len(&self) -> usize {
        base64_decoded_len(&self.data_base64)
    }

    /// Decode and validate the raster image bytes.
    ///
    /// The declared media type, detail hint, encoded size, decoded size, and
    /// magic bytes are re-validated before any bytes are returned, so a caller
    /// that persists a retained copy never writes an unvalidated payload.
    ///
    /// # Errors
    ///
    /// Returns a validation error when the image does not satisfy
    /// [`Self::validate`].
    pub fn decoded_bytes(&self) -> HermesResult<Vec<u8>> {
        self.validate()?;
        decode_base64(&self.data_base64, &IMAGE_BASE64_LIMITS)
    }
}

/// Decoded byte length of a padded standard base64 payload.
fn base64_decoded_len(encoded: &str) -> usize {
    let padding = usize::from(encoded.ends_with('=')) + usize::from(encoded.ends_with("=="));
    encoded
        .len()
        .checked_div(4)
        .unwrap_or(0)
        .saturating_mul(3)
        .saturating_sub(padding)
}

fn unsupported_image_media_type() -> HermesError {
    HermesError::Validation(
        "unsupported image media type; expected PNG, JPEG, GIF, or WebP".to_owned(),
    )
}

/// One video attachment carried by a message as padded standard base64.
///
/// The declared media type follows the upstream extension mapping: MP4, WebM,
/// and MOV keep their own spelling, AVI and MKV fall back to `video/mp4`, and
/// the `video/quicktime` alias canonicalizes to `video/mov`. Magic header
/// bytes must agree with the declared type, so a mislabeled payload fails
/// closed instead of reaching a provider.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VideoInput {
    /// Canonical MIME type (`video/mp4`, `video/webm`, `video/mov`, or `video/mpeg`).
    pub media_type: String,
    /// Base64-encoded video bytes.
    pub data_base64: String,
}

impl std::fmt::Debug for VideoInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("VideoInput")
            .field("media_type", &self.media_type)
            .field("data_base64", &RedactedBase64(self.data_base64.len()))
            .finish()
    }
}

impl VideoInput {
    /// Validate and construct a video from its encoded representation.
    pub fn new(media_type: impl AsRef<str>, data_base64: impl AsRef<str>) -> HermesResult<Self> {
        let media_type = canonical_video_media_type(media_type.as_ref())
            .ok_or_else(unsupported_video_media_type)?;
        let data_base64 = data_base64.as_ref();
        let decoded = decode_base64(data_base64, &VIDEO_BASE64_LIMITS)?;
        validate_video_bytes(media_type, &decoded)?;
        Ok(Self {
            media_type: media_type.to_owned(),
            data_base64: data_base64.to_owned(),
        })
    }

    /// Validate and encode raw video container bytes.
    pub fn from_bytes(media_type: impl AsRef<str>, bytes: &[u8]) -> HermesResult<Self> {
        let media_type = canonical_video_media_type(media_type.as_ref())
            .ok_or_else(unsupported_video_media_type)?;
        validate_video_bytes(media_type, bytes)?;
        Ok(Self {
            media_type: media_type.to_owned(),
            data_base64: encode_base64(bytes),
        })
    }

    /// Enforce MIME, canonical-spelling, encoded-size, decoded-size, and
    /// magic-byte invariants.
    pub fn validate(&self) -> HermesResult<()> {
        self.decoded_bytes().map(|_| ())
    }

    /// Decode and validate the exact bytes a provider would receive.
    ///
    /// The encoded and decoded ceilings, canonical media type, and container
    /// magic bytes are checked before any byte is returned.
    pub fn decoded_bytes(&self) -> HermesResult<Vec<u8>> {
        let media_type = canonical_video_media_type(&self.media_type)
            .ok_or_else(unsupported_video_media_type)?;
        if self.media_type != media_type {
            return Err(HermesError::Validation(
                "video media type must use its canonical spelling".to_owned(),
            ));
        }
        let decoded = decode_base64(&self.data_base64, &VIDEO_BASE64_LIMITS)?;
        validate_video_bytes(media_type, &decoded)?;
        Ok(decoded)
    }

    /// Return the decoded byte length without exposing the encoded payload.
    #[must_use]
    pub fn decoded_len(&self) -> usize {
        base64_decoded_len(&self.data_base64)
    }
}

/// One audio attachment carried by a message as padded standard base64.
///
/// Audio is sent as one `input_audio` part on routes that accept it. The
/// declared media type is canonicalized from the upstream format spelling
/// (`audio/wav`, `audio/mpeg`, `audio/ogg`, `audio/flac`, `audio/mp4`, or
/// `audio/webm`), and fixed magic bytes must agree with it so a mislabeled
/// payload never reaches a provider or a replay.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioInput {
    /// Canonical audio MIME type.
    pub media_type: String,
    /// Base64-encoded audio bytes.
    pub data_base64: String,
}

impl std::fmt::Debug for AudioInput {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("AudioInput")
            .field("media_type", &self.media_type)
            .field("data_base64", &RedactedBase64(self.data_base64.len()))
            .finish()
    }
}

impl AudioInput {
    /// Validate and construct an audio attachment from its encoded form.
    pub fn new(media_type: impl AsRef<str>, data_base64: impl AsRef<str>) -> HermesResult<Self> {
        let media_type = canonical_audio_media_type(media_type.as_ref())
            .ok_or_else(unsupported_audio_media_type)?;
        let data_base64 = data_base64.as_ref();
        let decoded = decode_base64(data_base64, &AUDIO_BASE64_LIMITS)?;
        validate_audio_bytes(media_type, &decoded)?;
        Ok(Self {
            media_type: media_type.to_owned(),
            data_base64: data_base64.to_owned(),
        })
    }

    /// Validate and encode raw audio bytes.
    pub fn from_bytes(media_type: impl AsRef<str>, bytes: &[u8]) -> HermesResult<Self> {
        let media_type = canonical_audio_media_type(media_type.as_ref())
            .ok_or_else(unsupported_audio_media_type)?;
        validate_audio_bytes(media_type, bytes)?;
        Ok(Self {
            media_type: media_type.to_owned(),
            data_base64: encode_base64(bytes),
        })
    }

    /// Enforce MIME, canonical-spelling, encoded-size, decoded-size, and
    /// magic-byte invariants.
    pub fn validate(&self) -> HermesResult<()> {
        self.decoded_bytes().map(|_| ())
    }

    /// Decode and validate the exact bytes a provider would receive.
    pub fn decoded_bytes(&self) -> HermesResult<Vec<u8>> {
        let media_type = canonical_audio_media_type(&self.media_type)
            .ok_or_else(unsupported_audio_media_type)?;
        if self.media_type != media_type {
            return Err(HermesError::Validation(
                "audio media type must use its canonical spelling".to_owned(),
            ));
        }
        let decoded = decode_base64(&self.data_base64, &AUDIO_BASE64_LIMITS)?;
        validate_audio_bytes(media_type, &decoded)?;
        Ok(decoded)
    }

    /// Return the decoded byte length without exposing the encoded payload.
    #[must_use]
    pub fn decoded_len(&self) -> usize {
        base64_decoded_len(&self.data_base64)
    }
}

fn unsupported_audio_media_type() -> HermesError {
    HermesError::Validation(
        "unsupported audio media type; expected WAV, MP3, OGG, FLAC, MP4, or WebM".to_owned(),
    )
}

fn canonical_audio_media_type(media_type: &str) -> Option<&'static str> {
    match media_type {
        "audio/wav" | "audio/x-wav" | "audio/vnd.wave" => Some("audio/wav"),
        "audio/mpeg" | "audio/mp3" => Some("audio/mpeg"),
        "audio/ogg" => Some("audio/ogg"),
        "audio/flac" | "audio/x-flac" => Some("audio/flac"),
        "audio/mp4" | "audio/m4a" | "audio/x-m4a" => Some("audio/mp4"),
        "audio/webm" => Some("audio/webm"),
        _ => None,
    }
}

/// Audio container families detected through fixed magic header bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum AudioContainer {
    /// RIFF/WAVE PCM or compressed WAV.
    Wav,
    /// MPEG audio frame or an ID3-tagged MP3.
    Mpeg,
    /// Ogg page stream (Vorbis or Opus).
    Ogg,
    /// Native FLAC stream.
    Flac,
    /// ISO base media `ftyp` box shared by MP4 and M4A.
    IsoBmff,
    /// EBML header shared by WebM and Matroska.
    Ebml,
}

fn sniff_audio_container(bytes: &[u8]) -> Option<AudioContainer> {
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WAVE" {
        Some(AudioContainer::Wav)
    } else if bytes.starts_with(b"ID3") || is_mpeg_audio_frame(bytes) {
        Some(AudioContainer::Mpeg)
    } else if bytes.starts_with(b"OggS") {
        Some(AudioContainer::Ogg)
    } else if bytes.starts_with(b"fLaC") {
        Some(AudioContainer::Flac)
    } else if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        Some(AudioContainer::IsoBmff)
    } else if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        Some(AudioContainer::Ebml)
    } else {
        None
    }
}

/// Whether `bytes` begins with a complete, valid MPEG Layer III frame header.
///
/// The first two bytes must carry the eleven-bit frame sync (`0xFF`, then
/// `(b1 & 0xE0) == 0xE0`) with a defined MPEG version (`!= 0b01`) and Layer III
/// (`(b1 & 0x06) == 0x02`). CRC-protected headers such as `FF FA` and MPEG-2.5
/// headers such as `FF E3` and `FF E2` are accepted, while a UTF-16 byte-order
/// mark, a reserved version, a free or invalid bitrate index, and the reserved
/// sample-rate index are rejected. Four header bytes are required so the
/// bitrate and sample-rate fields are actually present.
fn is_mpeg_audio_frame(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    let version = (bytes[1] >> 3) & 0x03;
    let layer = (bytes[1] >> 1) & 0x03;
    let bitrate_index = (bytes[2] >> 4) & 0x0F;
    let sample_rate_index = (bytes[2] >> 2) & 0x03;
    bytes[0] == 0xFF
        && (bytes[1] & 0xE0) == 0xE0
        && version != 0b01
        && layer == 0b01
        && bitrate_index != 0x00
        && bitrate_index != 0x0F
        && sample_rate_index != 0b11
}

fn container_matches_audio_media_type(container: AudioContainer, media_type: &str) -> bool {
    match container {
        AudioContainer::Wav => media_type == "audio/wav",
        AudioContainer::Mpeg => media_type == "audio/mpeg",
        AudioContainer::Ogg => media_type == "audio/ogg",
        AudioContainer::Flac => media_type == "audio/flac",
        AudioContainer::IsoBmff => media_type == "audio/mp4",
        AudioContainer::Ebml => media_type == "audio/webm",
    }
}

fn validate_audio_bytes(media_type: &str, bytes: &[u8]) -> HermesResult<()> {
    if bytes.is_empty() || bytes.len() > MAX_AUDIO_BYTES {
        return Err(HermesError::Validation(format!(
            "raw audio size must be between 1 and {MAX_AUDIO_BYTES} bytes"
        )));
    }
    let container = sniff_audio_container(bytes).ok_or_else(|| {
        HermesError::Validation(
            "audio magic bytes do not match a supported WAV, MP3, OGG, FLAC, MP4, or WebM container"
                .to_owned(),
        )
    })?;
    if !container_matches_audio_media_type(container, media_type) {
        return Err(HermesError::Validation(
            "audio magic bytes do not match the declared media type".to_owned(),
        ));
    }
    Ok(())
}

fn unsupported_video_media_type() -> HermesError {
    HermesError::Validation(
        "unsupported video media type; expected MP4, WebM, MOV, or MPEG".to_owned(),
    )
}

fn canonical_video_media_type(media_type: &str) -> Option<&'static str> {
    match media_type {
        "video/mp4" => Some("video/mp4"),
        "video/webm" => Some("video/webm"),
        "video/mov" | "video/quicktime" => Some("video/mov"),
        "video/mpeg" => Some("video/mpeg"),
        _ => None,
    }
}

/// Video container families detected through fixed magic header bytes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum VideoContainer {
    /// ISO base media `ftyp` box shared by MP4 and MOV files.
    IsoBmff,
    /// EBML header shared by WebM and Matroska files.
    Ebml,
    /// AVI RIFF chunk.
    Avi,
    /// MPEG program, elementary, or transport stream.
    Mpeg,
}

fn sniff_video_container(bytes: &[u8]) -> Option<VideoContainer> {
    if bytes.len() >= 8 && &bytes[4..8] == b"ftyp" {
        Some(VideoContainer::IsoBmff)
    } else if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        Some(VideoContainer::Ebml)
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"AVI " {
        Some(VideoContainer::Avi)
    } else if is_mpeg_stream(bytes) {
        Some(VideoContainer::Mpeg)
    } else {
        None
    }
}

/// Whether the bytes carry a genuine MPEG program, transport, or M2TS stream.
///
/// A lone `0x47` sync byte proves nothing - any text byte could match it - so
/// transport streams must repeat the 188-byte packet rhythm and M2TS must
/// repeat it behind its 4-byte timecode prefix before either counts as MPEG.
fn is_mpeg_stream(bytes: &[u8]) -> bool {
    bytes.starts_with(&[0x00, 0x00, 0x01, 0xBA])
        || bytes.starts_with(&[0x00, 0x00, 0x01, 0xB3])
        || (bytes.len() >= 376 && bytes[0] == 0x47 && bytes[188] == 0x47)
        || (bytes.len() >= 384 && bytes[4] == 0x47 && bytes[196] == 0x47)
}

/// Whether a sniffed container may carry the declared media type.
///
/// AVI and MKV files are declared as `video/mp4`, mirroring the upstream
/// extension mapping, so those containers validate against that MIME type.
fn container_matches_video_media_type(container: VideoContainer, media_type: &str) -> bool {
    match container {
        VideoContainer::IsoBmff => matches!(media_type, "video/mp4" | "video/mov"),
        VideoContainer::Ebml => matches!(media_type, "video/webm" | "video/mp4"),
        VideoContainer::Avi => media_type == "video/mp4",
        VideoContainer::Mpeg => media_type == "video/mpeg",
    }
}

fn validate_video_bytes(media_type: &str, bytes: &[u8]) -> HermesResult<()> {
    if bytes.is_empty() || bytes.len() > MAX_VIDEO_BYTES {
        return Err(HermesError::Validation(format!(
            "raw video size must be between 1 and {MAX_VIDEO_BYTES} bytes"
        )));
    }
    let container = sniff_video_container(bytes).ok_or_else(|| {
        HermesError::Validation(
            "video magic bytes do not match a supported MP4, WebM, MOV, AVI, MKV, or MPEG container"
                .to_owned(),
        )
    })?;
    if !container_matches_video_media_type(container, media_type) {
        return Err(HermesError::Validation(
            "video magic bytes do not match the declared media type".to_owned(),
        ));
    }
    Ok(())
}

fn canonical_image_media_type(media_type: &str) -> Option<&'static str> {
    match media_type {
        "image/png" => Some("image/png"),
        "image/jpeg" | "image/jpg" => Some("image/jpeg"),
        "image/gif" => Some("image/gif"),
        "image/webp" => Some("image/webp"),
        _ => None,
    }
}

fn validate_image_detail(detail: Option<&str>) -> HermesResult<()> {
    if detail.is_some_and(|value| !matches!(value, "auto" | "low" | "high")) {
        return Err(HermesError::Validation(
            "image detail must be 'auto', 'low', or 'high'".to_owned(),
        ));
    }
    Ok(())
}

fn sniff_image_media_type(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        Some("image/png")
    } else if bytes.starts_with(b"\xff\xd8\xff") {
        Some("image/jpeg")
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        Some("image/gif")
    } else if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        Some("image/webp")
    } else {
        None
    }
}

fn validate_image_bytes(media_type: &str, bytes: &[u8]) -> HermesResult<()> {
    if bytes.is_empty() || bytes.len() > MAX_IMAGE_BYTES {
        return Err(HermesError::Validation(format!(
            "raw image size must be between 1 and {MAX_IMAGE_BYTES} bytes"
        )));
    }
    if sniff_image_media_type(bytes) != Some(media_type) {
        return Err(HermesError::Validation(
            "image magic bytes do not match the declared media type".to_owned(),
        ));
    }
    Ok(())
}

fn encode_base64(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut encoded = String::with_capacity(bytes.len().saturating_add(2) / 3 * 4);
    for chunk in bytes.chunks(3) {
        let first = chunk[0];
        let second = chunk.get(1).copied().unwrap_or(0);
        let third = chunk.get(2).copied().unwrap_or(0);
        encoded.push(char::from(ALPHABET[usize::from(first >> 2)]));
        encoded.push(char::from(
            ALPHABET[usize::from((first & 0x03) << 4 | second >> 4)],
        ));
        if chunk.len() >= 2 {
            encoded.push(char::from(
                ALPHABET[usize::from((second & 0x0f) << 2 | third >> 6)],
            ));
        } else {
            encoded.push('=');
        }
        if chunk.len() == 3 {
            encoded.push(char::from(ALPHABET[usize::from(third & 0x3f)]));
        } else {
            encoded.push('=');
        }
    }
    encoded
}

/// Encoded and decoded size ceilings plus the payload label used in errors.
#[derive(Clone, Copy)]
struct Base64Limits {
    max_encoded: usize,
    max_decoded: usize,
    label: &'static str,
}

const IMAGE_BASE64_LIMITS: Base64Limits = Base64Limits {
    max_encoded: MAX_IMAGE_BASE64_BYTES,
    max_decoded: MAX_IMAGE_BYTES,
    label: "image",
};

const VIDEO_BASE64_LIMITS: Base64Limits = Base64Limits {
    max_encoded: MAX_VIDEO_BASE64_BYTES,
    max_decoded: MAX_VIDEO_BYTES,
    label: "video",
};

const AUDIO_BASE64_LIMITS: Base64Limits = Base64Limits {
    max_encoded: MAX_AUDIO_BASE64_BYTES,
    max_decoded: MAX_AUDIO_BYTES,
    label: "audio",
};

fn decode_base64(encoded: &str, limits: &Base64Limits) -> HermesResult<Vec<u8>> {
    let Base64Limits {
        max_encoded,
        max_decoded,
        label,
    } = *limits;
    if encoded.is_empty() || encoded.len() > max_encoded || !encoded.len().is_multiple_of(4) {
        return Err(HermesError::Validation(format!(
            "base64 {label} payload must have a non-empty multiple-of-four length up to {max_encoded} bytes"
        )));
    }
    let bytes = encoded.as_bytes();
    let padding = usize::from(encoded.ends_with('=')) + usize::from(encoded.ends_with("=="));
    let raw_len = (bytes.len() / 4)
        .checked_mul(3)
        .and_then(|length| length.checked_sub(padding))
        .ok_or_else(|| HermesError::Validation(format!("invalid base64 {label} length")))?;
    if raw_len == 0 || raw_len > max_decoded {
        return Err(HermesError::Validation(format!(
            "decoded {label} size must be between 1 and {max_decoded} bytes"
        )));
    }

    let mut decoded = Vec::with_capacity(raw_len);
    let chunk_count = bytes.len() / 4;
    for (index, chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        let is_last = index + 1 == chunk_count;
        let chunk_padding = match (chunk[2] == b'=', chunk[3] == b'=') {
            (false, false) => 0,
            (false, true) => 1,
            (true, true) => 2,
            (true, false) => {
                return Err(HermesError::Validation(format!(
                    "invalid base64 padding in {label} payload"
                )));
            }
        };
        if !is_last && chunk_padding != 0
            || chunk[0] == b'='
            || chunk[1] == b'='
            || is_last && padding != chunk_padding
        {
            return Err(HermesError::Validation(format!(
                "invalid base64 padding in {label} payload"
            )));
        }
        let first = decode_base64_value(chunk[0], label)?;
        let second = decode_base64_value(chunk[1], label)?;
        let third = if chunk_padding < 2 {
            decode_base64_value(chunk[2], label)?
        } else {
            0
        };
        let fourth = if chunk_padding == 0 {
            decode_base64_value(chunk[3], label)?
        } else {
            0
        };
        if chunk_padding == 2 && second & 0x0f != 0 || chunk_padding == 1 && third & 0x03 != 0 {
            return Err(HermesError::Validation(format!(
                "non-canonical trailing bits in base64 {label} payload"
            )));
        }
        decoded.push(first << 2 | second >> 4);
        if chunk_padding < 2 {
            decoded.push(second << 4 | third >> 2);
        }
        if chunk_padding == 0 {
            decoded.push(third << 6 | fourth);
        }
    }
    if decoded.len() != raw_len {
        return Err(HermesError::Validation(format!(
            "base64 {label} payload decoded to an unexpected length"
        )));
    }
    Ok(decoded)
}

fn decode_base64_value(byte: u8, label: &str) -> HermesResult<u8> {
    match byte {
        b'A'..=b'Z' => Ok(byte - b'A'),
        b'a'..=b'z' => Ok(byte - b'a' + 26),
        b'0'..=b'9' => Ok(byte - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(HermesError::Validation(format!(
            "invalid character in base64 {label} payload"
        ))),
    }
}

/// Display kind for a user message injected by `/steer`.
pub const STEER_DISPLAY_KIND: &str = "steer";

/// Model-visible classification for a failed tool result.
///
/// Tools return an `is_error` flag and free-form metadata, but providers only
/// receive the resulting text. Prefixing failed output with a stable header
/// keeps that distinction visible to the model across every provider.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolFailureStatus {
    /// The tool ran and reported a domain failure.
    Error,
    /// The tool or its transport exceeded a deadline.
    Timeout,
    /// Approval policy, an operator, or a security boundary refused the call.
    Denied,
}

impl ToolFailureStatus {
    /// Stable one-line status header placed before failed tool output.
    pub const fn header(self) -> &'static str {
        match self {
            Self::Error => "[tool status: error]",
            Self::Timeout => "[tool status: timeout]",
            Self::Denied => "[tool status: denied]",
        }
    }

    /// Prefix `output` with this status header exactly once.
    ///
    /// Successful results never call this helper. Re-formatting an already
    /// headed output is a no-op so persisted turns remain idempotent.
    pub fn format_output(self, output: &str) -> String {
        let header = self.header();
        if output.starts_with(header) {
            output.to_owned()
        } else {
            format!("{header}\n{output}")
        }
    }
}

/// A single message in a conversation transcript.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Message {
    /// Sender role.
    pub role: Role,
    /// Primary text payload.
    pub content: String,
    /// Raster images accompanying the text payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageInput>,
    /// Video attachments accompanying the text payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub videos: Vec<VideoInput>,
    /// Audio attachments accompanying the text payload.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audio: Vec<AudioInput>,
    /// Optional model reasoning / thinking trace.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    /// Tool calls issued by an assistant message.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// Matching `tool_call_id` for `Role::Tool` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Tool name for `Role::Tool` messages.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    /// Optional display classification for a transcript message.
    ///
    /// Persisted in `messages.display_kind` and restored on load. Compression
    /// CAS comparisons intentionally ignore transient in-memory display tags so
    /// a stale tag cannot block a content-preserving replacement.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_kind: Option<String>,
    /// Presentation metadata attached to a transcript row.
    ///
    /// Persisted in `messages.display_metadata` and restored on load. A row a
    /// queued correction became carries the correction's submission identity
    /// here, so a client can match its own pending bubble to the stored row.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub display_metadata: Option<serde_json::Map<String, serde_json::Value>>,
    /// Durable per-occurrence identity for this transcript message.
    ///
    /// A replacement or compaction re-inserts the same logical message under
    /// this identity, so equal timestamps and equal content remain separate
    /// turns. Older rows and callers that do not need identity may leave it
    /// unset. It is transport metadata and never serializes to a provider or
    /// gateway payload.
    #[serde(default, skip_serializing)]
    pub uid: Option<String>,
    /// Creation timestamp (UTC).
    #[serde(default = "OffsetDateTime::now_utc", with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
}

impl Message {
    /// Construct a system prompt message.
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: content.into(),
            images: Vec::new(),
            videos: Vec::new(),
            audio: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            display_kind: None,
            display_metadata: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Construct a user message.
    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: content.into(),
            images: Vec::new(),
            videos: Vec::new(),
            audio: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
            display_kind: None,
            display_metadata: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Construct a user message with raster image attachments.
    #[must_use]
    pub fn with_images(content: impl Into<String>, images: Vec<ImageInput>) -> Self {
        let mut message = Self::user(content);
        message.images = images;
        message
    }

    /// Construct a user message with video attachments.
    #[must_use]
    pub fn with_videos(content: impl Into<String>, videos: Vec<VideoInput>) -> Self {
        let mut message = Self::user(content);
        message.videos = videos;
        message
    }

    /// Construct a user message with audio attachments.
    #[must_use]
    pub fn with_audio(content: impl Into<String>, audio: Vec<AudioInput>) -> Self {
        let mut message = Self::user(content);
        message.audio = audio;
        message
    }

    /// Construct an assistant text response (optionally with reasoning and tool calls).
    pub fn assistant(
        content: impl Into<String>,
        reasoning: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content: content.into(),
            images: Vec::new(),
            videos: Vec::new(),
            audio: Vec::new(),
            reasoning,
            tool_calls,
            tool_call_id: None,
            name: None,
            display_kind: None,
            display_metadata: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Construct a tool result message bound to `tool_call_id` and `tool_name`.
    pub fn tool_result(
        tool_call_id: impl Into<String>,
        tool_name: impl Into<String>,
        content: impl Into<String>,
    ) -> Self {
        Self {
            role: Role::Tool,
            content: content.into(),
            images: Vec::new(),
            videos: Vec::new(),
            audio: Vec::new(),
            reasoning: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(tool_call_id.into()),
            name: Some(tool_name.into()),
            display_kind: None,
            display_metadata: None,
            uid: None,
            created_at: OffsetDateTime::now_utc(),
        }
    }

    /// Return the durable occurrence identity, generating one on first use.
    ///
    /// Call this before persisting a message that must remain distinguishable
    /// from another message with the same role, content, and timestamp.
    pub fn ensure_uid(&mut self) -> &str {
        self.uid
            .get_or_insert_with(|| Uuid::new_v4().to_string())
            .as_str()
    }
}

/// Build the row metadata naming every acknowledged send in `send_ids`.
///
/// The first identity is the row's primary `submission_id`; when a drain
/// joined several corrections, `submission_ids` keeps each one in drain order
/// so a client can match every pending bubble. Empty identities are skipped,
/// and an empty input produces no metadata.
#[must_use]
pub fn submission_metadata(
    send_ids: &[String],
) -> Option<serde_json::Map<String, serde_json::Value>> {
    let ids: Vec<&String> = send_ids
        .iter()
        .filter(|send_id| !send_id.is_empty())
        .collect();
    let first = ids.first().copied()?;
    let mut metadata = serde_json::Map::new();
    metadata.insert(
        "submission_id".to_owned(),
        serde_json::Value::String(first.clone()),
    );
    if ids.len() > 1 {
        metadata.insert(
            "submission_ids".to_owned(),
            serde_json::Value::Array(
                ids.into_iter()
                    .map(|send_id| serde_json::Value::String(send_id.clone()))
                    .collect(),
            ),
        );
    }
    Some(metadata)
}

/// Token consumption accounting for a turn or cumulative session.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TokenUsage {
    /// Prompt / input tokens billed.
    pub input_tokens: u64,
    /// Completion / output tokens billed.
    pub output_tokens: u64,
    /// Prompt-cache hit tokens.
    #[serde(default)]
    pub cache_read_tokens: u64,
    /// Prompt-cache creation tokens.
    #[serde(default)]
    pub cache_write_tokens: u64,
    /// Dedicated reasoning tokens when reported by the provider.
    #[serde(default)]
    pub reasoning_tokens: u64,
}

impl TokenUsage {
    /// Total tokens across the provider's separate input and output fields.
    ///
    /// This deliberately keeps the historical semantics of
    /// [`TokenUsage::input_tokens`]: prompt-cache read and write tokens remain
    /// separate fields and are not folded into this total.
    pub fn total(self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Total prompt tokens processed, including prompt-cache reads and writes.
    ///
    /// Providers that bill cached prompt tokens separately report only the
    /// uncached remainder in [`TokenUsage::input_tokens`]. Use this additive
    /// helper when a consumer needs the full prompt size, such as context
    /// accounting or compaction thresholds. The serialized fields and
    /// [`TokenUsage::input_tokens`] semantics are unchanged.
    pub const fn total_input_tokens(&self) -> u64 {
        self.input_tokens
            .saturating_add(self.cache_read_tokens)
            .saturating_add(self.cache_write_tokens)
    }

    /// Accumulate another usage record in place.
    pub fn add_assign(&mut self, other: Self) {
        self.input_tokens = self.input_tokens.saturating_add(other.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(other.output_tokens);
        self.cache_read_tokens = self
            .cache_read_tokens
            .saturating_add(other.cache_read_tokens);
        self.cache_write_tokens = self
            .cache_write_tokens
            .saturating_add(other.cache_write_tokens);
        self.reasoning_tokens = self.reasoning_tokens.saturating_add(other.reasoning_tokens);
    }
}

/// Stable session identifier wrapper.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct SessionId(pub String);

impl SessionId {
    /// Generate a fresh UUIDv4 session identifier.
    pub fn generate() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Borrow the underlying string slice.
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Display for SessionId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Wall-clock window, in seconds, during which a stored turn start is visible.
pub const ACTIVE_TURN_WINDOW_SECS: f64 = 300.0;

/// Return the stored turn start only while the session was active recently.
///
/// A non-finite or negative start is never visible. The boundary is strict:
/// a session whose `updated_at` is exactly [`ACTIVE_TURN_WINDOW_SECS`] old or
/// older reports `None` without changing the stored value.
#[must_use]
pub fn visible_turn_started_at(
    started_at: Option<f64>,
    updated_at: time::OffsetDateTime,
    now_secs: f64,
) -> Option<f64> {
    let started = started_at.filter(|value| value.is_finite() && *value >= 0.0)?;
    let last = time::Duration::seconds(updated_at.unix_timestamp()).as_seconds_f64()
        + f64::from(updated_at.nanosecond()) / 1_000_000_000.0;
    (now_secs - last < ACTIVE_TURN_WINDOW_SECS).then_some(started)
}

/// Persisted session summary metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionMetadata {
    /// Unique session ID.
    pub id: SessionId,
    /// Human-readable title (auto-generated or user-renamed).
    pub title: String,
    /// Owning platform surface (`cli`, `tui`, `telegram`, `discord`, `slack`, `cron`, `acp`).
    pub platform: String,
    /// Active provider identifier.
    pub provider: String,
    /// Active model identifier.
    pub model: String,
    /// Working directory when the session began.
    pub cwd: String,
    /// Optional parent session ID (subagent delegation or compression lineage).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_session_id: Option<SessionId>,
    /// Cumulative token usage.
    #[serde(default)]
    pub usage: TokenUsage,
    /// Number of stored messages.
    #[serde(default)]
    pub message_count: usize,
    /// Creation timestamp (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// Last modification timestamp (UTC).
    #[serde(with = "time::serde::rfc3339")]
    pub updated_at: OffsetDateTime,
    /// Epoch seconds when the currently running turn started, or `None` while idle.
    #[serde(default)]
    pub turn_started_at: Option<f64>,
}

/// The people a chat approval can address and whether its grant is shared.
///
/// A blank chat type means the transport did not identify the chat kind.
/// Unknown surfaces never receive shared-chat wording, and they withhold the
/// permanent `Always` tier whenever `shared_chat_always` is disabled, because
/// no participant list exists to prove the chat is private. Direct chats keep
/// the full choice set. Shared chats enforce the configured approver list while
/// preserving the transport's normal chat-member authorization.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ApprovalAudience {
    /// Chat kind reported by the transport (`private`, `group`, `channel`, ...).
    pub chat_type: Option<String>,
    /// Requester's transport identifier, when known.
    pub requester_id: Option<String>,
    /// Requester's display name, when known.
    pub requester_name: Option<String>,
    /// Configured actor identifiers allowed to answer (`*` = any member).
    pub approvers: Vec<String>,
    /// Transport hint retained for compatibility; `approvers` is authoritative.
    pub approvers_only: bool,
}

impl ApprovalAudience {
    /// Build an audience for an explicit chat kind.
    pub fn for_chat_type(chat_type: impl Into<String>) -> Self {
        Self {
            chat_type: Some(chat_type.into()),
            ..Self::default()
        }
    }

    /// Attach the requester's identifier and optional display name.
    #[must_use]
    pub fn with_requester(
        mut self,
        requester_id: impl Into<String>,
        requester_name: Option<String>,
    ) -> Self {
        self.requester_id = Some(requester_id.into());
        self.requester_name = requester_name;
        self
    }

    /// Attach the configured approver identifiers and only-approvers policy.
    #[must_use]
    pub fn with_approvers(mut self, approvers: Vec<String>, approvers_only: bool) -> Self {
        self.approvers = approvers;
        self.approvers_only = approvers_only;
        self
    }

    fn normalized_chat_type(&self) -> String {
        self.chat_type
            .as_deref()
            .map_or_default(str::trim)
            .to_ascii_lowercase()
    }

    /// Whether the transport positively identified a one-to-one chat.
    #[must_use]
    pub fn is_direct_chat(&self) -> bool {
        matches!(
            self.normalized_chat_type().as_str(),
            "dm" | "direct" | "private"
        )
    }

    /// Whether the transport did not identify the chat kind.
    #[must_use]
    pub fn is_unknown_chat(&self) -> bool {
        self.normalized_chat_type().is_empty()
    }

    /// Whether this is a shared chat rather than a direct or unknown one.
    #[must_use]
    pub fn is_shared_chat(&self) -> bool {
        let kind = self.normalized_chat_type();
        !kind.is_empty() && !matches!(kind.as_str(), "dm" | "direct" | "private")
    }

    /// Whether shared-chat answers are restricted to configured approvers.
    #[must_use]
    pub fn declares_approver_restriction(&self) -> bool {
        self.is_shared_chat()
            && !self
                .approvers
                .iter()
                .map(|approver| approver.trim())
                .any(|approver| approver == "*")
    }

    /// Whether an actor may answer this approval without consuming it.
    ///
    /// Direct and unidentified chats retain their normal authorization rules.
    /// Shared chats accept the wildcard or an exact, trimmed actor-ID match.
    /// An empty allowlist and a missing actor fail closed.
    #[must_use]
    pub fn actor_allowed(&self, actor_id: Option<&str>) -> bool {
        if !self.is_shared_chat()
            || self
                .approvers
                .iter()
                .map(|approver| approver.trim())
                .any(|approver| approver == "*")
        {
            return true;
        }
        actor_id.map(str::trim).is_some_and(|actor_id| {
            !actor_id.is_empty()
                && self
                    .approvers
                    .iter()
                    .map(|approver| approver.trim())
                    .any(|approver| !approver.is_empty() && approver == actor_id)
        })
    }

    /// Whether a permanent grant may be offered for this approval.
    ///
    /// Disabling `shared_chat_always` narrows permanent grants to chats the
    /// transport positively identified as one-to-one. A shared or unknown chat
    /// therefore withholds the permanent tier and fails closed.
    #[must_use]
    pub fn allows_permanent_always(&self, shared_chat_always: bool) -> bool {
        shared_chat_always || self.is_direct_chat()
    }

    /// The card line naming who may answer, or an empty string when the
    /// default audience wording already applies.
    #[must_use]
    pub fn audience_line(&self) -> String {
        if !self.is_shared_chat() {
            String::new()
        } else if self.declares_approver_restriction() {
            "Shared chat approval - only configured approvers can answer.".to_owned()
        } else {
            "Shared chat approval - any authorized member of this chat can answer.".to_owned()
        }
    }
}

/// Human decision returned for an interactive approval prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalChoice {
    /// Allow this single invocation.
    ApproveOnce,
    /// Allow matching invocations for the remainder of the session.
    ApproveSession,
    /// Allow matching invocations permanently.
    ApproveAlways,
    /// Deny this invocation and return a refusal message to the model.
    Deny,
}

impl ApprovalChoice {
    /// Settle a requested choice at the widest tier this request actually offered.
    ///
    /// A forged or stale `Always` answer to a request raised without the
    /// permanent tier becomes a session grant (or a one-shot grant when neither
    /// is offered), so every surface observes the same effective decision.
    #[must_use]
    pub fn settled_for(self, allow_always: bool, allow_session: bool) -> Self {
        match self {
            Self::ApproveAlways if !allow_always => {
                if allow_session {
                    Self::ApproveSession
                } else {
                    Self::ApproveOnce
                }
            }
            Self::ApproveSession if !allow_session => Self::ApproveOnce,
            other => other,
        }
    }
}

/// Live structured events emitted during an agent turn for TUI, CLI, and Gateway subscribers.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    /// Turn started with iteration limit.
    TurnStarted {
        /// Active session ID.
        session_id: SessionId,
        /// Turn sequence number (1-indexed).
        turn: usize,
    },
    /// The model has answered and only end-of-turn work remains.
    ///
    /// The turn still ends with [`Self::TurnCompleted`]. Interrupted turns and
    /// turns without an answer emit no finishing event.
    #[serde(rename = "turn.finishing")]
    TurnFinishing,
    /// Streamed assistant text chunk.
    TextDelta {
        /// Incremental UTF-8 text fragment.
        delta: String,
    },
    /// Seal the currently open streamed reply before an in-band follow-up.
    ReplySegmentSealed {
        /// Active session ID.
        session_id: SessionId,
        /// One-based segment identifier owned by the follow-up reply.
        next_segment: u64,
    },
    /// Streamed reasoning/thinking chunk.
    ReasoningDelta {
        /// Incremental reasoning fragment.
        delta: String,
    },
    /// Tool execution began.
    ToolStarted {
        /// Matching tool call ID.
        call_id: String,
        /// Tool name.
        name: String,
        /// Redacted short argument preview.
        summary: String,
    },
    /// Tool execution finished.
    ToolCompleted {
        /// Matching tool call ID.
        call_id: String,
        /// Tool name.
        name: String,
        /// True when the tool succeeded.
        ok: bool,
        /// Wall-clock duration in milliseconds.
        duration_ms: u64,
        /// Short output summary.
        preview: String,
    },
    /// Context compression ran and compacted older messages.
    ContextCompressed {
        /// Message count before compaction.
        before_messages: usize,
        /// Message count after compaction.
        after_messages: usize,
    },
    /// Subagent task lifecycle update.
    SubagentUpdated {
        /// Subagent session ID.
        child_id: SessionId,
        /// Role or task title.
        label: String,
        /// Current state (`running`, `completed`, `failed`).
        state: String,
        /// Unique run identity of the reporting delegation. A continued run of
        /// the same child reports a fresh, distinct one, so a client can tell
        /// a new run from a late frame of a finished run.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        delegation_id: Option<String>,
    },
    /// Turn completed with final response and usage.
    TurnCompleted {
        /// Active session ID.
        session_id: SessionId,
        /// Final assistant reply text.
        final_response: String,
        /// Turn token accounting.
        usage: TokenUsage,
    },
    /// Non-fatal status or warning banner.
    Status {
        /// Severity level (`info`, `warn`, `error`).
        level: String,
        /// Human-readable message.
        message: String,
    },
    /// Interactive approval requested for a gated tool call before execution.
    ApprovalRequested {
        /// Matching tool call ID awaiting the human decision.
        call_id: String,
        /// Tool name awaiting approval.
        tool: String,
        /// Redacted short preview of the invocation (e.g. command line).
        command_preview: String,
        /// Risk tier label (`low`, `medium`, `high`, `critical`).
        risk: String,
        /// Human-readable explanation surfaced with the approval prompt.
        reason: String,
        /// A job suggestion the person may dismiss by typing a message.
        #[serde(default)]
        optional: bool,
    },
    /// Active session switched (resume, `/new`, or subagent hand-off).
    SessionSwitched {
        /// Newly active session ID.
        session_id: SessionId,
        /// Human-readable title of the newly active session.
        title: String,
        /// Cumulative token usage carried into the session.
        usage: TokenUsage,
    },
    /// Turn aborted with an error before producing a final response.
    TurnFailed {
        /// Active session ID.
        session_id: SessionId,
        /// Human-readable error description.
        error: String,
    },
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{ApprovalAudience, ApprovalChoice, TokenUsage};
    use crate::ApprovalConfig;

    #[test]
    fn token_usage_cache_helpers_are_additive_and_serde_stable() {
        let usage = TokenUsage {
            input_tokens: 10,
            output_tokens: 2,
            cache_read_tokens: 3,
            cache_write_tokens: 5,
            reasoning_tokens: 1,
        };
        assert_eq!(usage.total_input_tokens(), 18);
        assert_eq!(usage.total(), 12);
        assert_eq!(
            TokenUsage {
                input_tokens: u64::MAX,
                cache_read_tokens: 1,
                cache_write_tokens: 1,
                ..TokenUsage::default()
            }
            .total_input_tokens(),
            u64::MAX
        );

        let encoded = serde_json::to_value(usage).unwrap();
        assert_eq!(encoded["input_tokens"], 10);
        assert_eq!(encoded["cache_read_tokens"], 3);
        assert_eq!(encoded["cache_write_tokens"], 5);
        let decoded: TokenUsage = serde_json::from_value(encoded).unwrap();
        assert_eq!(decoded, usage);
        assert_eq!(decoded.input_tokens, 10);
    }

    fn shared(approvers: &[&str], approvers_only: bool) -> ApprovalAudience {
        ApprovalAudience::for_chat_type("group")
            .with_requester("alice", Some("Alice".to_owned()))
            .with_approvers(
                approvers.iter().map(|id| (*id).to_owned()).collect(),
                approvers_only,
            )
    }

    #[test]
    fn shared_chat_actor_allowlist_is_exact_and_fails_closed() {
        let unrestricted = shared(&["*"], false);
        assert!(unrestricted.actor_allowed(Some("99999")));
        assert!(unrestricted.actor_allowed(None));
        assert!(!unrestricted.declares_approver_restriction());
        assert!(!unrestricted.allows_permanent_always(false));
        assert!(unrestricted.allows_permanent_always(true));

        let empty = shared(&[], false);
        assert!(!empty.actor_allowed(Some("12345")));
        assert!(!empty.actor_allowed(None));
        assert!(empty.declares_approver_restriction());

        let restricted = shared(&[" 12345 ", "CaseID"], true);
        assert!(restricted.actor_allowed(Some("12345")));
        assert!(restricted.actor_allowed(Some(" 12345 ")));
        assert!(restricted.actor_allowed(Some("CaseID")));
        assert!(!restricted.actor_allowed(Some("caseid")));
        assert!(!restricted.actor_allowed(Some("99999")));
        assert!(!restricted.actor_allowed(Some("123")));
        assert!(!restricted.actor_allowed(None));
        assert!(!restricted.actor_allowed(Some("")));

        let wildcard_hint = shared(&["*"], true);
        assert!(wildcard_hint.actor_allowed(Some("99999")));
        assert!(!wildcard_hint.declares_approver_restriction());
    }

    #[test]
    fn shared_chat_card_wording_matches_approver_enforcement() {
        let unrestricted = shared(&["*"], false);
        assert_eq!(
            unrestricted.audience_line(),
            "Shared chat approval - any authorized member of this chat can answer."
        );

        for restricted in [shared(&["carol"], true), shared(&[], false)] {
            assert_eq!(
                restricted.audience_line(),
                "Shared chat approval - only configured approvers can answer."
            );
            assert!(restricted.declares_approver_restriction());
            assert!(!restricted.allows_permanent_always(false));
        }
    }

    #[test]
    fn direct_chats_bypass_actor_restrictions_and_unknown_chats_fail_closed() {
        let direct = ApprovalAudience::for_chat_type("private")
            .with_approvers(vec!["carol".to_owned()], true);
        assert!(!direct.declares_approver_restriction());
        assert!(direct.actor_allowed(Some("99999")));
        assert!(direct.actor_allowed(None));
        assert_eq!(direct.audience_line(), "");
        assert!(direct.allows_permanent_always(false));
        assert!(direct.allows_permanent_always(true));

        let direct_empty = ApprovalAudience::for_chat_type("dm").with_approvers(Vec::new(), true);
        assert!(direct_empty.actor_allowed(None));

        // An unknown gateway chat type cannot prove the audience is private,
        // so a narrowed policy withholds the permanent tier.
        let unknown = ApprovalAudience::default();
        assert!(unknown.is_unknown_chat());
        assert!(unknown.actor_allowed(None));
        assert_eq!(unknown.audience_line(), "");
        assert!(!unknown.allows_permanent_always(false));
        assert!(unknown.allows_permanent_always(true));
    }

    #[test]
    fn permanent_answers_settle_at_each_requests_widest_offered_tier() {
        assert_eq!(
            ApprovalChoice::ApproveAlways.settled_for(false, true),
            ApprovalChoice::ApproveSession
        );
        assert_eq!(
            ApprovalChoice::ApproveAlways.settled_for(false, false),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(
            ApprovalChoice::ApproveAlways.settled_for(true, true),
            ApprovalChoice::ApproveAlways
        );
        assert_eq!(
            ApprovalChoice::ApproveSession.settled_for(true, false),
            ApprovalChoice::ApproveOnce
        );
        assert_eq!(
            ApprovalChoice::Deny.settled_for(false, false),
            ApprovalChoice::Deny
        );
    }

    #[test]
    fn shared_chat_always_defaults_to_true_when_omitted() {
        let config: ApprovalConfig = serde_yaml_ng::from_str("mode: smart").unwrap();
        assert!(config.shared_chat_always);
        let disabled: ApprovalConfig =
            serde_yaml_ng::from_str("shared_chat_always: false").unwrap();
        assert!(!disabled.shared_chat_always);

        let aliased: crate::HermesConfig =
            serde_yaml_ng::from_str("approvals:\n  shared_chat_always: false\n").unwrap();
        assert!(!aliased.approval.shared_chat_always);
    }

    #[test]
    fn approval_approvers_default_normalize_and_preserve_explicit_empty() {
        let defaults = ApprovalConfig::default();
        assert_eq!(defaults.approvers, vec!["*".to_owned()]);
        let omitted: ApprovalConfig = serde_yaml_ng::from_str("mode: smart").unwrap();
        assert_eq!(omitted.approvers, vec!["*".to_owned()]);

        let normalized: ApprovalConfig =
            serde_yaml_ng::from_str("approvers: [' 12345 ', '', '12345', '   ', '99999']").unwrap();
        assert_eq!(
            normalized.approvers,
            vec!["12345".to_owned(), "99999".to_owned()]
        );

        let empty: ApprovalConfig = serde_yaml_ng::from_str("approvers: []").unwrap();
        assert_eq!(empty.approvers, [] as [String; 0]);
        let aliased: crate::HermesConfig =
            serde_yaml_ng::from_str("approvals:\n  approvers: [' 12345 ', '12345']").unwrap();
        assert_eq!(aliased.approval.approvers, vec!["12345".to_owned()]);
    }

    #[test]
    fn mpeg_layer_three_frame_headers_are_decoded_and_invalid_syncs_are_rejected() {
        for header in [
            [0xFF, 0xFB, 0x90, 0x64],
            [0xFF, 0xFA, 0x90, 0x64],
            [0xFF, 0xF3, 0x90, 0x64],
            [0xFF, 0xE3, 0x90, 0x64],
            [0xFF, 0xE2, 0x90, 0x64],
        ] {
            assert!(super::is_mpeg_audio_frame(&header), "{header:02X?}");
            assert!(
                crate::AudioInput::from_bytes("audio/mpeg", &header).is_ok(),
                "{header:02X?}"
            );
        }
        for invalid in [
            vec![0xFF, 0xFB],
            vec![0xFF, 0xFB, 0x00, 0x64],
            vec![0xFF, 0xFB, 0xF0, 0x64],
            vec![0xFF, 0xFB, 0x9C, 0x64],
            vec![0xFF, 0xE9, 0x90, 0x64],
            vec![0xFF, 0xEB, 0x90, 0x64],
            vec![0xFF, 0xFE, 0x90, 0x64],
            vec![0xFE, 0xFB, 0x90, 0x64],
        ] {
            assert!(!super::is_mpeg_audio_frame(&invalid), "{invalid:02X?}");
            assert_ne!(
                super::sniff_audio_container(&invalid),
                Some(super::AudioContainer::Mpeg)
            );
        }
        assert_eq!(
            super::sniff_audio_container(b"ID3\x04\x00\x00\x00\x00\x00\x00"),
            Some(super::AudioContainer::Mpeg)
        );
    }
}
