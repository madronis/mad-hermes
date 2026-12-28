//! Image and video generation provider contracts plus hardened OpenAI and FAL
//! implementations.
//!
//! Remote generation responses are bounded before decoding: base64 image payloads
//! are size-checked before allocation, server-provided result URLs are revalidated
//! with [`hermes_security::SsrfPolicy`] (defeating queue-API SSRF pivots), and FAL job
//! polling has a fixed attempt budget. [`write_generated_image`] confines optional
//! workspace writes through a [`hermes_security::PathPolicy`].

use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use base64::engine::general_purpose::STANDARD as BASE64;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{
    OutboundPathDenial, OutboundSafetyPolicy, PathPolicy, check_raw_path,
    strip_windows_verbatim_drive,
};
use reqwest::header::CONTENT_TYPE;
use serde_json::{Map, Value, json};
use url::Url;
use zeroize::Zeroizing;

use crate::http::{
    build_pinned_client, ensure_same_origin, join_endpoint, parse_json_response,
    read_bounded_response_with_secret, read_error_body, resolve_media_endpoint, resolve_server_url,
    sanitize_secret_text, status_error, transport_error_with_secret, validate_media_endpoint,
};

/// Hard upper bound for one generated image (20 MiB).
pub const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;

/// Hard upper bound for cumulative image bytes accepted across one response (40 MiB).
const MAX_TOTAL_IMAGE_BYTES: usize = MAX_IMAGE_BYTES.saturating_mul(2);

/// Safe raster MIME types a provider may declare for a generated image.
const ALLOWED_RASTER_IMAGE_MIMES: &[&str] = &[
    "image/png",
    "image/jpeg",
    "image/gif",
    "image/webp",
    "image/bmp",
    "image/avif",
];

/// Largest accepted width or height of one generated image, in pixels.
const MAX_IMAGE_DIMENSION: u32 = 8_192;

/// Largest decoded RGBA footprint accepted for one generated image (64 MiB).
///
/// A small compressed payload can declare enormous dimensions, so the side
/// limit alone is not a decompression-bomb bound: this is the decoded size any
/// downstream decoder would have to materialize.
const MAX_DECODED_IMAGE_BYTES: u64 = 64 * 1024 * 1024;

/// Largest accepted pixel count for one generated image.
///
/// Expressed through the decoded-byte budget so the two limits can never
/// disagree: `MAX_IMAGE_PIXELS * 4` is exactly [`MAX_DECODED_IMAGE_BYTES`].
const MAX_IMAGE_PIXELS: u64 = MAX_DECODED_IMAGE_BYTES / 4;

/// Upper bound for a JSON image-generation response containing base64 payloads.
pub const MAX_IMAGE_RESPONSE_BYTES: usize = MAX_IMAGE_BYTES * 4 / 3 + 2 * 1024 * 1024;

/// Upper bound for queue, status, and job metadata responses (1 MiB).
pub const MAX_JOB_METADATA_BYTES: usize = 1024 * 1024;

/// Maximum Unicode scalar values accepted in a generation prompt.
pub const MAX_GENERATION_PROMPT_CHARS: usize = 32_000;

/// Maximum images accepted from one provider response.
///
/// A response that carries more is refused rather than silently truncated: the
/// caller must never believe it received every image when some were dropped.
const MAX_IMAGES_PER_RESPONSE: usize = 8;

/// Image provider request deadline.
const IMAGE_TIMEOUT: Duration = Duration::from_secs(180);

/// Queue submit/poll deadline for video providers.
const VIDEO_TIMEOUT: Duration = Duration::from_secs(120);

/// Default OpenAI image model.
const OPENAI_DEFAULT_IMAGE_MODEL: &str = "dall-e-3";

/// Retired direct image model eligible for fallback after an explicit refusal.
const OPENAI_RETIRED_IMAGE_MODEL: &str = "gpt-image-2";

/// Successor used only after OpenAI refuses the retired model by parameter.
const OPENAI_SUCCESSOR_IMAGE_MODEL: &str = "gpt-image-2.6-flare";

/// Default FAL image model.
const FAL_DEFAULT_IMAGE_MODEL: &str = "fal-ai/flux/schnell";

/// Default FAL video model.
const FAL_DEFAULT_VIDEO_MODEL: &str = "fal-ai/veo3";

/// Image generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct ImageGenRequest {
    /// Natural-language image prompt.
    pub prompt: String,
    /// Optional provider-specific model identifier.
    pub model: Option<String>,
    /// Optional size hint such as `1024x1024`.
    pub size: Option<String>,
    /// Optional quality hint such as `standard` or `hd`.
    pub quality: Option<String>,
    /// Number of images requested (`1..=8`).
    pub count: u8,
}

impl ImageGenRequest {
    /// Build a request for one image with provider defaults.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            model: None,
            size: None,
            quality: None,
            count: 1,
        }
    }

    /// Validate prompt bounds, counts, and optional metadata.
    pub fn validate(&self) -> HermesResult<()> {
        validate_prompt("image", &self.prompt)?;
        if !(1..=8).contains(&self.count) {
            return Err(HermesError::Validation(
                "image count must be between 1 and 8".to_owned(),
            ));
        }
        validate_optional_label("image model", self.model.as_deref())?;
        validate_optional_label("image size", self.size.as_deref())?;
        validate_optional_label("image quality", self.quality.as_deref())?;
        Ok(())
    }
}

impl Default for ImageGenRequest {
    fn default() -> Self {
        Self::new(String::new())
    }
}

/// One decoded image and the metadata supplied with it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneratedImage {
    /// Encoded image bytes, bounded by [`MAX_IMAGE_BYTES`].
    pub bytes: Vec<u8>,
    /// Detected or provider-declared MIME type.
    pub mime_type: String,
    /// Provider-revised prompt when returned.
    pub revised_prompt: Option<String>,
}

/// Decoded image-generation response.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ImageGenResponse {
    /// Generated images; never empty on success.
    pub images: Vec<GeneratedImage>,
    /// Stable provider identifier.
    pub provider: String,
    /// Model requested or reported by the provider.
    pub model: Option<String>,
}

/// Asynchronous image generation provider contract.
#[async_trait]
pub trait ImageGenProvider: Send + Sync {
    /// Stable provider identifier used in responses and diagnostics.
    fn name(&self) -> &str;

    /// Generate one or more images for `request`.
    async fn generate(&self, request: &ImageGenRequest) -> HermesResult<ImageGenResponse>;
}

/// Validate a generation prompt shared by image and video requests.
fn validate_prompt(kind: &str, prompt: &str) -> HermesResult<()> {
    if prompt.trim().is_empty() {
        return Err(HermesError::Validation(format!(
            "{kind} prompt must not be empty"
        )));
    }
    if prompt.contains('\0') {
        return Err(HermesError::Validation(format!(
            "{kind} prompt must not contain NUL bytes"
        )));
    }
    let characters = prompt.chars().count();
    if characters > MAX_GENERATION_PROMPT_CHARS {
        return Err(HermesError::Validation(format!(
            "{kind} prompt of {characters} characters exceeds the {MAX_GENERATION_PROMPT_CHARS}-character limit"
        )));
    }
    Ok(())
}

/// Reject empty or control-bearing optional labels.
fn validate_optional_label(label: &str, value: Option<&str>) -> HermesResult<()> {
    if let Some(value) = value {
        if value.trim().is_empty() {
            return Err(HermesError::Validation(format!(
                "{label} must not be empty"
            )));
        }
        if value.chars().any(char::is_control) {
            return Err(HermesError::Validation(format!(
                "{label} must not contain control characters"
            )));
        }
        if value.chars().count() > 256 {
            return Err(HermesError::Validation(format!(
                "{label} must be at most 256 characters"
            )));
        }
    }
    Ok(())
}

/// Validate a FAL model path such as `fal-ai/flux/schnell`.
fn validate_model_path(model: &str) -> HermesResult<()> {
    let valid = !model.is_empty()
        && model.len() <= 256
        && !model.starts_with('/')
        && !model.ends_with('/')
        && !model.split('/').any(|segment| {
            segment.is_empty()
                || segment == "."
                || segment == ".."
                || !segment.chars().all(|character| {
                    character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '.')
                })
        });
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(format!(
            "model path '{model}' is not a safe FAL model identifier"
        )))
    }
}

/// Decode a standard or data-URI base64 image while enforcing the image byte cap.
fn decode_base64_image(encoded: &str) -> HermesResult<Vec<u8>> {
    let payload = encoded
        .strip_prefix("data:")
        .and_then(|rest| rest.split_once(',').map(|(_, data)| data))
        .unwrap_or(encoded)
        .trim();
    if payload.is_empty() {
        return Err(HermesError::Provider(
            "provider returned an empty base64 image".to_owned(),
        ));
    }
    if payload.len() > MAX_IMAGE_RESPONSE_BYTES {
        return Err(HermesError::Provider(format!(
            "base64 image payload of {} bytes exceeds the response limit",
            payload.len()
        )));
    }
    let bytes = BASE64.decode(payload).map_err(|error| {
        HermesError::Provider(format!(
            "provider returned invalid base64 image data: {error}"
        ))
    })?;
    validate_image_bytes(&bytes, "generated image")?;
    Ok(bytes)
}

/// Enforce non-empty and size-bounded image bytes.
fn validate_image_bytes(bytes: &[u8], label: &str) -> HermesResult<()> {
    if bytes.is_empty() {
        return Err(HermesError::Provider(format!("{label} is empty")));
    }
    if bytes.len() > MAX_IMAGE_BYTES {
        return Err(HermesError::Provider(format!(
            "{label} of {} bytes exceeds the {MAX_IMAGE_BYTES}-byte limit",
            bytes.len()
        )));
    }
    Ok(())
}

/// Detect common image signatures, returning `None` for unknown formats.
fn detect_image_mime(bytes: &[u8]) -> Option<&'static str> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Some("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Some("image/jpeg");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Some("image/gif");
    }
    if bytes.len() >= 12 && bytes.starts_with(b"RIFF") && &bytes[8..12] == b"WEBP" {
        return Some("image/webp");
    }
    if bytes.starts_with(b"BM") {
        return Some("image/bmp");
    }
    // ISO base media files carry their brand in the `ftyp` box.
    if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" && is_avif_brand(&bytes[8..12]) {
        return Some("image/avif");
    }
    None
}

/// Whether an ISO base media file's major brand denotes AVIF.
fn is_avif_brand(brand: &[u8]) -> bool {
    brand == b"avif" || brand == b"avis" || brand == b"av01"
}

/// Read the dimensions an image header declares, or `None` when the header
/// cannot be parsed.
///
/// Only the fixed-layout size fields are read, never pixel data, so a declared
/// size cannot itself cost more than a bounded walk over the header. `None` does
/// not mean the payload is harmless: a decoder may still read a size this
/// parser could not, so callers must refuse such a payload.
fn image_dimensions(mime: &str, bytes: &[u8]) -> Option<(u32, u32)> {
    match mime {
        "image/png" => {
            // Signature (8), length (4), `IHDR` (4), then width and height.
            let header = bytes.get(12..24)?;
            (header.get(..4)? == b"IHDR").then_some(())?;
            Some((
                u32::from_be_bytes(header.get(4..8)?.try_into().ok()?),
                u32::from_be_bytes(header.get(8..12)?.try_into().ok()?),
            ))
        }
        "image/gif" => {
            let header = bytes.get(6..10)?;
            Some((
                u32::from(u16::from_le_bytes(header.get(..2)?.try_into().ok()?)),
                u32::from(u16::from_le_bytes(header.get(2..4)?.try_into().ok()?)),
            ))
        }
        "image/bmp" => {
            let header = bytes.get(14..26)?;
            let header_size = u32::from_le_bytes(header.get(..4)?.try_into().ok()?);
            if header_size == 12 {
                // BITMAPCOREHEADER stores 16-bit dimensions.
                let width = u16::from_le_bytes(header.get(4..6)?.try_into().ok()?);
                let height = u16::from_le_bytes(header.get(6..8)?.try_into().ok()?);
                return Some((u32::from(width), u32::from(height)));
            }
            let width = i32::from_le_bytes(header.get(4..8)?.try_into().ok()?);
            let height = i32::from_le_bytes(header.get(8..12)?.try_into().ok()?);
            Some((width.unsigned_abs(), height.unsigned_abs()))
        }
        "image/webp" => webp_dimensions(bytes),
        "image/jpeg" => jpeg_dimensions(bytes),
        "image/avif" => avif_dimensions(bytes),
        _ => None,
    }
}

/// Read a WebP canvas size from its first chunk.
fn webp_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let chunk: [u8; 4] = bytes.get(12..16)?.try_into().ok()?;
    match &chunk {
        b"VP8X" => {
            // Flags (4) + canvas width-1 (3, little endian) + height-1 (3).
            let header = bytes.get(24..30)?;
            let width = 1 + u32::from_le_bytes([header[0], header[1], header[2], 0]);
            let height = 1 + u32::from_le_bytes([header[3], header[4], header[5], 0]);
            Some((width, height))
        }
        b"VP8L" => {
            // Signature byte 0x2F, then 14-bit width-1 and 14-bit height-1.
            let header = bytes.get(20..25)?;
            if header[0] != 0x2F {
                return None;
            }
            let width = 1 + (u32::from(header[1]) | ((u32::from(header[2]) & 0x3F) << 8));
            let height = 1
                + (((u32::from(header[4]) & 0x0F) << 10)
                    | (u32::from(header[3]) << 2)
                    | ((u32::from(header[2]) & 0xC0) >> 6));
            Some((width, height))
        }
        b"VP8 " => {
            // 3-byte frame tag, the 0x9D 0x01 0x2A start code, then two 16-bit
            // dimensions whose upper two bits are the (unused) scaling hint.
            let header = bytes.get(23..30)?;
            if header.get(..3)? != b"\x9d\x01\x2a" {
                return None;
            }
            let width = u32::from(u16::from_le_bytes(header.get(3..5)?.try_into().ok()?) & 0x3FFF);
            let height = u32::from(u16::from_le_bytes(header.get(5..7)?.try_into().ok()?) & 0x3FFF);
            Some((width, height))
        }
        _ => None,
    }
}

/// Read a JPEG size from the first start-of-frame marker.
///
/// Marker segments are walked without following them, bounded by the payload
/// length and a fixed segment budget, so a crafted marker stream cannot spin.
fn jpeg_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    /// Upper bound on JPEG segments inspected before giving up.
    const MAX_JPEG_SEGMENTS: usize = 64;

    let mut cursor = 2_usize;
    for _ in 0..MAX_JPEG_SEGMENTS {
        let marker = *bytes.get(cursor + 1)?;
        if bytes.get(cursor) != Some(&0xFF) {
            return None;
        }
        match marker {
            // Standalone markers carry no length field.
            0x01 | 0xD0..=0xD7 => {
                cursor = cursor.checked_add(2)?;
            }
            // Start of scan or end of image: no size header was found.
            0xD9 | 0xDA => return None,
            // Start-of-frame markers except DHT (0xC4), JPG (0xC8), and DAC (0xCC).
            0xC0..=0xCF if !matches!(marker, 0xC4 | 0xC8 | 0xCC) => {
                let header = bytes.get(cursor + 5..cursor + 9)?;
                let height = u32::from(u16::from_be_bytes(header.get(..2)?.try_into().ok()?));
                let width = u32::from(u16::from_be_bytes(header.get(2..4)?.try_into().ok()?));
                return Some((width, height));
            }
            _ => {
                let length = usize::from(u16::from_be_bytes(
                    bytes.get(cursor + 2..cursor + 4)?.try_into().ok()?,
                ));
                if length < 2 {
                    return None;
                }
                cursor = cursor.checked_add(2)?.checked_add(length)?;
            }
        }
        if cursor >= bytes.len() {
            return None;
        }
    }
    None
}

/// Deepest nesting of container boxes inspected while reading AVIF extents.
const MAX_AVIF_BOX_DEPTH: usize = 8;

/// Read the largest `ispe` (image spatial extents) property in an AVIF file.
///
/// The box tree is walked structurally instead of searching the payload for an
/// `ispe` signature: only properties inside `meta`/`iprp`/`ipco` count, so pixel
/// data cannot pass for a size and no scan window can miss the real one.
/// `None` means the extents could not be established: a truncated or malformed
/// box, a tree nested too deeply, or no `ispe` property at all.
fn avif_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut extents: Option<(u32, u32)> = None;
    collect_avif_extents(bytes, 0, &mut extents)?;
    extents
}

/// Collect every `ispe` extent below one run of boxes into `extents`.
///
/// Returns `None` when the run is malformed, so a partly parsed tree never
/// yields a size. Boxes that hold media data are skipped by their size and
/// never entered.
fn collect_avif_extents(
    bytes: &[u8],
    depth: usize,
    extents: &mut Option<(u32, u32)>,
) -> Option<()> {
    if depth > MAX_AVIF_BOX_DEPTH {
        return None;
    }
    let mut cursor = 0_usize;
    while cursor < bytes.len() {
        let header: [u8; 8] = bytes.get(cursor..cursor + 8)?.try_into().ok()?;
        let kind = [header[4], header[5], header[6], header[7]];
        let (payload_start, end) =
            match u32::from_be_bytes([header[0], header[1], header[2], header[3]]) {
                // A zero size means the box runs to the end of its container.
                0 => (cursor + 8, bytes.len()),
                // A size of one introduces a 64-bit size after the type.
                1 => {
                    let large: [u8; 8] = bytes.get(cursor + 8..cursor + 16)?.try_into().ok()?;
                    let size = usize::try_from(u64::from_be_bytes(large)).ok()?;
                    (cursor + 16, cursor.checked_add(size)?)
                }
                size @ 8.. => (cursor + 8, cursor.checked_add(usize::try_from(size).ok()?)?),
                _ => return None,
            };
        if payload_start > end || end > bytes.len() {
            return None;
        }
        let payload = &bytes[payload_start..end];
        match &kind {
            b"ispe" => {
                // Version and flags precede the two 32-bit extents.
                let fields = payload.get(..12)?;
                let width = u32::from_be_bytes(fields.get(4..8)?.try_into().ok()?);
                let height = u32::from_be_bytes(fields.get(8..12)?.try_into().ok()?);
                if width == 0 || height == 0 {
                    return None;
                }
                let area = u64::from(width) * u64::from(height);
                let is_largest = extents.is_none_or(|(best_width, best_height)| {
                    u64::from(best_width) * u64::from(best_height) <= area
                });
                if is_largest {
                    *extents = Some((width, height));
                }
            }
            // `meta` is a FullBox: its payload starts with version and flags.
            b"meta" => collect_avif_extents(payload.get(4..)?, depth + 1, extents)?,
            b"iprp" | b"ipco" => collect_avif_extents(payload, depth + 1, extents)?,
            _ => {}
        }
        cursor = end;
    }
    Some(())
}

/// Enforce the dimension and decoded-byte bounds an image header declares.
fn validate_image_dimensions(width: u32, height: u32, label: &str) -> HermesResult<()> {
    if width == 0 || height == 0 || width > MAX_IMAGE_DIMENSION || height > MAX_IMAGE_DIMENSION {
        return Err(HermesError::Provider(format!(
            "{label} dimensions {width}x{height} exceed the {MAX_IMAGE_DIMENSION}-pixel-per-side limit"
        )));
    }
    let pixels = u64::from(width) * u64::from(height);
    let decoded = pixels.saturating_mul(4);
    if pixels > MAX_IMAGE_PIXELS || decoded > MAX_DECODED_IMAGE_BYTES {
        return Err(HermesError::Provider(format!(
            "{label} dimensions {width}x{height} decode to {decoded} RGBA bytes, exceeding the {MAX_DECODED_IMAGE_BYTES}-byte decoded limit"
        )));
    }
    Ok(())
}

/// Verify an image's signature against its declared type and enforce its bounds.
///
/// The declared type is never trusted on its own: a payload that does not carry
/// a recognized raster signature is refused, and a declared allowlisted raster
/// type must agree with the detected one. The dimensions are read from the
/// header and held to the side, pixel, and decoded-byte limits before any
/// decoder sees the payload. A payload whose dimensions cannot be read is
/// refused as well: a recognized signature alone says nothing about the size a
/// decoder would materialize.
fn validate_image_content(
    declared: Option<&str>,
    bytes: &[u8],
    label: &str,
) -> HermesResult<String> {
    validate_image_bytes(bytes, label)?;
    let detected = detect_image_mime(bytes).ok_or_else(|| {
        HermesError::Provider(format!(
            "{label} does not carry a recognized raster image signature"
        ))
    })?;
    if let Some(declared) = declared.map(str::trim).filter(|value| !value.is_empty()) {
        let normalized = declared
            .split(';')
            .next()
            .map_or(declared, str::trim)
            .to_ascii_lowercase();
        if ALLOWED_RASTER_IMAGE_MIMES.contains(&normalized.as_str()) && normalized != detected {
            return Err(HermesError::Provider(format!(
                "{label} declares {normalized} but its bytes are {detected}"
            )));
        }
    }
    let (width, height) = image_dimensions(detected, bytes).ok_or_else(|| {
        HermesError::Provider(format!(
            "{label} has a malformed or truncated {detected} header: its dimensions cannot be read"
        ))
    })?;
    validate_image_dimensions(width, height, label)?;
    Ok(detected.to_owned())
}

/// Return the remaining byte budget for the next image in a multi-image response.
fn remaining_image_budget(total_bytes: usize, label: &str) -> HermesResult<usize> {
    let remaining = MAX_TOTAL_IMAGE_BYTES.saturating_sub(total_bytes);
    if remaining == 0 {
        return Err(HermesError::Provider(format!(
            "{label} exceeded the {MAX_TOTAL_IMAGE_BYTES}-byte total image limit"
        )));
    }
    Ok(remaining.min(MAX_IMAGE_BYTES))
}

/// Record `added` image bytes against `MAX_TOTAL_IMAGE_BYTES`.
fn record_image_bytes(total_bytes: &mut usize, added: usize, label: &str) -> HermesResult<()> {
    let updated = total_bytes.saturating_add(added);
    if updated > MAX_TOTAL_IMAGE_BYTES {
        return Err(HermesError::Provider(format!(
            "{label} of {updated} cumulative bytes exceeds the {MAX_TOTAL_IMAGE_BYTES}-byte total image limit"
        )));
    }
    *total_bytes = updated;
    Ok(())
}

/// Convert an [`OutboundPathDenial`] into a media-scoped security error.
pub(crate) fn media_path_security_error(denial: OutboundPathDenial) -> HermesError {
    HermesError::Security(format!("media path rejected: {denial}"))
}

/// Resolve the operator home directory from `HOME` or `USERPROFILE`.
fn env_home_dir() -> Option<PathBuf> {
    for key in ["HOME", "USERPROFILE"] {
        if let Some(value) = std::env::var_os(key).filter(|value| !value.is_empty()) {
            return Some(strip_windows_verbatim_drive(Path::new(&value)));
        }
    }
    None
}

/// Return the base Hermes home when `path` is `<base>/profiles/<name>`.
fn parent_hermes_base_root(path: &Path) -> Option<PathBuf> {
    let profiles_dir = path.parent()?;
    if profiles_dir
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| name.eq_ignore_ascii_case("profiles"))
    {
        profiles_dir.parent().map(Path::to_path_buf)
    } else {
        None
    }
}

/// Push `candidate` into `roots` after stripping any Windows verbatim prefix,
/// skipping duplicates.
fn push_unique_root(roots: &mut Vec<PathBuf>, candidate: &Path) {
    let normalized = strip_windows_verbatim_drive(candidate);
    if !roots.contains(&normalized) {
        roots.push(normalized);
    }
}

/// Build a file-safety policy covering `workspace_root`, optional active
/// `hermes_home_root` (plus its parent base Hermes home when profile-scoped),
/// `<workspace_root>/.hermes`, and `$HOME`/`USERPROFILE`.
pub(crate) fn media_safety_policy(
    workspace_root: &Path,
    hermes_home_root: Option<&Path>,
) -> OutboundSafetyPolicy {
    let root = strip_windows_verbatim_drive(workspace_root);
    let mut homes = Vec::new();
    push_unique_root(&mut homes, &root);
    let env_home = env_home_dir();
    if let Some(home) = env_home.as_deref() {
        push_unique_root(&mut homes, home);
    }

    let mut hermes_roots = Vec::new();
    push_unique_root(&mut hermes_roots, &root.join(".hermes"));
    if root
        .file_name()
        .and_then(std::ffi::OsStr::to_str)
        .is_some_and(|name| name.eq_ignore_ascii_case(".hermes"))
    {
        push_unique_root(&mut hermes_roots, &root);
    }
    if let Some(hermes_root) = hermes_home_root {
        let stripped = strip_windows_verbatim_drive(hermes_root);
        push_unique_root(&mut hermes_roots, &stripped);
        if let Some(base) = parent_hermes_base_root(&stripped) {
            push_unique_root(&mut hermes_roots, &base);
        }
    }
    if let Some(home) = env_home.as_deref() {
        push_unique_root(&mut hermes_roots, &home.join(".hermes"));
    }
    OutboundSafetyPolicy::new(homes, hermes_roots)
}

/// Build the default file-safety policy covering `workspace_root`,
/// `<workspace_root>/.hermes`, and `$HOME`/`USERPROFILE`.
pub(crate) fn default_media_safety_policy(workspace_root: &Path) -> OutboundSafetyPolicy {
    media_safety_policy(workspace_root, None)
}

/// Anchor a relative media path under the plain-drive workspace root.
fn anchor_workspace_path(workspace_root: &Path, raw: &Path) -> PathBuf {
    if raw.is_absolute() {
        raw.to_path_buf()
    } else {
        strip_windows_verbatim_drive(workspace_root).join(raw)
    }
}

/// Validate a raw media write destination against raw-path and file-safety rules.
pub(crate) fn validate_media_write_path(
    path_policy: &PathPolicy,
    safety_policy: &OutboundSafetyPolicy,
    raw: &Path,
) -> HermesResult<PathBuf> {
    check_raw_path(raw).map_err(media_path_security_error)?;
    let anchored = anchor_workspace_path(path_policy.root(), raw);
    safety_policy
        .check_write_path(&anchored)
        .map_err(media_path_security_error)
}

/// Validate a raw media read source against raw-path and file-safety rules.
pub(crate) fn validate_media_read_path(
    path_policy: &PathPolicy,
    safety_policy: &OutboundSafetyPolicy,
    raw: &Path,
) -> HermesResult<PathBuf> {
    check_raw_path(raw).map_err(media_path_security_error)?;
    let anchored = anchor_workspace_path(path_policy.root(), raw);
    safety_policy
        .check_read_path(&anchored)
        .map_err(media_path_security_error)
}

/// Safely write one generated image to a `PathPolicy`-confined workspace path
/// after validating the destination against a default [`OutboundSafetyPolicy`].
pub fn write_generated_image(
    path_policy: &PathPolicy,
    relative_path: &Path,
    image: &GeneratedImage,
) -> HermesResult<PathBuf> {
    let safety_policy = default_media_safety_policy(path_policy.root());
    write_generated_image_with_policy(path_policy, &safety_policy, relative_path, image)
}

/// Safely write one generated image to a `PathPolicy`-confined workspace path
/// after validating the destination against `safety_policy`.
pub fn write_generated_image_with_policy(
    path_policy: &PathPolicy,
    safety_policy: &OutboundSafetyPolicy,
    relative_path: &Path,
    image: &GeneratedImage,
) -> HermesResult<PathBuf> {
    validate_media_write_path(path_policy, safety_policy, relative_path)?;
    validate_image_bytes(&image.bytes, "generated image")?;
    let outcome = path_policy.write_atomic_with_status(relative_path, &image.bytes, true)?;
    Ok(outcome.path)
}

/// OpenAI image provider (`POST /v1/images/generations`).
pub struct OpenAiImageProvider {
    api_key: Zeroizing<String>,
    endpoint: Url,
    allow_loopback: bool,
    official_api: bool,
}

impl std::fmt::Debug for OpenAiImageProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("OpenAiImageProvider")
            .field("endpoint", &self.endpoint.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl OpenAiImageProvider {
    /// Construct a provider, requiring a public destination.
    pub fn new(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, false)
    }

    /// Construct a provider that additionally permits loopback destinations.
    pub fn new_with_loopback(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, true)
    }

    /// Shared constructor with an explicit loopback decision.
    fn build(api_key: String, base_url: &str, allow_loopback: bool) -> HermesResult<Self> {
        if api_key.trim().is_empty() {
            return Err(HermesError::Config(
                "OpenAI image API key is not configured".to_owned(),
            ));
        }
        let base = validate_media_endpoint(base_url, allow_loopback)?;
        let endpoint = join_endpoint(&base, "v1/images/generations")?;
        let official_api = openai_image_endpoint_is_official(&endpoint);
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            endpoint,
            allow_loopback,
            official_api,
        })
    }

    /// Fully resolved generation endpoint.
    #[must_use]
    pub fn endpoint(&self) -> &Url {
        &self.endpoint
    }

    #[cfg(test)]
    fn with_official_api_for_test(mut self) -> Self {
        self.official_api = true;
        self
    }

    /// Fetch a provider-returned image URL after SSRF revalidation.
    async fn fetch_image_url(
        &self,
        url: &str,
        revised_prompt: Option<String>,
        max_bytes: usize,
    ) -> HermesResult<GeneratedImage> {
        let (validated, client) =
            build_pinned_client(url, self.allow_loopback, IMAGE_TIMEOUT).await?;
        // Provider credentials are scoped to the API origin only; CDN downloads are
        // unauthenticated and still DNS-pinned and SSRF-checked.
        let response = client.get(validated).send().await.map_err(|error| {
            transport_error_with_secret("OpenAI image download", error, Some(self.api_key.as_str()))
        })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                "OpenAI image download",
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let declared = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let bytes = read_bounded_response_with_secret(
            response,
            max_bytes,
            "OpenAI image download",
            Some(self.api_key.as_str()),
        )
        .await?;
        let mime_type =
            validate_image_content(declared.as_deref(), &bytes, "OpenAI downloaded image")?;
        Ok(GeneratedImage {
            bytes,
            mime_type,
            revised_prompt,
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct OpenAiImageModelSelection {
    requested: String,
    api_model: String,
    quality: Option<String>,
}

fn openai_image_model_selection(requested: &str) -> OpenAiImageModelSelection {
    for version in ["2.6", "2.5"] {
        for flavor in ["flare", "sunburst"] {
            let api_model = format!("gpt-image-{version}-{flavor}");
            let quality = if requested == api_model {
                Some("auto")
            } else {
                requested
                    .strip_prefix(&format!("{api_model}-"))
                    .filter(|tier| {
                        matches!(*tier, "auto" | "low" | "medium" | "high" | "xhigh" | "max")
                    })
            };
            if let Some(quality) = quality {
                return OpenAiImageModelSelection {
                    requested: requested.to_owned(),
                    api_model,
                    quality: Some(quality.to_owned()),
                };
            }
        }
    }
    if let Some(quality) = requested
        .strip_prefix("gpt-image-2-")
        .filter(|tier| matches!(*tier, "low" | "medium" | "high"))
    {
        return OpenAiImageModelSelection {
            requested: requested.to_owned(),
            api_model: OPENAI_RETIRED_IMAGE_MODEL.to_owned(),
            quality: Some(quality.to_owned()),
        };
    }
    OpenAiImageModelSelection {
        requested: requested.to_owned(),
        api_model: requested.to_owned(),
        quality: None,
    }
}

fn openai_image_endpoint_is_official(endpoint: &Url) -> bool {
    endpoint
        .host_str()
        .is_some_and(|host| host == "api.openai.com" || host.ends_with(".api.openai.com"))
}

fn openai_image_model_was_refused(status: reqwest::StatusCode, body: &str) -> bool {
    if !matches!(status.as_u16(), 400 | 404) {
        return false;
    }
    serde_json::from_str::<Value>(body)
        .ok()
        .and_then(|value| {
            value
                .pointer("/error/param")
                .or_else(|| value.get("param"))
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .as_deref()
        == Some("model")
}

fn openai_image_replacement_tier(quality: Option<&str>) -> String {
    quality.map_or_else(
        || OPENAI_SUCCESSOR_IMAGE_MODEL.to_owned(),
        |quality| format!("{OPENAI_SUCCESSOR_IMAGE_MODEL}-{quality}"),
    )
}

#[async_trait]
impl ImageGenProvider for OpenAiImageProvider {
    fn name(&self) -> &str {
        "openai-image"
    }

    #[allow(clippy::too_many_lines)]
    async fn generate(&self, request: &ImageGenRequest) -> HermesResult<ImageGenResponse> {
        request.validate()?;
        let selection = openai_image_model_selection(
            request
                .model
                .as_deref()
                .unwrap_or(OPENAI_DEFAULT_IMAGE_MODEL),
        );
        let mut api_model = selection.api_model.clone();
        let mut response_model = selection.requested.clone();
        let (endpoint, client) =
            build_pinned_client(self.endpoint.as_str(), self.allow_loopback, IMAGE_TIMEOUT).await?;
        let value = loop {
            let mut body = Map::new();
            body.insert("model".to_owned(), json!(api_model.clone()));
            body.insert("prompt".to_owned(), json!(request.prompt.as_str()));
            body.insert("n".to_owned(), json!(request.count));
            body.insert("response_format".to_owned(), json!("b64_json"));
            if let Some(size) = request.size.as_deref() {
                body.insert("size".to_owned(), json!(size));
            }
            if let Some(quality) = request.quality.as_deref().or(selection.quality.as_deref()) {
                body.insert("quality".to_owned(), json!(quality));
            }
            let response = client
                .post(endpoint.clone())
                .bearer_auth(self.api_key.as_str())
                .json(&Value::Object(body))
                .send()
                .await
                .map_err(|error| {
                    transport_error_with_secret("OpenAI image", error, Some(self.api_key.as_str()))
                })?;
            let status = response.status();
            if !status.is_success() {
                let error_body = read_error_body(response).await;
                if api_model == OPENAI_RETIRED_IMAGE_MODEL
                    && self.official_api
                    && openai_image_model_was_refused(status, &error_body)
                {
                    response_model = openai_image_replacement_tier(selection.quality.as_deref());
                    OPENAI_SUCCESSOR_IMAGE_MODEL.clone_into(&mut api_model);
                    continue;
                }
                return Err(status_error(
                    "OpenAI image",
                    status,
                    &error_body,
                    Some(self.api_key.as_str()),
                ));
            }
            let payload = read_bounded_response_with_secret(
                response,
                MAX_IMAGE_RESPONSE_BYTES,
                "OpenAI image",
                Some(self.api_key.as_str()),
            )
            .await?;
            break parse_json_response(&payload, "OpenAI image")?;
        };
        let entries = value.get("data").and_then(Value::as_array).ok_or_else(|| {
            HermesError::Provider("OpenAI image response is missing the data array".to_owned())
        })?;
        if entries.is_empty() {
            return Err(HermesError::Provider(
                "OpenAI image response contained no images".to_owned(),
            ));
        }
        if entries.len() > MAX_IMAGES_PER_RESPONSE {
            return Err(HermesError::Provider(format!(
                "OpenAI image response carried {} images, exceeding the {MAX_IMAGES_PER_RESPONSE}-image limit",
                entries.len()
            )));
        }
        let mut images = Vec::new();
        let mut total_bytes = 0usize;
        for entry in entries {
            let budget = remaining_image_budget(total_bytes, "OpenAI image response")?;
            let revised = entry
                .get("revised_prompt")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let image = if let Some(encoded) = entry.get("b64_json").and_then(Value::as_str) {
                let bytes = decode_base64_image(encoded)?;
                let mime_type = validate_image_content(None, &bytes, "OpenAI image")?;
                GeneratedImage {
                    mime_type,
                    bytes,
                    revised_prompt: revised,
                }
            } else if let Some(url) = entry.get("url").and_then(Value::as_str) {
                self.fetch_image_url(url, revised, budget).await?
            } else {
                return Err(HermesError::Provider(
                    "OpenAI image entry has neither b64_json nor url".to_owned(),
                ));
            };
            record_image_bytes(&mut total_bytes, image.bytes.len(), "OpenAI image response")?;
            images.push(image);
        }
        Ok(ImageGenResponse {
            images,
            provider: self.name().to_owned(),
            model: Some(response_model),
        })
    }
}

/// Polling policy for FAL queue jobs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PollConfig {
    /// Maximum number of status polls before the job is declared timed out.
    pub max_attempts: usize,
    /// Delay between status polls.
    pub interval: Duration,
}

impl Default for PollConfig {
    fn default() -> Self {
        Self {
            max_attempts: 60,
            interval: Duration::from_secs(1),
        }
    }
}

impl PollConfig {
    /// Validate the polling budget.
    pub fn validate(&self) -> HermesResult<()> {
        if self.max_attempts == 0 {
            return Err(HermesError::Validation(
                "polling requires at least one attempt".to_owned(),
            ));
        }
        if self.interval.is_zero() {
            tracing::debug!("polling interval of zero accepted for tests");
        }
        Ok(())
    }
}

/// FAL queue image provider.
pub struct FalImageProvider {
    api_key: Zeroizing<String>,
    base: Url,
    allow_loopback: bool,
    poll: PollConfig,
}

impl std::fmt::Debug for FalImageProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FalImageProvider")
            .field("base", &self.base.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("poll", &self.poll)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl FalImageProvider {
    /// Construct a provider, requiring a public destination.
    pub fn new(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, false)
    }

    /// Construct a provider that additionally permits loopback destinations.
    pub fn new_with_loopback(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, true)
    }

    /// Shared constructor with an explicit loopback decision.
    fn build(api_key: String, base_url: &str, allow_loopback: bool) -> HermesResult<Self> {
        if api_key.trim().is_empty() {
            return Err(HermesError::Config(
                "FAL API key is not configured".to_owned(),
            ));
        }
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            base: validate_media_endpoint(base_url, allow_loopback)?,
            allow_loopback,
            poll: PollConfig::default(),
        })
    }

    /// Override the polling policy.
    #[must_use]
    pub fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Submit a queue request and return the job response.
    async fn submit(
        &self,
        request: &ImageGenRequest,
        model: &str,
    ) -> HermesResult<VideoGenResponse> {
        let submit_url = join_endpoint(&self.base, model)?;
        let mut body = Map::new();
        body.insert("prompt".to_owned(), json!(request.prompt));
        body.insert("num_images".to_owned(), json!(request.count));
        if let Some(size) = request.size.as_deref() {
            body.insert("image_size".to_owned(), json!(size));
        }
        let (submit_url, client) =
            build_pinned_client(submit_url.as_str(), self.allow_loopback, IMAGE_TIMEOUT).await?;
        let response = client
            .post(submit_url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("FAL image submit", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "FAL image submit",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            "FAL image submit",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "FAL image submit")?;
        let request_id = sanitize_secret_text(
            &required_string(&value, "request_id")?,
            Some(self.api_key.as_str()),
        );
        let status_url = resolve_server_url(
            &self.base,
            &required_string(&value, "status_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &status_url, "FAL image status URL")?;
        let response_url = resolve_server_url(
            &self.base,
            &required_string(&value, "response_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &response_url, "FAL image response URL")?;
        Ok(VideoGenResponse {
            request_id,
            status_url: status_url.to_string(),
            response_url: response_url.to_string(),
            model: Some(model.to_owned()),
            provider: self.name().to_owned(),
        })
    }

    /// Poll one status endpoint and collect the result once complete.
    async fn poll_once(&self, job: &VideoGenResponse) -> HermesResult<FalImagePoll> {
        let status_url = validate_media_endpoint(&job.status_url, self.allow_loopback)?;
        ensure_same_origin(&self.base, &status_url, "FAL image status URL")?;
        let (status_url, client) =
            build_pinned_client(status_url.as_str(), self.allow_loopback, IMAGE_TIMEOUT).await?;
        let response = client
            .get(status_url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("FAL image status", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                "FAL image status",
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            "FAL image status",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "FAL image status")?;
        let state = job_state(&value, self.api_key.as_str())?;
        if state == VideoJobStatus::Completed {
            let response_url = validate_media_endpoint(&job.response_url, self.allow_loopback)?;
            ensure_same_origin(&self.base, &response_url, "FAL image response URL")?;
            let (response_url, result_client) =
                build_pinned_client(response_url.as_str(), self.allow_loopback, IMAGE_TIMEOUT)
                    .await?;
            let result_response = result_client
                .get(response_url)
                .header("authorization", format!("Key {}", self.api_key.as_str()))
                .send()
                .await
                .map_err(|error| {
                    transport_error_with_secret(
                        "FAL image result",
                        error,
                        Some(self.api_key.as_str()),
                    )
                })?;
            let result_status = result_response.status();
            if !result_status.is_success() {
                let body = read_error_body(result_response).await;
                return Err(status_error(
                    "FAL image result",
                    result_status,
                    &body,
                    Some(self.api_key.as_str()),
                ));
            }
            let result_payload = read_bounded_response_with_secret(
                result_response,
                MAX_IMAGE_RESPONSE_BYTES,
                "FAL image result",
                Some(self.api_key.as_str()),
            )
            .await?;
            let result_value = parse_json_response(&result_payload, "FAL image result")?;
            let images = self.collect_images(&result_value).await?;
            return Ok(FalImagePoll {
                state,
                images,
                error: None,
            });
        }
        Ok(FalImagePoll {
            state,
            images: Vec::new(),
            error: video_error_text(&value, self.api_key.as_str()),
        })
    }

    /// Extract and download every image reference in a FAL result payload.
    ///
    /// A payload carrying more than [`MAX_IMAGES_PER_RESPONSE`] images is
    /// refused rather than truncated, so a caller never believes it received a
    /// complete result while images were silently dropped.
    async fn collect_images(&self, value: &Value) -> HermesResult<Vec<GeneratedImage>> {
        let entries = value
            .get("images")
            .and_then(Value::as_array)
            .or_else(|| value.get("output").and_then(Value::as_array))
            .cloned()
            .or_else(|| value.get("image").cloned().map(|image| vec![image]))
            .unwrap_or_default();
        if entries.is_empty() {
            return Err(HermesError::Provider(
                "FAL image result contained no images".to_owned(),
            ));
        }
        if entries.len() > MAX_IMAGES_PER_RESPONSE {
            return Err(HermesError::Provider(format!(
                "FAL image result carried {} images, exceeding the {MAX_IMAGES_PER_RESPONSE}-image limit",
                entries.len()
            )));
        }
        let mut images = Vec::new();
        let mut total_bytes = 0usize;
        for entry in &entries {
            let budget = remaining_image_budget(total_bytes, "FAL image result")?;
            let revised = entry
                .get("revised_prompt")
                .and_then(Value::as_str)
                .map(str::to_owned);
            let image = if let Some(encoded) = entry.get("b64_json").and_then(Value::as_str) {
                let bytes = decode_base64_image(encoded)?;
                let mime_type = validate_image_content(None, &bytes, "FAL image")?;
                GeneratedImage {
                    mime_type,
                    bytes,
                    revised_prompt: revised,
                }
            } else {
                let Some(url) = entry.get("url").and_then(Value::as_str) else {
                    return Err(HermesError::Provider(
                        "FAL image entry has neither b64_json nor url".to_owned(),
                    ));
                };
                if url.starts_with("data:") {
                    let bytes = decode_base64_image(url)?;
                    let declared = data_uri_media_type(url);
                    let mime_type =
                        validate_image_content(declared.as_deref(), &bytes, "FAL image")?;
                    GeneratedImage {
                        mime_type,
                        bytes,
                        revised_prompt: revised,
                    }
                } else {
                    let declared = entry.get("content_type").and_then(Value::as_str);
                    self.download_image(url, declared, revised, budget).await?
                }
            };
            record_image_bytes(&mut total_bytes, image.bytes.len(), "FAL image result")?;
            images.push(image);
        }
        Ok(images)
    }

    /// Download a FAL image URL with SSRF revalidation and bounded bytes.
    async fn download_image(
        &self,
        url: &str,
        declared: Option<&str>,
        revised: Option<String>,
        max_bytes: usize,
    ) -> HermesResult<GeneratedImage> {
        let (validated, client) =
            build_pinned_client(url, self.allow_loopback, IMAGE_TIMEOUT).await?;
        // Media CDN URLs are unauthenticated by design: the FAL key never leaves the
        // provider origin, while the download remains DNS-pinned and SSRF-checked.
        let response = client.get(validated).send().await.map_err(|error| {
            transport_error_with_secret("FAL image download", error, Some(self.api_key.as_str()))
        })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                "FAL image download",
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let bytes = read_bounded_response_with_secret(
            response,
            max_bytes,
            "FAL image download",
            Some(self.api_key.as_str()),
        )
        .await?;
        let mime_type = validate_image_content(declared, &bytes, "FAL downloaded image")?;
        Ok(GeneratedImage {
            mime_type,
            bytes,
            revised_prompt: revised,
        })
    }
}

/// Media type declared by a base64 data URI, when it names an image.
fn data_uri_media_type(uri: &str) -> Option<String> {
    let header = uri.strip_prefix("data:")?.split_once(',')?.0;
    let media_type = header.split(';').next()?.trim();
    media_type
        .to_ascii_lowercase()
        .starts_with("image/")
        .then(|| media_type.to_owned())
}

#[async_trait]
impl ImageGenProvider for FalImageProvider {
    fn name(&self) -> &str {
        "fal-image"
    }

    async fn generate(&self, request: &ImageGenRequest) -> HermesResult<ImageGenResponse> {
        request.validate()?;
        self.poll.validate()?;
        let model = request.model.as_deref().unwrap_or(FAL_DEFAULT_IMAGE_MODEL);
        validate_model_path(model)?;
        let job = self.submit(request, model).await?;
        for attempt in 0..self.poll.max_attempts {
            let polled = self.poll_once(&job).await?;
            if polled.state == VideoJobStatus::Completed {
                return Ok(ImageGenResponse {
                    images: polled.images,
                    provider: self.name().to_owned(),
                    model: job.model.clone(),
                });
            }
            if polled.state == VideoJobStatus::Failed {
                return Err(HermesError::Provider(format!(
                    "FAL image job {} failed: {}",
                    job.request_id,
                    polled
                        .error
                        .unwrap_or_else(|| "no failure detail".to_owned())
                )));
            }
            if attempt + 1 < self.poll.max_attempts {
                tokio::time::sleep(self.poll.interval).await;
            }
        }
        Err(HermesError::Timeout(format!(
            "FAL image job {} did not complete within {} polls",
            job.request_id, self.poll.max_attempts
        )))
    }
}

/// Minimal state returned by one FAL image poll.
struct FalImagePoll {
    /// Normalized job state.
    state: VideoJobStatus,
    /// Downloaded images when complete.
    images: Vec<GeneratedImage>,
    /// Sanitized error text when failed.
    error: Option<String>,
}

/// Video generation request.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoGenRequest {
    /// Natural-language video prompt.
    pub prompt: String,
    /// Optional provider-specific model identifier.
    pub model: Option<String>,
    /// Optional public reference-image URL.
    pub image_url: Option<String>,
    /// Optional requested duration in seconds (`1..=60`).
    pub duration_seconds: Option<u32>,
    /// Optional aspect ratio such as `16:9`.
    pub aspect_ratio: Option<String>,
}

impl VideoGenRequest {
    /// Build a request with provider defaults.
    #[must_use]
    pub fn new(prompt: impl Into<String>) -> Self {
        Self {
            prompt: prompt.into(),
            model: None,
            image_url: None,
            duration_seconds: None,
            aspect_ratio: None,
        }
    }

    /// Validate prompt, duration, and optional labels.
    pub fn validate(&self) -> HermesResult<()> {
        validate_prompt("video", &self.prompt)?;
        if let Some(duration) = self.duration_seconds
            && !(1..=60).contains(&duration)
        {
            return Err(HermesError::Validation(
                "video duration must be between 1 and 60 seconds".to_owned(),
            ));
        }
        validate_optional_label("video model", self.model.as_deref())?;
        if let Some(aspect_ratio) = self.aspect_ratio.as_deref()
            && (aspect_ratio.len() > 16
                || !aspect_ratio
                    .chars()
                    .all(|character| character.is_ascii_digit() || matches!(character, ':' | 'x')))
        {
            return Err(HermesError::Validation(
                "video aspect ratio must look like 16:9".to_owned(),
            ));
        }
        Ok(())
    }
}

impl Default for VideoGenRequest {
    fn default() -> Self {
        Self::new(String::new())
    }
}

/// Lifecycle state of an asynchronous generation job.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VideoJobStatus {
    /// Job accepted but not yet started.
    Queued,
    /// Job is executing.
    Running,
    /// Job finished successfully.
    Completed,
    /// Job failed or was cancelled.
    Failed,
}

/// Queue submission response for an asynchronous video job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoGenResponse {
    /// Provider job identifier.
    pub request_id: String,
    /// Validated status polling URL.
    pub status_url: String,
    /// Validated result URL.
    pub response_url: String,
    /// Model submitted or reported by the provider.
    pub model: Option<String>,
    /// Stable provider identifier.
    pub provider: String,
}

/// One normalized poll of a video generation job.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VideoGenPoll {
    /// Provider job identifier.
    pub request_id: String,
    /// Current lifecycle state.
    pub status: VideoJobStatus,
    /// Final video URL when completed.
    pub video_url: Option<String>,
    /// Sanitized failure detail when failed.
    pub error: Option<String>,
}

/// Asynchronous video generation provider contract.
#[async_trait]
pub trait VideoGenProvider: Send + Sync {
    /// Stable provider identifier used in responses and diagnostics.
    fn name(&self) -> &str;

    /// Submit a generation job and return its queue handles.
    async fn submit(&self, request: &VideoGenRequest) -> HermesResult<VideoGenResponse>;

    /// Perform one status poll.
    async fn poll(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll>;

    /// Poll until completion, failure, or the provider's attempt budget is exhausted.
    async fn wait(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll>;
}

/// FAL-compatible queue video provider.
pub struct FalVideoProvider {
    api_key: Zeroizing<String>,
    base: Url,
    allow_loopback: bool,
    poll: PollConfig,
}

impl std::fmt::Debug for FalVideoProvider {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("FalVideoProvider")
            .field("base", &self.base.as_str())
            .field("allow_loopback", &self.allow_loopback)
            .field("poll", &self.poll)
            .field("api_key", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

impl FalVideoProvider {
    /// Construct a provider, requiring a public destination.
    pub fn new(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, false)
    }

    /// Construct a provider that additionally permits loopback destinations.
    pub fn new_with_loopback(api_key: impl Into<String>, base_url: &str) -> HermesResult<Self> {
        Self::build(api_key.into(), base_url, true)
    }

    /// Shared constructor with an explicit loopback decision.
    fn build(api_key: String, base_url: &str, allow_loopback: bool) -> HermesResult<Self> {
        if api_key.trim().is_empty() {
            return Err(HermesError::Config(
                "FAL API key is not configured".to_owned(),
            ));
        }
        Ok(Self {
            api_key: Zeroizing::new(api_key),
            base: validate_media_endpoint(base_url, allow_loopback)?,
            allow_loopback,
            poll: PollConfig::default(),
        })
    }

    /// Override the polling policy.
    #[must_use]
    pub fn with_poll_config(mut self, poll: PollConfig) -> Self {
        self.poll = poll;
        self
    }

    /// Fetch a JSON job endpoint with bounded reads and sanitized errors.
    ///
    /// The FAL key is only ever attached to requests whose URL is on the configured
    /// provider origin. Any server-returned URL that points elsewhere is refused
    /// before a client or request is created.
    async fn fetch_job_json(&self, url: &Url, label: &str) -> HermesResult<Value> {
        ensure_same_origin(&self.base, url, label)?;
        let (url, client) =
            build_pinned_client(url.as_str(), self.allow_loopback, VIDEO_TIMEOUT).await?;
        let response = client
            .get(url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret(label, error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let body = read_error_body(response).await;
            return Err(status_error(
                label,
                status,
                &body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            label,
            Some(self.api_key.as_str()),
        )
        .await?;
        parse_json_response(&payload, label)
    }
}

#[async_trait]
impl VideoGenProvider for FalVideoProvider {
    fn name(&self) -> &str {
        "fal-video"
    }

    async fn submit(&self, request: &VideoGenRequest) -> HermesResult<VideoGenResponse> {
        request.validate()?;
        let model = request.model.as_deref().unwrap_or(FAL_DEFAULT_VIDEO_MODEL);
        validate_model_path(model)?;
        let submit_url = join_endpoint(&self.base, model)?;
        let mut body = Map::new();
        body.insert("prompt".to_owned(), json!(request.prompt));
        if let Some(image_url) = request.image_url.as_deref() {
            validate_media_endpoint(image_url, self.allow_loopback)?;
            body.insert("image_url".to_owned(), json!(image_url));
        }
        if let Some(duration) = request.duration_seconds {
            body.insert("duration".to_owned(), json!(duration));
        }
        if let Some(aspect_ratio) = request.aspect_ratio.as_deref() {
            body.insert("aspect_ratio".to_owned(), json!(aspect_ratio));
        }
        let (submit_url, client) =
            build_pinned_client(submit_url.as_str(), self.allow_loopback, VIDEO_TIMEOUT).await?;
        let response = client
            .post(submit_url)
            .header("authorization", format!("Key {}", self.api_key.as_str()))
            .json(&Value::Object(body))
            .send()
            .await
            .map_err(|error| {
                transport_error_with_secret("FAL video submit", error, Some(self.api_key.as_str()))
            })?;
        let status = response.status();
        if !status.is_success() {
            let error_body = read_error_body(response).await;
            return Err(status_error(
                "FAL video submit",
                status,
                &error_body,
                Some(self.api_key.as_str()),
            ));
        }
        let payload = read_bounded_response_with_secret(
            response,
            MAX_JOB_METADATA_BYTES,
            "FAL video submit",
            Some(self.api_key.as_str()),
        )
        .await?;
        let value = parse_json_response(&payload, "FAL video submit")?;
        let request_id = sanitize_secret_text(
            &required_string(&value, "request_id")?,
            Some(self.api_key.as_str()),
        );
        let status_url = resolve_server_url(
            &self.base,
            &required_string(&value, "status_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &status_url, "FAL video status URL")?;
        let response_url = resolve_server_url(
            &self.base,
            &required_string(&value, "response_url")?,
            self.allow_loopback,
        )?;
        ensure_same_origin(&self.base, &response_url, "FAL video response URL")?;
        Ok(VideoGenResponse {
            request_id,
            status_url: status_url.to_string(),
            response_url: response_url.to_string(),
            model: Some(model.to_owned()),
            provider: self.name().to_owned(),
        })
    }

    async fn poll(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll> {
        let status_url = validate_media_endpoint(&job.status_url, self.allow_loopback)?;
        let value = self.fetch_job_json(&status_url, "FAL video status").await?;
        let state = job_state(&value, self.api_key.as_str())?;
        let mut video_url = extract_video_url(&value);
        let mut error = video_error_text(&value, self.api_key.as_str());
        if state == VideoJobStatus::Completed && video_url.is_none() {
            let response_url = validate_media_endpoint(&job.response_url, self.allow_loopback)?;
            let result = self
                .fetch_job_json(&response_url, "FAL video result")
                .await?;
            video_url = extract_video_url(&result);
            if error.is_none() {
                error = video_error_text(&result, self.api_key.as_str());
            }
        }
        if let Some(url) = video_url.as_deref() {
            // The final media URL may legitimately live on a CDN, so it is not
            // constrained to the provider origin, but it still gets full DNS-pinned
            // SSRF validation. No provider credential is attached to it.
            resolve_media_endpoint(url, self.allow_loopback).await?;
        }
        if state == VideoJobStatus::Completed && video_url.is_none() {
            return Err(HermesError::Provider(format!(
                "FAL video job {} completed without a video URL",
                job.request_id
            )));
        }
        Ok(VideoGenPoll {
            request_id: job.request_id.clone(),
            status: state,
            video_url,
            error,
        })
    }

    async fn wait(&self, job: &VideoGenResponse) -> HermesResult<VideoGenPoll> {
        self.poll.validate()?;
        for attempt in 0..self.poll.max_attempts {
            let poll = self.poll(job).await?;
            if matches!(
                poll.status,
                VideoJobStatus::Completed | VideoJobStatus::Failed
            ) {
                return Ok(poll);
            }
            if attempt + 1 < self.poll.max_attempts {
                tokio::time::sleep(self.poll.interval).await;
            }
        }
        Err(HermesError::Timeout(format!(
            "FAL video job {} did not complete within {} polls",
            job.request_id, self.poll.max_attempts
        )))
    }
}

/// Read a required non-empty string field from a JSON object.
fn required_string(value: &Value, field: &str) -> HermesResult<String> {
    value
        .get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Provider(format!("provider response is missing '{field}'")))
}

/// Normalize a redacted provider status string into [`VideoJobStatus`].
fn job_state(value: &Value, api_key: &str) -> HermesResult<VideoJobStatus> {
    let raw = value
        .get("status")
        .and_then(Value::as_str)
        .or_else(|| value.get("request_status").and_then(Value::as_str))
        .ok_or_else(|| {
            HermesError::Provider("provider response is missing a job status".to_owned())
        })?;
    // Sanitize before uppercasing so an exact-case API key or bearer token cannot
    // survive normalization and reappear in the unknown-status diagnostic.
    let sanitized = sanitize_secret_text(raw, Some(api_key));
    let status = match sanitized.trim().to_ascii_uppercase().as_str() {
        "COMPLETED" | "SUCCESS" | "SUCCEEDED" | "OK" => VideoJobStatus::Completed,
        "FAILED" | "ERROR" | "CANCELLED" | "CANCELED" => VideoJobStatus::Failed,
        "IN_QUEUE" | "QUEUED" | "PENDING" | "WAITING" => VideoJobStatus::Queued,
        "IN_PROGRESS" | "RUNNING" | "PROCESSING" | "STARTED" => VideoJobStatus::Running,
        other => {
            return Err(HermesError::Provider(format!(
                "provider returned unknown job status '{other}'"
            )));
        }
    };
    Ok(status)
}

/// Extract a safe, redacted failure message from a status payload.
fn video_error_text(value: &Value, api_key: &str) -> Option<String> {
    let raw = value
        .get("error")
        .and_then(Value::as_str)
        .or_else(|| value.get("detail").and_then(Value::as_str))
        .or_else(|| value.get("message").and_then(Value::as_str))?;
    let sanitized = sanitize_secret_text(raw.trim(), Some(api_key));
    (!sanitized.is_empty()).then_some(sanitized)
}

/// Extract the first video URL exposed by known FAL result shapes.
fn extract_video_url(value: &Value) -> Option<String> {
    const POINTERS: &[&str] = &[
        "/video/url",
        "/video_url",
        "/output/video/url",
        "/output/video_url",
        "/output/url",
        "/result/video/url",
        "/result/video_url",
    ];
    POINTERS
        .iter()
        .find_map(|pointer| value.pointer(pointer).and_then(Value::as_str))
        .map(str::to_owned)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn generated_image() -> GeneratedImage {
        GeneratedImage {
            bytes: b"generated image".to_vec(),
            mime_type: "image/png".to_owned(),
            revised_prompt: None,
        }
    }

    #[test]
    fn unknown_job_status_is_sanitized_and_known_statuses_pass() {
        let key = "fal-low-entropy-status";
        let dirty = json!({"status": format!("MYSTERY-{key}")});
        let error = job_state(&dirty, key).unwrap_err();
        let message = error.to_string();
        assert!(!message.contains(key), "{message}");
        assert!(message.contains("[REDACTED]"), "{message}");

        let bearer = "MYSTERY Bearer abcdefghijklmnopqrstuvwxyz";
        let error = job_state(&json!({"status": bearer}), key).unwrap_err();
        let message = error.to_string();
        assert!(!message.contains("abcdefghijklmnopqrstuvwxyz"), "{message}");
        assert!(message.contains("[REDACTED]"), "{message}");

        assert_eq!(
            job_state(&json!({"status": "IN_QUEUE"}), key).unwrap(),
            VideoJobStatus::Queued
        );
    }

    #[test]
    fn generated_image_write_creates_nested_parents() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let target = write_generated_image(
            &policy,
            Path::new("nested/images/output.png"),
            &generated_image(),
        )
        .unwrap();
        assert_eq!(target, policy.root().join("nested/images/output.png"));
        assert_eq!(std::fs::read(target).unwrap(), b"generated image");
    }

    #[test]
    fn generated_image_write_rejects_sensitive_and_verbatim_paths() {
        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        let image = generated_image();
        let blocked = [
            ".env",
            ".bashrc",
            ".ssh/id_rsa",
            ".hermes/auth.json",
            "secret.pem",
            r"\\?\C:\tmp\out.png",
            r"\\.\pipe\image",
        ];

        for path in blocked {
            let error = write_generated_image(&policy, Path::new(path), &image).unwrap_err();
            assert!(
                matches!(&error, HermesError::Security(_)),
                "{path}: {error:?}"
            );
        }
        for relative in [
            ".env",
            ".bashrc",
            ".ssh/id_rsa",
            ".hermes/auth.json",
            "secret.pem",
        ] {
            assert!(!directory.path().join(relative).exists(), "{relative}");
        }
    }

    #[cfg(unix)]
    #[test]
    fn generated_image_write_rejects_symlink_targets() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let policy = PathPolicy::new(directory.path()).unwrap();
        std::fs::write(directory.path().join("original.png"), b"original").unwrap();
        symlink("original.png", directory.path().join("linked.png")).unwrap();
        symlink("missing.png", directory.path().join("dangling.png")).unwrap();

        for path in ["linked.png", "dangling.png"] {
            let error =
                write_generated_image(&policy, Path::new(path), &generated_image()).unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error:?}");
        }
        assert_eq!(
            std::fs::read(directory.path().join("original.png")).unwrap(),
            b"original"
        );
        assert!(!directory.path().join("missing.png").exists());
    }

    /// Build a minimal PNG header with the given dimensions and no pixel data.
    fn png_header(width: u32, height: u32) -> Vec<u8> {
        let mut bytes = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        bytes.extend_from_slice(&13_u32.to_be_bytes());
        bytes.extend_from_slice(b"IHDR");
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes
    }

    /// Wrap `payload` in one ISO base media box of the given type.
    fn bmff_box(kind: [u8; 4], payload: &[u8]) -> Vec<u8> {
        let size = u32::try_from(8 + payload.len()).unwrap();
        let mut bytes = Vec::with_capacity(8 + payload.len());
        bytes.extend_from_slice(&size.to_be_bytes());
        bytes.extend_from_slice(&kind);
        bytes.extend_from_slice(payload);
        bytes
    }

    /// Build an AVIF file around one `ispe` property.
    ///
    /// `padding` bytes of free space precede the metadata, so the property can
    /// sit arbitrarily deep in the payload. `media` is the pixel data the file
    /// carries.
    fn avif_file(extents: Option<(u32, u32)>, padding: usize, media: &[u8]) -> Vec<u8> {
        let mut properties = Vec::new();
        if let Some((width, height)) = extents {
            let mut ispe = vec![0; 4];
            ispe.extend_from_slice(&width.to_be_bytes());
            ispe.extend_from_slice(&height.to_be_bytes());
            properties.extend_from_slice(&bmff_box(*b"ispe", &ispe));
        }
        let ipco = bmff_box(*b"ipco", &properties);
        let iprp = bmff_box(*b"iprp", &ipco);
        // `meta` is a FullBox: its payload starts with version and flags.
        let meta = bmff_box(*b"meta", &[&[0; 4][..], &iprp[..]].concat());
        let mut bytes = bmff_box(*b"ftyp", b"avif\x00\x00\x00\x00avif");
        bytes.extend_from_slice(&bmff_box(*b"free", &vec![0; padding]));
        bytes.extend_from_slice(&meta);
        bytes.extend_from_slice(&bmff_box(*b"mdat", media));
        bytes
    }

    /// Build a JPEG whose frame header declares `width` x `height` after
    /// `segments` empty application segments.
    fn jpeg_with_segments(segments: usize, width: u32, height: u32) -> Vec<u8> {
        let mut jpeg = vec![0xFF, 0xD8];
        for _ in 0..segments {
            // An APP1 segment whose length covers only its own two bytes.
            jpeg.extend_from_slice(&[0xFF, 0xE1, 0x00, 0x02]);
        }
        jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
        jpeg.extend_from_slice(&u16::try_from(height).unwrap().to_be_bytes());
        jpeg.extend_from_slice(&u16::try_from(width).unwrap().to_be_bytes());
        jpeg
    }

    #[test]
    fn image_content_must_match_its_declared_type_and_bounds() {
        let png = png_header(64, 32);
        assert_eq!(
            validate_image_content(Some("image/png"), &png, "image").unwrap(),
            "image/png"
        );
        assert_eq!(
            validate_image_content(Some("IMAGE/PNG; charset=binary"), &png, "image").unwrap(),
            "image/png"
        );
        // A non-image declaration is replaced by the detected signature, never
        // trusted as-is.
        assert_eq!(
            validate_image_content(Some("image/svg+xml"), &png, "image").unwrap(),
            "image/png"
        );
        assert_eq!(
            validate_image_content(None, &png, "image").unwrap(),
            "image/png"
        );

        // A declared raster type that disagrees with the bytes is spoofing.
        let error = validate_image_content(Some("image/jpeg"), &png, "image").unwrap_err();
        assert!(error.to_string().contains("declares image/jpeg"), "{error}");
        // Bytes with no raster signature are refused outright.
        for payload in [b"<svg/>".as_slice(), b"unknown", b"GIF89a"] {
            let error = validate_image_content(Some("image/png"), payload, "image").unwrap_err();
            assert!(
                matches!(&error, HermesError::Provider(_)),
                "{payload:?}: {error:?}"
            );
        }
    }

    #[test]
    fn declared_dimensions_are_bounded_before_any_decoder_runs() {
        assert!(
            validate_image_content(None, &png_header(7_680, 2_000), "image").is_ok(),
            "wide-but-bounded dimensions must be accepted"
        );
        assert!(
            validate_image_content(None, &png_header(4_096, 4_096), "image").is_ok(),
            "the exact decoded-byte ceiling must still be accepted"
        );

        for (width, height) in [
            (0, 16),
            (16, 0),
            (MAX_IMAGE_DIMENSION + 1, 8),
            (4_097, 4_096),
            (u32::MAX, u32::MAX),
        ] {
            let error =
                validate_image_content(None, &png_header(width, height), "image").unwrap_err();
            assert!(
                matches!(&error, HermesError::Provider(_)),
                "{width}x{height}: {error:?}"
            );
        }
        // 4096 x 4096 is 64 MiB of RGBA at the exact ceiling.
        assert_eq!(u64::from(4_096_u32) * 4_096 * 4, MAX_DECODED_IMAGE_BYTES);
        assert_eq!(MAX_IMAGE_PIXELS * 4, MAX_DECODED_IMAGE_BYTES);
    }

    #[test]
    fn jpeg_dimensions_are_read_from_the_first_start_of_frame() {
        let mut jpeg = vec![0xFF, 0xD8];
        // APP0 segment with an empty payload (length includes its own two bytes).
        jpeg.extend_from_slice(&[0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00]);
        jpeg.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x11, 0x08]);
        jpeg.extend_from_slice(&480_u16.to_be_bytes());
        jpeg.extend_from_slice(&640_u16.to_be_bytes());
        assert_eq!(detect_image_mime(&jpeg), Some("image/jpeg"));
        assert_eq!(image_dimensions("image/jpeg", &jpeg), Some((640, 480)));
    }

    #[test]
    fn gif_and_bmp_dimensions_are_parsed_from_their_headers() {
        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&320_u16.to_le_bytes());
        gif.extend_from_slice(&200_u16.to_le_bytes());
        assert_eq!(image_dimensions("image/gif", &gif), Some((320, 200)));

        let mut bmp = b"BM".to_vec();
        bmp.extend_from_slice(&[0; 12]);
        bmp.extend_from_slice(&40_u32.to_le_bytes());
        bmp.extend_from_slice(&640_i32.to_le_bytes());
        // A bottom-up bitmap stores a negative height.
        bmp.extend_from_slice(&(-480_i32).to_le_bytes());
        assert_eq!(image_dimensions("image/bmp", &bmp), Some((640, 480)));
    }

    #[test]
    fn image_signature_detection_covers_every_allowed_raster_type() {
        assert_eq!(detect_image_mime(b"BM\0\0\0\0"), Some("image/bmp"));
        let mut avif = vec![0, 0, 0, 24];
        avif.extend_from_slice(b"ftypavif");
        assert_eq!(detect_image_mime(&avif), Some("image/avif"));
        let avif = avif_file(Some((1_024, 768)), 0, &[]);
        assert_eq!(detect_image_mime(&avif), Some("image/avif"));
        assert_eq!(image_dimensions("image/avif", &avif), Some((1_024, 768)));
        assert_eq!(detect_image_mime(b"\x00\x01not-an-image"), None);
        assert_eq!(
            data_uri_media_type("data:image/png;base64,AAAA").as_deref(),
            Some("image/png")
        );
        assert_eq!(data_uri_media_type("data:text/plain,AAAA"), None);
    }

    #[test]
    fn unreadable_dimensions_fail_closed() {
        let refused = |bytes: &[u8], label: &str| {
            let error = validate_image_content(None, bytes, label).unwrap_err();
            assert!(
                error.to_string().contains("dimensions cannot be read"),
                "{label}: {error}"
            );
        };

        // A signature on its own, or with a header too short to hold a size,
        // is refused for every raster type.
        refused(&png_header(64, 32)[..8], "signature-only PNG");
        let mut no_ihdr = png_header(64, 32);
        no_ihdr[12..16].copy_from_slice(b"IDAT");
        refused(&no_ihdr, "PNG without an IHDR chunk");
        refused(b"GIF89a", "truncated GIF");
        refused(b"RIFF\0\0\0\0WEBP", "WebP without a chunk");
        let mut bmp = b"BM".to_vec();
        bmp.extend_from_slice(&[0; 10]);
        refused(&bmp, "truncated BMP");

        // A frame header past the segment budget cannot be read, so the payload
        // is refused although its signature is valid and a decoder would still
        // find the size.
        refused(
            &jpeg_with_segments(65, 65_535, 65_535),
            "JPEG with too many segments",
        );
        // The same oversized frame inside the budget is read and then refused.
        let oversized = jpeg_with_segments(10, 65_535, 65_535);
        let error = validate_image_content(None, &oversized, "image").unwrap_err();
        assert!(error.to_string().contains("exceed"), "{error}");
        let bounded = jpeg_with_segments(10, 640, 480);
        assert_eq!(
            validate_image_content(None, &bounded, "image").unwrap(),
            "image/jpeg"
        );

        // Extents are read from the box tree at any depth: a property past
        // 64 KiB is still found, and still held to the limits.
        let deep_small = avif_file(Some((64, 48)), 70 * 1024, &[]);
        assert_eq!(
            validate_image_content(None, &deep_small, "image").unwrap(),
            "image/avif"
        );
        let deep_huge = avif_file(Some((9_000, 8)), 70 * 1024, &[]);
        let error = validate_image_content(None, &deep_huge, "image").unwrap_err();
        assert!(error.to_string().contains("exceed"), "{error}");

        // An `ispe` signature inside pixel data is not a property: it never
        // stands in for a missing one and never hides a larger one.
        let forged = b"\x00\x00\x00\x14ispe\x00\x00\x00\x00\x00\x00\x00\x40\x00\x00\x00\x30";
        refused(&avif_file(None, 0, forged), "AVIF without an ispe property");
        let hidden = avif_file(Some((9_000, 8)), 0, forged);
        let error = validate_image_content(None, &hidden, "image").unwrap_err();
        assert!(error.to_string().contains("exceed"), "{error}");
        refused(&avif_file(Some((0, 16)), 0, &[]), "AVIF with a zero extent");

        // A truncated or malformed box tree never yields a size.
        let whole = avif_file(Some((64, 48)), 0, &[]);
        refused(&whole[..whole.len() - 1], "truncated AVIF");
        let mut malformed = whole;
        // The `ftyp` box claims to run far past the payload.
        malformed[0..4].copy_from_slice(&u32::MAX.to_be_bytes());
        refused(&malformed, "AVIF with an oversized box");
    }

    #[tokio::test]
    async fn fal_request_id_is_sanitized_and_clean_uuid_passes() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::post;

        let key = "fal-low-entropy-request";
        let dirty_request_id = format!("job-{key}-Bearer abcdefghijklmnopqrstuvwxyz");
        let clean_request_id = "123e4567-e89b-12d3-a456-426614174000";
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let base = format!("http://{address}");
        let route_base = base.clone();
        let calls = Arc::new(AtomicUsize::new(0));
        let handler_calls = Arc::clone(&calls);
        let app = Router::new().route(
            "/fal-ai/veo3",
            post(move || {
                let route_base = route_base.clone();
                let dirty_request_id = dirty_request_id.clone();
                let calls = Arc::clone(&handler_calls);
                async move {
                    let request_id = if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                        dirty_request_id
                    } else {
                        clean_request_id.to_owned()
                    };
                    axum::Json(json!({
                        "request_id": request_id,
                        "status_url": format!("{route_base}/status"),
                        "response_url": format!("{route_base}/result")
                    }))
                }
            }),
        );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider = FalVideoProvider::new_with_loopback(key, &base).unwrap();

        let dirty = provider
            .submit(&VideoGenRequest::new("a paper boat"))
            .await
            .unwrap();
        assert!(!dirty.request_id.contains(key), "{}", dirty.request_id);
        assert!(
            !dirty.request_id.contains("abcdefghijklmnopqrstuvwxyz"),
            "{}",
            dirty.request_id
        );
        assert!(
            dirty.request_id.contains("[REDACTED]"),
            "{}",
            dirty.request_id
        );

        let clean = provider
            .submit(&VideoGenRequest::new("a paper boat"))
            .await
            .unwrap();
        handle.abort();
        assert_eq!(clean.request_id, clean_request_id);
    }

    #[test]
    fn image_byte_budget_enforces_cumulative_cap() {
        let mut total = 0;
        assert_eq!(
            remaining_image_budget(total, "test").unwrap(),
            MAX_IMAGE_BYTES
        );
        record_image_bytes(&mut total, MAX_IMAGE_BYTES, "test").unwrap();
        assert_eq!(
            remaining_image_budget(total, "test").unwrap(),
            MAX_TOTAL_IMAGE_BYTES - MAX_IMAGE_BYTES
        );
        record_image_bytes(&mut total, MAX_TOTAL_IMAGE_BYTES - MAX_IMAGE_BYTES, "test").unwrap();
        assert!(remaining_image_budget(total, "test").is_err());
        assert!(record_image_bytes(&mut total, 1, "test").is_err());
    }

    #[tokio::test]
    async fn every_returned_image_is_downloaded_and_an_oversized_batch_is_refused() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use axum::Router;
        use axum::routing::{get, post};

        let downloads = Arc::new(AtomicUsize::new(0));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let img_url = format!("http://{addr}/img.png");
        let img_url_for_post = img_url.clone();
        let downloads_for_get = Arc::clone(&downloads);
        let app = Router::new()
            .route(
                "/v1/images/generations",
                post(move || {
                    let u = img_url_for_post.clone();
                    async move {
                        axum::Json(json!({
                            "data": [{"url": u}, {"url": u}, {"url": u}, {"url": u}, {"url": u}]
                        }))
                    }
                }),
            )
            .route(
                "/img.png",
                get(move || {
                    let counter = Arc::clone(&downloads_for_get);
                    async move {
                        counter.fetch_add(1, Ordering::SeqCst);
                        ([("content-type", "image/png")], png_header(64, 32))
                    }
                }),
            );
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let openai =
            OpenAiImageProvider::new_with_loopback("sk-test-key", &format!("http://{addr}"))
                .unwrap();
        let mut req = ImageGenRequest::new("sunset");
        req.count = 1;
        let resp = openai.generate(&req).await.unwrap();
        // The provider answered with five images although one was requested;
        // none of them is silently dropped.
        assert_eq!(resp.images.len(), 5);
        assert_eq!(downloads.load(Ordering::SeqCst), 5);

        let fal =
            FalImageProvider::new_with_loopback("fal-test-key", &format!("http://{addr}")).unwrap();
        let fal_payload = json!({
            "images": [{"url": img_url}, {"url": img_url}, {"url": img_url}, {"url": img_url}]
        });
        let fal_images = fal.collect_images(&fal_payload).await.unwrap();
        handle.abort();
        assert_eq!(fal_images.len(), 4);
        assert_eq!(downloads.load(Ordering::SeqCst), 9);
    }

    #[tokio::test]
    async fn an_image_batch_over_the_response_cap_is_refused_not_truncated() {
        let base = "http://127.0.0.1:1";
        let images = (0..=MAX_IMAGES_PER_RESPONSE)
            .map(|index| serde_json::json!({"url": format!("{base}/{index}.png")}))
            .collect::<Vec<_>>();
        let declared = serde_json::json!({ "images": images });
        let provider = FalImageProvider::new_with_loopback("fal-test-key", base).unwrap();
        let error = provider.collect_images(&declared).await.unwrap_err();
        assert!(matches!(&error, HermesError::Provider(_)), "{error:?}");
        assert!(
            error.to_string().contains("exceeding the 8-image limit"),
            "{error}"
        );
    }

    #[test]
    fn openai_image_tiers_map_to_api_models_and_model_refusal_is_specific() {
        for version in ["2.5", "2.6"] {
            for flavor in ["flare", "sunburst"] {
                for quality in ["auto", "low", "medium", "high", "xhigh", "max"] {
                    let requested = format!("gpt-image-{version}-{flavor}-{quality}");
                    let selected = openai_image_model_selection(&requested);
                    assert_eq!(selected.api_model, format!("gpt-image-{version}-{flavor}"));
                    assert_eq!(selected.quality.as_deref(), Some(quality));
                }
            }
        }
        let plain = openai_image_model_selection("gpt-image-2");
        assert_eq!(plain.api_model, "gpt-image-2");
        assert_eq!(plain.quality, None);
        assert_eq!(
            openai_image_replacement_tier(plain.quality.as_deref()),
            "gpt-image-2.6-flare"
        );
        assert_eq!(
            openai_image_replacement_tier(Some("medium")),
            "gpt-image-2.6-flare-medium"
        );

        assert!(openai_image_model_was_refused(
            reqwest::StatusCode::BAD_REQUEST,
            r#"{"error":{"param":"model","code":"model_not_found"}}"#
        ));
        assert!(openai_image_model_was_refused(
            reqwest::StatusCode::NOT_FOUND,
            r#"{"param":"model"}"#
        ));
        for (status, body) in [
            (
                reqwest::StatusCode::NOT_FOUND,
                r#"{"error":{"code":"model_not_found"}}"#,
            ),
            (
                reqwest::StatusCode::BAD_REQUEST,
                r#"{"error":{"param":"prompt"}}"#,
            ),
            (
                reqwest::StatusCode::INTERNAL_SERVER_ERROR,
                r#"{"param":"model"}"#,
            ),
            (reqwest::StatusCode::BAD_REQUEST, "not json"),
        ] {
            assert!(!openai_image_model_was_refused(status, body));
        }
    }

    #[tokio::test]
    async fn openai_image_retries_only_the_refused_retired_model_at_the_same_quality() {
        use std::sync::{Arc, Mutex};

        use axum::Router;
        use axum::http::StatusCode;
        use axum::response::IntoResponse;
        use axum::routing::post;

        let calls = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&calls);
        let app = Router::new().route(
            "/v1/images/generations",
            post(move |axum::Json(body): axum::Json<Value>| {
                let captured = Arc::clone(&captured);
                let png = BASE64.encode(png_header(1, 1));
                async move {
                    let model = body["model"].as_str().unwrap_or_default().to_owned();
                    let quality = body["quality"].as_str().unwrap_or_default().to_owned();
                    captured.lock().unwrap().push((model.clone(), quality));
                    if model == "gpt-image-2" {
                        (
                            StatusCode::BAD_REQUEST,
                            axum::Json(
                                json!({"error": {"param": "model", "code": "model_not_found"}}),
                            ),
                        )
                            .into_response()
                    } else {
                        axum::Json(json!({"data": [{"b64_json": png}]})).into_response()
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let provider = OpenAiImageProvider::new_with_loopback("key", &format!("http://{address}"))
            .unwrap()
            .with_official_api_for_test();
        let mut request = ImageGenRequest::new("a cat");
        request.model = Some("gpt-image-2-medium".to_owned());

        let response = provider.generate(&request).await.unwrap();
        assert_eq!(
            response.model.as_deref(),
            Some("gpt-image-2.6-flare-medium")
        );
        assert_eq!(
            *calls.lock().unwrap(),
            [
                ("gpt-image-2".to_owned(), "medium".to_owned()),
                ("gpt-image-2.6-flare".to_owned(), "medium".to_owned()),
            ]
        );

        let custom =
            OpenAiImageProvider::new_with_loopback("key", &format!("http://{address}")).unwrap();
        let error = custom.generate(&request).await.unwrap_err();
        assert!(matches!(error, HermesError::Provider(_)));
        assert_eq!(calls.lock().unwrap().len(), 3);
        handle.abort();
    }
}
