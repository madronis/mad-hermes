//! Keeps usable images when one damaged attachment breaks a turn.
//!
//! After a provider rejects a request because one embedded image cannot be
//! decoded, the turn is retried without the images that cannot be decoded,
//! then without images in formats many providers refuse, and only then
//! without any image. Each pass removes at least one image or falls through,
//! so repeated rejections end at text-only while a healthy sibling survives.
//!
//! A local inspection limit is not corruption: a probe that cannot judge
//! bytes reports [`DecodeVerdict::Inconclusive`] and the image is kept.

#![forbid(unsafe_code)]

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use hermes_core::{ImageInput, Message, Role};

/// Media types the inline wire paths of the major vision providers accept.
const SUPPORTED_INLINE_MEDIA_TYPES: [&str; 4] =
    ["image/jpeg", "image/png", "image/gif", "image/webp"];

/// Raster pixels above which a probe stops short: the local guard is not
/// evidence of damaged bytes.
const MAX_PROBE_PIXELS: u64 = 2 * 89_478_485;

/// Animation frames above which a probe stops counting: a long animation is
/// not evidence of damaged bytes either.
const MAX_PROBE_FRAMES: usize = 256;

/// Text left on a tool row that every image left, because the server does not
/// accept images at all.
pub const SERVER_REJECTS_IMAGES_PLACEHOLDER: &str =
    "[image content removed - server does not support images]";

/// Text left on a tool row that only the unreadable images left.
pub const PROVIDER_UNREADABLE_IMAGE_PLACEHOLDER: &str =
    "[image removed - the provider could not read it]";

/// What a container probe could establish about embedded image bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeVerdict {
    /// The container is complete and consistent with its declared type.
    Intact,
    /// The bytes are not a complete container of the declared type.
    Damaged,
    /// The probe cannot judge the bytes; an inspection limit is not damage.
    Inconclusive,
}

/// Which images leave one request, from the narrowest cut to the widest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageCut {
    /// Images whose embedded bytes cannot be decoded.
    Damaged,
    /// Images labelled with a format many providers refuse (HEIC, TIFF, SVG).
    UncommonFormat,
    /// Every image.
    All,
}

impl ImageCut {
    /// Whether `image` leaves the request under this cut.
    #[must_use]
    pub fn selects(self, image: &ImageInput) -> bool {
        match self {
            Self::Damaged => undecodable_image(image),
            Self::UncommonFormat => uncommon_format_image(image),
            Self::All => true,
        }
    }

    /// Text a tool row emptied by this cut keeps in place of its images.
    #[must_use]
    pub const fn placeholder(self) -> &'static str {
        match self {
            Self::All => SERVER_REJECTS_IMAGES_PLACEHOLDER,
            _ => PROVIDER_UNREADABLE_IMAGE_PLACEHOLDER,
        }
    }

    /// Status line that tells the person what the retry leaves out.
    #[must_use]
    pub const fn notice(self) -> &'static str {
        match self {
            Self::Damaged => {
                "Retrying without damaged image data; other attachments are unchanged."
            }
            Self::UncommonFormat => {
                "Retrying without images in a format this provider may not accept; other attachments are unchanged."
            }
            Self::All => {
                "Provider rejected a corrupted image - stripped images from the retry payload and retrying..."
            }
        }
    }
}

/// Outcome of one image strip pass over a request.
///
/// A tool row is rewritten, never deleted, so any row that lost an image is a
/// capture the model never saw; the next identical capture must reach it
/// again, which is why the count is reported separately.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ImageStrip {
    /// Images removed from the request.
    pub removed: usize,
    /// Tool rows that lost at least one image.
    pub tool_rows_rewritten: usize,
}

impl ImageStrip {
    /// Whether the pass left the request untouched.
    #[must_use]
    pub const fn is_empty(self) -> bool {
        self.removed == 0
    }
}

/// Whether `image` is labelled with a format most providers refuse inline.
///
/// The label is compared the way the inline wire paths see it: ASCII case is
/// ignored and `image/jpg` is the accepted `image/jpeg`.
#[must_use]
pub fn uncommon_format_image(image: &ImageInput) -> bool {
    if image.media_type.eq_ignore_ascii_case("image/jpg") {
        return false;
    }
    !SUPPORTED_INLINE_MEDIA_TYPES
        .iter()
        .any(|known| known.eq_ignore_ascii_case(&image.media_type))
}

/// Whether the embedded bytes of `image` cannot be decoded as a raster image.
///
/// Transport wrapping (line breaks) and omitted padding are accepted, stray
/// punctuation is not, and an empty payload is not an image.
#[must_use]
pub fn undecodable_image(image: &ImageInput) -> bool {
    embedded_bytes(image)
        .is_none_or(|bytes| probe_raster(&bytes, &image.media_type) == DecodeVerdict::Damaged)
}

/// Remove from `messages` every image that `cut` selects.
///
/// A row left without any content is dropped, unless it is a tool row or
/// carries tool calls: deleting it would orphan the paired `tool_call_id`.
/// Such a row keeps a placeholder instead.
#[must_use]
pub fn strip_request_images(messages: &mut Vec<Message>, cut: ImageCut) -> ImageStrip {
    let mut strip = ImageStrip::default();
    let mut index = 0;
    while index < messages.len() {
        let message = &mut messages[index];
        let lost_tool_row =
            message.role == Role::Tool && message.images.iter().any(|image| cut.selects(image));
        let before = message.images.len();
        message.images.retain(|image| !cut.selects(image));
        let removed = before.saturating_sub(message.images.len());
        if removed == 0 {
            index += 1;
            continue;
        }
        strip.removed = strip.removed.saturating_add(removed);
        strip.tool_rows_rewritten += usize::from(lost_tool_row);
        let emptied = message.content.trim().is_empty()
            && message.images.is_empty()
            && message.videos.is_empty()
            && message.audio.is_empty();
        if !emptied {
            index += 1;
        } else if message.role == Role::Tool || !message.tool_calls.is_empty() {
            cut.placeholder().clone_into(&mut message.content);
            index += 1;
        } else {
            messages.remove(index);
        }
    }
    strip
}

/// Narrowest cut first after a corrupt-image rejection: damaged bytes, then
/// formats many providers refuse, then every image.
///
/// Returns the cut that removed something, or `None` when the request holds
/// no image left to remove.
#[must_use]
pub fn strip_for_corrupt_image_rejection(messages: &mut Vec<Message>) -> Option<ImageCut> {
    [ImageCut::Damaged, ImageCut::UncommonFormat, ImageCut::All]
        .into_iter()
        .find(|cut| !strip_request_images(messages, *cut).is_empty())
}

/// Provider error bodies meaning "this particular image payload is bad".
///
/// The model can see; it could not decode what it was sent. A turn recovers
/// the same way as for an image-rejecting model, but must not remember the
/// model as image-rejecting, or the next request with a good image would be
/// stripped for the rest of the session.
const IMAGE_CORRUPT_PHRASES: [&str; 4] = [
    "input_image image_url unsupported image format",
    "you uploaded an unsupported image. please make sure",
    "image data you provided does not represent a valid image",
    "failed to decode image",
];

/// Whether a provider error says this one image payload could not be decoded.
///
/// Matching lowercases the body and looks for a phrase anywhere in it; the
/// two newest phrasings (an unsupported inline format, an uploaded image the
/// provider could not read) are the ones a decode rejection answers with.
#[must_use]
pub fn looks_like_corrupt_image_rejection(error_body: &str) -> bool {
    let body = error_body.to_ascii_lowercase();
    IMAGE_CORRUPT_PHRASES
        .iter()
        .any(|phrase| body.contains(phrase))
}

fn embedded_bytes(image: &ImageInput) -> Option<Vec<u8>> {
    let mut compact = String::with_capacity(image.data_base64.len());
    compact.extend(image.data_base64.chars().filter(|ch| !ch.is_whitespace()));
    let remainder = compact.len() % 4;
    if remainder != 0 {
        compact.extend(std::iter::repeat_n('=', 4 - remainder));
    }
    STANDARD.decode(compact).ok()
}

/// Raster containers this module can inspect without a codec.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Raster {
    Png,
    Jpeg,
    Gif,
    WebP,
}

impl Raster {
    fn from_media_type(media_type: &str) -> Option<Self> {
        [
            ("image/png", Self::Png),
            ("image/jpeg", Self::Jpeg),
            ("image/gif", Self::Gif),
            ("image/webp", Self::WebP),
        ]
        .into_iter()
        .find(|(known, _)| known.eq_ignore_ascii_case(media_type))
        .map(|(_, raster)| raster)
    }

    fn sniff(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(&[0x89, b'P', b'N', b'G']) {
            return Some(Self::Png);
        }
        if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return Some(Self::Jpeg);
        }
        if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            return Some(Self::Gif);
        }
        let is_webp = bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP".as_slice());
        is_webp.then_some(Self::WebP)
    }

    fn verdict(self, bytes: &[u8]) -> DecodeVerdict {
        match self {
            Self::Png => png_verdict(bytes),
            Self::Jpeg => jpeg_verdict(bytes),
            Self::Gif => gif_verdict(bytes),
            Self::WebP => webp_verdict(bytes),
        }
    }
}

/// Judge the container of `bytes` against the label `media_type`.
///
/// A label without a known codec is inconclusive. Otherwise the bytes must
/// carry that container and the container must be complete.
#[must_use]
pub fn probe_raster(bytes: &[u8], media_type: &str) -> DecodeVerdict {
    if bytes.is_empty() {
        return DecodeVerdict::Damaged;
    }
    let Some(declared) = Raster::from_media_type(media_type) else {
        return DecodeVerdict::Inconclusive;
    };
    match Raster::sniff(bytes) {
        Some(found) if found == declared => declared.verdict(bytes),
        _ => DecodeVerdict::Damaged,
    }
}

fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = u32::MAX;
    for &byte in bytes {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 == 1 {
                (crc >> 1) ^ 0xEDB8_8320
            } else {
                crc >> 1
            };
        }
    }
    !crc
}

fn png_verdict(bytes: &[u8]) -> DecodeVerdict {
    const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
    let Some(mut rest) = bytes.strip_prefix(&SIGNATURE) else {
        return DecodeVerdict::Damaged;
    };
    let mut header_seen = false;
    while let Some(header) = rest.first_chunk::<8>() {
        let raw_length = u32::from_be_bytes([header[0], header[1], header[2], header[3]]);
        let Ok(length) = usize::try_from(raw_length) else {
            return DecodeVerdict::Damaged;
        };
        let Some(total) = length.checked_add(12) else {
            return DecodeVerdict::Damaged;
        };
        let Some(chunk) = rest.get(..total) else {
            return DecodeVerdict::Damaged;
        };
        let Some(raw_checksum) = chunk.get(length + 8..length + 12) else {
            return DecodeVerdict::Damaged;
        };
        let checksum = u32::from_be_bytes([
            raw_checksum[0],
            raw_checksum[1],
            raw_checksum[2],
            raw_checksum[3],
        ]);
        if crc32(&chunk[4..length + 8]) != checksum {
            return DecodeVerdict::Damaged;
        }
        if !header_seen {
            if header[4..] != *b"IHDR" {
                return DecodeVerdict::Damaged;
            }
            header_seen = true;
            // Only the data bytes: the checksum after them is not a dimension.
            if over_pixel_guard(&chunk[8..length + 8]) {
                return DecodeVerdict::Inconclusive;
            }
        }
        rest = &rest[total..];
        if header[4..] == *b"IEND" {
            return DecodeVerdict::Intact;
        }
    }
    DecodeVerdict::Damaged
}

fn over_pixel_guard(header_data: &[u8]) -> bool {
    let Some(dims) = header_data.first_chunk::<8>() else {
        return true;
    };
    let width = u64::from(u32::from_be_bytes([dims[0], dims[1], dims[2], dims[3]]));
    let height = u64::from(u32::from_be_bytes([dims[4], dims[5], dims[6], dims[7]]));
    width
        .checked_mul(height)
        .is_none_or(|pixels| pixels > MAX_PROBE_PIXELS)
}

fn jpeg_verdict(bytes: &[u8]) -> DecodeVerdict {
    if !bytes.starts_with(&[0xFF, 0xD8]) {
        return DecodeVerdict::Damaged;
    }
    let mut index = 2;
    while let Some(offset) = next_marker(&bytes[index..]) {
        let marker = bytes[index + offset + 1];
        index += offset + 2;
        match marker {
            0xD9 => return DecodeVerdict::Intact,
            0xD0..=0xD7 | 0x01 => {}
            _ => {
                let Some(raw_length) = bytes.get(index..).and_then(|rest| rest.first_chunk::<2>())
                else {
                    return DecodeVerdict::Damaged;
                };
                let length = usize::from(u16::from_be_bytes(*raw_length));
                if length < 2 || index + length - 2 > bytes.len() {
                    return DecodeVerdict::Damaged;
                }
                index += length - 2;
            }
        }
    }
    DecodeVerdict::Damaged
}

/// Offset of the next marker start: `0xFF` followed by a byte that is neither
/// padding (`0xFF`) nor entropy-data escaping (`0x00`).
fn next_marker(bytes: &[u8]) -> Option<usize> {
    let mut index = 0;
    while index + 1 < bytes.len() {
        if bytes[index] != 0xFF || bytes[index + 1] == 0xFF {
            index += 1;
        } else if bytes[index + 1] == 0x00 {
            index += 2;
        } else {
            return Some(index);
        }
    }
    None
}

fn color_table_size(flags: u8) -> usize {
    usize::from(flags & 0x80 != 0) * (3 << (usize::from(flags & 0x07) + 1))
}

fn skip_sub_blocks(mut rest: &[u8]) -> Option<&[u8]> {
    loop {
        let (&size, tail) = rest.split_first()?;
        if size == 0 {
            return Some(tail);
        }
        rest = tail.get(usize::from(size)..)?;
    }
}

fn gif_verdict(bytes: &[u8]) -> DecodeVerdict {
    let Some(rest) = bytes
        .strip_prefix(b"GIF87a")
        .or_else(|| bytes.strip_prefix(b"GIF89a"))
    else {
        return DecodeVerdict::Damaged;
    };
    let Some(screen) = rest.get(..7) else {
        return DecodeVerdict::Damaged;
    };
    let mut offset = 7 + color_table_size(screen[4]);
    let mut frames = 0;
    while let Some(&block) = rest.get(offset) {
        match block {
            0x3B => return DecodeVerdict::Intact,
            0x21 => {
                // The label byte follows the introducer.
                let Some(after) = rest.get(offset + 2..).and_then(skip_sub_blocks) else {
                    return DecodeVerdict::Damaged;
                };
                offset = rest.len() - after.len();
            }
            0x2C => {
                frames += 1;
                if frames > MAX_PROBE_FRAMES {
                    return DecodeVerdict::Inconclusive;
                }
                let Some(descriptor) = rest.get(offset + 1..offset + 10) else {
                    return DecodeVerdict::Damaged;
                };
                let table = color_table_size(descriptor[8]);
                // Nine descriptor bytes, then the LZW minimum code size.
                let Some(after) = rest.get(offset + 11 + table..).and_then(skip_sub_blocks) else {
                    return DecodeVerdict::Damaged;
                };
                offset = rest.len() - after.len();
            }
            _ => return DecodeVerdict::Damaged,
        }
    }
    DecodeVerdict::Damaged
}

fn webp_verdict(bytes: &[u8]) -> DecodeVerdict {
    let Some(rest) = bytes.strip_prefix(b"RIFF") else {
        return DecodeVerdict::Damaged;
    };
    let Some(header) = rest.first_chunk::<8>() else {
        return DecodeVerdict::Damaged;
    };
    if header[4..] != *b"WEBP" {
        return DecodeVerdict::Damaged;
    }
    let raw_size = u32::from_le_bytes([header[0], header[1], header[2], header[3]]);
    let Ok(size) = usize::try_from(raw_size) else {
        return DecodeVerdict::Damaged;
    };
    // The size field counts the `size` bytes that follow it, "WEBP" included.
    let Some(body_end) = size.checked_add(8) else {
        return DecodeVerdict::Damaged;
    };
    let Some(body) = bytes.get(8..body_end) else {
        return DecodeVerdict::Damaged;
    };
    let Some(mut chunks) = body.get(4..) else {
        return DecodeVerdict::Damaged;
    };
    let mut frame_seen = false;
    while !chunks.is_empty() {
        let Some(chunk) = chunks.first_chunk::<8>() else {
            return DecodeVerdict::Damaged;
        };
        if chunk[..4].starts_with(b"VP8") {
            frame_seen = true;
        }
        let raw_size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
        let Ok(size) = usize::try_from(raw_size) else {
            return DecodeVerdict::Damaged;
        };
        let Some(padded) = size
            .checked_add(size & 1)
            .and_then(|even| even.checked_add(8))
        else {
            return DecodeVerdict::Damaged;
        };
        let Some(after) = chunks.get(padded..) else {
            return DecodeVerdict::Damaged;
        };
        chunks = after;
    }
    if frame_seen {
        DecodeVerdict::Intact
    } else {
        DecodeVerdict::Damaged
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;
    use hermes_core::ToolCall;

    fn png_chunk(kind: [u8; 4], data: &[u8]) -> Vec<u8> {
        let mut chunk = Vec::with_capacity(data.len() + 12);
        chunk.extend_from_slice(&u32::try_from(data.len()).unwrap().to_be_bytes());
        chunk.extend_from_slice(&kind);
        chunk.extend_from_slice(data);
        chunk.extend_from_slice(&crc32(&chunk[4..]).to_be_bytes());
        chunk
    }

    /// A 61-byte PNG, so its base64 form needs two padding characters.
    fn png(width: u32, height: u32) -> Vec<u8> {
        let mut data = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        let mut header = Vec::new();
        header.extend_from_slice(&width.to_be_bytes());
        header.extend_from_slice(&height.to_be_bytes());
        header.extend_from_slice(&[8, 2, 0, 0, 0]);
        data.extend_from_slice(&png_chunk(*b"IHDR", &header));
        data.extend_from_slice(&png_chunk(*b"IDAT", &[0x78, 0x9C, 0x01, 0x00]));
        data.extend_from_slice(&png_chunk(*b"IEND", &[]));
        data
    }

    fn animated_gif(frames: usize) -> Vec<u8> {
        let mut data = b"GIF89a".to_vec();
        data.extend_from_slice(&[1, 0, 1, 0, 0, 0, 0]);
        for _ in 0..frames {
            data.push(0x2C);
            data.extend_from_slice(&[0, 0, 0, 0, 1, 0, 1, 0, 0]);
            data.extend_from_slice(&[2, 1, 0, 0]);
        }
        data.push(0x3B);
        data
    }

    fn image(media_type: &str, bytes: &[u8]) -> ImageInput {
        ImageInput {
            media_type: media_type.to_owned(),
            data_base64: STANDARD.encode(bytes),
            detail: None,
        }
    }

    #[test]
    fn corrupt_retry_keeps_decodable_siblings_and_tool_rows_keep_pairing() {
        let good = image("image/png", &png(1, 1));
        let mut wrapped = good.clone();
        wrapped.data_base64 = format!(
            "{}\r\n{}",
            &wrapped.data_base64[..20],
            wrapped.data_base64[20..].trim_end_matches('=')
        );
        let bad = image("image/png", b"bad");
        let empty = image("image/png", b"");
        let mut malformed = image("image/png", &png(1, 1));
        malformed.data_base64.insert(0, '!');
        let text = "What color? See https://example.org/image.png";
        let mut photo = Message::tool_result("photo", "camera", "");
        photo.images = vec![bad.clone()];
        let mut messages = vec![
            Message::with_images(
                text,
                vec![good.clone(), bad, empty, malformed, wrapped.clone()],
            ),
            photo,
        ];
        assert!(looks_like_corrupt_image_rejection(
            "Input_image image_url unsupported image format: unknown"
        ));

        let strip = strip_request_images(&mut messages, ImageCut::Damaged);
        // The user row loses `bad`, `empty`, and `malformed`; the tool row
        // loses its own copy of `bad`.
        assert_eq!((strip.removed, strip.tool_rows_rewritten), (4, 1));
        assert_eq!(messages[0].images, vec![good.clone(), wrapped]);
        assert_eq!(messages[0].content, text);
        assert_eq!(messages[1].tool_call_id.as_deref(), Some("photo"));
        assert_eq!(messages[1].content, PROVIDER_UNREADABLE_IMAGE_PLACEHOLDER);

        assert_eq!(
            strip_for_corrupt_image_rejection(&mut messages),
            Some(ImageCut::All)
        );
        assert!(messages[0].images.is_empty());
        assert_eq!(messages[0].content, text);
        assert_eq!(messages[1].content, PROVIDER_UNREADABLE_IMAGE_PLACEHOLDER);
        assert_eq!(strip_for_corrupt_image_rejection(&mut messages), None);
    }

    #[test]
    fn an_emptied_user_row_is_dropped_and_tool_calls_keep_pairing() {
        let good = image("image/png", &png(1, 1));
        let mut call = Message::assistant(
            "",
            None,
            vec![ToolCall {
                id: "call-1".to_owned(),
                name: "camera".to_owned(),
                arguments: serde_json::Value::Null,
            }],
        );
        call.images = vec![good.clone()];
        let mut messages = vec![Message::with_images("", vec![good]), call];
        assert_eq!(
            strip_request_images(&mut messages, ImageCut::All).removed,
            2
        );
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].role, Role::Assistant);
        assert_eq!(messages[0].content, SERVER_REJECTS_IMAGES_PLACEHOLDER);
        assert_eq!(messages[0].tool_calls.len(), 1);
    }

    #[test]
    fn inspection_limits_are_not_decode_failures() {
        assert_eq!(probe_raster(&png(2, 2), "image/png"), DecodeVerdict::Intact);
        assert_eq!(
            probe_raster(&png(20_000, 20_000), "image/png"),
            DecodeVerdict::Inconclusive
        );
        assert!(!undecodable_image(&image(
            "image/png",
            &png(20_000, 20_000)
        )));
        assert_eq!(
            probe_raster(&animated_gif(MAX_PROBE_FRAMES + 1), "image/gif"),
            DecodeVerdict::Inconclusive
        );
        assert_eq!(
            probe_raster(&animated_gif(2), "image/gif"),
            DecodeVerdict::Intact
        );
    }

    #[test]
    fn a_format_without_a_codec_is_kept_until_the_uncommon_cut() {
        let heic = image("image/heic", &[0, 0, 0, 24, b'f', b't', b'y', b'p']);
        let good = image("image/png", &png(1, 1));
        let bad = image("image/png", b"bad");
        assert!(uncommon_format_image(&heic));
        assert!(!uncommon_format_image(&image("image/JPG", &png(1, 1))));
        assert_eq!(
            probe_raster(b"ftyp", "image/heic"),
            DecodeVerdict::Inconclusive
        );
        let mut messages = vec![Message::with_images(
            "",
            vec![heic.clone(), good.clone(), bad],
        )];

        assert_eq!(
            strip_for_corrupt_image_rejection(&mut messages),
            Some(ImageCut::Damaged)
        );
        assert_eq!(messages[0].images, vec![heic.clone(), good.clone()]);
        assert_eq!(
            strip_for_corrupt_image_rejection(&mut messages),
            Some(ImageCut::UncommonFormat)
        );
        assert_eq!(messages[0].images, vec![good]);
        assert_eq!(
            strip_for_corrupt_image_rejection(&mut messages),
            Some(ImageCut::All)
        );
        assert!(messages.is_empty());
        assert_eq!(
            ImageCut::Damaged.notice(),
            "Retrying without damaged image data; other attachments are unchanged."
        );
    }

    #[test]
    fn truncated_containers_and_mislabels_are_damaged() {
        let full = png(2, 2);
        assert_eq!(
            probe_raster(&full[..full.len() - 9], "image/png"),
            DecodeVerdict::Damaged
        );
        assert_eq!(probe_raster(&full, "image/jpeg"), DecodeVerdict::Damaged);
        let mut rotten = full.clone();
        let last = rotten.last_mut().unwrap();
        *last ^= 0xFF;
        assert_eq!(probe_raster(&rotten, "image/png"), DecodeVerdict::Damaged);
        assert_eq!(
            probe_raster(b"\xFF\xD8\xFF\xE0\x00\x04\x4A\x46\xFF\xD9", "image/jpeg"),
            DecodeVerdict::Intact
        );
        assert_eq!(
            probe_raster(b"\xFF\xD8\xFF\xE0\x00\x04\x4A\x46", "image/jpeg"),
            DecodeVerdict::Damaged
        );
        let mut webp = b"RIFF".to_vec();
        webp.extend_from_slice(&[18, 0, 0, 0]);
        webp.extend_from_slice(b"WEBPVP8L");
        webp.extend_from_slice(&[6, 0, 0, 0, 1, 2, 3, 4, 5, 6]);
        assert_eq!(probe_raster(&webp, "image/webp"), DecodeVerdict::Intact);
        assert_eq!(
            probe_raster(&webp[..webp.len() - 3], "image/webp"),
            DecodeVerdict::Damaged
        );
        assert_eq!(probe_raster(&[], "image/png"), DecodeVerdict::Damaged);
    }

    #[test]
    fn a_corrupt_rejection_is_not_an_image_support_rejection() {
        assert!(looks_like_corrupt_image_rejection(
            "You uploaded an unsupported image. Please make sure"
        ));
        assert!(looks_like_corrupt_image_rejection(
            "Invalid request: prepare image failed: failed to decode image"
        ));
        assert!(!looks_like_corrupt_image_rejection(
            "this model does not support images"
        ));
        assert!(!looks_like_corrupt_image_rejection(""));
    }
}
