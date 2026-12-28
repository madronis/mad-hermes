//! Magic-byte labelling of inline images.
//!
//! Claude checks the declared media type of an inline image against its payload
//! bytes and rejects a mismatch with HTTP 400. The image stays in history, so one
//! mislabelled screenshot fails every later Claude request of the session. Other
//! models accept the stored label, and rewriting a message they have already
//! seen would only invalidate their prompt cache, so byte-sniffed correction is
//! scoped to Claude and Anthropic routes:
//!
//! - [`sniff_inline_image_media_type`] and [`sniff_inline_image_base64_head`]
//!   identify PNG, JPEG, GIF, and WebP from the leading bytes of a payload. The
//!   base64 sniffer decodes only the few leading characters that carry every
//!   signature, never the multi-megabyte payload.
//! - [`data_url_labelled_by_bytes`] re-declares a supported `data:` URL whose
//!   bytes name another accepted format.
//! - [`inline_image_labelled_by_bytes`] and [`validated_inline_image`] apply the
//!   same rule to an [`ImageInput`] before it reaches a Claude wire, then enforce
//!   every other image invariant on the result.
//! - [`model_corrects_mislabelled_images`] and
//!   [`route_corrects_mislabelled_images`] decide which routes apply that rule.
//!
//! Remote URLs, unrecognized bytes, and already-matching labels are never
//! rewritten. An unsupported declared label such as `image/bmp` or `image/tiff`
//! is never silently replaced by the sniffed type: it keeps the placeholder
//! handling its caller already applies. A payload that cannot be validated
//! still fails closed.

use std::borrow::Cow;

use hermes_core::{HermesResult, ImageInput};

/// Media types every major vision provider accepts inline.
pub const UNIVERSAL_INLINE_IMAGE_MEDIA_TYPES: [&str; 4] =
    ["image/png", "image/jpeg", "image/gif", "image/webp"];

/// Leading base64 characters examined when identifying an inline image.
///
/// Sixteen characters carry twelve bytes, which covers the longest signature
/// (`RIFF....WEBP`, read at offsets 0 and 8). Nothing past them is decoded.
pub const INLINE_IMAGE_SNIFF_BASE64_CHARS: usize = 16;

/// Decoded bytes covered by [`INLINE_IMAGE_SNIFF_BASE64_CHARS`].
const SNIFFED_BYTES: usize = INLINE_IMAGE_SNIFF_BASE64_CHARS / 4 * 3;

/// Identify an inline image from the leading magic bytes of `bytes`.
///
/// Returns the canonical media type of a PNG, JPEG, GIF, or WebP payload, or
/// `None` when the bytes name none of them. Identification only: the rest of
/// the payload is neither decoded nor validated.
#[must_use]
pub fn sniff_inline_image_media_type(bytes: &[u8]) -> Option<&'static str> {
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

/// Identify an inline image from the head of its standard base64 payload.
///
/// Only whole four-character groups among the first
/// [`INLINE_IMAGE_SNIFF_BASE64_CHARS`] characters are decoded. Returns `None`
/// when that head is not well-formed padded standard base64 or when the bytes
/// it carries name no supported format.
#[must_use]
pub fn sniff_inline_image_base64_head(data: &str) -> Option<&'static str> {
    let head = data.as_bytes();
    let head = &head[..head.len().min(INLINE_IMAGE_SNIFF_BASE64_CHARS)];
    let mut bytes = [0_u8; SNIFFED_BYTES];
    let mut len = 0;
    for group in head.as_chunks::<4>().0 {
        let padding = trailing_padding(group)?;
        let decoded = decode_group(group, padding)?;
        let kept = &decoded[..decoded.len() - padding];
        bytes[len..len + kept.len()].copy_from_slice(kept);
        len += kept.len();
        if padding > 0 {
            break;
        }
    }
    sniff_inline_image_media_type(&bytes[..len])
}

/// Number of `=` characters closing a well-formed four-character group.
fn trailing_padding(group: &[u8]) -> Option<usize> {
    match (group[2] == b'=', group[3] == b'=') {
        (false, false) => Some(0),
        (false, true) => Some(1),
        (true, true) => Some(2),
        (true, false) => None,
    }
}

/// Decode one well-formed four-character base64 group.
///
/// Padding positions decode to zero; the caller drops them.
fn decode_group(group: &[u8], padding: usize) -> Option<[u8; 3]> {
    let mut sextets = [0_u8; 4];
    for (index, slot) in sextets.iter_mut().enumerate() {
        let byte = group[index];
        *slot = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' if index >= 2 && padding > 0 => 0,
            _ => return None,
        };
    }
    let [first, second, third, fourth] = sextets;
    Some([
        first << 2 | second >> 4,
        second << 4 | third >> 2,
        third << 6 | fourth,
    ])
}

/// Canonical spelling of an inline image media type label, matched ASCII
/// case-insensitively.
///
/// `image/jpg` is the common alias of `image/jpeg`. Returns `None` for any
/// other label.
#[must_use]
pub fn canonical_inline_image_media_type(label: &str) -> Option<&'static str> {
    const CANONICAL_LABELS: [(&str, &str); 5] = [
        ("image/png", "image/png"),
        ("image/jpeg", "image/jpeg"),
        ("image/jpg", "image/jpeg"),
        ("image/gif", "image/gif"),
        ("image/webp", "image/webp"),
    ];
    CANONICAL_LABELS
        .iter()
        .find(|(alias, _)| label.eq_ignore_ascii_case(alias))
        .map(|(_, canonical)| *canonical)
}

/// Re-declare a `data:` URL as the type its bytes carry.
///
/// The URL is rewritten only when its declared label is one the vision wires
/// accept and its head sniffs as a different PNG, JPEG, GIF, or WebP
/// (`image/jpg` counts as JPEG). Anything else comes back unchanged: remote
/// URLs, non-base64 or unrecognized payloads, correct labels, and unsupported
/// declared labels such as `image/bmp`, which keep the placeholder handling
/// their caller already applies rather than being silently relabelled. The
/// returned value borrows `url` whenever nothing changed.
#[must_use]
pub fn data_url_labelled_by_bytes(url: &str) -> Cow<'_, str> {
    let Some(rest) = url.strip_prefix("data:") else {
        return Cow::Borrowed(url);
    };
    let Some((header, data)) = rest.split_once(',') else {
        return Cow::Borrowed(url);
    };
    if !header_has_base64_marker(header) {
        return Cow::Borrowed(url);
    }
    let Some(sniffed) = sniff_inline_image_base64_head(data) else {
        return Cow::Borrowed(url);
    };
    let declared = header.split(';').next().unwrap_or_default().trim();
    let Some(declared) = canonical_inline_image_media_type(declared) else {
        return Cow::Borrowed(url);
    };
    if declared == sniffed {
        return Cow::Borrowed(url);
    }
    Cow::Owned(format!("data:{sniffed};base64,{data}"))
}

/// Whether a data-URL header carries the `;base64` marker, ASCII
/// case-insensitively, without allocating.
fn header_has_base64_marker(header: &str) -> bool {
    const MARKER: &[u8] = b";base64";
    header
        .as_bytes()
        .windows(MARKER.len())
        .any(|window| window.eq_ignore_ascii_case(MARKER))
}

/// Label an inline image by its bytes.
///
/// When the declared label is one the vision wires accept, the payload head
/// sniffs as a different PNG, JPEG, GIF, or WebP, and the declared media type is
/// not already that canonical type, the returned image carries the sniffed
/// type; the image is returned as borrowed otherwise. An unsupported declared
/// label such as `image/bmp` or `image/tiff` is never rewritten: it stays as
/// stored so callers keep their unsupported-placeholder handling. Nothing else
/// is validated here: pair this with [`ImageInput::validate`] or use
/// [`validated_inline_image`].
#[must_use]
pub fn inline_image_labelled_by_bytes(image: &ImageInput) -> Cow<'_, ImageInput> {
    if canonical_inline_image_media_type(&image.media_type).is_none() {
        return Cow::Borrowed(image);
    }
    match sniff_inline_image_base64_head(&image.data_base64) {
        Some(sniffed) if image.media_type != sniffed => Cow::Owned(ImageInput {
            media_type: sniffed.to_owned(),
            data_base64: image.data_base64.clone(),
            detail: image.detail.clone(),
        }),
        _ => Cow::Borrowed(image),
    }
}

/// Validate an inline image for the wire under the label its bytes carry.
///
/// The image is first labelled by its bytes ([`inline_image_labelled_by_bytes`]),
/// so a stored image whose supported label disagrees with its payload is sent
/// with the type the provider will see. An unsupported declared label keeps its
/// placeholder instead of being relabelled. Every other invariant, base64
/// integrity, size limits, the detail hint, and magic-byte agreement, is then
/// enforced on the result, so unrecognized or malformed bytes still fail
/// closed.
///
/// # Errors
///
/// Returns a validation error when the byte-labelled image does not satisfy
/// [`ImageInput::validate`].
pub fn validated_inline_image(image: &ImageInput) -> HermesResult<Cow<'_, ImageInput>> {
    let labelled = inline_image_labelled_by_bytes(image);
    labelled.as_ref().validate().map(|()| labelled)
}

/// Whether a Claude model is selected by name on a shared route.
///
/// OpenAI-compatible chat routes can serve a Claude model through an upstream
/// router, so the model name alone decides whether that route corrects a stored
/// inline-image label.
#[must_use]
pub fn model_corrects_mislabelled_images(model: &str) -> bool {
    model.trim().to_ascii_lowercase().contains("claude")
}

/// Whether a provider route corrects a stored inline-image label to its bytes.
///
/// Claude rejects a request whose declared media type disagrees with the
/// payload's magic bytes on every replay, so Claude routes correct the label.
/// Other models accept the stored label, and rewriting a message they have
/// already seen would only invalidate their prompt cache, so they keep it
/// unchanged. Bedrock fronts Claude models, an Anthropic provider serves them
/// directly, and a Claude model on a shared OpenAI-compatible route is
/// recognized by name.
#[must_use]
pub fn route_corrects_mislabelled_images(provider: &str, model: &str) -> bool {
    let provider = provider.trim().to_ascii_lowercase();
    provider == "bedrock"
        || provider == "claude"
        || provider.contains("anthropic")
        || model_corrects_mislabelled_images(model)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{HermesError, ImageInput};

    use super::*;

    fn image(media_type: &str, data_base64: &str) -> ImageInput {
        ImageInput {
            media_type: media_type.to_owned(),
            data_base64: data_base64.to_owned(),
            detail: None,
        }
    }

    #[test]
    fn head_sniff_decodes_only_the_leading_groups() {
        assert_eq!(
            sniff_inline_image_base64_head("iVBORw0KGgoAAA"),
            Some("image/png")
        );
        assert_eq!(
            sniff_inline_image_base64_head("/9j/4AAQ"),
            Some("image/jpeg")
        );
        assert_eq!(
            sniff_inline_image_base64_head("R0lGODlh"),
            Some("image/gif")
        );
        assert_eq!(
            sniff_inline_image_base64_head("UklGRgAAAABXRUJQ"),
            Some("image/webp")
        );
        for junk in [
            "",
            "AAAA",
            "iVBORw0KGgo*",
            "éAAA",
            "AAAA B",
            "AAA=A",
            "AAAA=",
        ] {
            assert_eq!(sniff_inline_image_base64_head(junk), None, "{junk:?}");
        }
    }

    #[test]
    fn data_url_relabel_follows_the_bytes_and_leaves_everything_else_alone() {
        let jpeg = "/9j/4AAQSkZJRg";
        assert_eq!(
            data_url_labelled_by_bytes(&format!("data:image/png;base64,{jpeg}")),
            format!("data:image/jpeg;base64,{jpeg}"),
            "JPEG bytes under a PNG label are re-declared as JPEG"
        );

        // A full PNG signature is eight bytes, so the payload carries three
        // decoded groups; the sniff never looks past the first sixteen characters.
        let png = "iVBORw0KGgoAAA";
        assert_eq!(
            data_url_labelled_by_bytes(&format!("data:image/jpeg;base64,{png}")),
            format!("data:image/png;base64,{png}")
        );
        let aliased = format!("data:image/jpg;base64,{jpeg}");
        assert!(
            matches!(data_url_labelled_by_bytes(&aliased), Cow::Borrowed(_)),
            "the jpg alias counts as JPEG, so this label already matches"
        );

        let matching = format!("data:image/png;base64,{png}");
        assert!(matches!(
            data_url_labelled_by_bytes(&matching),
            Cow::Borrowed(_)
        ));

        for untouched in [
            "https://example.invalid/frame.png",
            "data:image/png;base64,AAAA",
            "data:image/png;base64,",
            "data:image/png;base64,not*base64",
            "data:image/png,iVBORw0KGgo=",
            "data:image/png;base64",
            "DATA:image/png;base64,iVBORw0KGgo=",
            "data:IMAGE/PNG;base64,iVBORw0KGgoAAA",
            "data:image/bmp;base64,iVBORw0KGgoAAA",
            "data:image/tiff;base64,/9j/4AAQSkZJRg",
        ] {
            assert!(
                matches!(data_url_labelled_by_bytes(untouched), Cow::Borrowed(_)),
                "{untouched}"
            );
        }
        assert_eq!(
            data_url_labelled_by_bytes("data:image/jpeg;BASE64,iVBORw0KGgoAAA"),
            "data:image/png;base64,iVBORw0KGgoAAA"
        );
    }

    #[test]
    fn image_relabel_heals_a_mislabel_and_fails_closed_on_unknown_bytes() {
        let mislabelled = image("image/png", "/9j/4AAQ");
        let healed = validated_inline_image(&mislabelled).unwrap();
        assert_eq!(healed.media_type, "image/jpeg");
        let aliased = image("image/jpg", "/9j/4AAQ");
        assert_eq!(
            validated_inline_image(&aliased).unwrap().media_type,
            "image/jpeg"
        );

        let matching = image("image/png", "iVBORw0KGgoAAA==");
        assert!(matches!(
            validated_inline_image(&matching).unwrap(),
            Cow::Borrowed(_)
        ));

        // An unsupported label is never silently rewritten to the sniffed type;
        // it keeps its placeholder failure instead.
        let unsupported = image("image/bmp", "iVBORw0KGgoAAA==");
        assert!(matches!(
            inline_image_labelled_by_bytes(&unsupported),
            Cow::Borrowed(_)
        ));
        assert_eq!(
            inline_image_labelled_by_bytes(&unsupported).media_type,
            "image/bmp"
        );
        assert!(matches!(
            validated_inline_image(&unsupported),
            Err(HermesError::Validation(_))
        ));

        for invalid in [
            image("image/png", "AAAA"),
            image("image/bmp", "AAAA"),
            image("image/png", "not*base64"),
            image("image/png", ""),
        ] {
            assert!(matches!(
                validated_inline_image(&invalid),
                Err(HermesError::Validation(_))
            ));
        }
    }

    #[test]
    fn claude_route_scope_is_narrower_than_the_broad_relabeler() {
        assert!(route_corrects_mislabelled_images(
            "anthropic",
            "claude-sonnet-4"
        ));
        assert!(route_corrects_mislabelled_images(
            "bedrock",
            "anthropic.claude-v2"
        ));
        assert!(route_corrects_mislabelled_images(
            "openrouter",
            "anthropic/claude-sonnet-4"
        ));
        assert!(route_corrects_mislabelled_images("", "claude-3-7-sonnet"));
        assert!(!route_corrects_mislabelled_images("openai", "gpt-5.5"));
        assert!(!route_corrects_mislabelled_images(
            "openai-responses",
            "o3-mini"
        ));
        assert!(model_corrects_mislabelled_images("claude-opus-4.5"));
        assert!(!model_corrects_mislabelled_images("gpt-5.5"));
    }
}
