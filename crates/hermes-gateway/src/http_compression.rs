//! HTTP representation compression negotiation and validator policy.
//!
//! The gateway serves finite JSON and text representations over HTTP. This
//! module keeps the transport-independent protocol pieces together:
//! RFC 9110 `Accept-Encoding` quality negotiation, bypass rules for responses
//! that must stay identity encoded, encoding-isolated entity tags, and weak
//! `If-None-Match` revalidation. Byte compression itself belongs to the
//! transport layer and is intentionally not linked here.

use sha2::{Digest, Sha256};

/// Smallest representation size that may be compressed.
pub const MIN_GZIP_BYTES: usize = 1024;

/// Maximum accepted `Accept-Encoding` header length.
pub const MAX_ACCEPT_ENCODING_BYTES: usize = 8 * 1024;

/// Cache policy paired with a representation entity tag.
pub const CACHE_CONTROL_NO_CACHE: &str = "no-cache";

/// Vary value that keeps caches encoding aware.
pub const VARY_ACCEPT_ENCODING: &str = "Accept-Encoding";

/// Maximum accepted `If-None-Match` header length.
const MAX_IF_NONE_MATCH_BYTES: usize = 8 * 1024;

/// Request properties that decide whether a response may be compressed.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompressionRequest<'a> {
    /// Raw `Accept-Encoding` header value, when present.
    pub accept_encoding: Option<&'a str>,
    /// Whether the request carried a `Range` header.
    pub has_range: bool,
    /// Whether the peer address is a loopback address.
    pub peer_is_loopback: bool,
    /// Whether loopback peers must receive identity representations.
    pub skip_loopback: bool,
}

/// Response properties that decide whether a response may be compressed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompressionResponse<'a> {
    /// HTTP status code.
    pub status: u16,
    /// Existing `Content-Encoding` header value.
    pub content_encoding: Option<&'a str>,
    /// Existing `Content-Disposition` header value.
    pub content_disposition: Option<&'a str>,
    /// Existing `Content-Type` header value.
    pub content_type: Option<&'a str>,
    /// Known representation length in bytes.
    pub content_length: Option<usize>,
    /// Existing `Accept-Ranges` header value.
    pub accept_ranges: Option<&'a str>,
}

impl Default for CompressionResponse<'_> {
    fn default() -> Self {
        Self {
            status: 200,
            content_encoding: None,
            content_disposition: None,
            content_type: None,
            content_length: None,
            accept_ranges: None,
        }
    }
}

/// Validators and cache policy for one representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RepresentationHeaders<'a> {
    /// Entity tag for the exact encoded representation.
    pub etag: &'a str,
    /// Cache directive paired with the entity tag.
    pub cache_control: &'static str,
    /// Variance that covers content-coding negotiation.
    pub vary: &'static str,
}

impl<'a> RepresentationHeaders<'a> {
    /// Build the validator set for `etag`.
    pub const fn new(etag: &'a str) -> Self {
        Self {
            etag,
            cache_control: CACHE_CONTROL_NO_CACHE,
            vary: VARY_ACCEPT_ENCODING,
        }
    }
}

/// Conditional revalidation result for one representation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ConditionalRevalidation<'a> {
    /// Whether `If-None-Match` matched and a `304` response is allowed.
    pub not_modified: bool,
    /// Headers to send on the `200` and `304` paths alike.
    pub headers: RepresentationHeaders<'a>,
}

/// Evaluate `If-None-Match` against `current_etag`.
///
/// Both the `200` and `304` paths receive the same validator headers, so
/// `Vary: Accept-Encoding` is preserved when a conditional request succeeds.
pub fn evaluate_revalidation<'a>(
    if_none_match: Option<&str>,
    current_etag: &'a str,
) -> ConditionalRevalidation<'a> {
    ConditionalRevalidation {
        not_modified: if_none_match_matches(if_none_match, current_etag),
        headers: RepresentationHeaders::new(current_etag),
    }
}

/// Parse RFC 9110 `Accept-Encoding` and report whether gzip is acceptable.
///
/// Coding names and the `q` parameter are case-insensitive. `gzip` and
/// `x-gzip` are equivalent; `*` supplies the fallback quality. Explicit
/// gzip rejection wins over a wildcard, while a positive explicit quality
/// wins over a rejected wildcard. Malformed weights, duplicate `q`
/// parameters, malformed members, and oversized headers fail closed.
pub fn accepts_gzip(header: Option<&str>) -> bool {
    let Some(header) = header else {
        return false;
    };
    if header.len() > MAX_ACCEPT_ENCODING_BYTES {
        return false;
    }
    let header = header.trim();
    if header.is_empty() {
        return false;
    }

    let mut explicit = None;
    let mut wildcard = None;
    for member in header.split(',') {
        let Some(preference) = parse_encoding_member(member) else {
            return false;
        };
        match preference.target {
            EncodingTarget::Gzip => merge_acceptability(&mut explicit, preference.quality),
            EncodingTarget::Wildcard => merge_acceptability(&mut wildcard, preference.quality),
            EncodingTarget::Other => {}
        }
    }

    explicit.or(wildcard).unwrap_or(false)
}

/// Decide whether a response may be gzip encoded.
///
/// Compression is skipped when the client does not accept gzip, for
/// configured loopback peers, ranged requests, informational and bodyless
/// statuses, downloads, range-capable media, server-sent events, responses
/// that already carry `Content-Encoding`, and representations smaller than
/// [`MIN_GZIP_BYTES`]. A missing length is treated as potentially large.
pub fn should_compress_response(
    request: &CompressionRequest<'_>,
    response: &CompressionResponse<'_>,
) -> bool {
    if !accepts_gzip(request.accept_encoding) {
        return false;
    }
    if request.skip_loopback && request.peer_is_loopback {
        return false;
    }
    if request.has_range || is_bypass_status(response.status) {
        return false;
    }
    if response.content_encoding.is_some() {
        return false;
    }
    if response.content_disposition.is_some_and(is_attachment) {
        return false;
    }
    if response.content_type.is_some_and(is_event_stream) {
        return false;
    }
    if response
        .accept_ranges
        .is_some_and(|value| !value.trim().is_empty())
    {
        return false;
    }
    if response
        .content_length
        .is_some_and(|length| length < MIN_GZIP_BYTES)
    {
        return false;
    }
    true
}

/// Lower-case hexadecimal SHA-256 digest of `payload`.
pub fn content_digest(payload: &[u8]) -> String {
    hex::encode(Sha256::digest(payload))
}

/// Build an entity tag isolated by representation encoding.
///
/// Identity representations use `"<digest>"`. Gzip and x-gzip
/// representations use `"<digest>-gzip"`, and other encodings receive a
/// sanitized suffix so a compressed entity can never share a validator with
/// its uncompressed counterpart.
pub fn build_etag(payload_digest: &str, content_encoding: Option<&str>) -> String {
    let digest = payload_digest.trim();
    match encoding_variant(content_encoding) {
        Some(variant) => format!("\"{digest}-{variant}\""),
        None => format!("\"{digest}\""),
    }
}

/// Weakly compare an `If-None-Match` header with the current entity tag.
///
/// `*` matches any current representation. Otherwise the header is a
/// comma-separated list of quoted entity tags; commas and escaped characters
/// inside quotes are preserved, and the `W/` weakness prefix is ignored on
/// both sides. A malformed current tag or malformed list member fails closed.
pub fn if_none_match_matches(header: Option<&str>, current_etag: &str) -> bool {
    let Some(header) = header else {
        return false;
    };
    if header.len() > MAX_IF_NONE_MATCH_BYTES {
        return false;
    }
    let header = header.trim();
    if header.is_empty() {
        return false;
    }
    let Some(current) = canonical_opaque_tag(current_etag) else {
        return false;
    };
    if header == "*" {
        return true;
    }
    let Some(members) = split_etag_list(header) else {
        return false;
    };

    let mut parsed = Vec::with_capacity(members.len());
    for member in members {
        let Some(tag) = canonical_opaque_tag(member) else {
            return false;
        };
        parsed.push(tag);
    }
    parsed.contains(&current)
}

#[derive(Debug, Clone, Copy)]
enum EncodingTarget {
    Gzip,
    Wildcard,
    Other,
}

#[derive(Debug, Clone, Copy)]
struct EncodingPreference {
    target: EncodingTarget,
    quality: bool,
}

fn merge_acceptability(slot: &mut Option<bool>, quality: bool) {
    if *slot != Some(true) {
        *slot = Some(quality);
    }
}

fn parse_encoding_member(member: &str) -> Option<EncodingPreference> {
    let mut parts = member.split(';');
    let coding = parts.next()?.trim();
    if !is_token(coding) {
        return None;
    }
    let target = if coding.eq_ignore_ascii_case("gzip") || coding.eq_ignore_ascii_case("x-gzip") {
        EncodingTarget::Gzip
    } else if coding == "*" {
        EncodingTarget::Wildcard
    } else {
        EncodingTarget::Other
    };

    let mut quality = None;
    for parameter in parts {
        let parameter = parameter.trim();
        if parameter.is_empty() || quality.is_some() {
            return None;
        }
        let (name, value) = parameter.split_once('=')?;
        if !name.trim().eq_ignore_ascii_case("q") {
            return None;
        }
        quality = Some(parse_quality(value.trim())?);
    }

    Some(EncodingPreference {
        target,
        quality: quality.unwrap_or(true),
    })
}

fn parse_quality(value: &str) -> Option<bool> {
    let (whole, fraction) = match value.split_once('.') {
        Some((whole, fraction)) => (whole, Some(fraction)),
        None => (value, None),
    };
    match whole {
        "0" => {
            let Some(fraction) = fraction else {
                return Some(false);
            };
            if fraction.len() > 3 || !fraction.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            Some(fraction.bytes().any(|byte| byte != b'0'))
        }
        "1" => {
            let Some(fraction) = fraction else {
                return Some(true);
            };
            if fraction.len() > 3 || !fraction.bytes().all(|byte| byte == b'0') {
                return None;
            }
            Some(true)
        }
        _ => None,
    }
}

const fn is_token_byte(byte: u8) -> bool {
    byte.is_ascii_alphanumeric()
        || matches!(
            byte,
            b'!' | b'#'
                | b'$'
                | b'%'
                | b'&'
                | b'\''
                | b'*'
                | b'+'
                | b'-'
                | b'.'
                | b'^'
                | b'_'
                | b'`'
                | b'|'
                | b'~'
        )
}

fn is_token(value: &str) -> bool {
    !value.is_empty() && value.bytes().all(is_token_byte)
}

const fn is_bypass_status(status: u16) -> bool {
    status < 200 || matches!(status, 204 | 206 | 304)
}

fn primary_header_value(value: &str) -> &str {
    match value.split_once(';') {
        Some((primary, _)) => primary.trim(),
        None => value.trim(),
    }
}

fn is_attachment(value: &str) -> bool {
    primary_header_value(value).eq_ignore_ascii_case("attachment")
}

fn is_event_stream(value: &str) -> bool {
    primary_header_value(value).eq_ignore_ascii_case("text/event-stream")
}

fn encoding_variant(content_encoding: Option<&str>) -> Option<String> {
    let encoding = content_encoding?.trim();
    if encoding.is_empty() || encoding.eq_ignore_ascii_case("identity") {
        return None;
    }
    if encoding.eq_ignore_ascii_case("gzip") || encoding.eq_ignore_ascii_case("x-gzip") {
        return Some("gzip".to_owned());
    }

    let mut variant = String::with_capacity(encoding.len());
    for character in encoding.chars() {
        if character.is_ascii_alphanumeric() || matches!(character, '-' | '_') {
            variant.push(character.to_ascii_lowercase());
        } else if !variant.ends_with('-') {
            variant.push('-');
        }
    }
    let trimmed = variant.trim_matches('-');
    if trimmed.is_empty() {
        Some("encoded".to_owned())
    } else {
        Some(trimmed.to_owned())
    }
}

fn split_etag_list(header: &str) -> Option<Vec<&str>> {
    let mut members = Vec::new();
    let mut start = 0;
    let mut quoted = false;
    let mut escaped = false;
    for (index, character) in header.char_indices() {
        if escaped {
            escaped = false;
            continue;
        }
        match character {
            '\\' if quoted => escaped = true,
            '"' => quoted = !quoted,
            ',' if !quoted => {
                let member = header[start..index].trim();
                if member.is_empty() {
                    return None;
                }
                members.push(member);
                start = index + character.len_utf8();
            }
            _ => {}
        }
    }
    if quoted || escaped {
        return None;
    }
    let member = header[start..].trim();
    if member.is_empty() {
        return None;
    }
    members.push(member);
    Some(members)
}

fn canonical_opaque_tag(raw: &str) -> Option<String> {
    let tag = raw.trim();
    let tag = tag
        .strip_prefix("W/")
        .or_else(|| tag.strip_prefix("w/"))
        .map_or(tag, str::trim_start);
    let mut characters = tag.chars();
    if characters.next()? != '"' {
        return None;
    }

    let mut opaque = String::new();
    loop {
        let character = characters.next()?;
        match character {
            '"' => {
                if characters.next().is_some() {
                    return None;
                }
                return Some(opaque);
            }
            '\\' => {
                let escaped = characters.next()?;
                if escaped.is_control() {
                    return None;
                }
                opaque.push(escaped);
            }
            control if control.is_control() => return None,
            plain => opaque.push(plain),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(accept_encoding: &str) -> CompressionRequest<'_> {
        CompressionRequest {
            accept_encoding: Some(accept_encoding),
            ..CompressionRequest::default()
        }
    }

    fn response(status: u16, content_length: usize) -> CompressionResponse<'static> {
        CompressionResponse {
            status,
            content_length: Some(content_length),
            ..CompressionResponse::default()
        }
    }

    #[test]
    fn accepts_plain_alias_and_case_insensitive_codings() {
        assert!(accepts_gzip(Some("gzip")));
        assert!(accepts_gzip(Some("GZIP")));
        assert!(accepts_gzip(Some(" x-gzip ")));
        assert!(accepts_gzip(Some("br, gzip")));
        assert!(accepts_gzip(Some("identity, X-GZip;q=0.5")));
    }

    #[test]
    fn accepts_valid_quality_weights() {
        assert!(accepts_gzip(Some("gzip;q=0.001")));
        assert!(accepts_gzip(Some("gzip;q=0.5")));
        assert!(accepts_gzip(Some("gzip;q=1")));
        assert!(accepts_gzip(Some("gzip;q=1.000")));
        assert!(accepts_gzip(Some("gzip; q = 0.25")));
    }

    #[test]
    fn handles_wildcard_fallback_quality() {
        assert!(accepts_gzip(Some("*;q=0.5")));
        assert!(accepts_gzip(Some("*")));
        assert!(!accepts_gzip(Some("*;q=0")));
        assert!(!accepts_gzip(None));
        assert!(!accepts_gzip(Some("identity")));
    }

    #[test]
    fn explicit_gzip_rejection_overrides_wildcard() {
        assert!(!accepts_gzip(Some("gzip;q=0")));
        assert!(!accepts_gzip(Some("x-gzip;q=0")));
        assert!(!accepts_gzip(Some("gzip;q=0, *;q=1")));
        assert!(!accepts_gzip(Some("*, gzip;q=0.000")));
    }

    #[test]
    fn explicit_acceptance_survives_rejected_wildcard() {
        assert!(accepts_gzip(Some("gzip;q=0.5, *;q=0")));
        assert!(accepts_gzip(Some("*;q=0, gzip;q=1")));
    }

    #[test]
    fn malformed_quality_values_fail_closed() {
        for header in [
            "gzip;q=abc",
            "gzip;q=2",
            "gzip;q=-0.1",
            "gzip;q=0.0001",
            "gzip;q=1.001",
            "gzip;q=.5",
            "gzip;q=",
            "gzip;q=0.5;q=0.5",
            "gzip;",
            ",gzip",
            "gzip;q=0.5, ",
            "br;q=bad, gzip",
        ] {
            assert!(!accepts_gzip(Some(header)), "{header}");
        }
    }

    #[test]
    fn oversized_accept_encoding_header_fails_closed() {
        let oversized = format!("gzip, {}", "br".repeat(MAX_ACCEPT_ENCODING_BYTES));
        assert!(!accepts_gzip(Some(oversized.as_str())));
    }

    #[test]
    fn compresses_ordinary_large_representation() {
        let response = response(200, MIN_GZIP_BYTES);
        assert!(should_compress_response(&request("gzip"), &response));
    }

    #[test]
    fn loopback_policy_only_skips_when_configured() {
        let response = response(200, 4096);
        let mut request = request("gzip");
        request.peer_is_loopback = true;
        request.skip_loopback = true;
        assert!(!should_compress_response(&request, &response));

        request.skip_loopback = false;
        assert!(should_compress_response(&request, &response));
    }

    #[test]
    fn ranged_requests_are_never_compressed() {
        let response = response(200, 4096);
        let mut request = request("gzip");
        request.has_range = true;
        assert!(!should_compress_response(&request, &response));
    }

    #[test]
    fn informational_and_bodyless_statuses_are_bypassed() {
        for status in [100, 101, 199, 204, 206, 304] {
            assert!(
                !should_compress_response(&request("gzip"), &response(status, 4096)),
                "{status}"
            );
        }
        assert!(should_compress_response(
            &request("gzip"),
            &response(200, 4096)
        ));
        assert!(should_compress_response(
            &request("gzip"),
            &response(201, 4096)
        ));
    }

    #[test]
    fn attachment_downloads_are_bypassed() {
        let mut response = response(200, 4096);
        response.content_disposition = Some("attachment; filename=\"chat.md\"");
        assert!(!should_compress_response(&request("gzip"), &response));

        response.content_disposition = Some("inline");
        assert!(should_compress_response(&request("gzip"), &response));
    }

    #[test]
    fn existing_encoding_and_range_capability_are_bypassed() {
        let mut response = response(200, 4096);
        response.content_encoding = Some("br");
        assert!(!should_compress_response(&request("gzip"), &response));

        response.content_encoding = None;
        response.accept_ranges = Some("bytes");
        assert!(!should_compress_response(&request("gzip"), &response));

        response.accept_ranges = Some("   ");
        assert!(should_compress_response(&request("gzip"), &response));
    }

    #[test]
    fn event_streams_are_bypassed() {
        let mut response = response(200, 4096);
        response.content_type = Some("text/event-stream; charset=utf-8");
        assert!(!should_compress_response(&request("gzip"), &response));

        response.content_type = Some("application/json; charset=utf-8");
        assert!(should_compress_response(&request("gzip"), &response));
    }

    #[test]
    fn small_and_unknown_lengths_follow_the_threshold() {
        assert!(!should_compress_response(
            &request("gzip"),
            &response(200, MIN_GZIP_BYTES - 1)
        ));
        assert!(should_compress_response(
            &request("gzip"),
            &response(200, MIN_GZIP_BYTES)
        ));

        let unknown = CompressionResponse::default();
        assert!(should_compress_response(&request("gzip"), &unknown));
        assert!(!should_compress_response(
            &CompressionRequest::default(),
            &response(200, 4096)
        ));
    }

    #[test]
    fn digest_is_deterministic_sha256_hex() {
        assert_eq!(
            content_digest(b"hello"),
            "2cf24dba5fb0a30e26e83b2ac5b9e29e1b161e5c1fa7425e73043362938b9824"
        );
        assert_eq!(content_digest(b"hello"), content_digest(b"hello"));
        assert_ne!(content_digest(b"hello"), content_digest(b"world"));
    }

    #[test]
    fn etags_are_isolated_by_encoding() {
        let digest = content_digest(b"hello");
        let identity = build_etag(&digest, None);
        let gzip = build_etag(&digest, Some("gzip"));
        let brotli = build_etag(&digest, Some("br"));

        assert_eq!(identity, format!("\"{digest}\""));
        assert_eq!(gzip, format!("\"{digest}-gzip\""));
        assert_eq!(build_etag(&digest, Some("x-gzip")), gzip);
        assert_eq!(build_etag(&digest, Some("identity")), identity);
        assert_ne!(identity, gzip);
        assert_ne!(identity, brotli);
        assert_ne!(gzip, brotli);
    }

    #[test]
    fn cross_encoding_validators_do_not_match() {
        let identity = build_etag("abc123", None);
        let gzip = build_etag("abc123", Some("gzip"));

        assert!(!if_none_match_matches(Some(identity.as_str()), &gzip));
        assert!(!if_none_match_matches(Some(gzip.as_str()), &identity));
    }

    #[test]
    fn if_none_match_handles_wildcard_lists_and_weak_tags() {
        let tag = build_etag("abc123", None);
        let weak = format!("W/{tag}");
        let listed = format!("{tag}, \"other\"");
        let weak_listed = format!("w/\"other\", W/{tag}");

        assert!(if_none_match_matches(Some("*"), &tag));
        assert!(if_none_match_matches(Some(tag.as_str()), &tag));
        assert!(if_none_match_matches(Some(weak.as_str()), &tag));
        assert!(if_none_match_matches(Some(listed.as_str()), &tag));
        assert!(if_none_match_matches(Some(weak_listed.as_str()), &tag));
        assert!(!if_none_match_matches(Some("\"other\""), &tag));
        assert!(!if_none_match_matches(None, &tag));
        assert!(!if_none_match_matches(Some(""), &tag));
    }

    #[test]
    fn if_none_match_understands_quoted_commas_and_escapes() {
        let quoted_comma = r#""a,b""#;
        let escaped_quote = r#""a\"b""#;

        assert!(if_none_match_matches(
            Some(r#""a,b", "other""#),
            quoted_comma
        ));
        assert!(if_none_match_matches(Some(quoted_comma), quoted_comma));
        assert!(if_none_match_matches(Some(escaped_quote), escaped_quote));
    }

    #[test]
    fn malformed_if_none_match_fails_closed() {
        for header in ["\"unterminated", "\"a\" \"b\"", "*, \"a\"", "\"a\",", "\"a"] {
            assert!(!if_none_match_matches(Some(header), "\"a\""), "{header}");
        }
        assert!(!if_none_match_matches(Some("*"), "not-a-tag"));
        assert!(!if_none_match_matches(Some("\"a\""), "not-a-tag"));
    }

    #[test]
    fn revalidation_preserves_vary_on_success_and_not_modified() {
        let tag = build_etag("abc123", Some("gzip"));
        let success = evaluate_revalidation(None, &tag);
        assert!(!success.not_modified);
        assert_eq!(success.headers.etag, tag.as_str());
        assert_eq!(success.headers.cache_control, CACHE_CONTROL_NO_CACHE);
        assert_eq!(success.headers.vary, VARY_ACCEPT_ENCODING);

        let not_modified = evaluate_revalidation(Some(tag.as_str()), &tag);
        assert!(not_modified.not_modified);
        assert_eq!(not_modified.headers.etag, tag.as_str());
        assert_eq!(not_modified.headers.cache_control, CACHE_CONTROL_NO_CACHE);
        assert_eq!(not_modified.headers.vary, VARY_ACCEPT_ENCODING);
    }
}
