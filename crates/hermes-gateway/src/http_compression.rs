//! HTTP representation compression negotiation and validator policy.
//!
//! The gateway serves finite JSON and text representations over HTTP. This
//! module keeps the transport-independent protocol pieces together:
//! RFC 9110 `Accept-Encoding` quality negotiation, bypass rules for responses
//! that must stay identity encoded, encoding-isolated entity tags, and weak
//! `If-None-Match` revalidation. Byte compression itself belongs to the
//! transport layer and is intentionally not linked here.

use std::borrow::Cow;

use sha2::{Digest, Sha256};

/// Smallest representation size that may be compressed.
pub const MIN_GZIP_BYTES: usize = 1024;

/// Maximum accepted `Accept-Encoding` header length.
pub const MAX_ACCEPT_ENCODING_BYTES: usize = 8 * 1024;

/// Cache policy paired with a representation entity tag.
pub const CACHE_CONTROL_NO_CACHE: &str = "no-cache";

/// Vary value that keeps caches encoding aware.
pub const VARY_ACCEPT_ENCODING: &str = "Accept-Encoding";

/// Maximum accepted `If-Match` or `If-None-Match` header length.
const MAX_ETAG_LIST_BYTES: usize = 8 * 1024;

/// Maximum accepted payload digest length.
const MAX_PAYLOAD_DIGEST_BYTES: usize = 128;

/// Request properties that decide whether a response may be compressed.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CompressionRequest<'a> {
    /// Raw `Accept-Encoding` header value, when present.
    pub accept_encoding: Option<&'a str>,
    /// Whether the request carried a `Range` header.
    pub has_range: bool,
    /// Whether the request carried credentials or an authenticated session.
    pub has_credentials: bool,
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
    /// Whether the response carries a `Set-Cookie` header.
    pub has_set_cookie: bool,
    /// Existing `Cache-Control` header value.
    pub cache_control: Option<&'a str>,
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
            has_set_cookie: false,
            cache_control: None,
        }
    }
}

/// Validators and cache policy for one representation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepresentationHeaders<'a> {
    /// Entity tag for the exact encoded representation.
    pub etag: &'a str,
    /// Cache directive paired with the entity tag.
    pub cache_control: Cow<'a, str>,
    /// Variance that covers content-coding negotiation.
    pub vary: Cow<'a, str>,
}

impl<'a> RepresentationHeaders<'a> {
    /// Build the validator set for a public, unauthenticated static representation.
    ///
    /// Dynamic or authenticated responses must use
    /// [`Self::for_response`] so an existing restrictive `Cache-Control`
    /// policy and unrelated `Vary` tokens are preserved.
    pub const fn new(etag: &'a str) -> Self {
        Self {
            etag,
            cache_control: Cow::Borrowed(CACHE_CONTROL_NO_CACHE),
            vary: Cow::Borrowed(VARY_ACCEPT_ENCODING),
        }
    }

    /// Build validators while preserving an existing cache policy and variance.
    pub fn for_response(
        etag: &'a str,
        existing_cache_control: Option<&str>,
        existing_vary: Option<&str>,
    ) -> Self {
        Self {
            etag,
            cache_control: Cow::Owned(safe_cache_control(existing_cache_control)),
            vary: Cow::Owned(merge_vary(existing_vary)),
        }
    }
}

/// Merge an existing `Vary` policy with `Accept-Encoding`.
///
/// Existing valid field-name tokens are retained in order. Control characters
/// are stripped and malformed token members are discarded, so untrusted header
/// text can never inject a new header line. A wildcard variance stays `*`.
pub fn merge_vary(existing: Option<&str>) -> String {
    let Some(existing) = existing else {
        return VARY_ACCEPT_ENCODING.to_owned();
    };
    let cleaned: String = existing
        .chars()
        .filter(|character| !character.is_control())
        .collect();
    let mut merged = String::new();
    let mut has_accept_encoding = false;
    for member in cleaned.split(',') {
        let token = member.trim();
        if token == "*" {
            return "*".to_owned();
        }
        if !is_token(token) {
            continue;
        }
        if !merged.is_empty() {
            merged.push_str(", ");
        }
        merged.push_str(token);
        if token.eq_ignore_ascii_case(VARY_ACCEPT_ENCODING) {
            has_accept_encoding = true;
        }
    }
    if merged.is_empty() {
        return VARY_ACCEPT_ENCODING.to_owned();
    }
    if !has_accept_encoding {
        merged.push_str(", ");
        merged.push_str(VARY_ACCEPT_ENCODING);
    }
    merged
}

/// Preserve an existing `Cache-Control` policy or fall back to `no-cache`.
///
/// Restrictive directives such as `no-store` and `private` are never
/// downgraded to `no-cache`. Control characters are stripped to prevent header
/// injection, and an absent or empty policy receives the safe default.
pub fn safe_cache_control(existing: Option<&str>) -> String {
    let Some(existing) = existing else {
        return CACHE_CONTROL_NO_CACHE.to_owned();
    };
    let cleaned: String = existing
        .chars()
        .filter(|character| !character.is_control())
        .collect();
    let cleaned = cleaned.trim();
    if cleaned.is_empty() {
        CACHE_CONTROL_NO_CACHE.to_owned()
    } else {
        cleaned.to_owned()
    }
}

/// Conditional revalidation result for one representation.
#[derive(Debug, Clone, PartialEq, Eq)]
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
/// This constructor is for public, unauthenticated static representations
/// whose cache policy can safely use the default.
pub fn evaluate_revalidation<'a>(
    if_none_match: Option<&str>,
    current_etag: &'a str,
) -> ConditionalRevalidation<'a> {
    ConditionalRevalidation {
        not_modified: if_none_match_matches(if_none_match, current_etag),
        headers: RepresentationHeaders::new(current_etag),
    }
}

/// Evaluate `If-None-Match` while preserving response cache and variance policy.
pub fn evaluate_revalidation_for_response<'a>(
    if_none_match: Option<&str>,
    current_etag: &'a str,
    existing_cache_control: Option<&str>,
    existing_vary: Option<&str>,
) -> ConditionalRevalidation<'a> {
    ConditionalRevalidation {
        not_modified: if_none_match_matches(if_none_match, current_etag),
        headers: RepresentationHeaders::for_response(
            current_etag,
            existing_cache_control,
            existing_vary,
        ),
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
/// credential-bearing requests or responses that set cookies, for configured
/// loopback peers, ranged requests, informational and bodyless statuses,
/// downloads, range-capable media, server-sent events, responses that already
/// carry `Content-Encoding`, and responses whose `Cache-Control` policy
/// forbids transformation. Compression also requires a known length of at
/// least [`MIN_GZIP_BYTES`]; unknown-length streaming responses fail closed so
/// small secret-bearing streams cannot become compression oracles.
pub fn should_compress_response(
    request: &CompressionRequest<'_>,
    response: &CompressionResponse<'_>,
) -> bool {
    if !accepts_gzip(request.accept_encoding) {
        return false;
    }
    if request.has_credentials || response.has_set_cookie {
        return false;
    }
    if response
        .cache_control
        .is_some_and(cache_control_blocks_compression)
    {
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
        .is_none_or(|length| length < MIN_GZIP_BYTES)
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
/// Identity representations use `"<digest>"` and gzip or x-gzip
/// representations use `"<digest>-gzip"`. Every other valid content-coding
/// list receives an injective hexadecimal suffix so distinct encodings can
/// never collide. Returns `None` when the digest is empty, longer than 128
/// ASCII hex characters, or when the content-coding list is not a strict
/// RFC 9110 token list.
pub fn build_etag(payload_digest: &str, content_encoding: Option<&str>) -> Option<String> {
    let digest = payload_digest.trim();
    if digest.is_empty()
        || digest.len() > MAX_PAYLOAD_DIGEST_BYTES
        || !digest.bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return None;
    }
    match encoding_variant(content_encoding) {
        Ok(Some(variant)) => Some(format!("\"{digest}-{variant}\"")),
        Ok(None) => Some(format!("\"{digest}\"")),
        Err(InvalidEncoding) => None,
    }
}

/// Weakly compare an `If-None-Match` header with the current entity tag.
///
/// `*` matches any current representation. Otherwise the header is a
/// comma-separated list of RFC 9110 entity tags; commas inside quotes are
/// literal opaque-tag bytes, and the `W/` weakness prefix is ignored on both
/// sides. Every member is validated without heap allocation so any malformed
/// tag anywhere in the header fails closed.
pub fn if_none_match_matches(header: Option<&str>, current_etag: &str) -> bool {
    let Some(current) = parse_opaque_tag(current_etag) else {
        return false;
    };
    let Some(header) = validated_etag_header(header) else {
        return false;
    };
    if header == "*" {
        return true;
    }
    let mut matched = false;
    for member in split_etag_list(header) {
        let Ok(member) = member else {
            return false;
        };
        let Some(tag) = parse_opaque_tag(member) else {
            return false;
        };
        if !matched && tag.opaque == current.opaque {
            matched = true;
        }
    }
    matched
}

/// Strongly compare an `If-Match` header with the current entity tag.
///
/// `*` matches any existing representation. RFC 9110 strong comparison is
/// used: neither the current tag nor a listed tag may be weak, and every
/// member is validated without heap allocation so any malformed tag fails
/// closed.
pub fn if_match_matches(header: Option<&str>, current_etag: &str) -> bool {
    let Some(current) = parse_opaque_tag(current_etag) else {
        return false;
    };
    if current.weak {
        return false;
    }
    let Some(header) = validated_etag_header(header) else {
        return false;
    };
    if header == "*" {
        return true;
    }
    let mut matched = false;
    for member in split_etag_list(header) {
        let Ok(member) = member else {
            return false;
        };
        let Some(tag) = parse_opaque_tag(member) else {
            return false;
        };
        if !matched && !tag.weak && tag.opaque == current.opaque {
            matched = true;
        }
    }
    matched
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

fn trim_ows(value: &str) -> &str {
    value.trim_matches(|character| matches!(character, ' ' | '\t'))
}

const fn is_bypass_status(status: u16) -> bool {
    status < 200 || matches!(status, 204 | 206 | 304)
}

fn cache_control_blocks_compression(value: &str) -> bool {
    value.split(',').any(|directive| {
        let name = directive
            .split_once('=')
            .map_or(directive, |(name, _value)| name)
            .trim();
        name.eq_ignore_ascii_case("no-store")
            || name.eq_ignore_ascii_case("private")
            || name.eq_ignore_ascii_case("no-transform")
    })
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

#[derive(Debug, Clone, Copy)]
struct InvalidEncoding;

fn encoding_variant(content_encoding: Option<&str>) -> Result<Option<String>, InvalidEncoding> {
    let Some(encoding) = content_encoding else {
        return Ok(None);
    };
    let encoding = trim_ows(encoding);
    if encoding.is_empty() {
        return Ok(None);
    }

    let mut codings = Vec::new();
    for coding in encoding.split(',') {
        let coding = trim_ows(coding);
        if !is_token(coding) {
            return Err(InvalidEncoding);
        }
        if coding.eq_ignore_ascii_case("gzip") || coding.eq_ignore_ascii_case("x-gzip") {
            codings.push("gzip".to_owned());
        } else {
            codings.push(coding.to_ascii_lowercase());
        }
    }
    let canonical = codings.join(",");
    if canonical.eq_ignore_ascii_case("identity") {
        return Ok(None);
    }
    if canonical == "gzip" {
        return Ok(Some("gzip".to_owned()));
    }
    Ok(Some(format!("enc-{}", hex::encode(canonical.as_bytes()))))
}

#[derive(Debug, Clone, Copy)]
struct InvalidEtagList;

#[derive(Debug, Clone)]
struct EtagList<'a> {
    header: &'a str,
    start: usize,
    finished: bool,
}

impl<'a> EtagList<'a> {
    const fn new(header: &'a str) -> Self {
        Self {
            header,
            start: 0,
            finished: false,
        }
    }
}

impl<'a> Iterator for EtagList<'a> {
    type Item = Result<&'a str, InvalidEtagList>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.finished {
            return None;
        }
        let mut quoted = false;
        let mut index = self.start;
        while let Some(&byte) = self.header.as_bytes().get(index) {
            match byte {
                b'"' => quoted = !quoted,
                b',' if !quoted => {
                    let Some(member) = self.header.get(self.start..index) else {
                        self.finished = true;
                        return Some(Err(InvalidEtagList));
                    };
                    self.start = index + 1;
                    let member = trim_ows(member);
                    if member.is_empty() {
                        self.finished = true;
                        return Some(Err(InvalidEtagList));
                    }
                    return Some(Ok(member));
                }
                _ => {}
            }
            index += 1;
        }

        self.finished = true;
        if quoted {
            return Some(Err(InvalidEtagList));
        }
        let Some(member) = self.header.get(self.start..) else {
            return Some(Err(InvalidEtagList));
        };
        let member = trim_ows(member);
        if member.is_empty() {
            Some(Err(InvalidEtagList))
        } else {
            Some(Ok(member))
        }
    }
}

fn split_etag_list(header: &str) -> EtagList<'_> {
    EtagList::new(header)
}

fn validated_etag_header(header: Option<&str>) -> Option<&str> {
    let header = header?;
    if header.len() > MAX_ETAG_LIST_BYTES {
        return None;
    }
    let header = trim_ows(header);
    if header.is_empty() {
        None
    } else {
        Some(header)
    }
}

#[derive(Debug, Clone, Copy)]
struct ParsedTag<'a> {
    weak: bool,
    opaque: &'a str,
}

const fn is_etagc_byte(byte: u8) -> bool {
    byte == 0x21 || matches!(byte, 0x23..=0x7e | 0x80..=0xff)
}

fn parse_opaque_tag(raw: &str) -> Option<ParsedTag<'_>> {
    let raw = trim_ows(raw);
    let (weak, tag) = match raw.strip_prefix("W/") {
        Some(tag) => (true, tag),
        None => (false, raw),
    };
    let bytes = tag.as_bytes();
    if bytes.len() < 2 || bytes.first() != Some(&b'"') || bytes.last() != Some(&b'"') {
        return None;
    }
    let opaque = tag.get(1..bytes.len() - 1)?;
    if !opaque.as_bytes().iter().copied().all(is_etagc_byte) {
        return None;
    }
    Some(ParsedTag { weak, opaque })
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::expect_used,
        clippy::indexing_slicing,
        clippy::panic,
        clippy::unwrap_used
    )]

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

    fn expect_etag(result: Option<String>) -> String {
        match result {
            Some(etag) => etag,
            None => panic!("expected a valid entity tag"),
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
    fn credential_and_cookie_responses_are_never_compressed() {
        let mut credential_request = request("gzip");
        credential_request.has_credentials = true;
        assert!(!should_compress_response(
            &credential_request,
            &response(200, 4096)
        ));

        let mut cookie_response = response(200, 4096);
        cookie_response.has_set_cookie = true;
        assert!(!should_compress_response(
            &request("gzip"),
            &cookie_response
        ));
    }

    #[test]
    fn restrictive_cache_control_blocks_compression() {
        for policy in [
            "no-store",
            "private",
            "no-transform",
            "public, PRIVATE=\"Set-Cookie, Authorization\"",
            "max-age=0, No-Store",
        ] {
            let mut response = response(200, 4096);
            response.cache_control = Some(policy);
            assert!(
                !should_compress_response(&request("gzip"), &response),
                "{policy}"
            );
        }

        let mut public = response(200, 4096);
        public.cache_control = Some("public, max-age=60");
        assert!(should_compress_response(&request("gzip"), &public));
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
        assert!(!should_compress_response(&request("gzip"), &unknown));
        assert!(!should_compress_response(
            &CompressionRequest::default(),
            &response(200, 4096)
        ));
    }

    #[test]
    fn vary_merge_preserves_unrelated_and_existing_encoding_tokens() {
        assert_eq!(merge_vary(None), VARY_ACCEPT_ENCODING);
        assert_eq!(merge_vary(Some("   ")), VARY_ACCEPT_ENCODING);
        assert_eq!(
            merge_vary(Some("Origin, Accept-Language")),
            "Origin, Accept-Language, Accept-Encoding"
        );
        assert_eq!(
            merge_vary(Some("Origin, accept-encoding")),
            "Origin, accept-encoding"
        );
        assert_eq!(merge_vary(Some("Origin, *")), "*");
        let control_stripped = merge_vary(Some("Origin\r\nAccept-Encoding"));
        assert!(!control_stripped.contains('\r'));
        assert!(!control_stripped.contains('\n'));
        assert!(control_stripped.ends_with(", Accept-Encoding"));
        assert_eq!(
            merge_vary(Some("Origin; bad, Accept-Encoding")),
            "Accept-Encoding"
        );
    }

    #[test]
    fn safe_cache_control_never_downgrades_restrictive_policies() {
        assert_eq!(safe_cache_control(None), CACHE_CONTROL_NO_CACHE);
        assert_eq!(safe_cache_control(Some("  ")), CACHE_CONTROL_NO_CACHE);
        assert_eq!(safe_cache_control(Some(" no-store ")), "no-store");
        assert_eq!(
            safe_cache_control(Some("private, max-age=0")),
            "private, max-age=0"
        );
        assert_eq!(
            safe_cache_control(Some("no-store\r\nX-Injected: yes")),
            "no-storeX-Injected: yes"
        );
        assert!(!safe_cache_control(Some("private\r\nX-Injected: yes")).contains('\r'));
        assert!(!safe_cache_control(Some("private\nX-Injected: yes")).contains('\n'));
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
        let identity = expect_etag(build_etag(&digest, None));
        let gzip = expect_etag(build_etag(&digest, Some("gzip")));
        let brotli = expect_etag(build_etag(&digest, Some("br")));

        assert_eq!(identity, format!("\"{digest}\""));
        assert_eq!(gzip, format!("\"{digest}-gzip\""));
        assert_eq!(build_etag(&digest, Some("x-gzip")), Some(gzip.clone()));
        assert_eq!(
            build_etag(&digest, Some("identity")),
            Some(identity.clone())
        );
        assert_ne!(identity, gzip);
        assert_ne!(identity, brotli);
        assert_ne!(gzip, brotli);
    }

    #[test]
    fn etag_digest_and_encoding_inputs_fail_closed() {
        assert!(build_etag("", None).is_none());
        assert!(build_etag("   ", None).is_none());
        assert!(build_etag("abc-123", None).is_none());
        assert!(build_etag("abc123\r\nX-Injected: yes", None).is_none());
        assert!(build_etag(&"a".repeat(MAX_PAYLOAD_DIGEST_BYTES + 1), None).is_none());
        assert!(build_etag("abc123", Some("br\r\nX-Injected: yes")).is_none());
        assert!(build_etag("abc123", Some("br\r\n")).is_none());
        assert!(build_etag("abc123", Some("\r\nbr")).is_none());
        assert!(build_etag("abc123", Some("gzip, bad coding")).is_none());
        assert!(build_etag("abc123", Some("gzip,,br")).is_none());
        assert!(build_etag("abc123", Some("gzip;q=1")).is_none());
        assert!(build_etag("abc123", Some("\tbr\t")).is_some());
    }

    #[test]
    fn etag_encoding_variants_do_not_collide() {
        let punctuation = expect_etag(build_etag("abc123", Some("a!b")));
        let hyphen = expect_etag(build_etag("abc123", Some("a-b")));
        let multi = expect_etag(build_etag("abc123", Some("gzip, br")));
        let multi_case = expect_etag(build_etag("abc123", Some("GZIP, BR")));

        assert_ne!(punctuation, hyphen);
        assert_eq!(multi, multi_case);
        assert_ne!(multi, hyphen);
        assert!(punctuation.contains("enc-"));
    }

    #[test]
    fn cross_encoding_validators_do_not_match() {
        let identity = expect_etag(build_etag("abc123", None));
        let gzip = expect_etag(build_etag("abc123", Some("gzip")));

        assert!(!if_none_match_matches(Some(identity.as_str()), &gzip));
        assert!(!if_none_match_matches(Some(gzip.as_str()), &identity));
    }

    #[test]
    fn if_none_match_handles_wildcard_lists_and_weak_tags() {
        let tag = expect_etag(build_etag("abc123", None));
        let weak = format!("W/{tag}");
        let listed = format!("{tag}, \"other\"");
        let weak_listed = format!("W/\"other\", W/{tag}");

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
    fn etag_parsing_treats_backslash_literally() {
        let quoted_comma = r#""a,b""#;
        let literal_backslash = r#""a\b""#;
        let escaped_quote = r#""a\"b""#;

        assert!(if_none_match_matches(
            Some(r#""a,b", "other""#),
            quoted_comma
        ));
        assert!(if_none_match_matches(Some(quoted_comma), quoted_comma));
        assert!(if_none_match_matches(
            Some(literal_backslash),
            literal_backslash
        ));
        assert!(!if_none_match_matches(Some(r#""ab""#), literal_backslash));
        assert!(!if_none_match_matches(
            Some(escaped_quote),
            literal_backslash
        ));
        assert!(!if_none_match_matches(Some(escaped_quote), escaped_quote));
    }

    #[test]
    fn if_match_requires_strong_rfc9110_tags() {
        let tag = expect_etag(build_etag("abc123", None));
        let weak = format!("W/{tag}");
        let weak_list_then_strong = format!("W/\"other\", {tag}");

        assert!(if_match_matches(Some(tag.as_str()), &tag));
        assert!(if_match_matches(Some("*"), &tag));
        assert!(if_match_matches(Some(weak_list_then_strong.as_str()), &tag));
        assert!(!if_match_matches(Some(weak.as_str()), &tag));
        assert!(!if_match_matches(Some(tag.as_str()), &weak));
        assert!(!if_match_matches(Some("*"), &weak));
        assert!(!if_match_matches(None, &tag));
        assert!(!if_match_matches(Some("\"other\""), &tag));
    }

    #[test]
    fn malformed_if_none_match_fails_closed() {
        for header in [
            "\"unterminated",
            "\"a\" \"b\"",
            "*, \"a\"",
            "\"a\",",
            "\"a",
            "w/\"a\"",
            "\"a\r\nb\"",
        ] {
            assert!(!if_none_match_matches(Some(header), "\"a\""), "{header}");
        }
        assert!(!if_none_match_matches(Some("*"), "not-a-tag"));
        assert!(!if_none_match_matches(Some("\"a\""), "not-a-tag"));
        assert!(!if_none_match_matches(Some("\"a\"\r\n"), "\"a\""));
        assert!(!if_none_match_matches(Some("\"a\""), "\"a\"\r\n"));
        assert!(!if_none_match_matches(Some("\"a\r\nb\""), "\"a\r\nb\""));
    }

    #[test]
    fn revalidation_preserves_vary_on_success_and_not_modified() {
        let tag = expect_etag(build_etag("abc123", Some("gzip")));
        let success = evaluate_revalidation(None, &tag);
        assert!(!success.not_modified);
        assert_eq!(success.headers.etag, tag.as_str());
        assert_eq!(
            success.headers.cache_control.as_ref(),
            CACHE_CONTROL_NO_CACHE
        );
        assert_eq!(success.headers.vary.as_ref(), VARY_ACCEPT_ENCODING);

        let not_modified = evaluate_revalidation(Some(tag.as_str()), &tag);
        assert!(not_modified.not_modified);
        assert_eq!(not_modified.headers.etag, tag.as_str());
        assert_eq!(
            not_modified.headers.cache_control.as_ref(),
            CACHE_CONTROL_NO_CACHE
        );
        assert_eq!(not_modified.headers.vary.as_ref(), VARY_ACCEPT_ENCODING);
    }

    #[test]
    fn response_revalidation_preserves_existing_cache_and_variance() {
        let tag = expect_etag(build_etag("abc123", None));
        let headers =
            RepresentationHeaders::for_response(&tag, Some("private, max-age=0"), Some("Origin"));
        assert_eq!(headers.etag, tag.as_str());
        assert_eq!(headers.cache_control.as_ref(), "private, max-age=0");
        assert_eq!(headers.vary.as_ref(), "Origin, Accept-Encoding");

        let result = evaluate_revalidation_for_response(
            Some(tag.as_str()),
            &tag,
            Some("no-store"),
            Some("Accept-Encoding"),
        );
        assert!(result.not_modified);
        assert_eq!(result.headers.cache_control.as_ref(), "no-store");
        assert_eq!(result.headers.vary.as_ref(), "Accept-Encoding");
    }
}
