//! Bounded `Content-Encoding` policy for HTTP response bodies.
//!
//! Ports the upstream bounded-decode contract for `gzip`/`x-gzip`/`deflate`
//! response bodies: stacked or unsupported encodings are refused, the received
//! byte stream is budgeted against the body limit plus a fixed framing slack so
//! a later member cannot smuggle a bomb past the first, decoded pieces are
//! capped at the inflate step, gzip members are joined with only zero padding
//! tolerated between them, and a body that received bytes without a completed
//! final member is refused as truncated instead of passing as a short answer.
//! The Huffman decode itself stays with the transport layer; this module owns
//! the admission, budget, member-framing, and truncation rules around it.
//!
//! Request-side invariants live here too: the 10 MiB response-body cap with
//! its `Content-Length` precheck (skipped for HEAD and the bodyless 1xx/204/
//! 304 statuses), RFC 9110 quoted-string-aware `Content-Type` parameter
//! parsing that refuses smuggled, empty, duplicated, or unsafe `charset`
//! labels fail-closed, and refusing a malformed request URL as a value instead
//! of a late parse error.

/// Maximum decoded bytes produced by one decompressor step.
pub const INFLATE_STEP_BYTES: usize = 64 * 1024;

/// Framing slack allowed around a body that does not compress.
pub const ENCODING_SLACK_BYTES: usize = 64 * 1024;

/// Maximum decoded size of one plugin HTTP response body (10 MiB).
pub const MAX_RESPONSE_BODY_BYTES: usize = 10 * 1024 * 1024;

/// `Accept-Encoding` a bounded request sends, matching the codings
/// [`ContentCoding::parse_header`] admits.
pub const DEFAULT_ACCEPT_ENCODING: &str = "gzip, deflate";

/// One supported response content coding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ContentCoding {
    /// `gzip` or `x-gzip` members.
    Gzip,
    /// `deflate` (zlib-wrapped, with a raw fallback).
    Deflate,
}

impl ContentCoding {
    /// Parse one `Content-Encoding` header value.
    ///
    /// `None` means the body is identity-coded (unset, empty, or `identity`).
    /// Stacked encodings and unknown codings are refused.
    pub fn parse_header(header: &str) -> Result<Option<Self>, ContentCodingError> {
        let codings: Vec<String> = header
            .split(',')
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .filter(|coding| !coding.is_empty() && coding != "identity")
            .collect();
        if codings.len() > 1 {
            return Err(ContentCodingError::StackedEncodings);
        }
        match codings.first().map(String::as_str) {
            None => Ok(None),
            Some("gzip" | "x-gzip") => Ok(Some(Self::Gzip)),
            Some("deflate") => Ok(Some(Self::Deflate)),
            Some(_) => Err(ContentCodingError::UnsupportedEncoding),
        }
    }
}

/// Why a coded response body was refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ContentCodingError {
    /// More than one non-identity coding was stacked.
    #[error("Stacked content encodings are not supported")]
    StackedEncodings,
    /// The coding is not `gzip`, `x-gzip`, or `deflate`.
    #[error("The response uses an unsupported content encoding")]
    UnsupportedEncoding,
    /// The body exceeded its byte limit.
    #[error("Response body exceeds the {limit}-byte limit")]
    BodyLimitExceeded {
        /// The limit that was exceeded.
        limit: usize,
    },
    /// One decoded piece exceeded the inflate step.
    #[error("Decoded piece exceeds the {step}-byte inflate step")]
    OversizedPiece {
        /// The maximum bytes one decode step may produce.
        step: usize,
    },
    /// Bytes were received but no member completed.
    #[error("Truncated compressed response")]
    Truncated,
    /// Malformed framing around the compressed data.
    #[error("Invalid compressed data: {detail}")]
    Invalid {
        /// What was malformed.
        detail: &'static str,
    },
}

/// Validate one complete gzip member header and return its total length.
///
/// The fixed ten-byte header must carry the gzip magic, the deflate compression
/// method, and no reserved flag bits; optional fields (`FEXTRA`, `FNAME`,
/// `FCOMMENT`, `FHCRC`) must be complete within `header`. `None` comes back
/// only for a header shorter than the fixed ten bytes.
fn gzip_member_header_len(header: &[u8]) -> Result<Option<usize>, ContentCodingError> {
    let Some(fixed) = header.get(..10) else {
        return Ok(None);
    };
    if fixed[0] != 0x1f || fixed[1] != 0x8b {
        return Err(ContentCodingError::Invalid {
            detail: "gzip member magic",
        });
    }
    if fixed[2] != 8 {
        return Err(ContentCodingError::Invalid {
            detail: "gzip compression method",
        });
    }
    let flags = fixed[3];
    if flags & 0xe0 != 0 {
        return Err(ContentCodingError::Invalid {
            detail: "reserved gzip flag bits",
        });
    }
    let mut offset = 10;
    if flags & 0x04 != 0 {
        let extra_length = header
            .get(offset..offset + 2)
            .map(|bytes| u16::from_le_bytes([bytes[0], bytes[1]]) as usize)
            .ok_or(ContentCodingError::Truncated)?;
        offset = offset
            .checked_add(2)
            .and_then(|offset| offset.checked_add(extra_length))
            .ok_or(ContentCodingError::Invalid {
                detail: "gzip extra length",
            })?;
        if header.get(..offset).is_none() {
            return Err(ContentCodingError::Truncated);
        }
    }
    if flags & 0x08 != 0
        && let Some(end) = header[offset..].iter().position(|byte| *byte == 0)
    {
        offset += end + 1;
    } else if flags & 0x08 != 0 {
        return Err(ContentCodingError::Truncated);
    }
    if flags & 0x10 != 0
        && let Some(end) = header[offset..].iter().position(|byte| *byte == 0)
    {
        offset += end + 1;
    } else if flags & 0x10 != 0 {
        return Err(ContentCodingError::Truncated);
    }
    if flags & 0x02 != 0 {
        offset = offset.checked_add(2).ok_or(ContentCodingError::Invalid {
            detail: "gzip header crc",
        })?;
        if header.get(..offset).is_none() {
            return Err(ContentCodingError::Truncated);
        }
    }
    Ok(Some(offset))
}

/// Streaming budget and member-framing policy for one coded response body.
///
/// The transport layer feeds the raw chunk sizes through
/// [`BoundedBodyPolicy::record_input`], each decoded piece (already produced in
/// step-bounded increments) through [`BoundedBodyPolicy::record_output`], and
/// the gzip member boundaries through [`BoundedBodyPolicy::begin_gzip_member`]
/// and [`BoundedBodyPolicy::end_member`], then closes the body with
/// [`BoundedBodyPolicy::finish`].
#[derive(Debug)]
pub struct BoundedBodyPolicy {
    coding: ContentCoding,
    limit: usize,
    received: usize,
    produced: usize,
    member_finished: bool,
}

impl BoundedBodyPolicy {
    /// Start a policy for one coding with a decoded-body byte limit.
    #[must_use]
    pub fn new(coding: ContentCoding, limit: usize) -> Self {
        Self {
            coding,
            limit,
            received: 0,
            produced: 0,
            member_finished: false,
        }
    }

    /// Record one raw network chunk on the input side of the stream.
    ///
    /// Every member of the stream counts: gzip framing of a body that does not
    /// compress is allowed [`ENCODING_SLACK_BYTES`] beyond the limit, and
    /// anything past that is refused before it is decoded.
    pub fn record_input(&mut self, chunk: &[u8]) -> Result<(), ContentCodingError> {
        self.received = self.received.saturating_add(chunk.len());
        if self.received > self.limit.saturating_add(ENCODING_SLACK_BYTES) {
            return Err(ContentCodingError::BodyLimitExceeded { limit: self.limit });
        }
        Ok(())
    }

    /// Record one decoded piece from the output side of the stream.
    ///
    /// A piece larger than [`INFLATE_STEP_BYTES`] means the decode step was not
    /// honored, and the cumulative decoded size may never exceed the body limit.
    pub fn record_output(&mut self, piece: &[u8]) -> Result<(), ContentCodingError> {
        if piece.len() > INFLATE_STEP_BYTES {
            return Err(ContentCodingError::OversizedPiece {
                step: INFLATE_STEP_BYTES,
            });
        }
        self.produced = self.produced.saturating_add(piece.len());
        if self.produced > self.limit {
            return Err(ContentCodingError::BodyLimitExceeded { limit: self.limit });
        }
        Ok(())
    }

    /// Begin a new gzip member at `header`, validating its complete header.
    pub fn begin_gzip_member(&mut self, header: &[u8]) -> Result<(), ContentCodingError> {
        match gzip_member_header_len(header)? {
            Some(_) => {
                self.member_finished = false;
                Ok(())
            }
            None => Err(ContentCodingError::Truncated),
        }
    }

    /// End the current member; `padding` is whatever followed its trailer.
    ///
    /// gzip permits only zero bytes after a member; `deflate` permits none.
    pub fn end_member(&mut self, padding: &[u8]) -> Result<(), ContentCodingError> {
        let forbidden = match self.coding {
            ContentCoding::Gzip => padding.iter().any(|byte| *byte != 0),
            ContentCoding::Deflate => !padding.is_empty(),
        };
        if forbidden {
            return Err(ContentCodingError::Invalid {
                detail: "junk after a member",
            });
        }
        self.member_finished = true;
        Ok(())
    }

    /// Close the body: input that arrived without a completed final member is
    /// refused as truncated rather than passing as a short answer.
    pub fn finish(&self) -> Result<(), ContentCodingError> {
        if self.received > 0 && !self.member_finished {
            return Err(ContentCodingError::Truncated);
        }
        Ok(())
    }
}

impl Default for BoundedBodyPolicy {
    /// The production policy: gzip member framing over the
    /// [`MAX_RESPONSE_BODY_BYTES`] decoded-body limit, so a default-constructed
    /// policy never ships without the response-body cap.
    fn default() -> Self {
        Self::new(ContentCoding::Gzip, MAX_RESPONSE_BODY_BYTES)
    }
}

/// Whether a declared `Content-Length` may be checked up front against the
/// body limit: HEAD responses and the bodyless statuses (1xx, 204, 304)
/// describe the body another request would get, so theirs is skipped.
#[must_use]
pub fn content_length_precheck_applies(status_code: u16, method: &str) -> bool {
    if method.eq_ignore_ascii_case("head") {
        return false;
    }
    !(status_code < 200 || status_code == 204 || status_code == 304)
}

/// Refuse up front when a declared `Content-Length` already exceeds `limit`
/// on a response whose length the precheck covers; malformed or absent
/// values are left to the streaming budget.
pub fn check_content_length(
    content_length: Option<&str>,
    limit: usize,
    status_code: u16,
    method: &str,
) -> Result<(), ContentCodingError> {
    if !content_length_precheck_applies(status_code, method) {
        return Ok(());
    }
    if let Some(declared) = content_length
        && let Ok(length) = declared.trim().parse::<u64>()
        && usize::try_from(length).is_ok_and(|length| length > limit)
    {
        return Err(ContentCodingError::BodyLimitExceeded { limit });
    }
    Ok(())
}

/// The media type of a `Content-Type` value without its parameters, so a
/// value such as `application/json; charset=utf-8` routes as
/// `application/json`.
#[must_use]
pub fn content_type_media_type(header: &str) -> &str {
    header.split(';').next().unwrap_or("").trim()
}

/// Whether a `Content-Type` value carries parameters such as
/// `; charset=utf-8`; structured content-type fields refuse parameters, so
/// such a value must be sent as one raw header value.
#[must_use]
pub fn content_type_has_parameters(header: &str) -> bool {
    header.contains(';')
}

/// The `charset` parameter of a `Content-Type` value, parsed with RFC 9110
/// quoting and refused fail-closed.
///
/// `;` inside `"..."` does not separate parameters and `\"`/`\\` quoted-pairs
/// are honored while scanning, so a quoted value cannot smuggle a hidden
/// `charset`. `None` comes back for a parameter stream that cannot be trusted
/// (an unclosed or stray quote, a malformed parameter name), an empty charset
/// (`charset=`, `charset=""`), a duplicated `charset` parameter, and any label
/// that is not a safe ASCII token on `SAFE_CHARSET_LABELS` (`utf-7` among
/// them). Admitted labels keep the casing they were sent with.
#[must_use]
pub fn content_type_charset(header: &str) -> Option<&str> {
    let segments = split_unquoted_semicolons(header)?;
    let mut charset = None;
    for segment in segments.iter().skip(1) {
        let segment = segment.trim();
        if segment.is_empty() {
            continue;
        }
        let (name, value) = segment.split_once('=')?;
        let name = name.trim();
        if !is_rfc9110_token(name) {
            return None;
        }
        if !name.eq_ignore_ascii_case("charset") {
            continue;
        }
        // A second `charset` parameter is ambiguous; refuse the header instead
        // of letting either copy win.
        if charset.is_some() {
            return None;
        }
        let label = unquote_parameter_value(value.trim())?;
        let safe = SAFE_CHARSET_LABELS
            .iter()
            .any(|candidate| label.eq_ignore_ascii_case(candidate));
        if !is_rfc9110_token(label) || !safe {
            return None;
        }
        charset = Some(label);
    }
    charset
}

/// Charset labels [`content_type_charset`] admits, matched case-insensitively:
/// the safe ASCII encodings a response body may actually be decoded as. Every
/// other label — exotic, unknown, or injection-friendly (`utf-7` included) —
/// is refused fail-closed.
const SAFE_CHARSET_LABELS: &[&str] = &[
    "utf-8",
    "us-ascii",
    "ascii",
    "iso-8859-1",
    "latin1",
    "latin-1",
    "windows-1252",
    "cp1252",
];

/// Whether `label` is a non-empty RFC 9110 `token` — the only shape a safe
/// charset label or parameter name can take.
fn is_rfc9110_token(label: &str) -> bool {
    !label.is_empty()
        && label.bytes().all(|byte| {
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
        })
}

/// Split a `Content-Type` value on `;` separators that are not inside an
/// RFC 9110 quoted-string, honoring `\"` and `\\` quoted-pairs while scanning.
/// `None` when a quote is left unclosed or an escape dangles, so the parameter
/// stream cannot be trusted.
fn split_unquoted_semicolons(header: &str) -> Option<Vec<&str>> {
    let mut segments = Vec::new();
    let mut start = 0;
    let mut in_quotes = false;
    let mut escaped = false;
    for (index, character) in header.char_indices() {
        if in_quotes {
            if escaped {
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                in_quotes = false;
            }
        } else if character == '"' {
            in_quotes = true;
        } else if character == ';' {
            segments.push(&header[start..index]);
            start = index + 1;
        }
    }
    if in_quotes || escaped {
        return None;
    }
    segments.push(&header[start..]);
    Some(segments)
}

/// The label of one parameter value: the inner text of a well-formed RFC 9110
/// quoted-string, or the value itself when unquoted. `None` when a quoted
/// value is not closed (`charset="utf-8`), so malformed values never pass as
/// labels.
fn unquote_parameter_value(value: &str) -> Option<&str> {
    let Some(quoted) = value.strip_prefix('"') else {
        return Some(value);
    };
    quoted.strip_suffix('"')
}

/// Why an outbound request URL was refused before any fetch or navigation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum RequestUrlError {
    /// The URL did not parse at all.
    #[error("Malformed URL")]
    Malformed,
    /// The scheme is neither `http` nor `https`.
    #[error("URL scheme must be http or https")]
    UnsupportedScheme,
    /// The URL parses but names no host.
    #[error("URL has no host")]
    MissingHost,
}

/// Parse and admit one outbound request URL: a malformed URL is refused here
/// as a value, never raised later from the middle of a fetch or navigation.
pub fn validate_request_url(raw: &str) -> Result<url::Url, RequestUrlError> {
    let parsed = url::Url::parse(raw.trim()).map_err(|_| RequestUrlError::Malformed)?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(RequestUrlError::UnsupportedScheme);
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err(RequestUrlError::MissingHost);
    }
    Ok(parsed)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn gzip_member_header(flags: u8) -> Vec<u8> {
        let mut header = vec![0x1f, 0x8b, 8, flags, 0, 0, 0, 0, 0, 0xff];
        if flags & 0x04 != 0 {
            header.extend_from_slice(&4_u16.to_le_bytes());
            header.extend_from_slice(b"abcd");
        }
        if flags & 0x08 != 0 {
            header.extend_from_slice(b"name.rs");
            header.push(0);
        }
        if flags & 0x10 != 0 {
            header.extend_from_slice(b"comment");
            header.push(0);
        }
        if flags & 0x02 != 0 {
            header.extend_from_slice(&[0x11, 0x22]);
        }
        header
    }

    #[test]
    fn content_coding_header_parsing() {
        assert_eq!(
            ContentCoding::parse_header("gzip"),
            Ok(Some(ContentCoding::Gzip))
        );
        assert_eq!(
            ContentCoding::parse_header(" X-GZIP "),
            Ok(Some(ContentCoding::Gzip))
        );
        assert_eq!(
            ContentCoding::parse_header("deflate"),
            Ok(Some(ContentCoding::Deflate))
        );
        assert_eq!(ContentCoding::parse_header("identity"), Ok(None));
        assert_eq!(ContentCoding::parse_header(""), Ok(None));
        assert_eq!(
            ContentCoding::parse_header("identity, gzip"),
            Ok(Some(ContentCoding::Gzip))
        );
        assert_eq!(
            ContentCoding::parse_header("gzip, gzip"),
            Err(ContentCodingError::StackedEncodings)
        );
        assert_eq!(
            ContentCoding::parse_header("br"),
            Err(ContentCodingError::UnsupportedEncoding)
        );
    }

    #[test]
    fn received_budget_accepts_the_limit_and_refuses_one_more_byte() {
        let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 64 * 1024);
        let budget = 64 * 1024 + ENCODING_SLACK_BYTES;
        assert_eq!(policy.record_input(&vec![0u8; budget]), Ok(()));
        assert_eq!(
            policy.record_input(&[0]),
            Err(ContentCodingError::BodyLimitExceeded { limit: 64 * 1024 })
        );
        let mut produced = BoundedBodyPolicy::new(ContentCoding::Gzip, 4);
        assert_eq!(produced.record_output(&[0; 4]), Ok(()));
        assert_eq!(
            produced.record_output(&[0; 5]),
            Err(ContentCodingError::BodyLimitExceeded { limit: 4 })
        );
    }

    #[test]
    fn later_members_count_towards_the_received_budget() {
        let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 0);
        assert_eq!(
            policy.record_input(&vec![0u8; ENCODING_SLACK_BYTES]),
            Ok(())
        );
        assert_eq!(
            policy.record_input(&[0]),
            Err(ContentCodingError::BodyLimitExceeded { limit: 0 })
        );
    }

    #[test]
    fn decoded_pieces_are_capped_at_the_inflate_step() {
        let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 1024 * 1024);
        assert_eq!(
            policy.record_output(&vec![0u8; INFLATE_STEP_BYTES + 1]),
            Err(ContentCodingError::OversizedPiece {
                step: INFLATE_STEP_BYTES
            })
        );
        assert_eq!(policy.record_output(&vec![0u8; INFLATE_STEP_BYTES]), Ok(()));
    }

    #[test]
    fn gzip_members_are_joined_and_zero_padding_is_tolerated() {
        let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 1024);
        let first = gzip_member_header(0x08);
        let second = gzip_member_header(0x00);
        assert_eq!(policy.record_input(&first), Ok(()));
        assert_eq!(policy.begin_gzip_member(&first), Ok(()));
        assert_eq!(policy.record_output(b"one"), Ok(()));
        assert_eq!(policy.end_member(&[0, 0, 0]), Ok(()));
        assert_eq!(policy.record_input(&second), Ok(()));
        assert_eq!(policy.begin_gzip_member(&second), Ok(()));
        assert_eq!(policy.record_output(b"two"), Ok(()));
        assert_eq!(policy.end_member(&[]), Ok(()));
        assert_eq!(policy.finish(), Ok(()));
    }

    #[test]
    fn junk_after_a_gzip_member_is_refused() {
        let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 1024);
        let header = gzip_member_header(0x00);
        assert_eq!(policy.begin_gzip_member(&header), Ok(()));
        assert_eq!(
            policy.end_member(b"j"),
            Err(ContentCodingError::Invalid {
                detail: "junk after a member"
            })
        );
        let mut deflate = BoundedBodyPolicy::new(ContentCoding::Deflate, 1024);
        assert_eq!(
            deflate.end_member(&[0]),
            Err(ContentCodingError::Invalid {
                detail: "junk after a member"
            })
        );
    }

    #[test]
    fn a_cut_body_is_refused_as_truncated() {
        let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 1024);
        let header = gzip_member_header(0x00);
        assert_eq!(policy.record_input(&header), Ok(()));
        assert_eq!(policy.begin_gzip_member(&header), Ok(()));
        assert_eq!(policy.finish(), Err(ContentCodingError::Truncated));
        let empty = BoundedBodyPolicy::new(ContentCoding::Gzip, 1024);
        assert_eq!(empty.finish(), Ok(()));
        let mut short_header = BoundedBodyPolicy::new(ContentCoding::Gzip, 1024);
        assert_eq!(
            short_header.begin_gzip_member(&[0x1f, 0x8b, 8]),
            Err(ContentCodingError::Truncated)
        );
    }

    #[test]
    fn gzip_member_headers_are_validated_fail_closed() {
        let mut bad_magic = gzip_member_header(0x00);
        bad_magic[0] = 0x2f;
        assert_eq!(
            gzip_member_header_len(&bad_magic),
            Err(ContentCodingError::Invalid {
                detail: "gzip member magic"
            })
        );
        let mut bad_method = gzip_member_header(0x00);
        bad_method[2] = 9;
        assert_eq!(
            gzip_member_header_len(&bad_method),
            Err(ContentCodingError::Invalid {
                detail: "gzip compression method"
            })
        );
        let mut reserved = gzip_member_header(0x00);
        reserved[3] = 0x20;
        assert_eq!(
            gzip_member_header_len(&reserved),
            Err(ContentCodingError::Invalid {
                detail: "reserved gzip flag bits"
            })
        );
        let named = gzip_member_header(0x08);
        assert_eq!(gzip_member_header_len(&named), Ok(Some(10 + 8)));
        let unterminated = {
            let mut header = gzip_member_header(0x08);
            header.pop();
            header
        };
        assert_eq!(
            gzip_member_header_len(&unterminated),
            Err(ContentCodingError::Truncated)
        );
        let full = gzip_member_header(0x1e);
        assert_eq!(gzip_member_header_len(&full), Ok(Some(10 + 6 + 8 + 8 + 2)));
        let mut short_extra = gzip_member_header(0x04);
        short_extra.truncate(12);
        assert_eq!(
            gzip_member_header_len(&short_extra),
            Err(ContentCodingError::Truncated)
        );
        assert_eq!(gzip_member_header_len(&[0x1f, 0x8b, 8]), Ok(None));
    }

    #[test]
    fn response_body_cap_and_content_length_precheck() {
        assert_eq!(MAX_RESPONSE_BODY_BYTES, 10 * 1024 * 1024);
        assert_eq!(DEFAULT_ACCEPT_ENCODING, "gzip, deflate");
        assert!(content_length_precheck_applies(200, "GET"));
        assert!(content_length_precheck_applies(404, "POST"));
        assert!(!content_length_precheck_applies(200, "HEAD"));
        assert!(!content_length_precheck_applies(200, "head"));
        assert!(!content_length_precheck_applies(100, "GET"));
        assert!(!content_length_precheck_applies(199, "GET"));
        assert!(!content_length_precheck_applies(204, "GET"));
        assert!(!content_length_precheck_applies(304, "GET"));
        assert_eq!(
            check_content_length(Some("10485761"), MAX_RESPONSE_BODY_BYTES, 200, "GET"),
            Err(ContentCodingError::BodyLimitExceeded {
                limit: MAX_RESPONSE_BODY_BYTES
            })
        );
        assert_eq!(
            check_content_length(Some("10485760"), MAX_RESPONSE_BODY_BYTES, 200, "GET"),
            Ok(())
        );
        assert_eq!(
            check_content_length(Some("10485761"), MAX_RESPONSE_BODY_BYTES, 204, "GET"),
            Ok(())
        );
        assert_eq!(
            check_content_length(Some("10485761"), MAX_RESPONSE_BODY_BYTES, 304, "GET"),
            Ok(())
        );
        assert_eq!(
            check_content_length(Some("10485761"), MAX_RESPONSE_BODY_BYTES, 100, "GET"),
            Ok(())
        );
        assert_eq!(
            check_content_length(Some("10485761"), MAX_RESPONSE_BODY_BYTES, 200, "HEAD"),
            Ok(())
        );
        assert_eq!(
            check_content_length(Some("not-a-number"), MAX_RESPONSE_BODY_BYTES, 200, "GET"),
            Ok(())
        );
        assert_eq!(
            check_content_length(None, MAX_RESPONSE_BODY_BYTES, 200, "GET"),
            Ok(())
        );
    }

    #[test]
    fn content_type_parameters_are_accepted_and_parsed() {
        assert_eq!(
            content_type_media_type("application/json; charset=utf-8"),
            "application/json"
        );
        assert_eq!(content_type_media_type("  text/plain "), "text/plain");
        assert_eq!(
            content_type_media_type("application/json"),
            "application/json"
        );
        assert!(content_type_has_parameters(
            "application/json; charset=utf-8"
        ));
        assert!(!content_type_has_parameters("application/json"));
        assert_eq!(
            content_type_charset("application/json; charset=utf-8"),
            Some("utf-8")
        );
        assert_eq!(
            content_type_charset("text/html; Charset=\"ISO-8859-1\""),
            Some("ISO-8859-1")
        );
        assert_eq!(content_type_charset("application/json"), None);
        assert_eq!(content_type_charset("application/json; boundary=xyz"), None);
    }

    #[test]
    fn charset_parsing_is_quoted_string_aware_and_fails_closed() {
        // A quoted `;` does not separate parameters and cannot smuggle a
        // charset out of a quoted value.
        assert_eq!(
            content_type_charset("text/html; boundary=\"; charset=utf-7; x=\""),
            None
        );
        // Quoted-pairs keep their quoted string together across a `;`.
        assert_eq!(
            content_type_charset(
                "multipart/form-data; boundary=\"a\\\"b; charset=utf-8\"; charset=utf-8"
            ),
            Some("utf-8")
        );
        // An escape inside a quoted charset label is not a token.
        assert_eq!(
            content_type_charset("text/plain; charset=\"ut\\f-8\""),
            None
        );
        // Unclosed or stray quotes refuse the whole header.
        assert_eq!(content_type_charset("text/plain; charset=\"utf-8"), None);
        assert_eq!(
            content_type_charset("text/plain; boundary=\"x; charset=utf-8"),
            None
        );
        assert_eq!(content_type_charset("text/plain; boundary=x\"y; c=1"), None);
        assert_eq!(content_type_charset("text/plain; charset=\""), None);
        // Empty charset values are refused.
        assert_eq!(content_type_charset("text/plain; charset="), None);
        assert_eq!(content_type_charset("text/plain; charset=\"\""), None);
        // Duplicate charset parameters are refused, whichever copy wins.
        assert_eq!(
            content_type_charset("text/plain; charset=utf-8; charset=iso-8859-1"),
            None
        );
        assert_eq!(
            content_type_charset("text/plain; charset=utf-8; CHARSET=UTF-8"),
            None
        );
        // Unsafe or unknown labels are refused.
        assert_eq!(content_type_charset("text/plain; charset=utf-7"), None);
        assert_eq!(content_type_charset("text/plain; charset=bogus"), None);
        assert_eq!(content_type_charset("text/plain; charset=UTF-7"), None);
        assert_eq!(content_type_charset("text/plain; charset=ut\\f-8"), None);
        // Malformed parameter names refuse the header.
        assert_eq!(content_type_charset("text/plain; bogus name=1; c=2"), None);
        assert_eq!(content_type_charset("text/plain; =utf-8"), None);
    }

    #[test]
    fn charset_labels_admit_only_safe_ascii_encodings() {
        for label in [
            "utf-8",
            "UTF-8",
            "us-ascii",
            "ascii",
            "iso-8859-1",
            "ISO-8859-1",
            "latin1",
            "latin-1",
            "windows-1252",
            "cp1252",
        ] {
            assert_eq!(
                content_type_charset(&format!("text/plain; charset={label}")),
                Some(label),
                "{label}"
            );
            assert_eq!(
                content_type_charset(&format!("text/plain; charset=\"{label}\"")),
                Some(label),
                "{label}"
            );
        }
    }

    #[test]
    fn default_policy_wires_the_production_body_limit() {
        let mut policy = BoundedBodyPolicy::default();
        assert_eq!(
            policy.record_input(&vec![0u8; MAX_RESPONSE_BODY_BYTES + ENCODING_SLACK_BYTES]),
            Ok(())
        );
        assert_eq!(
            policy.record_input(&[0]),
            Err(ContentCodingError::BodyLimitExceeded {
                limit: MAX_RESPONSE_BODY_BYTES
            })
        );
        // The default coding is gzip: nonzero padding after a member is junk.
        let mut fresh = BoundedBodyPolicy::default();
        assert_eq!(
            fresh.end_member(&[1]),
            Err(ContentCodingError::Invalid {
                detail: "junk after a member"
            })
        );
    }

    #[test]
    fn default_accept_encoding_codings_are_each_admitted() {
        for coding in DEFAULT_ACCEPT_ENCODING.split(',') {
            assert!(
                matches!(ContentCoding::parse_header(coding), Ok(Some(_))),
                "{coding}"
            );
        }
        assert_eq!(
            ContentCoding::parse_header(DEFAULT_ACCEPT_ENCODING),
            Err(ContentCodingError::StackedEncodings)
        );
    }

    #[test]
    fn malformed_request_urls_are_refused_as_values() {
        let parsed = validate_request_url("https://example.com/path?q=1").unwrap();
        assert_eq!(parsed.host_str(), Some("example.com"));
        assert_eq!(
            validate_request_url("  http://127.0.0.1:8080/x  ")
                .unwrap()
                .scheme(),
            "http"
        );
        assert_eq!(
            validate_request_url("not a url"),
            Err(RequestUrlError::Malformed)
        );
        assert_eq!(
            validate_request_url("https://"),
            Err(RequestUrlError::Malformed)
        );
        assert_eq!(
            validate_request_url("ftp://example.com/f"),
            Err(RequestUrlError::UnsupportedScheme)
        );
        assert_eq!(
            validate_request_url("file:///etc/passwd"),
            Err(RequestUrlError::UnsupportedScheme)
        );
        assert_eq!(
            validate_request_url("mailto:alice@example.com"),
            Err(RequestUrlError::UnsupportedScheme)
        );
    }
}
