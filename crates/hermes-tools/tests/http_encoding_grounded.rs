#![forbid(unsafe_code)]
//! Deterministic integration tests for bounded HTTP encoding and request validation.

use hermes_tools::http_encoding::{
    BoundedBodyPolicy, ContentCoding, ContentCodingError, ENCODING_SLACK_BYTES, INFLATE_STEP_BYTES,
    RequestUrlError, check_content_length, content_length_precheck_applies, content_type_charset,
    content_type_has_parameters, content_type_media_type, validate_request_url,
};

#[test]
fn parses_only_single_supported_content_codings() {
    assert_eq!(ContentCoding::parse_header(""), Ok(None));
    assert_eq!(ContentCoding::parse_header(" identity "), Ok(None));
    assert_eq!(
        ContentCoding::parse_header("GZip"),
        Ok(Some(ContentCoding::Gzip))
    );
    assert_eq!(
        ContentCoding::parse_header("x-gzip"),
        Ok(Some(ContentCoding::Gzip))
    );
    assert_eq!(
        ContentCoding::parse_header("deflate"),
        Ok(Some(ContentCoding::Deflate))
    );
    assert_eq!(
        ContentCoding::parse_header("gzip, deflate"),
        Err(ContentCodingError::StackedEncodings)
    );
    assert_eq!(
        ContentCoding::parse_header("compress"),
        Err(ContentCodingError::UnsupportedEncoding)
    );
}

#[test]
fn enforces_input_output_and_piece_limits() {
    let mut policy = BoundedBodyPolicy::new(ContentCoding::Gzip, 4);
    assert_eq!(policy.record_input(&[1, 2, 3, 4]), Ok(()));
    assert_eq!(policy.record_output(&[5, 6, 7, 8]), Ok(()));
    assert_eq!(
        policy.record_output(&[9]),
        Err(ContentCodingError::BodyLimitExceeded { limit: 4 })
    );

    let oversized = vec![0_u8; INFLATE_STEP_BYTES + 1];
    assert_eq!(
        policy.record_output(&oversized),
        Err(ContentCodingError::OversizedPiece {
            step: INFLATE_STEP_BYTES
        })
    );

    let mut input_policy = BoundedBodyPolicy::new(ContentCoding::Deflate, 0);
    let excessive_input = vec![0_u8; ENCODING_SLACK_BYTES + 1];
    assert_eq!(
        input_policy.record_input(&excessive_input),
        Err(ContentCodingError::BodyLimitExceeded { limit: 0 })
    );
}

#[test]
fn validates_member_completion_truncation_and_padding() {
    let header = [0x1f, 0x8b, 8, 0, 0, 0, 0, 0, 0, 0];
    let mut gzip = BoundedBodyPolicy::new(ContentCoding::Gzip, 16);
    assert_eq!(gzip.record_input(&header), Ok(()));
    assert_eq!(gzip.finish(), Err(ContentCodingError::Truncated));
    assert_eq!(gzip.begin_gzip_member(&header), Ok(()));
    assert_eq!(gzip.end_member(&[0, 0]), Ok(()));
    assert_eq!(gzip.finish(), Ok(()));
    assert_eq!(
        gzip.end_member(&[1]),
        Err(ContentCodingError::Invalid {
            detail: "junk after a member"
        })
    );
    assert_eq!(
        gzip.begin_gzip_member(&header[..4]),
        Err(ContentCodingError::Truncated)
    );

    let mut deflate = BoundedBodyPolicy::new(ContentCoding::Deflate, 16);
    assert_eq!(
        deflate.end_member(&[0]),
        Err(ContentCodingError::Invalid {
            detail: "junk after a member"
        })
    );
}

#[test]
fn applies_content_length_precheck_only_to_body_bearing_responses() {
    assert!(content_length_precheck_applies(200, "GET"));
    assert!(!content_length_precheck_applies(200, "HEAD"));
    assert!(!content_length_precheck_applies(199, "GET"));
    assert!(!content_length_precheck_applies(204, "GET"));
    assert!(!content_length_precheck_applies(304, "GET"));
    assert_eq!(
        check_content_length(Some(" 11 "), 10, 200, "GET"),
        Err(ContentCodingError::BodyLimitExceeded { limit: 10 })
    );
    assert_eq!(check_content_length(Some("11"), 10, 200, "HEAD"), Ok(()));
    assert_eq!(
        check_content_length(Some("invalid"), 10, 200, "GET"),
        Ok(())
    );
    assert_eq!(check_content_length(None, 10, 200, "GET"), Ok(()));
}

#[test]
fn parses_content_type_parameters_and_safe_charsets() {
    let header = "application/json; charset=utf-8";
    assert_eq!(content_type_media_type(header), "application/json");
    assert!(content_type_has_parameters(header));
    assert!(!content_type_has_parameters("text/plain"));
    assert_eq!(content_type_charset(header), Some("utf-8"));
    assert_eq!(
        content_type_charset("text/plain; charset=\"UTF-8\""),
        Some("UTF-8")
    );
    assert_eq!(
        content_type_charset("text/plain; note=\"a;b\"; charset=us-ascii"),
        Some("us-ascii")
    );
    assert_eq!(content_type_charset("text/plain; charset=utf-7"), None);
    assert_eq!(content_type_charset("text/plain; charset="), None);
    assert_eq!(
        content_type_charset("text/plain; charset=utf-8; charset=ascii"),
        None
    );
    assert_eq!(content_type_charset("text/plain; charset=\"utf-8"), None);
}

#[test]
fn admits_http_hosts_and_rejects_invalid_request_urls() {
    let http = validate_request_url(" http://api.example.invalid/path ");
    assert!(http.is_ok());
    let https = validate_request_url("https://example.invalid/resource");
    assert!(https.is_ok());
    assert_eq!(
        validate_request_url("not a url"),
        Err(RequestUrlError::Malformed)
    );
    assert_eq!(
        validate_request_url("ftp://example.invalid/file"),
        Err(RequestUrlError::UnsupportedScheme)
    );
    assert!(matches!(
        validate_request_url("http://"),
        Err(RequestUrlError::Malformed | RequestUrlError::MissingHost)
    ));
}
