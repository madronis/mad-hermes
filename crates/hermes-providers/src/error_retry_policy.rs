//! Retry, fallback, and user-facing summaries for provider failures.
//!
//! A server's no-replay directive never disables configured fallback. TLS
//! certificate failures fail fast on both initial requests and stream
//! reconnects, while errors returned by an already-reached gateway keep their
//! original status and upstream text.
#![forbid(unsafe_code)]

use serde_json::Value;

/// Recovery class assigned to a provider failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RetryReason {
    /// The provider is temporarily overloaded.
    Overloaded,
    /// A generic server failure.
    ServerError,
    /// A transport or response deadline expired.
    Timeout,
    /// The failure has no more specific classification.
    Unknown,
    /// Rate limiting requires rotation or a reset wait.
    RateLimit,
    /// Credential rotation changes the next request.
    Rotation,
    /// Context compression changes the next request.
    Compression,
    /// TLS certificate verification failed permanently.
    TlsCertificate,
}
/// Whether a provider or profile hook owns custom fallback policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PolicyOrigin {
    /// Use the standard fallback chain.
    Standard,
    /// Preserve a provider plugin's fallback decision.
    Plugin,
    /// Preserve a provider profile's fallback decision.
    Profile,
}
/// Retry and fallback decision for one provider attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryVerdict {
    /// Whether the identical request may be replayed.
    pub retry: bool,
    /// Whether the configured fallback provider may be attempted.
    pub fallback: bool,
    /// The stable recovery classification.
    pub reason: RetryReason,
}
impl RetryVerdict {
    /// Construct a retryable overloaded verdict, such as for HTTP 503 or 529.
    #[must_use]
    pub const fn overloaded() -> Self {
        Self {
            retry: true,
            fallback: true,
            reason: RetryReason::Overloaded,
        }
    }
    fn replay_only(self) -> bool {
        matches!(
            self.reason,
            RetryReason::Overloaded
                | RetryReason::ServerError
                | RetryReason::Timeout
                | RetryReason::Unknown
        )
    }
}
/// Honor an exact, case-insensitive `x-should-retry: false` value.
#[must_use]
pub fn header_forbids_retry(value: Option<&str>) -> bool {
    value.is_some_and(|value| value.trim().eq_ignore_ascii_case("false"))
}
/// Apply the server's no-replay directive without losing provider fallback.
/// Only replay-only verdicts change; rate-limit, rotation, and compression
/// recovery already change the next request and therefore remain intact.
#[must_use]
pub fn apply_no_retry_policy(
    mut verdict: RetryVerdict,
    should_retry_header: Option<&str>,
    origin: PolicyOrigin,
) -> RetryVerdict {
    if header_forbids_retry(should_retry_header) && verdict.replay_only() {
        verdict.retry = false;
        verdict.reason = RetryReason::ServerError;
        if origin == PolicyOrigin::Standard {
            verdict.fallback = true;
        }
    }
    verdict
}
/// Whether a streaming 5xx failure may use the one-shot unmask replay probe.
#[must_use]
pub fn allow_unmask_probe(
    status: Option<u16>,
    deltas_sent: bool,
    should_retry_header: Option<&str>,
) -> bool {
    status.is_some_and(|status| status >= 500)
        && !deltas_sent
        && !header_forbids_retry(should_retry_header)
}
fn has_marker(text: &str, markers: &[&str]) -> bool {
    let lowered = text.to_ascii_lowercase();
    markers.iter().any(|marker| lowered.contains(marker))
}
/// Recognize certificate verification failures anywhere in an SDK cause chain.
#[must_use]
pub fn is_tls_certificate_failure(causes: &[&str]) -> bool {
    causes.iter().any(|cause| {
        has_marker(
            cause,
            &[
                "certificate verify failed",
                "certificate_verify_failed",
                "invalid peer certificate",
                "unknownissuer",
                "certificate expired",
                "notvalidforname",
                "badsignature",
                "invalidcertificate",
                "certexpired",
                "unknown issuer",
                "self-signed",
                "self signed certificate",
                "hostname mismatch",
                "permitted subtree violation",
                "handshake failure",
            ],
        )
    })
}
/// A dropped stream may reconnect only when its cause is not a bad certificate.
#[must_use]
pub fn may_reconnect_stream(causes: &[&str]) -> bool {
    !is_tls_certificate_failure(causes)
}
/// Return a permanent TLS verdict when any wrapped cause verifies as a TLS
/// certificate failure.
#[must_use]
pub fn tls_failure_verdict(causes: &[&str]) -> Option<RetryVerdict> {
    is_tls_certificate_failure(causes).then_some(RetryVerdict {
        retry: false,
        fallback: true,
        reason: RetryReason::TlsCertificate,
    })
}
fn tls_detail(cause: &str) -> Option<&str> {
    let lower = cause.to_ascii_lowercase();
    let start = lower.find("certificate verify failed:")? + "certificate verify failed:".len();
    let detail = cause.get(start..)?.split("(_ssl.c").next()?.trim();
    (!detail.is_empty()).then_some(detail)
}
/// Summarize a provider failure, distinguishing local connect failures from
/// errors that an HTTP gateway or an in-stream upstream frame actually returned.
///
/// An OpenRouter "Provider returned error" body names the upstream provider
/// and its own reason instead of the wrapper's bare message.
#[must_use]
pub fn summarize_provider_error(
    endpoint: &str,
    status: Option<u16>,
    upstream_body: Option<&str>,
    causes: &[&str],
) -> String {
    let upstream = upstream_body.and_then(openrouter_upstream_body);
    if let Some(status) = status {
        let detail = upstream
            .as_deref()
            .or(upstream_body)
            .unwrap_or("provider request failed");
        return format!("HTTP {status}: {detail}");
    }
    if let Some(upstream) = upstream {
        return upstream;
    }
    if let Some(body) = upstream_body {
        return body.to_owned();
    }
    for cause in causes {
        if has_marker(
            cause,
            &[
                "temporary failure in name resolution",
                "network is unreachable",
            ],
        ) {
            return "Hermes can't reach the model provider. You may be offline. \
                    Check your internet connection and try again."
                .to_owned();
        }
        if is_tls_certificate_failure(&[*cause]) {
            return tls_detail(cause).map_or_else(
                || format!("TLS certificate verification failed for {endpoint}"),
                |detail| format!("TLS certificate verification failed for {endpoint} ({detail})"),
            );
        }
        if has_marker(
            cause,
            &["connection refused", "actively refused", "winerror 10061"],
        ) {
            return format!(
                "Couldn't connect to {endpoint} (connection refused). Check that the model \
                 server, and your proxy if you use one, is running."
            );
        }
        if has_marker(cause, &["no route to host", "host is unreachable"]) {
            return format!(
                "Couldn't reach {endpoint} (no route to host). Check the URL, your network, \
                 or proxy."
            );
        }
    }
    causes.first().map_or_else(
        || "Connection error.".to_owned(),
        |cause| (*cause).to_owned(),
    )
}

/// The OpenRouter upstream provider and reason carried by a JSON error body.
fn openrouter_upstream_body(body: &str) -> Option<String> {
    let parsed: Value = serde_json::from_str(body).ok()?;
    let error = parsed
        .get("error")
        .filter(|nested| nested.is_object())
        .unwrap_or(&parsed);
    crate::provider_discovery_and_errors::openrouter_upstream_text(error)
}
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    #[test]
    fn no_retry_stops_replay_but_preserves_fallback_and_special_recovery() {
        for origin in [PolicyOrigin::Plugin, PolicyOrigin::Profile] {
            let mut hooked = RetryVerdict::overloaded();
            hooked.fallback = false;
            let verdict = apply_no_retry_policy(hooked, Some(" FALSE "), origin);
            assert!(!verdict.retry && !verdict.fallback);
            assert_eq!(verdict.reason, RetryReason::ServerError);
        }
        let standard = apply_no_retry_policy(
            RetryVerdict::overloaded(),
            Some("false"),
            PolicyOrigin::Standard,
        );
        assert!(!standard.retry && standard.fallback);
        assert!(
            apply_no_retry_policy(
                RetryVerdict::overloaded(),
                Some("true"),
                PolicyOrigin::Standard
            )
            .retry
        );
        assert!(!allow_unmask_probe(Some(503), false, Some("false")));
        assert!(allow_unmask_probe(Some(503), false, None));
        for reason in [
            RetryReason::RateLimit,
            RetryReason::Rotation,
            RetryReason::Compression,
        ] {
            let verdict = RetryVerdict {
                retry: true,
                fallback: true,
                reason,
            };
            assert_eq!(
                apply_no_retry_policy(verdict, Some("false"), PolicyOrigin::Standard),
                verdict
            );
        }
    }
    #[test]
    fn wrapped_tls_failures_fail_fast_including_stream_reconnects() {
        let causes = [
            "Connection error.",
            "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed: self-signed certificate (_ssl.c:1082)",
        ];
        assert_eq!(
            tls_failure_verdict(&causes).map(|verdict| verdict.reason),
            Some(RetryReason::TlsCertificate)
        );
        assert!(!may_reconnect_stream(&causes));
        assert!(may_reconnect_stream(&["Connection reset by peer"]));
    }
    #[test]
    fn rustls_webpki_and_native_tls_certificate_errors_fail_fast() {
        for cause in [
            "rustls: invalid peer certificate: UnknownIssuer",
            "webpki: CertExpired",
            "certificate expired",
            "webpki: NotValidForName",
            "webpki: BadSignature",
            "rustls: InvalidCertificate",
            "native-tls: certificate has an unknown issuer",
            "native-tls: self-signed certificate in chain",
            "TLS handshake failure",
        ] {
            assert!(is_tls_certificate_failure(&[cause]), "{cause}");
            assert!(!may_reconnect_stream(&[cause]), "{cause}");
        }
    }
    #[test]
    fn summaries_name_connect_failures_and_preserve_gateway_messages() {
        let tls = summarize_provider_error(
            "127.0.0.1:8443",
            None,
            None,
            &["certificate verify failed: permitted subtree violation (_ssl.c:1)"],
        );
        assert!(tls.contains("127.0.0.1:8443") && tls.contains("permitted subtree violation"));
        let refused = summarize_provider_error(
            "127.0.0.1:8080",
            None,
            None,
            &["[Errno 111] Connection refused"],
        );
        assert!(refused.contains("connection refused") && refused.contains("proxy"));
        assert_eq!(
            summarize_provider_error(
                "gateway:8080",
                Some(502),
                Some("connection refused to upstream"),
                &[]
            ),
            "HTTP 502: connection refused to upstream"
        );
        assert_eq!(
            summarize_provider_error("gateway", None, Some("upstream exploded"), &[]),
            "upstream exploded"
        );
    }

    #[test]
    fn summaries_name_the_openrouter_upstream_provider_and_reason() {
        let body = r#"{"error":{"message":"Provider returned error","metadata":{"provider_name":"upstream-provider/model-a","raw":"{\"error\":{\"message\":\"upstream is overloaded\"}}"}}}"#;
        let summary = summarize_provider_error("gateway", Some(502), Some(body), &[]);
        assert!(summary.starts_with("HTTP 502: "), "{summary}");
        assert!(summary.contains("upstream-provider/model-a"), "{summary}");
        assert!(summary.contains("upstream is overloaded"), "{summary}");
        let plain = summarize_provider_error(
            "gateway",
            Some(502),
            Some("connection refused to upstream"),
            &[],
        );
        assert_eq!(plain, "HTTP 502: connection refused to upstream");
    }
}
