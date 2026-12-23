//! Bounded refresh of the published revoked skills list.
//!
//! The shipped list ([`hermes_skills::revoked`]) always applies, and every
//! install, update check and load works offline from it plus the last saved
//! online copy. This module only replaces that saved copy:
//!
//! - each download is SSRF-validated by the shared HTTP helper, capped at
//!   [`MAX_REVOCATION_FEED_BYTES`], required to answer inside the policy's
//!   wall-clock limit, and parsed with a UTF-8 BOM accepted;
//! - a payload that names no usable entry, is malformed, or is oversized is
//!   refused instead of replacing the saved copy, and so is one whose compact
//!   deduplicated saved form would exceed the cap;
//! - any failure leaves the shipped and saved lists untouched, returns
//!   [`RevocationRefresh::Unavailable`], and remembers the failure in a marker
//!   file so the next minute does not pay the timeout again;
//! - a saved copy younger than the policy's `max_age` makes no request.
//!
//! Nothing here is on the load path: a session never waits for the network. A
//! caller opts in ([`refresh_revocations`]) at an online command such as an
//! install.

use std::path::{Path, PathBuf};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_security::Redactor;
use hermes_skills::revoked;

use crate::support::http_get_bounded_with_policy;

/// Published copies of the revoked skills list, tried in order.
pub const LIVE_REVOCATION_URLS: [&str; 2] = [
    "https://hermes-assets.nousresearch.com/api/revoked-skills.json",
    "https://hermes-agent.nousresearch.com/docs/api/revoked-skills.json",
];

/// Maximum bytes accepted for a published revoked skills list (512 KiB).
pub const MAX_REVOCATION_FEED_BYTES: usize = revoked::MAX_REVOKED_FEED_BYTES;

/// Name of the per-home failure marker that holds the retry backoff.
pub const REVOCATION_FAILURE_MARKER: &str = "revoked-skills.failure";

/// The outcome of one bounded refresh attempt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RevocationRefresh {
    /// The saved copy was younger than the policy's `max_age`; no request was
    /// made.
    Fresh,
    /// The published list was fetched, validated and saved.
    Saved {
        /// The URL that answered.
        url: String,
        /// Number of usable entries saved.
        entries: usize,
    },
    /// Every URL failed or held an unusable payload. The shipped and saved
    /// lists still apply.
    Unavailable {
        /// What went wrong, with credential-bearing URL parts redacted.
        reason: String,
    },
}

impl RevocationRefresh {
    /// Whether the published list was saved.
    #[must_use]
    pub fn is_saved(&self) -> bool {
        matches!(self, Self::Saved { .. })
    }

    /// Whether the saved copy was already fresh.
    #[must_use]
    pub fn is_fresh(&self) -> bool {
        matches!(self, Self::Fresh)
    }
}

/// Bounds for one refresh attempt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RevocationRefreshPolicy {
    /// Allow private or loopback destinations (loopback tests only).
    pub allow_private: bool,
    /// Require HTTPS for every published URL.
    pub require_https: bool,
    /// How old a saved copy may be before a fetch is attempted.
    pub max_age: Duration,
    /// Wall-clock limit covering connect, redirects and the whole body.
    pub timeout: Duration,
}

impl Default for RevocationRefreshPolicy {
    fn default() -> Self {
        Self {
            allow_private: false,
            require_https: true,
            max_age: Duration::from_secs(revoked::REVOCATION_INSTALL_REFRESH_SECS),
            timeout: Duration::from_secs(revoked::REVOCATION_DOWNLOAD_TIMEOUT_SECS),
        }
    }
}

impl RevocationRefreshPolicy {
    /// Construct the default policy.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
}

/// The marker file recording that a refresh failed recently for `home`.
#[must_use]
pub fn failure_marker_path(home: &Path) -> PathBuf {
    home.join("cache").join(REVOCATION_FAILURE_MARKER)
}

/// Fetch the published list unless `home`'s saved copy is younger than the
/// policy's `max_age`, a recent failure is still backing off, the policy's
/// timeout expires first, or every URL holds an unusable payload.
///
/// Never returns an error: the shipped and saved lists always apply, so a
/// caller treats [`RevocationRefresh::Unavailable`] as "keep what we have".
pub async fn refresh_revocations(
    home: &Path,
    policy: RevocationRefreshPolicy,
) -> RevocationRefresh {
    refresh_revocations_from(home, policy, &LIVE_REVOCATION_URLS).await
}

/// [`refresh_revocations`] against explicit published URLs. Production passes
/// [`LIVE_REVOCATION_URLS`]; a test can pass a loopback server while every
/// bound (SSRF policy, size cap, wall-clock limit, validation) stays the same.
pub async fn refresh_revocations_from(
    home: &Path,
    policy: RevocationRefreshPolicy,
    urls: &[&str],
) -> RevocationRefresh {
    let saved = revoked::saved_feed_path(home);
    if revoked::feed_is_fresh(&saved, policy.max_age) {
        return RevocationRefresh::Fresh;
    }
    let marker = failure_marker_path(home);
    if revoked::feed_is_fresh(
        &marker,
        Duration::from_secs(revoked::REVOCATION_FAILURE_BACKOFF_SECS),
    ) {
        return RevocationRefresh::Unavailable {
            reason: format!(
                "a recent fetch failed; retrying in under {}s",
                revoked::REVOCATION_FAILURE_BACKOFF_SECS
            ),
        };
    }
    let timeout_secs = policy.timeout.as_secs().max(1);
    let deadline = Instant::now() + policy.timeout;
    let mut reasons: Vec<String> = Vec::new();
    for url in urls {
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            reasons.push(format!("{url}: no time left for another URL"));
            break;
        }
        let fetch = http_get_bounded_with_policy(
            url,
            policy.allow_private,
            timeout_secs,
            MAX_REVOCATION_FEED_BYTES,
            policy.require_https,
        );
        match tokio::time::timeout(remaining, fetch).await {
            Ok(Ok(bytes)) => match revoked::save_feed_bytes(home, &bytes) {
                Ok(entries) => {
                    clear_failure_marker(home);
                    return RevocationRefresh::Saved {
                        url: (*url).to_owned(),
                        entries,
                    };
                }
                Err(error) => reasons.push(Redactor::redact_text(&format!("{url}: {error}"), None)),
            },
            Ok(Err(error)) => reasons.push(Redactor::redact_text(&format!("{url}: {error}"), None)),
            Err(_) => reasons.push(format!(
                "{url}: no answer within {}s",
                policy.timeout.as_secs_f64()
            )),
        }
    }
    mark_failure(home);
    RevocationRefresh::Unavailable {
        reason: reasons.join("; "),
    }
}

/// Fetch with the production bounds: HTTPS, strict SSRF, ten seconds and the
/// shipped list's staleness window.
pub async fn refresh_revocations_default(home: &Path, allow_private: bool) -> RevocationRefresh {
    refresh_revocations(
        home,
        RevocationRefreshPolicy {
            allow_private,
            ..RevocationRefreshPolicy::default()
        },
    )
    .await
}

/// Seconds since the Unix epoch, saturating rather than panicking before it.
fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_secs())
}

fn mark_failure(home: &Path) {
    let marker = failure_marker_path(home);
    if let Some(parent) = marker.parent() {
        let _ = hermes_core::ensure_private_dir(parent);
    }
    let stamp = unix_now_secs().to_string();
    let _ = std::fs::write(&marker, stamp.as_bytes());
}

fn clear_failure_marker(home: &Path) {
    let _ = std::fs::remove_file(failure_marker_path(home));
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use axum::Router;
    use axum::extract::State;
    use axum::http::StatusCode;
    use axum::response::{IntoResponse, Response};
    use axum::routing::get;
    use serde_json::json;
    use tempfile::tempdir;

    use super::{
        MAX_REVOCATION_FEED_BYTES, RevocationRefresh, RevocationRefreshPolicy, failure_marker_path,
        refresh_revocations_from,
    };

    #[derive(Clone)]
    struct FeedState {
        body: Vec<u8>,
        hits: Arc<AtomicUsize>,
        delay: Option<Duration>,
    }

    async fn feed_response(State(state): State<FeedState>) -> Response {
        state.hits.fetch_add(1, Ordering::SeqCst);
        if let Some(delay) = state.delay {
            tokio::time::sleep(delay).await;
        }
        (StatusCode::OK, state.body).into_response()
    }

    async fn serve(body: Vec<u8>, delay: Option<Duration>) -> (String, Arc<AtomicUsize>) {
        let hits = Arc::new(AtomicUsize::new(0));
        let state = FeedState {
            body,
            hits: Arc::clone(&hits),
            delay,
        };
        let app = Router::new()
            .route("/revoked.json", get(feed_response))
            .with_state(state);
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        (format!("http://{address}/revoked.json"), hits)
    }

    fn policy(timeout: Duration) -> RevocationRefreshPolicy {
        RevocationRefreshPolicy {
            allow_private: true,
            require_https: false,
            max_age: Duration::ZERO,
            timeout,
        }
    }

    fn listed_feed() -> Vec<u8> {
        let document = json!({
            "revoked": [{
                "repo": "evil/pack",
                "reason": "December 2026 campaign review.",
                "date": "2026-12-23",
            }]
        });
        serde_json::to_vec(&document).unwrap()
    }

    #[tokio::test]
    async fn a_bom_prefixed_feed_is_saved_and_a_fresh_copy_makes_no_request() {
        let home = tempdir().unwrap();
        let mut body = vec![0xEF, 0xBB, 0xBF];
        body.extend_from_slice(&listed_feed());
        let (url, hits) = serve(body, None).await;

        let outcome =
            refresh_revocations_from(home.path(), policy(Duration::from_secs(2)), &[url.as_str()])
                .await;
        assert!(
            matches!(&outcome, RevocationRefresh::Saved { entries, .. } if *entries == 1),
            "{outcome:?}"
        );
        assert_eq!(hits.load(Ordering::SeqCst), 1);
        let saved = hermes_skills::revoked::read_feed_file(
            &hermes_skills::revoked::saved_feed_path(home.path()),
        );
        assert_eq!(saved.len(), 1);
        assert_eq!(saved[0].repo, "evil/pack");

        let fresh = refresh_revocations_from(
            home.path(),
            RevocationRefreshPolicy {
                max_age: Duration::from_secs(300),
                ..policy(Duration::from_secs(2))
            },
            &[url.as_str()],
        )
        .await;
        assert_eq!(fresh, RevocationRefresh::Fresh);
        assert_eq!(hits.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn an_unusable_payload_keeps_the_saved_copy_and_backs_off() {
        let home = tempdir().unwrap();
        let (good_url, good_hits) = serve(listed_feed(), None).await;
        let saved = refresh_revocations_from(
            home.path(),
            policy(Duration::from_secs(2)),
            &[good_url.as_str()],
        )
        .await;
        assert!(saved.is_saved());
        assert_eq!(good_hits.load(Ordering::SeqCst), 1);

        let (bad_url, bad_hits) = serve(b"{not json".to_vec(), None).await;
        let outcome = refresh_revocations_from(
            home.path(),
            policy(Duration::from_secs(2)),
            &[bad_url.as_str()],
        )
        .await;
        assert!(matches!(outcome, RevocationRefresh::Unavailable { .. }));
        assert_eq!(bad_hits.load(Ordering::SeqCst), 1);
        assert!(failure_marker_path(home.path()).is_file());
        let still_saved = hermes_skills::revoked::read_feed_file(
            &hermes_skills::revoked::saved_feed_path(home.path()),
        );
        assert!(still_saved.iter().any(|entry| entry.repo == "evil/pack"));

        let backed_off = refresh_revocations_from(
            home.path(),
            policy(Duration::from_secs(2)),
            &[bad_url.as_str()],
        )
        .await;
        assert!(matches!(
            &backed_off,
            RevocationRefresh::Unavailable { reason } if reason.contains("recent fetch failed")
        ));
        assert_eq!(bad_hits.load(Ordering::SeqCst), 1);

        let empty_url = serve(br#"{"revoked":[]}"#.to_vec(), None).await.0;
        std::fs::remove_file(failure_marker_path(home.path())).unwrap();
        let empty = refresh_revocations_from(
            home.path(),
            policy(Duration::from_secs(2)),
            &[empty_url.as_str()],
        )
        .await;
        assert!(matches!(empty, RevocationRefresh::Unavailable { .. }));
        assert!(
            hermes_skills::revoked::read_feed_file(&hermes_skills::revoked::saved_feed_path(
                home.path()
            ))
            .iter()
            .any(|entry| entry.repo == "evil/pack")
        );
    }

    #[tokio::test]
    async fn an_oversized_payload_is_refused() {
        let home = tempdir().unwrap();
        let (url, _hits) = serve(vec![b'x'; MAX_REVOCATION_FEED_BYTES + 16], None).await;
        let outcome =
            refresh_revocations_from(home.path(), policy(Duration::from_secs(2)), &[url.as_str()])
                .await;
        assert!(matches!(outcome, RevocationRefresh::Unavailable { .. }));
        assert!(!hermes_skills::revoked::saved_feed_path(home.path()).exists());
    }

    #[tokio::test]
    async fn a_stalled_body_does_not_hold_the_caller_past_the_limit() {
        let home = tempdir().unwrap();
        let (url, _hits) = serve(listed_feed(), Some(Duration::from_secs(5))).await;
        let started = Instant::now();
        let outcome = refresh_revocations_from(
            home.path(),
            policy(Duration::from_millis(150)),
            &[url.as_str()],
        )
        .await;
        assert!(Instant::now().duration_since(started) < Duration::from_secs(2));
        assert!(
            matches!(&outcome, RevocationRefresh::Unavailable { reason } if reason.contains("no answer")),
            "{outcome:?}"
        );
    }

    #[tokio::test]
    async fn a_private_destination_is_refused_unless_the_policy_allows_it() {
        let home = tempdir().unwrap();
        let (url, hits) = serve(listed_feed(), None).await;
        let outcome = refresh_revocations_from(
            home.path(),
            RevocationRefreshPolicy {
                allow_private: false,
                require_https: false,
                max_age: Duration::ZERO,
                timeout: Duration::from_secs(2),
            },
            &[url.as_str()],
        )
        .await;
        assert!(matches!(outcome, RevocationRefresh::Unavailable { .. }));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert!(!hermes_skills::revoked::saved_feed_path(home.path()).exists());
    }
}
