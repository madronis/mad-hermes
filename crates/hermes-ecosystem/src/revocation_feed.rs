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

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock, Weak};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use hermes_security::Redactor;
use hermes_skills::revoked;

use crate::support::http_get_bounded_with_policy;

fn normalized_lock_key(home: &Path) -> PathBuf {
    if let Ok(canon) = std::fs::canonicalize(home) {
        return canon;
    }
    if let (Some(parent), Some(name)) = (home.parent(), home.file_name())
        && let Ok(canon_parent) = std::fs::canonicalize(parent)
    {
        return canon_parent.join(name);
    }
    home.to_path_buf()
}

fn revocation_refresh_lock_for(home: &Path) -> Arc<tokio::sync::Mutex<()>> {
    static LOCKS: OnceLock<std::sync::Mutex<HashMap<PathBuf, Weak<tokio::sync::Mutex<()>>>>> =
        OnceLock::new();
    let key = normalized_lock_key(home);
    let table = LOCKS.get_or_init(|| std::sync::Mutex::new(HashMap::new()));
    let mut guard = table
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    guard.retain(|_, weak| weak.strong_count() > 0);
    if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
        return existing;
    }
    let lock = Arc::new(tokio::sync::Mutex::new(()));
    guard.insert(key, Arc::downgrade(&lock));
    lock
}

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
    let allow_private = policy.allow_private;
    let require_https = policy.require_https;
    let refresh_lock = revocation_refresh_lock_for(home);
    refresh_revocations_from_with(
        home,
        policy,
        urls,
        &refresh_lock,
        move |url, timeout| async move {
            http_get_bounded_with_policy(
                &url,
                allow_private,
                timeout.as_secs().max(1),
                MAX_REVOCATION_FEED_BYTES,
                require_https,
            )
            .await
        },
    )
    .await
}

async fn refresh_revocations_from_with<F, Fut>(
    home: &Path,
    policy: RevocationRefreshPolicy,
    urls: &[&str],
    refresh_lock: &tokio::sync::Mutex<()>,
    download: F,
) -> RevocationRefresh
where
    F: FnMut(String, Duration) -> Fut + Send,
    Fut: std::future::Future<Output = hermes_core::HermesResult<Vec<u8>>> + Send,
{
    let deadline = tokio::time::Instant::now() + policy.timeout;
    let Ok(first_guard) = refresh_lock.try_lock() else {
        let Ok(_waited_guard) = tokio::time::timeout_at(deadline, refresh_lock.lock()).await else {
            return RevocationRefresh::Unavailable {
                reason: "refresh lock wait exhausted the download deadline".to_owned(),
            };
        };
        return download_after_wait(home, policy, urls, deadline, download, true).await;
    };
    let _refresh_guard = first_guard;
    download_after_wait(home, policy, urls, deadline, download, false).await
}

async fn download_after_wait<F, Fut>(
    home: &Path,
    policy: RevocationRefreshPolicy,
    urls: &[&str],
    deadline: tokio::time::Instant,
    mut download: F,
    waited: bool,
) -> RevocationRefresh
where
    F: FnMut(String, Duration) -> Fut + Send,
    Fut: std::future::Future<Output = hermes_core::HermesResult<Vec<u8>>> + Send,
{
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
    if deadline <= tokio::time::Instant::now() {
        return RevocationRefresh::Unavailable {
            reason: "no time left to download the revoked skills list".to_owned(),
        };
    }
    let mut reasons: Vec<String> = Vec::new();
    let mut shortened_timeout = false;
    for url in urls {
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            reasons.push(format!("{url}: no time left for another URL"));
            shortened_timeout = waited;
            break;
        }
        let fetch = download((*url).to_owned(), remaining);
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
            Ok(Err(error)) => {
                let timed_out = is_timeout_error(&error);
                reasons.push(Redactor::redact_text(&format!("{url}: {error}"), None));
                if timed_out {
                    shortened_timeout = waited;
                    break;
                }
            }
            Err(_) => {
                reasons.push(format!(
                    "{url}: no answer within the shared refresh deadline"
                ));
                shortened_timeout = waited;
                break;
            }
        }
    }
    if !shortened_timeout {
        mark_failure(home);
    }
    RevocationRefresh::Unavailable {
        reason: reasons.join("; "),
    }
}

fn is_timeout_error(error: &hermes_core::HermesError) -> bool {
    if matches!(error, hermes_core::HermesError::Timeout(_)) {
        return true;
    }
    let description = error.to_string().to_ascii_lowercase();
    description.contains("timed out") || description.contains("timeout")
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

/// Record the retry-backoff stamp for one home.
///
/// The marker is written through [`crate::support::atomic_write_private`], which
/// refuses a symlinked target, creates the private parent directory, writes an
/// owner-only temporary file, and renames it into place. A raw `fs::write` would
/// follow a planted symlink and could leave a torn stamp that a concurrent
/// refresh reads as a different backoff.
fn mark_failure(home: &Path) {
    let marker = failure_marker_path(home);
    let stamp = unix_now_secs().to_string();
    let _ = crate::support::atomic_write_private(&marker, stamp.as_bytes());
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
        mark_failure, refresh_revocations_from,
    };

    #[test]
    fn failure_marker_is_written_atomically_and_privately() {
        let home = tempdir().unwrap();
        mark_failure(home.path());

        let marker = failure_marker_path(home.path());
        assert!(marker.is_file());
        let stamp = std::fs::read_to_string(&marker).unwrap();
        assert!(stamp.parse::<u64>().is_ok(), "unexpected stamp: {stamp}");

        let parent = marker.parent().unwrap();
        assert!(std::fs::read_dir(parent).unwrap().all(|entry| {
            let name = entry.unwrap().file_name();
            !name.to_string_lossy().contains(".tmp.")
        }));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mode = std::fs::metadata(&marker).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, 0o600, "marker mode {mode:o} is not private");
            let parent_mode = std::fs::metadata(parent).unwrap().permissions().mode();
            assert_eq!(
                parent_mode & 0o777,
                0o700,
                "marker directory mode {parent_mode:o} is not private"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn failure_marker_never_follows_a_planted_symlink() {
        use std::os::unix::fs::symlink;

        let home = tempdir().unwrap();
        let marker = failure_marker_path(home.path());
        std::fs::create_dir_all(marker.parent().unwrap()).unwrap();
        let target = home.path().join("outside.txt");
        std::fs::write(&target, b"untouched").unwrap();
        symlink(&target, &marker).unwrap();

        mark_failure(home.path());

        assert_eq!(std::fs::read(&target).unwrap(), b"untouched");
        assert!(
            std::fs::symlink_metadata(&marker)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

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
        assert!(Instant::now().duration_since(started) < Duration::from_secs(3));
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

    #[tokio::test(start_paused = true)]
    async fn lock_wait_and_download_share_one_controlled_deadline() {
        let home = tempdir().unwrap();
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let guard = lock.lock().await;
        let budgets = Arc::new(std::sync::Mutex::new(Vec::new()));
        let task_lock = Arc::clone(&lock);
        let task_home = home.path().to_path_buf();
        let recorded = Arc::clone(&budgets);
        let body = listed_feed();
        let refresh = tokio::spawn(async move {
            super::refresh_revocations_from_with(
                &task_home,
                policy(Duration::from_secs(10)),
                &["https://example.invalid/revoked.json"],
                &task_lock,
                move |_url, budget| {
                    recorded.lock().unwrap().push(budget);
                    let body = body.clone();
                    async move { Ok(body) }
                },
            )
            .await
        });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(7_500)).await;
        drop(guard);
        let outcome = refresh.await.unwrap();
        assert!(outcome.is_saved(), "{outcome:?}");
        assert_eq!(*budgets.lock().unwrap(), vec![Duration::from_millis(2_500)]);
    }

    #[tokio::test(start_paused = true)]
    async fn exhausting_the_lock_wait_skips_download_and_cooldown() {
        let home = tempdir().unwrap();
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let guard = lock.lock().await;
        let hits = Arc::new(AtomicUsize::new(0));
        let task_lock = Arc::clone(&lock);
        let task_home = home.path().to_path_buf();
        let task_hits = Arc::clone(&hits);
        let refresh = tokio::spawn(async move {
            super::refresh_revocations_from_with(
                &task_home,
                policy(Duration::from_secs(10)),
                &["https://example.invalid/revoked.json"],
                &task_lock,
                move |_url, _budget| {
                    task_hits.fetch_add(1, Ordering::SeqCst);
                    async { Ok(listed_feed()) }
                },
            )
            .await
        });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_secs(10)).await;
        let outcome = refresh.await.unwrap();
        assert!(matches!(outcome, RevocationRefresh::Unavailable { .. }));
        assert_eq!(hits.load(Ordering::SeqCst), 0);
        assert!(!failure_marker_path(home.path()).exists());
        drop(guard);
    }

    #[tokio::test(start_paused = true)]
    async fn wait_shortened_timeout_skips_cooldown_and_allows_immediate_retry() {
        let home = tempdir().unwrap();
        let lock = Arc::new(tokio::sync::Mutex::new(()));
        let guard = lock.lock().await;
        let budgets = Arc::new(std::sync::Mutex::new(Vec::new()));
        let task_lock = Arc::clone(&lock);
        let task_home = home.path().to_path_buf();
        let recorded = Arc::clone(&budgets);
        let refresh = tokio::spawn(async move {
            super::refresh_revocations_from_with(
                &task_home,
                policy(Duration::from_secs(10)),
                &["https://example.invalid/revoked.json"],
                &task_lock,
                move |_url, budget| {
                    recorded.lock().unwrap().push(budget);
                    async { std::future::pending::<hermes_core::HermesResult<Vec<u8>>>().await }
                },
            )
            .await
        });
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(9_500)).await;
        drop(guard);
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(500)).await;
        let outcome = refresh.await.unwrap();
        assert!(matches!(outcome, RevocationRefresh::Unavailable { .. }));
        assert_eq!(*budgets.lock().unwrap(), vec![Duration::from_millis(500)]);
        assert!(!failure_marker_path(home.path()).exists());

        let retry = super::refresh_revocations_from_with(
            home.path(),
            policy(Duration::from_secs(10)),
            &["https://example.invalid/revoked.json"],
            &lock,
            |_url, _budget| async { Ok(listed_feed()) },
        )
        .await;
        assert!(retry.is_saved(), "{retry:?}");
    }

    #[tokio::test(start_paused = true)]
    async fn full_timeout_and_non_timeout_after_wait_still_start_cooldown() {
        for timeout_after_wait in [false, true] {
            let home = tempdir().unwrap();
            let lock = Arc::new(tokio::sync::Mutex::new(()));
            let guard = if timeout_after_wait {
                Some(Arc::clone(&lock).lock_owned().await)
            } else {
                None
            };
            let task_lock = Arc::clone(&lock);
            let task_home = home.path().to_path_buf();
            let refresh = tokio::spawn(async move {
                super::refresh_revocations_from_with(
                    &task_home,
                    policy(Duration::from_secs(10)),
                    &["https://example.invalid/revoked.json"],
                    &task_lock,
                    move |_url, _budget| async move {
                        if timeout_after_wait {
                            Err(hermes_core::HermesError::Protocol(
                                "connection refused".to_owned(),
                            ))
                        } else {
                            std::future::pending::<hermes_core::HermesResult<Vec<u8>>>().await
                        }
                    },
                )
                .await
            });
            tokio::task::yield_now().await;
            if let Some(guard) = guard {
                tokio::time::advance(Duration::from_secs(4)).await;
                drop(guard);
                tokio::task::yield_now().await;
            } else {
                tokio::time::advance(Duration::from_secs(10)).await;
            }
            let outcome = refresh.await.unwrap();
            assert!(matches!(outcome, RevocationRefresh::Unavailable { .. }));
            assert!(failure_marker_path(home.path()).exists());
        }
    }
}
