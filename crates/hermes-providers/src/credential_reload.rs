//! Live credential sources used for one bounded retry after HTTP 401.
#![forbid(unsafe_code)]

use std::ffi::OsString;
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{
    FILE_BACKED_ENV_KEYS, HermesError, HermesResult, ScopeBoundSecretStore, SecretStore,
    read_file_backed_secret,
};
use hermes_security::Redactor;
use tokio::sync::watch;
use tokio::time::sleep;
use zeroize::Zeroizing;

use crate::types::ProviderError;

/// Bounds concurrent blocking credential reads across all reload sources.
///
/// A cancelled 401 retry cannot abort an in-flight blocking read, so unbounded
/// `spawn_blocking` calls on a stalled file or secret store could exhaust
/// Tokio's blocking pool. The permit is moved into the blocking closure and is
/// therefore held until the read actually returns, not merely until the caller
/// stops awaiting it.
static RELOAD_SEMAPHORE: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(32);

/// Asynchronous source of the current credential for one provider profile.
///
/// The interface deliberately carries only a secret and cannot change the
/// provider's validated HTTP route.
#[async_trait]
pub trait CredentialReload: fmt::Debug + Send + Sync {
    /// Read the latest value from the backing source.
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>>;
}

/// Live reload from a configured `<KEY>_FILE` mount.
#[derive(Clone)]
pub struct FileCredentialReload {
    path: PathBuf,
    key: String,
}

impl fmt::Debug for FileCredentialReload {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FileCredentialReload")
            .field("path", &self.path)
            .field("key", &self.key)
            .finish()
    }
}

impl FileCredentialReload {
    /// Configure a reload source without reading it until an HTTP 401 occurs.
    pub fn new(path: impl Into<PathBuf>, key: impl Into<String>) -> HermesResult<Self> {
        let path = path.into();
        let key = key.into();
        if path.as_os_str().is_empty() {
            return Err(HermesError::Validation(format!(
                "{key}_FILE must name a nonempty path"
            )));
        }
        if !FILE_BACKED_ENV_KEYS.contains(&key.as_str()) {
            return Err(HermesError::Validation(format!(
                "{key} is not registered for file-backed secrets"
            )));
        }
        Ok(Self { path, key })
    }

    /// Resolve `<KEY>_FILE` from the trusted launching process environment.
    pub fn from_env(key: &str) -> HermesResult<Option<Self>> {
        Self::from_env_lookup(key, |env_key| std::env::var_os(env_key))
    }

    pub(crate) fn from_env_lookup<F>(key: &str, lookup: F) -> HermesResult<Option<Self>>
    where
        F: Fn(&str) -> Option<OsString>,
    {
        let file_key = format!("{key}_FILE");
        let Some(path) = lookup(&file_key) else {
            return Ok(None);
        };
        Self::new(PathBuf::from(path), key).map(Some)
    }
}

#[async_trait]
impl CredentialReload for FileCredentialReload {
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
        let path = self.path.clone();
        let key = self.key.clone();
        let permit = RELOAD_SEMAPHORE
            .acquire()
            .await
            .map_err(|_| HermesError::Provider("credential reload semaphore closed".to_owned()))?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            read_file_backed_secret(&path, &key)
        })
        .await
        .map_err(|error| {
            HermesError::Provider(format!("credential reload worker failed: {error}"))
        })?
        .map(Some)
    }
}

/// Live reload through a store permanently bound to one secret scope.
#[derive(Debug, Clone)]
pub struct SecretStoreCredentialReload {
    store: ScopeBoundSecretStore,
    key: String,
}

impl SecretStoreCredentialReload {
    /// Configure `key` lookup in the supplied fixed scope.
    pub fn new(store: ScopeBoundSecretStore, key: impl Into<String>) -> Self {
        Self {
            store,
            key: key.into(),
        }
    }
}

#[async_trait]
impl CredentialReload for SecretStoreCredentialReload {
    async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
        let store = self.store.clone();
        let key = self.key.clone();
        let permit = RELOAD_SEMAPHORE
            .acquire()
            .await
            .map_err(|_| HermesError::Provider("credential reload semaphore closed".to_owned()))?;
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            store.get(&key)
        })
        .await
        .map_err(|error| {
            HermesError::Provider(format!("credential reload worker failed: {error}"))
        })?
    }
}

pub(crate) fn ensure_not_cancelled(
    cancel: Option<&watch::Receiver<bool>>,
) -> Result<(), ProviderError> {
    if cancel.is_some_and(|receiver| *receiver.borrow()) {
        Err(ProviderError::Cancelled(
            "provider turn cancelled before credential retry".to_owned(),
        ))
    } else {
        Ok(())
    }
}

pub(crate) async fn sleep_or_cancel(
    delay: Duration,
    cancel: Option<&watch::Receiver<bool>>,
) -> Result<(), ProviderError> {
    ensure_not_cancelled(cancel)?;
    let Some(cancel) = cancel else {
        sleep(delay).await;
        return Ok(());
    };
    let mut rx = cancel.clone();
    tokio::select! {
        biased;
        Ok(_) = rx.wait_for(|cancelled| *cancelled) => Err(ProviderError::Cancelled(
            "provider retry cancelled during backoff".to_owned(),
        )),
        () = sleep(delay) => ensure_not_cancelled(Some(cancel)),
    }
}

/// Marker prefix a reload source uses to report a terminal, structured refusal.
///
/// A reload source usually fails soft: a transient read miss keeps the original
/// authentication failure. Some failures are not transient, though - a borrowed
/// Claude Code login that cannot be renewed needs operator action, and hiding
/// its code behind a generic HTTP 401 strands the operator. The prefix carries
/// that verdict through the existing [`CredentialReload`] channel without
/// changing the trait.
pub(crate) const CREDENTIAL_RELOAD_REFUSAL_MARKER: &str = "credential_reload_refusal: ";

/// Builds the terminal refusal error a reload source returns when retrying
/// cannot help and the caller must see the structured reason.
pub(crate) fn credential_reload_refusal(code: &str, message: &str) -> HermesError {
    HermesError::Provider(format!(
        "{CREDENTIAL_RELOAD_REFUSAL_MARKER}{code}: {message}"
    ))
}

/// Extracts the structured refusal from a terminal reload error.
///
/// Returns `None` for ordinary provider errors, which keep the historical
/// fail-soft behavior.
pub(crate) fn terminal_credential_reload_refusal(error: &HermesError) -> Option<&str> {
    match error {
        HermesError::Provider(message) => message.strip_prefix(CREDENTIAL_RELOAD_REFUSAL_MARKER),
        _ => None,
    }
}

pub(crate) async fn reload_rotated_credential(
    reload: Option<&Arc<dyn CredentialReload>>,
    rejected: Option<&Zeroizing<String>>,
    cancel: Option<&watch::Receiver<bool>>,
) -> Result<Option<Zeroizing<String>>, ProviderError> {
    ensure_not_cancelled(cancel)?;
    let (Some(reload), Some(rejected)) = (reload, rejected) else {
        return Ok(None);
    };
    let reload_result = if let Some(cancel) = cancel {
        let mut rx = cancel.clone();
        tokio::select! {
            biased;
            Ok(_) = rx.wait_for(|cancelled| *cancelled) => {
                return Err(ProviderError::Cancelled(
                    "provider turn cancelled during credential reload".to_owned(),
                ));
            }
            result = reload.reload() => result,
        }
    } else {
        reload.reload().await
    };
    let fresh = match reload_result {
        Ok(fresh) => fresh,
        Err(error) => {
            // A terminal, structured refusal is not a transient miss:
            // propagate it so the caller sees the real code and the operator
            // action instead of a generic 401. Ordinary reload failures stay
            // fail-soft.
            if let Some(refusal) = terminal_credential_reload_refusal(&error) {
                tracing::warn!(
                    "live credential reload refused after HTTP 401; surfacing the structured \
                     refusal"
                );
                return Err(ProviderError::Auth(refusal.to_owned()));
            }
            tracing::warn!(
                "live credential reload failed after HTTP 401; preserving the authentication \
                 failure"
            );
            return Ok(None);
        }
    };
    ensure_not_cancelled(cancel)?;
    Ok(fresh.and_then(|value| {
        // File-backed and secret-store values commonly carry a trailing
        // newline. Trim boundary whitespace, then reject any control character
        // that survives (an embedded NUL, CR, LF, or tab is never valid inside
        // a bearer credential), and compare against the rejected value without
        // early-exit timing.
        let trimmed = value.trim();
        if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
            return None;
        }
        if Redactor::constant_time_eq(trimmed.as_bytes(), rejected.trim().as_bytes()) {
            return None;
        }
        Some(Zeroizing::new(trimmed.to_owned()))
    }))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[derive(Debug)]
    struct StaticReload;

    #[async_trait]
    impl CredentialReload for StaticReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new("rotated-test-credential".to_owned())))
        }
    }

    #[tokio::test]
    async fn dropped_false_cancel_sender_does_not_cancel_credential_reload() {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        drop(cancel_tx);
        let reload: Arc<dyn CredentialReload> = Arc::new(StaticReload);
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());

        let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), Some(&cancel_rx))
            .await
            .unwrap()
            .unwrap();

        assert_eq!(fresh.as_str(), "rotated-test-credential");
    }

    /// Returns the structured refusal the production Claude Code reload emits.
    #[derive(Debug)]
    struct RefusingReload;

    #[async_trait]
    impl CredentialReload for RefusingReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Err(credential_reload_refusal(
                crate::claude_code_auth::CLAUDE_CODE_REFRESH_BLOCKED_CODE,
                crate::claude_code_auth::CLAUDE_CODE_RENEWAL_MESSAGE,
            ))
        }
    }

    /// Returns an ordinary transient reload failure.
    #[derive(Debug)]
    struct BrokenReload;

    #[async_trait]
    impl CredentialReload for BrokenReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Err(HermesError::Provider(
                "the credential file is temporarily unreadable".to_owned(),
            ))
        }
    }

    #[tokio::test]
    async fn terminal_reload_refusal_propagates_while_transient_misses_stay_soft() {
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());

        let refusing: Arc<dyn CredentialReload> = Arc::new(RefusingReload);
        let error = reload_rotated_credential(Some(&refusing), Some(&rejected), None)
            .await
            .expect_err("a terminal refusal must not be swallowed");
        match error {
            ProviderError::Auth(message) => {
                assert!(message.contains("claude_code_refresh_blocked"), "{message}");
                assert!(
                    message.contains("Renew your login in Claude Code"),
                    "{message}"
                );
            }
            other => panic!("expected an auth refusal, got {other:?}"),
        }

        let broken: Arc<dyn CredentialReload> = Arc::new(BrokenReload);
        let fresh = reload_rotated_credential(Some(&broken), Some(&rejected), None)
            .await
            .expect("a transient reload miss stays fail-soft");
        assert!(fresh.is_none());
    }

    #[tokio::test]
    async fn marked_refusal_is_detected_only_for_the_marker_channel() {
        let refusal = credential_reload_refusal("some_code", "some operator action");
        assert_eq!(
            terminal_credential_reload_refusal(&refusal),
            Some("some_code: some operator action")
        );
        assert!(
            terminal_credential_reload_refusal(&HermesError::Provider("plain".to_owned()))
                .is_none()
        );
        assert!(
            terminal_credential_reload_refusal(&HermesError::Validation("x".to_owned())).is_none()
        );
    }

    #[tokio::test]
    async fn dropped_false_cancel_sender_does_not_cancel_retry_backoff() {
        let (cancel_tx, cancel_rx) = watch::channel(false);
        drop(cancel_tx);

        tokio::time::timeout(
            Duration::from_secs(1),
            sleep_or_cancel(Duration::ZERO, Some(&cancel_rx)),
        )
        .await
        .unwrap()
        .unwrap();
    }

    #[derive(Debug)]
    struct WhitespaceReload;

    #[async_trait]
    impl CredentialReload for WhitespaceReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new(" \t\r\n ".to_owned())))
        }
    }

    #[tokio::test]
    async fn whitespace_only_rotated_credential_is_rejected() {
        let reload: Arc<dyn CredentialReload> = Arc::new(WhitespaceReload);
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());

        let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), None)
            .await
            .unwrap();

        assert!(fresh.is_none());
    }

    #[derive(Debug)]
    struct FixedReload(&'static str);

    #[async_trait]
    impl CredentialReload for FixedReload {
        async fn reload(&self) -> HermesResult<Option<Zeroizing<String>>> {
            Ok(Some(Zeroizing::new(self.0.to_owned())))
        }
    }

    #[tokio::test]
    async fn malformed_rotated_credentials_are_rejected() {
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());
        for value in [
            " rejected-test-credential",
            "rejected-test-credential ",
            "rejected-test-credential\n",
            "rejected-test-credential\r",
            "fresh\ntoken",
            "fresh\rtoken",
            "fresh\ttoken",
            "fresh\0token",
            "  fresh\ntoken  ",
            "  fresh\0token  ",
            "  fresh\ttoken  ",
        ] {
            let reload: Arc<dyn CredentialReload> = Arc::new(FixedReload(value));
            let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), None)
                .await
                .unwrap();
            assert!(fresh.is_none(), "{value:?}");
        }
    }

    #[tokio::test]
    async fn surrounding_whitespace_is_trimmed_from_rotated_credential() {
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());
        for (value, expected) in [
            ("  fresh-test-credential  ", "fresh-test-credential"),
            ("\nfresh-test-credential\t", "fresh-test-credential"),
            ("fresh token ", "fresh token"),
        ] {
            let reload: Arc<dyn CredentialReload> = Arc::new(FixedReload(value));
            let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), None)
                .await
                .unwrap()
                .expect("trimmed fresh credential");
            assert_eq!(fresh.as_str(), expected, "{value:?}");
        }
    }

    #[tokio::test]
    async fn trimmed_rejected_credential_is_not_a_fresh_rotation() {
        let reload: Arc<dyn CredentialReload> = Arc::new(FixedReload("rejected-test-credential "));
        let rejected = Zeroizing::new(" rejected-test-credential".to_owned());

        let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), None)
            .await
            .unwrap();

        assert!(fresh.is_none());
    }

    #[tokio::test]
    async fn clean_rotated_credential_is_accepted() {
        let reload: Arc<dyn CredentialReload> = Arc::new(FixedReload("fresh-test-credential"));
        let rejected = Zeroizing::new("rejected-test-credential".to_owned());

        let fresh = reload_rotated_credential(Some(&reload), Some(&rejected), None)
            .await
            .unwrap()
            .expect("clean rotated credential");

        assert_eq!(fresh.as_str(), "fresh-test-credential");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn file_reload_refuses_symlinked_secret_file() {
        let directory = tempfile::tempdir().unwrap();
        let target = directory.path().join("target-secret");
        std::fs::write(&target, "rotated-test-credential\n").unwrap();
        let link = directory.path().join("linked-secret");
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let reload = FileCredentialReload::new(link, "OPENAI_API_KEY").unwrap();
        let result = reload.reload().await;
        let Err(error) = result else {
            panic!("symlinked secret file must be refused");
        };

        assert!(error.to_string().contains("symlink"), "{error}");
    }
}
