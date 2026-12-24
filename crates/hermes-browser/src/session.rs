//! Named, session-scoped browser tab tracking and transport lifecycle.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{Arc, Mutex as StdMutex};
use std::time::{Duration, Instant};

use futures_util::future::join_all;
use hermes_core::{HermesError, HermesResult};
use hermes_security::Redactor;
use serde::{Deserialize, Serialize};
use time::OffsetDateTime;
use tokio::sync::RwLock;
use url::Url;

use crate::cdp::CDP_CLOSE_TIMEOUT;
use crate::{CdpTransport, DialogRegistry};

/// Smallest accepted viewport width or height.
pub const MIN_VIEWPORT_DIMENSION: u32 = 1;
/// Largest accepted viewport width or height.
pub const MAX_VIEWPORT_DIMENSION: u32 = 8_192;
/// Default idle lifetime for an untouched browser tab.
pub const DEFAULT_SESSION_IDLE_TTL: Duration = Duration::from_mins(30);
/// Default maximum number of simultaneously open sessions and tabs.
pub const DEFAULT_MAX_SESSIONS: usize = 64;
/// Default maximum number of active tabs within one session namespace.
pub const DEFAULT_MAX_TABS_PER_SESSION: usize = 8;
/// Default maximum number of URLs retained per tab.
pub const DEFAULT_MAX_URL_HISTORY: usize = 100;
/// Maximum UTF-8 byte length of one URL retained in navigation history.
pub const MAX_HISTORY_URL_BYTES: usize = 4_096;
/// Maximum UTF-8 byte length of stored titles and dialog text fields.
pub const MAX_SESSION_TEXT_BYTES: usize = 4_096;
/// Maximum input scanned while redacting one session text field or history URL.
const MAX_REDACTION_INPUT_BYTES: usize = 64 * 1024;

/// Bounded browser or desktop viewport dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Viewport {
    /// Width in CSS pixels.
    pub width: u32,
    /// Height in CSS pixels.
    pub height: u32,
}

#[derive(Deserialize)]
struct ViewportFields {
    width: u32,
    height: u32,
}

impl<'de> Deserialize<'de> for Viewport {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let fields = ViewportFields::deserialize(deserializer)?;
        Self::new(fields.width, fields.height).map_err(serde::de::Error::custom)
    }
}

impl Viewport {
    /// Construct dimensions within the inclusive `1..=8192` bounds.
    pub fn new(width: u32, height: u32) -> HermesResult<Self> {
        if !(MIN_VIEWPORT_DIMENSION..=MAX_VIEWPORT_DIMENSION).contains(&width)
            || !(MIN_VIEWPORT_DIMENSION..=MAX_VIEWPORT_DIMENSION).contains(&height)
        {
            return Err(HermesError::Validation(format!(
                "viewport dimensions {width}x{height} exceed the supported 1..=8192 bounds"
            )));
        }
        Ok(Self { width, height })
    }

    /// Whether finite coordinates identify a pixel inside this viewport.
    #[must_use]
    pub fn contains(self, x: f64, y: f64) -> bool {
        x.is_finite()
            && y.is_finite()
            && x >= 0.0
            && y >= 0.0
            && x < f64::from(self.width)
            && y < f64::from(self.height)
    }
}

impl Default for Viewport {
    fn default() -> Self {
        Self {
            width: 1_280,
            height: 720,
        }
    }
}

/// Observable JavaScript dialog state for a browser tab.
///
/// Text fields are redacted and byte-bounded before they are stored, and the
/// same redaction is re-applied on deserialization and serialization so
/// credential shapes, URL userinfo, query parameters, and fragments can never
/// reach stored or serialized session metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Default)]
pub struct DialogState {
    /// Whether an alert, confirmation, prompt, or before-unload dialog is open.
    pub open: bool,
    /// CDP dialog kind when known, redacted like the other text fields.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub kind: Option<String>,
    /// Redacted dialog message when known.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub message: Option<String>,
    /// Redacted initial prompt value when known.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub default_prompt: Option<String>,
}

#[derive(Deserialize)]
struct DialogStateFields {
    open: bool,
    kind: Option<String>,
    message: Option<String>,
    default_prompt: Option<String>,
}

impl<'de> Deserialize<'de> for DialogState {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let fields = DialogStateFields::deserialize(deserializer)?;
        Ok(Self {
            open: fields.open,
            kind: fields.kind,
            message: fields.message,
            default_prompt: fields.default_prompt,
        }
        .sanitized())
    }
}

impl DialogState {
    /// Return this state with bounded, redacted observable text.
    fn sanitized(self) -> Self {
        Self {
            open: self.open,
            kind: self.kind.map(|kind| redact_session_text(&kind)),
            message: self.message.map(|message| redact_session_text(&message)),
            default_prompt: self
                .default_prompt
                .map(|prompt| redact_session_text(&prompt)),
        }
    }
}

/// Serializable information about one managed browser tab.
///
/// Stored history, title, and dialog text are sanitized on write,
/// deserialization, and serialization (see [`DialogState`]).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct BrowserSessionInfo {
    /// Owning agent session namespace.
    pub session_id: String,
    /// Caller-provided tab name within the namespace.
    pub tab: String,
    /// Bounded chronological navigation history with userinfo, query, and
    /// fragment stripped. Deserialization retains at most
    /// [`DEFAULT_MAX_URL_HISTORY`] entries.
    #[serde(serialize_with = "serialize_history_urls")]
    pub url_history: Vec<String>,
    /// Most recently observed document title.
    #[serde(serialize_with = "serialize_redacted_text")]
    pub last_title: Option<String>,
    /// Last known JavaScript dialog state.
    pub dialog: DialogState,
    /// Bounds used to validate coordinate actions.
    pub viewport: Viewport,
    /// Creation timestamp.
    #[serde(with = "time::serde::rfc3339")]
    pub created_at: OffsetDateTime,
    /// Most recent transport or metadata activity.
    #[serde(with = "time::serde::rfc3339")]
    pub last_activity: OffsetDateTime,
}

#[derive(Deserialize)]
struct BrowserSessionInfoFields {
    session_id: String,
    tab: String,
    #[serde(deserialize_with = "deserialize_history_urls")]
    url_history: Vec<String>,
    last_title: Option<String>,
    dialog: DialogState,
    viewport: Viewport,
    #[serde(with = "time::serde::rfc3339")]
    created_at: OffsetDateTime,
    #[serde(with = "time::serde::rfc3339")]
    last_activity: OffsetDateTime,
}

impl<'de> Deserialize<'de> for BrowserSessionInfo {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let fields = BrowserSessionInfoFields::deserialize(deserializer)?;
        validate_component(&fields.session_id, "session id").map_err(serde::de::Error::custom)?;
        validate_component(&fields.tab, "tab name").map_err(serde::de::Error::custom)?;
        Ok(Self {
            session_id: fields.session_id,
            tab: fields.tab,
            url_history: fields.url_history,
            last_title: fields.last_title.map(|title| redact_session_text(&title)),
            dialog: fields.dialog,
            viewport: fields.viewport,
            created_at: fields.created_at,
            last_activity: fields.last_activity,
        })
    }
}

/// Administrative limits for [`BrowserSessionManager`].
#[derive(Debug, Clone, Copy)]
pub struct SessionConfig {
    /// Maximum duration for which a tab may remain idle.
    pub idle_ttl: Duration,
    /// Viewport initially assigned to each new tab.
    pub viewport: Viewport,
    /// Maximum total open tabs across all namespaces.
    pub max_sessions: usize,
    /// Maximum active tabs within one session namespace.
    pub max_tabs_per_session: usize,
    /// Maximum URL entries retained per tab.
    pub max_url_history: usize,
}

impl Default for SessionConfig {
    fn default() -> Self {
        Self {
            idle_ttl: DEFAULT_SESSION_IDLE_TTL,
            viewport: Viewport::default(),
            max_sessions: DEFAULT_MAX_SESSIONS,
            max_tabs_per_session: DEFAULT_MAX_TABS_PER_SESSION,
            max_url_history: DEFAULT_MAX_URL_HISTORY,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct SessionKey {
    session_id: String,
    tab: String,
}

struct BrowserSession {
    info: BrowserSessionInfo,
    transport: Arc<dyn CdpTransport>,
    last_used: Instant,
}

impl BrowserSession {
    fn touch(&mut self) {
        self.last_used = Instant::now();
        self.info.last_activity = OffsetDateTime::now_utc();
    }

    fn info(&self) -> BrowserSessionInfo {
        self.info.clone()
    }
}

/// Thread-safe registry for browser tabs, URL history, and transport cleanup.
pub struct BrowserSessionManager {
    sessions: RwLock<BTreeMap<SessionKey, BrowserSession>>,
    config: SessionConfig,
    dialogs: StdMutex<Arc<DialogRegistry>>,
}

impl std::fmt::Debug for BrowserSessionManager {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserSessionManager")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

impl Default for BrowserSessionManager {
    fn default() -> Self {
        Self {
            sessions: RwLock::new(BTreeMap::new()),
            dialogs: StdMutex::new(Arc::new(DialogRegistry::new())),
            config: SessionConfig::default(),
        }
    }
}

impl BrowserSessionManager {
    /// Construct a manager with default limits and a custom idle TTL.
    ///
    /// A zero TTL is clamped to one millisecond so sessions cannot become
    /// immortal or overflow duration arithmetic.
    #[must_use]
    pub fn new(idle_ttl: Duration) -> Self {
        Self::with_config(SessionConfig {
            idle_ttl: idle_ttl.max(Duration::from_millis(1)),
            ..SessionConfig::default()
        })
    }

    /// Construct a manager with explicit administrative limits.
    ///
    /// Viewport dimensions outside the supported bounds are clamped to them.
    #[must_use]
    pub fn with_config(config: SessionConfig) -> Self {
        Self {
            sessions: RwLock::new(BTreeMap::new()),
            dialogs: StdMutex::new(Arc::new(DialogRegistry::new())),
            config: SessionConfig {
                idle_ttl: config.idle_ttl.max(Duration::from_millis(1)),
                viewport: Viewport {
                    width: config
                        .viewport
                        .width
                        .clamp(MIN_VIEWPORT_DIMENSION, MAX_VIEWPORT_DIMENSION),
                    height: config
                        .viewport
                        .height
                        .clamp(MIN_VIEWPORT_DIMENSION, MAX_VIEWPORT_DIMENSION),
                },
                max_sessions: config.max_sessions.max(1),
                max_tabs_per_session: config.max_tabs_per_session.max(1),
                max_url_history: config.max_url_history.max(1),
            },
        }
    }

    pub(crate) fn dialog_registry(&self) -> Arc<DialogRegistry> {
        let dialogs = match self.dialogs.lock() {
            Ok(dialogs) => dialogs,
            Err(poisoned) => poisoned.into_inner(),
        };
        Arc::clone(&dialogs)
    }

    pub(crate) fn set_dialog_registry(&self, dialogs: Arc<DialogRegistry>) {
        let mut current = match self.dialogs.lock() {
            Ok(current) => current,
            Err(poisoned) => poisoned.into_inner(),
        };
        *current = dialogs;
    }

    fn remove_dialog_transport(&self, session_id: &str, transport: &Arc<dyn CdpTransport>) {
        self.dialog_registry()
            .remove_transport(session_id, transport);
    }

    /// Open a uniquely named tab with an injected real or mock transport.
    ///
    /// Tabs whose idle deadline has passed or whose transport has closed are
    /// swept before the capacity checks, so unavailable entries never consume
    /// global or per-session quota slots or collide with a re-opened tab name.
    ///
    /// When the open is rejected, the injected transport is rolled back and
    /// closed best-effort so a failed open can never leak a live connection.
    /// A transport that is already registered under another tab (for example
    /// a shared CDP client) is left untouched for its remaining users.
    pub async fn open_session(
        &self,
        session_id: &str,
        tab: &str,
        transport: Arc<dyn CdpTransport>,
    ) -> HermesResult<BrowserSessionInfo> {
        match self
            .insert_session(session_id, tab, Arc::clone(&transport))
            .await
        {
            Ok(info) => Ok(info),
            Err(error) => {
                let shared = self
                    .sessions
                    .read()
                    .await
                    .values()
                    .any(|session| Arc::ptr_eq(&session.transport, &transport));
                if !shared {
                    close_transport_best_effort(transport).await;
                }
                Err(error)
            }
        }
    }

    /// Insert one tab after validating its names, sweeping expired entries,
    /// and enforcing both the global and per-namespace capacity limits.
    async fn insert_session(
        &self,
        session_id: &str,
        tab: &str,
        transport: Arc<dyn CdpTransport>,
    ) -> HermesResult<BrowserSessionInfo> {
        validate_component(session_id, "session id")?;
        validate_component(tab, "tab name")?;
        self.cleanup_expired().await?;
        let key = SessionKey {
            session_id: session_id.to_owned(),
            tab: tab.to_owned(),
        };
        let now = OffsetDateTime::now_utc();
        let info = BrowserSessionInfo {
            session_id: key.session_id.clone(),
            tab: key.tab.clone(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: self.config.viewport,
            created_at: now,
            last_activity: now,
        };
        let session = BrowserSession {
            info: info.clone(),
            transport,
            last_used: Instant::now(),
        };
        let mut sessions = self.sessions.write().await;
        if sessions.contains_key(&key) {
            return Err(HermesError::Validation(format!(
                "browser tab '{tab}' already exists in session '{session_id}'"
            )));
        }
        if sessions.iter().any(|(existing, registered)| {
            existing.session_id != session_id
                && Arc::ptr_eq(&registered.transport, &session.transport)
        }) {
            return Err(HermesError::Validation(
                "browser transport is already registered under a different session namespace"
                    .to_owned(),
            ));
        }
        if sessions.len() >= self.config.max_sessions {
            return Err(HermesError::Validation(format!(
                "browser session limit of {} tabs has been reached",
                self.config.max_sessions
            )));
        }
        let session_tabs = sessions
            .keys()
            .filter(|existing| existing.session_id == session_id)
            .count();
        if session_tabs >= self.config.max_tabs_per_session {
            return Err(HermesError::Validation(format!(
                "browser session '{session_id}' tab limit of {} has been reached",
                self.config.max_tabs_per_session
            )));
        }
        sessions.insert(key, session);
        Ok(info)
    }

    /// Return a live transport and refresh the tab's idle deadline.
    ///
    /// The lookup, expiry check, eviction, and touch happen under one
    /// continuous write-lock acquisition, so a tab cannot be replaced between
    /// the check and the mutation.
    pub async fn transport(
        &self,
        session_id: &str,
        tab: &str,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        self.mutate_live_tab(session_id, tab, |session| Arc::clone(&session.transport))
            .await
    }

    /// Record a successful navigation and optionally update the document title.
    ///
    /// The URL is parsed and must use `http`, `https`, or exactly `about:blank`;
    /// userinfo credentials, query parameters, and fragments are stripped, and
    /// control characters are rejected. The title is redacted and bounded
    /// before either is stored.
    pub async fn record_navigation(
        &self,
        session_id: &str,
        tab: &str,
        url: &str,
        title: Option<String>,
    ) -> HermesResult<()> {
        let url = sanitize_history_url(url)?;
        let title = title.map(|title| redact_session_text(&title));
        self.update(session_id, tab, |session| {
            session.info.url_history.push(url);
            let overflow = session
                .info
                .url_history
                .len()
                .saturating_sub(self.config.max_url_history);
            if overflow > 0 {
                session.info.url_history.drain(..overflow);
            }
            session.info.last_title = title;
        })
        .await
    }

    /// Update the last observed title after redacting and bounding it.
    pub async fn set_title(
        &self,
        session_id: &str,
        tab: &str,
        title: Option<String>,
    ) -> HermesResult<()> {
        let title = title.map(|title| redact_session_text(&title));
        self.update(session_id, tab, |session| {
            session.info.last_title = title;
        })
        .await
    }

    /// Replace the observable dialog state after bounding its text fields.
    pub async fn set_dialog(
        &self,
        session_id: &str,
        tab: &str,
        dialog: DialogState,
    ) -> HermesResult<()> {
        let dialog = dialog.sanitized();
        self.update(session_id, tab, |session| {
            session.info.dialog = dialog;
        })
        .await
    }

    /// Replace the viewport used for subsequent coordinate validation.
    pub async fn set_viewport(
        &self,
        session_id: &str,
        tab: &str,
        viewport: Viewport,
    ) -> HermesResult<()> {
        Viewport::new(viewport.width, viewport.height)?;
        self.update(session_id, tab, |session| {
            session.info.viewport = viewport;
        })
        .await
    }

    /// Retrieve one tab's metadata without exposing its transport.
    ///
    /// The idle touch and the metadata clone happen under one continuous
    /// write-lock acquisition.
    pub async fn info(&self, session_id: &str, tab: &str) -> HermesResult<BrowserSessionInfo> {
        self.mutate_live_tab(session_id, tab, |session| session.info())
            .await
    }

    /// List live metadata for exactly one session namespace in deterministic
    /// order.
    ///
    /// The namespace must be named explicitly: the manager never enumerates
    /// tabs across namespaces, so one agent session can never observe another
    /// namespace's URL history, titles, or dialog state.
    pub async fn list_sessions(&self, session_id: &str) -> Vec<BrowserSessionInfo> {
        self.sweep_unavailable().await;
        self.sessions
            .read()
            .await
            .values()
            .filter(|session| session.info.session_id == session_id)
            .map(BrowserSession::info)
            .collect()
    }

    /// Return every live transport in one session namespace in tab-name order.
    ///
    /// The returned clones let dialog supervision drain CDP events and route a
    /// response through the exact target that reported the dialog without
    /// exposing session metadata mutation.
    pub async fn transports_for_session(&self, session_id: &str) -> Vec<Arc<dyn CdpTransport>> {
        self.sweep_unavailable().await;
        self.sessions
            .read()
            .await
            .iter()
            .filter(|(key, _)| key.session_id == session_id)
            .map(|(_, session)| Arc::clone(&session.transport))
            .collect()
    }

    /// Run `action` while holding the sessions read lock, but only when
    /// `transport` is still a live tab of `session_id`.
    ///
    /// A transport whose connection already closed is rejected even while its
    /// map entry still awaits the next sweep, so a dialog captured from a
    /// stale snapshot cannot be enqueued onto a dead connection. The read
    /// lock is held across `action`, so the callback is atomic with
    /// respect to the `close_all`, `close_session`, and sweep teardown paths,
    /// which take the sessions write lock before clearing the dialog
    /// registry: work captured from a stale transport snapshot can never
    /// resurrect a queue the closer already cleared. Returns `None` when
    /// the transport is no longer registered or live, so callers drop the
    /// stale work.
    pub(crate) async fn with_live_transport<R>(
        &self,
        session_id: &str,
        transport: &Arc<dyn CdpTransport>,
        action: impl FnOnce() -> R,
    ) -> Option<R> {
        let sessions = self.sessions.read().await;
        let live = sessions.iter().any(|(existing, session)| {
            existing.session_id == session_id
                && Arc::ptr_eq(&session.transport, transport)
                && !session.transport.is_closed()
        });
        live.then(action)
    }

    /// Close and remove one tab, returning whether it existed.
    ///
    /// Queued dialogs for the namespace are cleared when this was the last
    /// open tab of the session. A transport retained by another tab is left
    /// open until its final managed tab is removed.
    pub async fn close_session(&self, session_id: &str, tab: &str) -> HermesResult<bool> {
        let (removed, still_shared) = {
            let mut sessions = self.sessions.write().await;
            let removed = sessions.remove(&key(session_id, tab));
            let still_shared = removed
                .as_ref()
                .is_some_and(|session| is_transport_shared(&sessions, &session.transport));
            if let Some(session) = removed.as_ref()
                && (!still_shared || session.transport.is_closed())
            {
                self.remove_dialog_transport(session_id, &session.transport);
            }
            if removed.is_some() {
                self.clear_namespace_dialogs_if_empty(&sessions, session_id);
            }
            (removed, still_shared)
        };
        match removed {
            Some(session) => {
                if !still_shared {
                    close_transport_checked(session.transport).await?;
                }
                Ok(true)
            }
            None => Ok(false),
        }
    }

    /// Remove expired or closed tabs and close their transports concurrently
    /// with a bounded timeout, logging and ignoring individual close failures
    /// so one hung transport cannot stall or fail unrelated callers.
    ///
    /// Queued dialogs are cleared for every namespace whose last tab was
    /// removed here.
    pub async fn cleanup_expired(&self) -> HermesResult<usize> {
        Ok(self.sweep_unavailable().await)
    }

    async fn sweep_unavailable(&self) -> usize {
        let (unavailable, to_close) = {
            let mut sessions = self.sessions.write().await;
            let keys = sessions
                .iter()
                .filter(|(_, session)| self.is_expired(session) || session.transport.is_closed())
                .map(|(key, _)| key.clone())
                .collect::<Vec<_>>();
            let unavailable = keys
                .iter()
                .filter_map(|key| sessions.remove(key))
                .collect::<Vec<_>>();
            if unavailable.is_empty() {
                return 0;
            }
            let live_transports = sessions
                .values()
                .map(|session| Arc::as_ptr(&session.transport).cast::<()>() as usize)
                .collect::<BTreeSet<_>>();
            let to_close = unavailable
                .iter()
                .filter(|session| {
                    let transport = Arc::as_ptr(&session.transport).cast::<()>() as usize;
                    !live_transports.contains(&transport)
                })
                .map(|session| Arc::clone(&session.transport))
                .collect::<Vec<_>>();
            for session in &unavailable {
                let transport = Arc::as_ptr(&session.transport).cast::<()>() as usize;
                if !live_transports.contains(&transport) || session.transport.is_closed() {
                    self.remove_dialog_transport(&session.info.session_id, &session.transport);
                }
            }
            let affected = unavailable
                .iter()
                .map(|session| session.info.session_id.clone())
                .collect::<BTreeSet<_>>();
            let active_session_ids = sessions
                .keys()
                .map(|key| key.session_id.clone())
                .collect::<BTreeSet<_>>();
            for session_id in affected {
                if !active_session_ids.contains(&session_id) {
                    self.dialog_registry().clear(&session_id);
                }
            }
            (unavailable, to_close)
        };
        let count = unavailable.len();
        if !to_close.is_empty() {
            join_all(
                deduplicate_transports(to_close)
                    .into_iter()
                    .map(close_transport_best_effort),
            )
            .await;
        }
        count
    }

    /// Close every managed transport and clear all metadata and queued dialogs.
    pub async fn close_all(&self) -> HermesResult<usize> {
        let removed = {
            let mut sessions = self.sessions.write().await;
            let removed = std::mem::take(&mut *sessions)
                .into_values()
                .map(|session| (session.info.session_id, session.transport))
                .collect::<Vec<_>>();
            let dialogs = self.dialog_registry();
            for (session_id, transport) in &removed {
                dialogs.remove_transport(session_id, transport);
                dialogs.clear(session_id);
            }
            removed
        };
        let count = removed.len();
        close_transports(removed.into_iter().map(|(_, transport)| transport)).await?;
        Ok(count)
    }

    /// Return the current number of live, unexpired managed tabs.
    pub async fn session_count(&self) -> usize {
        self.sweep_unavailable().await;
        self.sessions.read().await.len()
    }

    /// Update a live tab. Idle-expired and closed tabs are removed and their
    /// transports closed instead of being resurrected by a touch, mirroring
    /// [`BrowserSessionManager::transport`].
    async fn update<F>(&self, session_id: &str, tab: &str, update: F) -> HermesResult<()>
    where
        F: FnOnce(&mut BrowserSession),
    {
        self.mutate_live_tab(session_id, tab, update).await
    }

    /// Apply `mutate` to one live tab under a single continuous write-lock
    /// acquisition.
    ///
    /// The lookup, expiry/closed check, eviction, touch, and mutation all
    /// happen while the same lock is held, eliminating the split-lock TOCTOU
    /// window in which a tab could be closed, expired, or replaced between
    /// the availability check and the state update. Evicted transports also
    /// release their dialog state while that lock is held, when no live tab
    /// retains them or when they have closed, and are closed only after the
    /// lock is released and only when no live tab retains them. Queued
    /// dialogs for the namespace are cleared when the eviction removed the
    /// session's last tab. An unavailable or missing tab always fails with
    /// [`HermesError::NotFound`].
    async fn mutate_live_tab<T>(
        &self,
        session_id: &str,
        tab: &str,
        mutate: impl FnOnce(&mut BrowserSession) -> T,
    ) -> HermesResult<T> {
        let key = key(session_id, tab);
        let (evicted, reason, still_shared) = {
            let mut sessions = self.sessions.write().await;
            let reason = sessions
                .get(&key)
                .and_then(|session| tab_unavailable_reason(session, self.config.idle_ttl));
            let Some(reason) = reason else {
                return match sessions.get_mut(&key) {
                    Some(session) => {
                        session.touch();
                        Ok(mutate(session))
                    }
                    None => Err(Self::not_found(session_id, tab)),
                };
            };
            let removed = sessions.remove(&key);
            match removed {
                Some(session) => {
                    let still_shared = is_transport_shared(&sessions, &session.transport);
                    if !still_shared || session.transport.is_closed() {
                        self.remove_dialog_transport(session_id, &session.transport);
                    }
                    self.clear_namespace_dialogs_if_empty(&sessions, session_id);
                    (session, reason, still_shared)
                }
                None => return Err(Self::not_found(session_id, tab)),
            }
        };
        if !still_shared {
            close_transport_best_effort(evicted.transport).await;
        }
        Err(HermesError::NotFound(format!(
            "browser tab '{tab}' {reason} in session '{session_id}'"
        )))
    }

    /// Clear queued dialogs for `session_id` when the namespace no longer has
    /// any managed tabs, so dialog state cannot outlive every tab that could
    /// report or resolve it.
    ///
    /// Must be called while the sessions write lock is held so a concurrently
    /// re-opened tab cannot race the decision.
    fn clear_namespace_dialogs_if_empty(
        &self,
        sessions: &BTreeMap<SessionKey, BrowserSession>,
        session_id: &str,
    ) {
        if !sessions
            .keys()
            .any(|existing| existing.session_id == session_id)
        {
            self.dialog_registry().clear(session_id);
        }
    }

    fn is_expired(&self, session: &BrowserSession) -> bool {
        session.last_used.elapsed() >= self.config.idle_ttl
    }

    fn not_found(session_id: &str, tab: &str) -> HermesError {
        HermesError::NotFound(format!(
            "browser tab '{tab}' does not exist in session '{session_id}'"
        ))
    }
}

async fn close_transport_checked(transport: Arc<dyn CdpTransport>) -> HermesResult<()> {
    tokio::time::timeout(CDP_CLOSE_TIMEOUT, transport.close())
        .await
        .map_err(|_| HermesError::Timeout("browser transport close".to_owned()))?
}

async fn close_transport_best_effort(transport: Arc<dyn CdpTransport>) {
    if let Err(error) = close_transport_checked(transport).await {
        tracing::warn!(%error, "failed to close unavailable browser transport");
    }
}

fn is_transport_shared(
    sessions: &BTreeMap<SessionKey, BrowserSession>,
    transport: &Arc<dyn CdpTransport>,
) -> bool {
    sessions
        .values()
        .any(|session| Arc::ptr_eq(&session.transport, transport))
}

fn deduplicate_transports<I>(transports: I) -> Vec<Arc<dyn CdpTransport>>
where
    I: IntoIterator<Item = Arc<dyn CdpTransport>>,
{
    let mut seen = BTreeSet::new();
    transports
        .into_iter()
        .filter(|transport| seen.insert(Arc::as_ptr(transport).cast::<()>() as usize))
        .collect()
}

async fn close_transports<I>(transports: I) -> HermesResult<()>
where
    I: IntoIterator<Item = Arc<dyn CdpTransport>>,
{
    let results = join_all(
        deduplicate_transports(transports)
            .into_iter()
            .map(close_transport_checked),
    )
    .await;
    let mut first_error = None;
    for result in results {
        if let Err(error) = result
            && first_error.is_none()
        {
            first_error = Some(error);
        }
    }
    match first_error {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

fn key(session_id: &str, tab: &str) -> SessionKey {
    SessionKey {
        session_id: session_id.to_owned(),
        tab: tab.to_owned(),
    }
}

/// Why a looked-up tab is unavailable and must be evicted instead of touched.
fn tab_unavailable_reason(session: &BrowserSession, idle_ttl: Duration) -> Option<&'static str> {
    if session.last_used.elapsed() >= idle_ttl {
        Some("expired")
    } else if session.transport.is_closed() {
        Some("is closed")
    } else {
        None
    }
}

/// Validate and sanitize one URL before it is recorded in navigation history.
///
/// The URL is parsed properly and must use the `http`/`https` scheme (or be
/// exactly `about:blank`); `javascript:`, `file:`, `data:`, and every other
/// scheme is rejected, as are control characters and unparseable input.
/// Userinfo credentials, query parameters, and fragments are stripped so
/// page-embedded tokens can never reach stored metadata, and a parsed
/// split-userinfo lookalike (a `host:port` authority whose `@` separator
/// hides inside the path, query, or fragment) is scrubbed fail-closed, with
/// the scrubbed form re-parsed and rejected when it is not a valid
/// `http`/`https` URL. The result is truncated to [`MAX_HISTORY_URL_BYTES`]
/// on a UTF-8 character boundary. Inputs larger than
/// [`MAX_REDACTION_INPUT_BYTES`] are rejected before any URL parsing or
/// scanning.
fn sanitize_history_url(url: &str) -> HermesResult<String> {
    if url.len() > MAX_REDACTION_INPUT_BYTES {
        return Err(HermesError::Validation(format!(
            "browser history URL exceeds {MAX_REDACTION_INPUT_BYTES} bytes"
        )));
    }
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "browser history URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "browser history URL contains control characters".to_owned(),
        ));
    }
    let mut parsed = Url::parse(trimmed).map_err(|error| {
        HermesError::Validation(format!("browser history URL is not parseable: {error}"))
    })?;
    match parsed.scheme() {
        "http" | "https" => {
            if let Some(scrubbed) = strip_parsed_split_userinfo_lookalike(&parsed, trimmed) {
                parsed = Url::parse(&scrubbed).map_err(|error| {
                    HermesError::Validation(format!(
                        "browser history URL is not parseable after scrubbing: {error}"
                    ))
                })?;
                if !matches!(parsed.scheme(), "http" | "https") {
                    return Err(HermesError::Validation(
                        "browser history URL is not http or https after scrubbing".to_owned(),
                    ));
                }
            }
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_query(None);
            parsed.set_fragment(None);
        }
        "about" => {
            if parsed.as_str() != "about:blank" {
                return Err(HermesError::Validation(
                    "browser history URLs accept only about:blank".to_owned(),
                ));
            }
        }
        scheme => {
            return Err(HermesError::Validation(format!(
                "browser history URL scheme '{scheme}' is not http, https, or about:blank"
            )));
        }
    }
    let redacted = Redactor::redact_text(parsed.as_str(), None);
    Ok(truncate_utf8_bounded(&redacted, MAX_HISTORY_URL_BYTES).to_owned())
}

/// Strip userinfo credentials, query parameters, and fragments from an
/// `http`/`https` URL or from every embedded `http`/`https` URL in prose.
///
/// The embedded scan is a bounded, linear pass over the input bytes. Malformed
/// embedded URLs that fail [`Url::parse`] still lose their userinfo, query, and
/// fragment so secrets cannot survive inside damaged URL tokens, and tokens
/// that parse into a split-userinfo lookalike (a `host:port` authority with a
/// single-label, dotted, `localhost`, IPv4, or bracketed IPv6 host whose `@`
/// separator hides inside the path, query, or fragment) are stripped the same
/// fail-closed way.
pub(crate) fn strip_url_sensitive_parts(text: &str) -> String {
    if !text
        .chars()
        .any(|character| character.is_whitespace() || character.is_control())
        && let Ok(mut parsed) = Url::parse(text)
        && matches!(parsed.scheme(), "http" | "https")
    {
        if let Some(stripped) = strip_parsed_split_userinfo_lookalike(&parsed, text) {
            return stripped;
        }
        strip_parsed_url_sensitive_parts(&mut parsed);
        return parsed.as_str().to_owned();
    }

    let bytes = text.as_bytes();
    let mut output = String::with_capacity(bytes.len());
    let mut cursor = 0;
    let mut index = 0;

    while index < bytes.len() {
        let Some(remaining) = bytes.get(index..) else {
            break;
        };
        let Some((prefix_len, _)) = special_scheme_prefix(remaining) else {
            index += 1;
            continue;
        };

        let mut token_end = embedded_url_token_end(text, index);
        if let Some(extended_end) =
            malformed_url_continuation_end(text, index, token_end, prefix_len)
        {
            token_end = extended_end;
        }

        output.push_str(text.get(cursor..index).unwrap_or(""));
        let token = text.get(index..token_end).unwrap_or("");
        let (url_part, trailing) = trim_url_trailing_punctuation(token);
        output.push_str(&strip_url_token(url_part));
        output.push_str(trailing);
        cursor = token_end;
        index = token_end;
    }

    output.push_str(text.get(cursor..).unwrap_or(""));
    output
}

fn strip_parsed_url_sensitive_parts(parsed: &mut Url) {
    let _ = parsed.set_username("");
    let _ = parsed.set_password(None);
    parsed.set_query(None);
    parsed.set_fragment(None);
}

/// Byte length and normalized form of a special-scheme `http:` or `https:`
/// URL prefix.
///
/// WHATWG special-scheme parsing accepts any run of slashes and backslashes
/// (including none at all) between the scheme and its authority: `https://`,
/// `https:\\`, `https:/\`, `https:\/`, `https:\`, and a bare `https:` all
/// introduce the authority and [`Url::parse`] normalizes them to
/// `https://`. The returned length spans the scheme, the colon, and that
/// whole raw run; the returned prefix is the normalized `https://` or
/// `http://` form every stripped URL re-emits.
fn special_scheme_prefix(bytes: &[u8]) -> Option<(usize, &'static str)> {
    let (scheme_len, normalized) = if bytes
        .get(..6)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"https:"))
    {
        (6, "https://")
    } else if bytes
        .get(..5)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"http:"))
    {
        (5, "http://")
    } else {
        return None;
    };
    let mut prefix_len = scheme_len;
    while bytes
        .get(prefix_len)
        .is_some_and(|&byte| byte == b'/' || byte == b'\\')
    {
        prefix_len += 1;
    }
    Some((prefix_len, normalized))
}

/// Whether a character terminates an embedded URL token.
fn is_url_token_delimiter(ch: char) -> bool {
    matches!(ch, '"' | '\'' | '<' | '>' | '`')
}

/// Whether `candidate` is the closing delimiter matching `opening`.
fn closes_url_token_delimiter(opening: char, candidate: char) -> bool {
    matches!(
        (opening, candidate),
        ('"', '"') | ('\'', '\'') | ('`', '`') | ('<', '>')
    )
}

/// End of an embedded URL token, stopping at whitespace or a delimiter.
fn embedded_url_token_end(text: &str, start: usize) -> usize {
    let Some(rest) = text.get(start..) else {
        return text.len();
    };
    for (offset, ch) in rest.char_indices() {
        if ch.is_whitespace() || is_url_token_delimiter(ch) {
            return start + offset;
        }
    }
    text.len()
}

/// Whether a token is only `http(s)://` plus an authority with no path, query,
/// or fragment, so a whitespace-split malformed authority may continue in the
/// next token.
fn is_bare_http_authority(token: &str, prefix_len: usize) -> bool {
    let Some(rest) = token.get(prefix_len..) else {
        return false;
    };
    !rest.is_empty() && !rest.bytes().any(|byte| matches!(byte, b'/' | b'?' | b'#'))
}

/// Extend a whitespace- or delimiter-split malformed URL token when the
/// following token looks like a host/port/path continuation carrying query or
/// fragment data.
fn malformed_url_continuation_end(
    text: &str,
    token_start: usize,
    token_end: usize,
    prefix_len: usize,
) -> Option<usize> {
    let token = text.get(token_start..token_end)?;
    if !is_bare_http_authority(token, prefix_len) {
        return None;
    }
    let preceding = text
        .get(..token_start)
        .and_then(|prefix| prefix.chars().next_back());
    let mut continuation_start = token_end;
    while let Some(ch) = text
        .get(continuation_start..)
        .and_then(|rest| rest.chars().next())
    {
        if ch.is_whitespace() {
            continuation_start += ch.len_utf8();
        } else if is_url_token_delimiter(ch) {
            if preceding.is_some_and(|opening| closes_url_token_delimiter(opening, ch)) {
                return None;
            }
            continuation_start += ch.len_utf8();
        } else {
            break;
        }
    }
    if continuation_start == token_end {
        return None;
    }
    let continuation_end = embedded_url_token_end(text, continuation_start);
    if continuation_end == continuation_start {
        return None;
    }
    let continuation = text.get(continuation_start..continuation_end)?;
    looks_like_malformed_url_continuation(continuation).then_some(continuation_end)
}

/// Whether a whitespace- or delimiter-split token continues a preceding bare
/// `http(s)://` authority that lost its host, path, query, or fragment.
///
/// A leading `@` marks userinfo split from its host and always continues into
/// a host-like authority: both `@localhost` and `@localhost?code=...` rejoin
/// the damaged URL so the userinfo, query, and fragment are stripped with it.
/// Query and fragment continuations with content (`?code=abc`, `#frag`) also
/// rejoin a bare authority, while bare `?` and `#` punctuation do not. A
/// leading `/` joins only when it carries query or fragment data
/// (`/cb?code=abc`, `/p#frag`), so a whitespace-split path never leaks its
/// query or fragment, while a bare path (`/tmp`) does not rejoin. Without the
/// `@`, other tokens must look unambiguously host-like: a bracketed host
/// literal, a dotted or `host:port` authority, or a single-label host carrying
/// a path with query or fragment markers, or a query or fragment with content
/// (`host?code=abc`, `host#frag`). A trailing prose question mark with nothing
/// after it (`why?`) never joins.
fn looks_like_malformed_url_continuation(token: &str) -> bool {
    let (has_at_prefix, body) = match token.strip_prefix('@') {
        Some(body) => (true, body),
        None => (false, token),
    };
    let Some(&first) = body.as_bytes().first() else {
        return false;
    };
    if matches!(first, b'?' | b'#') {
        return body.len() > 1;
    }
    if first == b'/' {
        return body.contains(['?', '#']);
    }
    if !(first.is_ascii_alphanumeric() || first == b'[') {
        return false;
    }
    if !has_at_prefix && special_scheme_prefix(body.as_bytes()).is_some() {
        return false;
    }
    let segment_end = body.find(['/', '?', '#']);
    let authority = body.get(..segment_end.unwrap_or(body.len())).unwrap_or("");
    if has_at_prefix {
        return !authority.is_empty();
    }
    if segment_end.is_none() {
        return false;
    }
    if first == b'[' || authority.contains('.') {
        return true;
    }
    if authority
        .rsplit_once(':')
        .is_some_and(|(_, port)| !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return true;
    }
    (token.contains('/') && (token.contains('?') || token.contains('#')))
        || token
            .find(['?', '#'])
            .is_some_and(|delim| token.get(delim + 1..).is_some_and(|rest| !rest.is_empty()))
}

/// Split trailing sentence/enclosing punctuation from a URL token while keeping
/// closing brackets that balance an opening bracket inside the token.
fn trim_url_trailing_punctuation(token: &str) -> (&str, &str) {
    let bytes = token.as_bytes();
    let mut paren_open = 0_usize;
    let mut paren_close = 0_usize;
    let mut bracket_open = 0_usize;
    let mut bracket_close = 0_usize;
    let mut brace_open = 0_usize;
    let mut brace_close = 0_usize;
    for &byte in bytes {
        match byte {
            b'(' => paren_open += 1,
            b')' => paren_close += 1,
            b'[' => bracket_open += 1,
            b']' => bracket_close += 1,
            b'{' => brace_open += 1,
            b'}' => brace_close += 1,
            _ => {}
        }
    }

    let mut end = bytes.len();
    while let Some(byte) = end
        .checked_sub(1)
        .and_then(|index| bytes.get(index))
        .copied()
    {
        match byte {
            b'.' | b',' | b';' | b':' | b'!' | b'?' => end -= 1,
            b')' if paren_close > paren_open => {
                paren_close -= 1;
                end -= 1;
            }
            b']' if bracket_close > bracket_open => {
                bracket_close -= 1;
                end -= 1;
            }
            b'}' if brace_close > brace_open => {
                brace_close -= 1;
                end -= 1;
            }
            _ => break,
        }
    }

    match (token.get(..end), token.get(end..)) {
        (Some(url), Some(trailing)) => (url, trailing),
        _ => (token, ""),
    }
}

fn strip_url_token(url: &str) -> String {
    let Ok(mut parsed) = Url::parse(url) else {
        return strip_malformed_url_token(url);
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return strip_malformed_url_token(url);
    }
    if let Some(stripped) = strip_parsed_split_userinfo_lookalike(&parsed, url) {
        return stripped;
    }
    strip_parsed_url_sensitive_parts(&mut parsed);
    parsed.as_str().to_owned()
}

/// Strip a successfully parsed `http(s)://` URL that only looks parsed: a
/// bare `host:port` authority whose `@` separator hides inside the raw
/// path, query, or fragment.
///
/// The URL parser reads `https://alice:1234/tok@evil.example.invalid` as host
/// `alice`, port `1234`, and a path carrying `tok@...`, so a token whose
/// parsed userinfo is empty yet whose tail contains `tok@host` text gets the
/// same fail-closed strip as its malformed sibling: only the host-like text
/// after the last `@` survives, with any query or fragment cut. WHATWG
/// special-scheme parsing normalizes every slash and backslash run between
/// the scheme and the authority (`https:\\`, `https:/\`, `https:\`, and a
/// bare `https:` with no separators at all) to `https://`, so detection
/// reads that raw run through [`special_scheme_prefix`] and the stripped
/// token re-emits the normalized `https://` or `http://` prefix. The port is
/// read from the raw authority because the parser normalizes default ports
/// (`:443`, `:80`) to `None`, and no host shape is exempt: dotted,
/// `localhost`, IPv4 labels, and bracketed IPv6 literals hide split
/// credentials just as well as a bare single label. A bracketed IPv6
/// authority skips the explicit numeric port requirement because its colons
/// belong to the host literal, so its eligible tail `@` alone marks the
/// split. An `@` directly after a `/` (a `path/@handle` shape) is ordinary
/// path text, so [`Url`] keeps those tokens intact, and an empty host
/// segment after the `@` (`tok@`, `tok@?q`, `tok@#f`, `tok@/p`) fails
/// closed to the bare scheme prefix, matching [`strip_malformed_url_token`],
/// so zero credential bytes survive. Returns `None` when `url` is not a
/// split-userinfo lookalike and the regular parsed strip should run.
fn strip_parsed_split_userinfo_lookalike(parsed: &Url, url: &str) -> Option<String> {
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return None;
    }
    let (prefix_len, scheme_prefix) = special_scheme_prefix(url.as_bytes())?;
    let rest = url.get(prefix_len..)?;
    // The URL parser normalizes `\` to `/` inside special-scheme paths, so
    // the raw authority ends at any of these delimiters.
    let authority_end = rest.find(['/', '\\', '?', '#']).unwrap_or(rest.len());
    let raw_authority = rest.get(..authority_end)?;
    if !raw_authority.starts_with('[') {
        // The port must be explicit in the raw authority, and the raw bytes
        // are what counts: `Url::parse` normalizes default ports like `:443`
        // and `:80` to `None`, so asking the parsed URL would miss those
        // shapes.
        let port = raw_authority.rsplit_once(':')?.1;
        if port.is_empty() || !port.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
    }
    let tail = rest.get(authority_end..)?;
    // A credential-split `@` never follows a `/` directly (a `path/@handle`
    // shape is ordinary path text). Scan right-to-left across eligible `@`
    // separators so a trailing `/@handle` segment cannot veto an earlier
    // `tok@host` split, and fail closed even when the host segment after the
    // `@` is empty.
    let kept = split_userinfo_host_after(tail)?;
    let mut stripped = String::with_capacity(scheme_prefix.len() + kept.len());
    stripped.push_str(scheme_prefix);
    if !kept.is_empty() && !kept.starts_with('/') {
        stripped.push_str(kept);
    }
    Some(stripped)
}

/// Host-like text kept after the last eligible split-userinfo `@` in a tail.
///
/// An eligible `@` is never directly preceded by `/`, so a genuine
/// `path/@handle` segment never marks a split. An `@` inside a query or
/// fragment that follows a non-empty, `@`-free path segment never marks a
/// split either: userinfo can never span a path, so a genuine
/// `host:port/path` with an `@` inside its query keeps its authority and
/// path with only the query or fragment cut, while `?tok@host` and
/// `#tok@host` tails attached directly to the authority still fail closed.
/// The kept
/// text runs from just after that `@` to the next `?` or `#`, so query and
/// fragment data is cut, and it may be empty or start with `/` (an empty
/// host segment after the `@`); callers fail closed to the bare scheme
/// prefix for those shapes. Returns `None` when the tail carries no
/// eligible `@`.
fn split_userinfo_host_after(tail: &str) -> Option<&str> {
    // A query or fragment that opens after a non-empty, `@`-free path
    // segment belongs to a genuine URL: the path bytes would have to be
    // part of the userinfo for a later `@` to split it, which no authority
    // can contain. Only a path segment with real content counts, so a bare
    // `/` before the delimiter keeps failing closed.
    if let Some(query_start) = tail.find(['?', '#'])
        && tail.get(..query_start).is_some_and(|pre_query| {
            !pre_query.contains('@') && pre_query.bytes().any(|byte| !matches!(byte, b'/' | b'\\'))
        })
    {
        return None;
    }
    let at = tail
        .rmatch_indices('@')
        .map(|(index, _)| index)
        .find(|&index| {
            !tail
                .get(..index)
                .is_some_and(|prefix| prefix.ends_with('/'))
        })?;
    let after_at = tail.get(at + 1..)?;
    let kept_end = after_at.find(['?', '#']).unwrap_or(after_at.len());
    after_at.get(..kept_end)
}

/// Fail-closed sanitization for an embedded `http(s)://` token that does not
/// parse, stripping authority userinfo and truncating at query and fragment
/// delimiters. Both slash styles terminate the authority.
///
/// WHATWG special-scheme parsing accepts any slash and backslash run
/// between the scheme and the authority, so the token is split through
/// [`special_scheme_prefix`] and re-emits the normalized `https://` or
/// `http://` prefix.
///
/// When the authority holds an `@`, userinfo is stripped up to the last `@`
/// in the pre-query text, so a password that itself contains `@`, `/`, or
/// `\` (for example `user:p@ss/w@host.example`) cannot leak ahead of the
/// later host marker. A non-bracketed authority without any `@` that
/// [`looks_like_split_userinfo`] marks as a `user:password` shape had its `@`
/// separator swallowed by the malformation: only the text after the last `@`
/// of the whole token is kept (with any query or fragment after it cut), and
/// when no `@` exists at all only the scheme is kept, so raw credentials can
/// never leak. The colons of a bracketed IPv6 literal belong to the host, so
/// an `@` inside the authority itself still ends the userinfo, but an
/// eligible split-userinfo `@` hiding in the tail fails closed exactly like
/// the parsed lookalike: only the host-like text after the last eligible `@`
/// survives, and an empty host segment leaves only the scheme.
fn strip_malformed_url_token(url: &str) -> String {
    let Some((prefix_len, scheme)) = special_scheme_prefix(url.as_bytes()) else {
        return url.to_owned();
    };
    let Some(rest) = url.get(prefix_len..) else {
        return url.to_owned();
    };
    let cut = rest.find(['?', '#']).unwrap_or(rest.len());
    let before_query = rest.get(..cut).unwrap_or(rest);
    let authority_end = before_query.find(['/', '\\']).unwrap_or(before_query.len());
    let authority = before_query.get(..authority_end).unwrap_or("");
    let without_userinfo = if authority.starts_with('[') {
        match split_userinfo_host_after(rest.get(authority_end..).unwrap_or("")) {
            Some(kept) if !kept.is_empty() && !kept.starts_with('/') => kept,
            Some(_) => "",
            None => authority
                .rfind('@')
                .and_then(|at| before_query.get(at + 1..))
                .unwrap_or(before_query),
        }
    } else if authority.contains('@') {
        // The last `@` before any query or fragment ends the userinfo, so a
        // later `@` after a `/` always belongs to the real host marker.
        before_query
            .rfind('@')
            .and_then(|at| before_query.get(at + 1..))
            .unwrap_or(before_query)
    } else if looks_like_split_userinfo(authority, rest) {
        // The separator `@` may hide behind a `?` or `#` inside the password,
        // so scan the whole token and keep only the host-like tail.
        match rest.rfind('@') {
            Some(at) => {
                let after = rest.get(at + 1..).unwrap_or("");
                let host_end = after.find(['?', '#']).unwrap_or(after.len());
                after.get(..host_end).unwrap_or("")
            }
            None => "",
        }
    } else {
        before_query
    };
    let mut stripped = String::with_capacity(scheme.len() + without_userinfo.len());
    stripped.push_str(scheme);
    stripped.push_str(without_userinfo);
    stripped
}

/// Whether a non-bracketed authority containing `:` marks a `user:password`
/// shape whose `@` separator was lost to a `/`, `\`, `?`, or `#` inside the
/// password.
///
/// Split userinfo is detected fail-closed on three shapes: an authority with
/// more than one colon (`user:secret:1234`), a final `:...` tail that cannot
/// be a numeric port (`user:pass`), or an `@` anywhere in the rest of the
/// token (`user:99999/tok@host.example`). The last rule holds because this
/// check only runs after [`Url::parse`] already failed: a genuinely valid
/// `host:numeric_port` never reaches here, so a numeric tail followed by `@`
/// text is a password whose separator moved into the path, query, or
/// fragment. Bracketed IPv6 authorities never match because their colons
/// belong to the host literal.
fn looks_like_split_userinfo(authority: &str, rest: &str) -> bool {
    if authority.starts_with('[') {
        return false;
    }
    authority.rsplit_once(':').is_some_and(|(_, tail)| {
        authority.matches(':').count() > 1
            || (!tail.is_empty() && !tail.bytes().all(|byte| byte.is_ascii_digit()))
            || rest.contains('@')
    })
}

/// Redact credential shapes and embedded URL userinfo, queries, and fragments
/// from text stored in session metadata. Processing is pre-truncated to
/// [`MAX_REDACTION_INPUT_BYTES`] and its output is bounded to
/// [`MAX_SESSION_TEXT_BYTES`].
fn redact_session_text(text: &str) -> String {
    let bounded = truncate_utf8_bounded(text, MAX_REDACTION_INPUT_BYTES);
    let stripped = strip_url_sensitive_parts(bounded);
    let redacted = Redactor::redact_text(&stripped, None);
    truncate_utf8_bounded(&redacted, MAX_SESSION_TEXT_BYTES).to_owned()
}

/// Truncate to at most `maximum` bytes without splitting a UTF-8 character.
fn truncate_utf8_bounded(text: &str, maximum: usize) -> &str {
    if text.len() <= maximum {
        return text;
    }
    let mut end = maximum;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    text.get(..end).unwrap_or("")
}

/// Deserialize a navigation history sequence through a bounded ring buffer.
///
/// A crafted payload with an oversized JSON array can never allocate an
/// unbounded `Vec<String>`: entries stream in one at a time through
/// [`serde::de::SeqAccess`], each one sanitized (and rejected wholesale on
/// failure) as it arrives, and overflow entries replace the oldest retained
/// slot so only the newest [`DEFAULT_MAX_URL_HISTORY`] entries survive,
/// mirroring record_navigation's overflow drain.
fn deserialize_history_urls<'de, D>(deserializer: D) -> Result<Vec<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct HistoryUrlsVisitor;

    impl<'de> serde::de::Visitor<'de> for HistoryUrlsVisitor {
        type Value = Vec<String>;

        fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            formatter.write_str("a sequence of navigation history URLs")
        }

        fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
        where
            A: serde::de::SeqAccess<'de>,
        {
            let mut retained: VecDeque<String> = VecDeque::with_capacity(DEFAULT_MAX_URL_HISTORY);
            while let Some(url) = seq.next_element::<String>()? {
                let sanitized = sanitize_history_url(&url).map_err(serde::de::Error::custom)?;
                if retained.len() >= DEFAULT_MAX_URL_HISTORY {
                    retained.pop_front();
                }
                retained.push_back(sanitized);
            }
            Ok(retained.into_iter().collect())
        }
    }

    deserializer.deserialize_seq(HistoryUrlsVisitor)
}

/// Serialize only the newest [`DEFAULT_MAX_URL_HISTORY`] history URLs, each
/// one re-sanitized, so a hand-built value can never emit more entries than
/// deserialization would retain.
fn serialize_history_urls<S>(urls: &[String], serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    serializer.collect_seq(
        urls.iter()
            .skip(urls.len().saturating_sub(DEFAULT_MAX_URL_HISTORY))
            .map(|url| {
                let bounded = truncate_utf8_bounded(url, MAX_REDACTION_INPUT_BYTES);
                let stripped = strip_url_sensitive_parts(bounded);
                let redacted = Redactor::redact_text(&stripped, None);
                truncate_utf8_bounded(&redacted, MAX_HISTORY_URL_BYTES).to_owned()
            }),
    )
}

#[allow(clippy::ref_option)]
fn serialize_redacted_text<S>(value: &Option<String>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: serde::Serializer,
{
    match value {
        Some(text) => serializer.serialize_some(&redact_session_text(text)),
        None => serializer.serialize_none(),
    }
}

fn validate_component(value: &str, name: &str) -> HermesResult<()> {
    if value.is_empty()
        || value.len() > 128
        || !value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-' | b'.'))
    {
        return Err(HermesError::Validation(format!(
            "browser {name} must contain 1..=128 ASCII alphanumeric, '.', '_' or '-' characters"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::sync::atomic::{AtomicUsize, Ordering};

    use async_trait::async_trait;
    use serde_json::{Value, json};

    use super::*;
    use hermes_core::HermesResult;

    #[derive(Default)]
    struct CountingTransport {
        closes: AtomicUsize,
    }

    impl CountingTransport {
        fn close_count(&self) -> usize {
            self.closes.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl CdpTransport for CountingTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn per_session_tab_quota_leaves_capacity_for_other_sessions() {
        let sessions = BrowserSessionManager::default();
        for index in 0..DEFAULT_MAX_TABS_PER_SESSION {
            sessions
                .open_session(
                    "one",
                    &format!("tab-{index}"),
                    Arc::new(CountingTransport::default()),
                )
                .await
                .unwrap();
        }

        let error = sessions
            .open_session("one", "overflow", Arc::new(CountingTransport::default()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("tab limit of 8"), "{error}");

        sessions
            .set_title("one", "tab-0", Some("updated".to_owned()))
            .await
            .unwrap();
        sessions
            .open_session("two", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        assert_eq!(
            sessions.session_count().await,
            DEFAULT_MAX_TABS_PER_SESSION + 1
        );
        assert_eq!(
            sessions
                .info("one", "tab-0")
                .await
                .unwrap()
                .last_title
                .as_deref(),
            Some("updated")
        );
    }

    #[tokio::test]
    async fn history_urls_are_parsed_scheme_checked_and_stripped() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        // Userinfo, query parameters, and fragments are stripped before storage.
        sessions
            .record_navigation(
                "one",
                "main",
                "https://alice:top_secret_pw@example.test/private/path?token=tok_leak_99#frag",
                None,
            )
            .await
            .unwrap();
        sessions
            .record_navigation("one", "main", "about:blank", None)
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.url_history,
            ["https://example.test/private/path", "about:blank"]
        );

        // Dangerous schemes, control characters, and unparseable input are rejected.
        for rejected in [
            "javascript:alert(1)",
            "file:///etc/passwd",
            "data:text/html,hello",
            "chrome://settings",
            "about:config",
            "https://example.test/\0",
            "https://example.test/o\u{85}k",
            "   ",
            "not a url at all",
        ] {
            let error = sessions
                .record_navigation("one", "main", rejected, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{rejected}: {error}"
            );
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(info.url_history.len(), 2, "{:?}", info.url_history);
    }

    #[tokio::test]
    async fn history_lookalike_urls_are_scrubbed_before_storage() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        // Dotted and `localhost` usernames plus explicit default ports
        // (`:443`, `:80`) are lookalikes the parsed URL cannot expose, so the
        // history stores only the host-like text after the last `@`, while a
        // genuine `path/@handle` segment survives untouched.
        for url in [
            "https://alice.bob:1234/tok@evil.example.invalid",
            "https://alice:443/tok@evil.example.invalid",
            "http://alice:80/tok@evil.example.invalid",
            "https://localhost:1234/tok@evil.example.invalid",
            "https://alice:1234/tok@evil.example.invalid/@handle",
            "https://example.test:8080/path/@handle",
        ] {
            sessions
                .record_navigation("one", "main", url, None)
                .await
                .unwrap();
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.url_history,
            [
                "https://evil.example.invalid/",
                "https://evil.example.invalid/",
                "http://evil.example.invalid/",
                "https://evil.example.invalid/",
                "https://evil.example.invalid/@handle",
                "https://example.test:8080/path/@handle",
            ]
        );
        assert_eq!(sessions.list_sessions("one").await, vec![info.clone()]);
        // Raw credentials never survive into observable metadata or its
        // Debug form.
        let rendered = format!("{info:?}");
        for secret in ["alice", "bob", "tok", "localhost"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
    }

    #[tokio::test]
    async fn history_ipv6_and_empty_host_lookalikes_are_scrubbed_or_rejected() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        // Bracketed IPv6 splits lose their credential tail before storage
        // exactly like the non-bracketed lookalikes.
        for url in [
            "https://[2001:db8::1]:8443/tok@evil.example.invalid",
            "https://[2001:db8::1]:8443/tok@evil.example.invalid/@handle",
            "https://alice:1234/tok@evil.example.invalid/@handle",
        ] {
            sessions
                .record_navigation("one", "main", url, None)
                .await
                .unwrap();
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.url_history,
            [
                "https://evil.example.invalid/",
                "https://evil.example.invalid/@handle",
                "https://evil.example.invalid/@handle",
            ]
        );
        let rendered = format!("{info:?}");
        for secret in ["alice", "tok"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }

        // Empty-host splits scrub down to the bare scheme, which cannot be
        // re-parsed as an http URL, so recording them fails closed instead
        // of ever storing credential bytes.
        for url in [
            "https://alice:1234/tok@",
            "https://alice:1234/tok@?x=1",
            "https://alice:1234/tok@#frag",
            "https://alice:1234/tok@/path",
            "https://[2001:db8::1]:8443/tok@/path",
        ] {
            let error = sessions
                .record_navigation("one", "main", url, None)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{url}: {error}"
            );
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(info.url_history.len(), 3, "{:?}", info.url_history);
    }

    #[tokio::test]
    async fn history_whatwg_slash_run_lookalikes_are_scrubbed() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        // Every WHATWG slash and backslash run between the scheme and the
        // authority parses as host `alice`, port `1234`, and a path carrying
        // `tok@...`, so each recorded variant is scrubbed to the normalized
        // scheme prefix and the host-like tail before storage.
        for url in [
            r"https:\\alice:1234\tok@evil.example.invalid",
            r"https:/\alice:1234/tok@evil.example.invalid",
            r"https:\/alice:1234/tok@evil.example.invalid",
            r"http:\\alice:1234\tok@evil.example.invalid",
            "https:alice:1234/tok@evil.example.invalid",
        ] {
            sessions
                .record_navigation("one", "main", url, None)
                .await
                .unwrap();
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.url_history,
            [
                "https://evil.example.invalid/",
                "https://evil.example.invalid/",
                "https://evil.example.invalid/",
                "http://evil.example.invalid/",
                "https://evil.example.invalid/",
            ]
        );
        let rendered = format!("{info:?}");
        for secret in ["alice", "1234", "tok"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
    }

    #[tokio::test]
    async fn history_urls_truncate_at_utf8_boundaries() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        let url = format!("https://example.test/{}", "é".repeat(MAX_HISTORY_URL_BYTES));
        sessions
            .record_navigation("one", "main", &url, None)
            .await
            .unwrap();

        let info = sessions.info("one", "main").await.unwrap();
        let recorded = info.url_history.first().unwrap();
        assert!(url.len() > MAX_HISTORY_URL_BYTES);
        assert!(recorded.len() <= MAX_HISTORY_URL_BYTES);
        assert!(recorded.starts_with("https://example.test/"));
        assert!(recorded.is_char_boundary(recorded.len()));
        // Also verify direct UTF-8 boundary truncation on raw multibyte strings.
        let multibyte = format!("https://example.test/{}", "é".repeat(MAX_HISTORY_URL_BYTES));
        let truncated = truncate_utf8_bounded(&multibyte, MAX_HISTORY_URL_BYTES);
        assert!(truncated.len() <= MAX_HISTORY_URL_BYTES);
        assert!(truncated.len() >= MAX_HISTORY_URL_BYTES - 1);
        assert!(truncated.ends_with('é'));
    }

    #[tokio::test]
    async fn titles_and_dialog_text_are_redacted_capped_and_re_redacted_on_serialization() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        // A title that is a bare URL loses its userinfo, query, and fragment.
        sessions
            .set_title(
                "one",
                "main",
                Some(
                    "https://alice:top_secret_pw@example.test/private?token=tok_leak_99#f"
                        .to_owned(),
                ),
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(
            info.last_title.as_deref(),
            Some("https://example.test/private")
        );

        // Mixed-text titles have credential shapes redacted.
        sessions
            .set_title(
                "one",
                "main",
                Some("Signed in with password=hunter2secret and sk-abcdefghijklmnop".to_owned()),
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        let stored_title = info.last_title.as_deref().unwrap();
        assert!(!stored_title.contains("hunter2secret"), "{stored_title}");
        assert!(
            !stored_title.contains("sk-abcdefghijklmnop"),
            "{stored_title}"
        );
        assert!(stored_title.contains("[REDACTED]"), "{stored_title}");

        // Titles, dialog messages, and default prompts are capped at 4_096 bytes.
        sessions
            .set_title("one", "main", Some("x".repeat(MAX_SESSION_TEXT_BYTES * 2)))
            .await
            .unwrap();
        sessions
            .set_dialog(
                "one",
                "main",
                DialogState {
                    open: true,
                    kind: Some("k".repeat(MAX_SESSION_TEXT_BYTES * 2)),
                    message: Some("m".repeat(MAX_SESSION_TEXT_BYTES * 2)),
                    default_prompt: Some("p".repeat(MAX_SESSION_TEXT_BYTES * 2)),
                },
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        assert!(
            info.last_title
                .as_deref()
                .is_some_and(|title| title.len() <= MAX_SESSION_TEXT_BYTES)
        );
        assert!(
            info.dialog
                .kind
                .as_deref()
                .is_some_and(|kind| kind.len() <= MAX_SESSION_TEXT_BYTES)
        );
        assert!(
            info.dialog
                .message
                .as_deref()
                .is_some_and(|message| message.len() <= MAX_SESSION_TEXT_BYTES)
        );
        assert!(
            info.dialog
                .default_prompt
                .as_deref()
                .is_some_and(|prompt| prompt.len() <= MAX_SESSION_TEXT_BYTES)
        );

        // Serialization re-applies the redaction even for hand-built values.
        let mut crafted = info.clone();
        crafted.last_title = Some("https://user:secret@example.test/?token=1#f".to_owned());
        crafted.url_history = vec!["https://user:secret@example.test/path?token=2#frag".to_owned()];
        crafted.dialog = DialogState {
            open: true,
            kind: Some("k".repeat(MAX_SESSION_TEXT_BYTES * 2)),
            message: Some("password=hunter2secret".to_owned()),
            default_prompt: None,
        };
        let serialized = serde_json::to_value(&crafted).unwrap();
        let rendered = serialized.to_string();
        assert!(!rendered.contains("secret"), "{rendered}");
        assert!(!rendered.contains("token=1"), "{rendered}");
        assert!(!rendered.contains("token=2"), "{rendered}");
        assert!(!rendered.contains("hunter2secret"), "{rendered}");
        assert!(rendered.contains("https://example.test/path"), "{rendered}");
        let dialog_kind = serialized["dialog"]["kind"].as_str().unwrap();
        assert!(dialog_kind.len() <= MAX_SESSION_TEXT_BYTES);
    }

    #[tokio::test]
    async fn embedded_url_secrets_are_stripped_from_titles_dialogs_and_serialized_info() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        let raw =
            "Continue at https://alice:s3cr3t@example.invalid/cb?code=one-time-secret#fragment";
        let expected = "Continue at https://example.invalid/cb";

        sessions
            .set_title("one", "main", Some(raw.to_owned()))
            .await
            .unwrap();
        sessions
            .set_dialog(
                "one",
                "main",
                DialogState {
                    open: true,
                    kind: Some("alert".to_owned()),
                    message: Some(raw.to_owned()),
                    default_prompt: Some(raw.to_owned()),
                },
            )
            .await
            .unwrap();

        let info = sessions.info("one", "main").await.unwrap();
        assert_eq!(info.last_title.as_deref(), Some(expected));
        assert_eq!(info.dialog.message.as_deref(), Some(expected));
        assert_eq!(info.dialog.default_prompt.as_deref(), Some(expected));

        // Serialization re-sanitizes each field even for hand-built values.
        let mut crafted = info.clone();
        crafted.last_title = Some(raw.to_owned());
        crafted.dialog.message = Some(raw.to_owned());
        crafted.dialog.default_prompt = Some(raw.to_owned());
        let serialized = serde_json::to_value(&crafted).unwrap();
        let rendered = serialized.to_string();
        for secret in ["alice", "s3cr3t", "code=one-time-secret", "#fragment"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
        assert_eq!(serialized["last_title"].as_str(), Some(expected));
        assert_eq!(serialized["dialog"]["message"].as_str(), Some(expected));
        assert_eq!(
            serialized["dialog"]["default_prompt"].as_str(),
            Some(expected)
        );
    }

    #[test]
    fn embedded_urls_are_stripped_across_mixed_case_punctuation_and_multiple_occurrences() {
        assert_eq!(
            strip_url_sensitive_parts(
                "multiple URLs: http://a:b@one.test/p?q=1 and https://c:d@two.test/x#frag"
            ),
            "multiple URLs: http://one.test/p and https://two.test/x"
        );
        assert_eq!(
            strip_url_sensitive_parts("(see HTTPS://user:pass@example.test/path?token=abc#sec.)"),
            "(see https://example.test/path.)"
        );
        assert_eq!(
            strip_url_sensitive_parts("\"HTTPS://user:pass@example.test/path?token=abc#sec\"."),
            "\"https://example.test/path\"."
        );
        assert_eq!(
            strip_url_sensitive_parts(
                "balanced https://u:p@example.test/foo_(bar)?token=abc#frag and <http://x:y@other.test/z?q=1>!"
            ),
            "balanced https://example.test/foo_(bar) and <http://other.test/z>!"
        );
        assert_eq!(
            strip_url_sensitive_parts("Plain title: what? alice@example.test"),
            "Plain title: what? alice@example.test"
        );
    }

    #[test]
    fn enclosed_urls_preserve_matching_delimiters() {
        assert_eq!(
            strip_url_sensitive_parts("\"https://alice:pw@example.test/p?q=1\" next"),
            "\"https://example.test/p\" next"
        );
        assert_eq!(
            strip_url_sensitive_parts("<https://alice:pw@example.test/p?q=1>"),
            "<https://example.test/p>"
        );
        assert_eq!(
            strip_url_sensitive_parts("\"https://example.test\""),
            "\"https://example.test/\""
        );
        assert_eq!(
            strip_url_sensitive_parts("<https://example.test>"),
            "<https://example.test/>"
        );
        assert_eq!(
            strip_url_sensitive_parts("'https://example.test'"),
            "'https://example.test/'"
        );
        assert_eq!(
            strip_url_sensitive_parts("`https://example.test`"),
            "`https://example.test/`"
        );
    }

    #[test]
    fn malformed_embedded_http_urls_fail_closed_without_leaking_secrets() {
        let malformed_space =
            "Malformed https://alice:s3cr3t@bad host:99999/cb?code=one-time-secret#frag tail";
        assert_eq!(
            strip_url_sensitive_parts(malformed_space),
            "Malformed https://bad host:99999/cb tail"
        );
        assert_eq!(
            strip_url_sensitive_parts(
                "https://alice:s3cr3t@bad host:99999/cb?code=one-time-secret#frag"
            ),
            "https://bad host:99999/cb"
        );
        for malformed in [
            malformed_space,
            "Malformed https://alice:s3cr3t@bad.test:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@[::1/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad/path?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\r\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\u{00a0}host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\"host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t\n@host.example/cb?code=one-time-secret#frag tail",
        ] {
            let stripped = strip_url_sensitive_parts(malformed);
            for secret in ["alice", "s3cr3t", "code=one-time-secret", "#frag"] {
                assert!(!stripped.contains(secret), "{secret} leaked in {stripped}");
            }
            assert!(stripped.contains("Malformed https://"), "{stripped}");
            assert!(stripped.ends_with(" tail"), "{stripped}");
        }
    }

    #[tokio::test]
    async fn split_malformed_url_continuations_are_scrubbed_in_session_fields() {
        let sessions = BrowserSessionManager::default();
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        for raw in [
            // Whitespace (LF, CRLF, NBSP) and stray quotes, angle brackets, and
            // backticks split the userinfo from its authority.
            "Malformed https://alice:s3cr3t@bad\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\r\nhost:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\u{00a0}host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad\"host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad'host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad<host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad>host:99999/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@bad`host:99999/cb?code=one-time-secret#frag tail",
            // Split userinfo rejoins dotted and single-label hosts alike, with
            // or without a path, query, or fragment.
            "Malformed https://alice:s3cr3t\n@host.example/cb?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t\n@localhost?code=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t\n@localhost tail",
            // A single-label host without an `@` still continues when it
            // carries a query or fragment without a slash.
            "Malformed https://alice:s3cr3t@bad\nhost?code=one-time-secret#frag tail",
        ] {
            sessions
                .set_title("one", "main", Some(raw.to_owned()))
                .await
                .unwrap();
            sessions
                .set_dialog(
                    "one",
                    "main",
                    DialogState {
                        open: true,
                        kind: Some("alert".to_owned()),
                        message: Some(raw.to_owned()),
                        default_prompt: Some(raw.to_owned()),
                    },
                )
                .await
                .unwrap();

            let info = sessions.info("one", "main").await.unwrap();
            for value in [
                info.last_title.as_deref().unwrap(),
                info.dialog.message.as_deref().unwrap(),
                info.dialog.default_prompt.as_deref().unwrap(),
            ] {
                for secret in ["alice", "s3cr3t", "code=one-time-secret", "#frag"] {
                    assert!(!value.contains(secret), "{secret} leaked in {value:?}");
                }
                assert!(value.starts_with("Malformed "), "{value:?}");
                assert!(value.ends_with(" tail"), "{value:?}");
            }

            let mut crafted = info.clone();
            crafted.last_title = Some(raw.to_owned());
            crafted.dialog.kind = Some("alert".to_owned());
            crafted.dialog.message = Some(raw.to_owned());
            crafted.dialog.default_prompt = Some(raw.to_owned());
            let serialized = serde_json::to_value(&crafted).unwrap();
            for value in [
                serialized["last_title"].as_str().unwrap(),
                serialized["dialog"]["message"].as_str().unwrap(),
                serialized["dialog"]["default_prompt"].as_str().unwrap(),
            ] {
                for secret in ["alice", "s3cr3t", "code=one-time-secret", "#frag"] {
                    assert!(!value.contains(secret), "{secret} leaked in {value:?}");
                }
                assert!(value.starts_with("Malformed "), "{value:?}");
                assert!(value.ends_with(" tail"), "{value:?}");
            }
        }

        // A bare valid URL followed by an ordinary prose question keeps the
        // question intact: the trailing `?` with nothing after it never looks
        // like a continuation.
        let prose = "See https://example.test why?";
        sessions
            .set_title("one", "main", Some(prose.to_owned()))
            .await
            .unwrap();
        sessions
            .set_dialog(
                "one",
                "main",
                DialogState {
                    open: true,
                    kind: Some("alert".to_owned()),
                    message: Some(prose.to_owned()),
                    default_prompt: Some(prose.to_owned()),
                },
            )
            .await
            .unwrap();
        let info = sessions.info("one", "main").await.unwrap();
        let expected = "See https://example.test/ why?";
        for value in [
            info.last_title.as_deref().unwrap(),
            info.dialog.message.as_deref().unwrap(),
            info.dialog.default_prompt.as_deref().unwrap(),
        ] {
            assert_eq!(value, expected);
        }

        let mut crafted = info.clone();
        crafted.last_title = Some(prose.to_owned());
        crafted.dialog.message = Some(prose.to_owned());
        crafted.dialog.default_prompt = Some(prose.to_owned());
        let serialized = serde_json::to_value(&crafted).unwrap();
        for value in [
            serialized["last_title"].as_str().unwrap(),
            serialized["dialog"]["message"].as_str().unwrap(),
            serialized["dialog"]["default_prompt"].as_str().unwrap(),
        ] {
            assert_eq!(value, expected);
        }
    }

    #[tokio::test]
    async fn list_sessions_never_enumerates_across_namespaces() {
        let sessions = BrowserSessionManager::default();
        for (namespace, tab) in [("one", "main"), ("one", "extra"), ("two", "main")] {
            sessions
                .open_session(namespace, tab, Arc::new(CountingTransport::default()))
                .await
                .unwrap();
        }
        let listed = sessions.list_sessions("one").await;
        assert_eq!(listed.len(), 2);
        assert!(listed.iter().all(|info| info.session_id == "one"));
        let two = sessions.list_sessions("two").await;
        assert_eq!(two.len(), 1);
        assert_eq!(two[0].session_id, "two");
        assert!(
            sessions.list_sessions("missing").await.is_empty(),
            "unknown namespaces list nothing"
        );
    }

    #[tokio::test]
    async fn expired_tabs_cannot_be_resurrected_by_update_or_info() {
        let transport = Arc::new(CountingTransport::default());
        let sessions = BrowserSessionManager::new(Duration::from_millis(1));
        sessions
            .open_session("one", "main", transport.clone())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;

        let error = sessions
            .set_title("one", "main", Some("late".to_owned()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert!(error.to_string().contains("expired"), "{error}");
        for result in [
            sessions.info("one", "main").await.map(|_| ()),
            sessions
                .record_navigation("one", "main", "https://example.test/", None)
                .await,
            sessions
                .set_dialog("one", "main", DialogState::default())
                .await,
        ] {
            let error = result.unwrap_err();
            assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        }

        assert_eq!(sessions.session_count().await, 0);
        assert_eq!(transport.close_count(), 1);
    }

    #[tokio::test]
    async fn expired_tabs_are_swept_before_capacity_enforcement() {
        let first = Arc::new(CountingTransport::default());
        // The second tab must stay live until the limit is checked again.
        let sessions = BrowserSessionManager::with_config(SessionConfig {
            idle_ttl: Duration::from_millis(500),
            max_sessions: 1,
            ..SessionConfig::default()
        });
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(600)).await;

        // The idle tab must not consume the single capacity slot.
        let second = Arc::new(CountingTransport::default());
        sessions
            .open_session("two", "main", second.clone())
            .await
            .unwrap();
        assert_eq!(sessions.session_count().await, 1);
        assert_eq!(first.close_count(), 1);
        assert_eq!(second.close_count(), 0);

        // A live tab still enforces the limit.
        let error = sessions
            .open_session("three", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[tokio::test]
    async fn open_session_rejection_rolls_back_the_rejected_transport() {
        let sessions = BrowserSessionManager::with_config(SessionConfig {
            max_sessions: 2,
            max_tabs_per_session: 1,
            ..SessionConfig::default()
        });
        let first = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();

        // A rejected duplicate open of the registered (shared) transport must
        // not tear down the live tab that still uses it.
        let error = sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(first.close_count(), 0);

        // The per-namespace limit is enforced alongside the global cap and
        // closes the freshly rejected transport.
        let namespace_rejected = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("one", "extra", namespace_rejected.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("tab limit"), "{error}");
        assert_eq!(namespace_rejected.close_count(), 1);

        // Invalid component names fail before insertion and roll back too.
        let invalid = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("bad name!", "main", invalid.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(invalid.close_count(), 1);

        // Filling the namespace pool makes the global limit reject a third
        // namespace, and that rejected transport is closed as well.
        let second = Arc::new(CountingTransport::default());
        sessions
            .open_session("two", "main", second.clone())
            .await
            .unwrap();
        let global = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("three", "main", global.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("session limit"), "{error}");
        assert_eq!(global.close_count(), 1);
        assert_eq!(first.close_count(), 0);
        assert_eq!(second.close_count(), 0);
        assert_eq!(sessions.session_count().await, 2);
    }

    #[tokio::test]
    async fn closing_or_expiring_the_last_tab_clears_queued_dialogs() {
        let sessions = BrowserSessionManager::default();
        let first = Arc::new(CountingTransport::default());
        let second = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();
        sessions
            .open_session("one", "aux", second.clone())
            .await
            .unwrap();
        let dialogs = sessions.dialog_registry();
        dialogs
            .enqueue(
                "one",
                crate::PendingDialog::new(
                    "d-1",
                    "alert",
                    "Blocked",
                    "",
                    "https://example.test/",
                    "target-1",
                ),
            )
            .unwrap();
        assert_eq!(dialogs.len("one"), 1);

        // Closing one of two tabs retains the queued dialog.
        sessions.close_session("one", "aux").await.unwrap();
        assert_eq!(dialogs.len("one"), 1);

        // Closing the last tab clears the namespace dialog queue.
        sessions.close_session("one", "main").await.unwrap();
        assert_eq!(dialogs.len("one"), 0);
        assert!(dialogs.is_empty("one"));
        assert_eq!(first.close_count(), 1);
        assert_eq!(second.close_count(), 1);

        // Expiry-driven eviction clears the queue as well.
        let expiring = BrowserSessionManager::new(Duration::from_millis(1));
        let transport = Arc::new(CountingTransport::default());
        expiring
            .open_session("two", "main", transport.clone())
            .await
            .unwrap();
        let expiring_dialogs = expiring.dialog_registry();
        expiring_dialogs
            .enqueue(
                "two",
                crate::PendingDialog::new(
                    "d-2",
                    "confirm",
                    "Also blocked",
                    "",
                    "https://example.test/",
                    "target-2",
                ),
            )
            .unwrap();
        tokio::time::sleep(Duration::from_millis(10)).await;
        let error = expiring
            .transport("two", "main")
            .await
            .err()
            .expect("expected expired error");
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert!(error.to_string().contains("expired"), "{error}");
        assert_eq!(expiring_dialogs.len("two"), 0);
        assert_eq!(transport.close_count(), 1);
    }

    #[tokio::test]
    async fn closed_tab_is_evicted_exactly_once_under_concurrent_entry_points() {
        let sessions = Arc::new(BrowserSessionManager::default());
        let transport = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", transport.clone())
            .await
            .unwrap();
        transport.peer_close();

        let mut tasks = Vec::new();
        for _ in 0..8 {
            let sessions = Arc::clone(&sessions);
            tasks.push(tokio::spawn(async move {
                let updated = sessions
                    .set_title("one", "main", Some("raced".to_owned()))
                    .await;
                let listed = sessions.list_sessions("one").await;
                (updated.is_ok(), listed.is_empty())
            }));
        }
        let results = join_all(tasks).await;
        for result in results {
            let (updated, listed_empty) = result.unwrap();
            assert!(!updated, "a closed tab must never be mutated");
            assert!(listed_empty, "a closed tab must never be listed");
        }
        // Exactly one eviction closed the transport; every other racer saw a
        // missing entry instead of touching stale state.
        assert_eq!(transport.close_count(), 1);
        assert_eq!(sessions.session_count().await, 0);
    }

    #[tokio::test]
    async fn concurrent_updates_of_a_live_tab_apply_atomically() {
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session("one", "main", Arc::new(CountingTransport::default()))
            .await
            .unwrap();

        let mut tasks = Vec::new();
        for index in 0..8 {
            let sessions = Arc::clone(&sessions);
            tasks.push(tokio::spawn(async move {
                for round in 0..4 {
                    sessions
                        .set_title("one", "main", Some(format!("title-{index}-{round}")))
                        .await
                        .unwrap();
                    let info = sessions.info("one", "main").await.unwrap();
                    assert_eq!(info.tab, "main");
                    assert!(
                        info.last_title
                            .as_deref()
                            .is_some_and(|title| title.starts_with("title-"))
                    );
                    sessions.transport("one", "main").await.unwrap();
                    assert_eq!(sessions.list_sessions("one").await.len(), 1);
                }
            }));
        }
        for task in tasks {
            task.await.unwrap();
        }
        let info = sessions.info("one", "main").await.unwrap();
        assert!(
            info.last_title
                .as_deref()
                .is_some_and(|title| title.starts_with("title-"))
        );
    }

    #[derive(Default)]
    struct CloseAwareTransport {
        closed: std::sync::atomic::AtomicBool,
        closes: AtomicUsize,
    }

    impl CloseAwareTransport {
        fn peer_close(&self) {
            self.closed.store(true, Ordering::SeqCst);
        }

        fn close_count(&self) -> usize {
            self.closes.load(Ordering::SeqCst)
        }
    }

    #[async_trait]
    impl CdpTransport for CloseAwareTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        fn is_closed(&self) -> bool {
            self.closed.load(Ordering::SeqCst)
        }

        async fn close(&self) -> HermesResult<()> {
            self.closed.store(true, Ordering::SeqCst);
            self.closes.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn closed_tabs_are_absent_from_every_session_entry_point() {
        let sessions = BrowserSessionManager::with_config(SessionConfig {
            max_sessions: 1,
            ..SessionConfig::default()
        });

        let first = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", first.clone())
            .await
            .unwrap();
        first.peer_close();
        let second = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", second.clone())
            .await
            .unwrap();
        assert_eq!(first.close_count(), 1);
        assert_eq!(sessions.session_count().await, 1);

        second.peer_close();
        assert_eq!(sessions.list_sessions("one").await.len(), 0);
        assert_eq!(second.close_count(), 1);
        assert_eq!(sessions.session_count().await, 0);

        let third = Arc::new(CloseAwareTransport::default());
        sessions
            .open_session("one", "main", third.clone())
            .await
            .unwrap();
        third.peer_close();
        assert_eq!(sessions.cleanup_expired().await.unwrap(), 1);
        assert_eq!(third.close_count(), 1);
        assert_eq!(sessions.session_count().await, 0);
    }

    #[tokio::test]
    async fn with_live_transport_rejects_a_closed_transport_awaiting_sweep() {
        let sessions = BrowserSessionManager::default();
        let transport = Arc::new(CloseAwareTransport::default());
        let dyn_transport: Arc<dyn CdpTransport> = Arc::clone(&transport) as Arc<dyn CdpTransport>;
        sessions
            .open_session("one", "main", Arc::clone(&dyn_transport))
            .await
            .unwrap();
        assert_eq!(
            sessions
                .with_live_transport("one", &dyn_transport, || "enqueued")
                .await,
            Some("enqueued")
        );
        // A transport whose connection already closed but whose map entry
        // still awaits the next sweep must never enqueue stale dialog work.
        transport.peer_close();
        assert_eq!(
            sessions
                .with_live_transport("one", &dyn_transport, || "enqueued")
                .await,
            None
        );
    }

    struct HungTransport;

    #[async_trait]
    impl CdpTransport for HungTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            std::future::pending::<()>().await;
            Ok(())
        }
    }

    struct FailingCloseTransport;

    #[async_trait]
    impl CdpTransport for FailingCloseTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            Err(HermesError::Protocol("close exploded".to_owned()))
        }
    }

    #[tokio::test]
    async fn cleanup_expired_bounds_hung_and_failing_closes_concurrently() {
        // Every open sweeps expired tabs, so all six must be opened within one
        // idle lifetime for the cleanup below to find them together.
        let sessions = BrowserSessionManager::new(Duration::from_millis(500));
        for idx in 0..4 {
            sessions
                .open_session(&format!("hung-{idx}"), "main", Arc::new(HungTransport))
                .await
                .unwrap();
        }
        sessions
            .open_session("fail", "main", Arc::new(FailingCloseTransport))
            .await
            .unwrap();
        let healthy = Arc::new(CountingTransport::default());
        sessions
            .open_session("ok", "main", healthy.clone())
            .await
            .unwrap();
        tokio::time::sleep(Duration::from_millis(600)).await;

        let started = Instant::now();
        let cleaned = sessions.cleanup_expired().await.unwrap();
        let elapsed = started.elapsed();
        assert_eq!(cleaned, 6);
        assert_eq!(sessions.session_count().await, 0);
        assert_eq!(healthy.close_count(), 1);
        // All 4 hung transports must time out concurrently within ~CDP_CLOSE_TIMEOUT, not 4x.
        assert!(
            elapsed < Duration::from_secs(4),
            "cleanup_expired took {elapsed:?}"
        );
    }

    async fn expire_tabs(sessions: &BrowserSessionManager, tabs: &[(&str, &str)]) {
        tokio::time::sleep(Duration::from_millis(15)).await;
        let targets = tabs
            .iter()
            .map(|(session_id, tab)| key(session_id, tab))
            .collect::<BTreeSet<_>>();
        let mut registered = sessions.sessions.write().await;
        for (existing, session) in &mut *registered {
            if !targets.contains(existing) {
                session.touch();
            }
        }
    }

    #[tokio::test]
    async fn shared_transport_survives_single_tab_close_and_rejects_cross_tenant_reuse() {
        let sessions = BrowserSessionManager::default();
        let shared = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", shared.clone())
            .await
            .unwrap();
        sessions
            .open_session("one", "aux", shared.clone())
            .await
            .unwrap();

        let error = sessions
            .open_session("two", "main", shared.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("different session"), "{error}");
        assert_eq!(shared.close_count(), 0);
        assert_eq!(sessions.session_count().await, 2);

        assert!(sessions.close_session("one", "main").await.unwrap());
        assert_eq!(shared.close_count(), 0);
        sessions
            .transport("one", "aux")
            .await
            .unwrap()
            .command("Runtime.evaluate", json!({"expression": "1"}))
            .await
            .unwrap();
        assert_eq!(sessions.list_sessions("one").await.len(), 1);

        assert!(sessions.close_session("one", "aux").await.unwrap());
        assert_eq!(shared.close_count(), 1);
    }

    #[tokio::test]
    async fn shared_transport_dialog_survives_until_last_sharing_tab_closes() {
        let sessions = BrowserSessionManager::default();
        let shared = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", shared.clone())
            .await
            .unwrap();
        sessions
            .open_session("one", "aux", shared.clone())
            .await
            .unwrap();
        let dialogs = sessions.dialog_registry();
        dialogs
            .enqueue_with_transport(
                "one",
                crate::PendingDialog::new(
                    "shared-dialog",
                    "alert",
                    "Waiting",
                    "",
                    "https://example.test/",
                    "target-aux",
                ),
                Some(shared.clone()),
            )
            .unwrap();

        assert!(sessions.close_session("one", "main").await.unwrap());
        assert_eq!(dialogs.len("one"), 1);
        assert_eq!(shared.close_count(), 0);
        assert_eq!(sessions.info("one", "aux").await.unwrap().tab, "aux");

        assert!(sessions.close_session("one", "aux").await.unwrap());
        assert_eq!(dialogs.len("one"), 0);
        assert_eq!(shared.close_count(), 1);
    }

    #[tokio::test]
    async fn targeted_eviction_preserves_a_shared_transport_with_a_live_tab() {
        let sessions = BrowserSessionManager::new(Duration::from_millis(5));
        let shared = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", shared.clone())
            .await
            .unwrap();
        sessions
            .open_session("one", "aux", shared.clone())
            .await
            .unwrap();
        let dialogs = sessions.dialog_registry();
        dialogs
            .enqueue_with_transport(
                "one",
                crate::PendingDialog::new(
                    "shared-dialog",
                    "alert",
                    "Waiting",
                    "",
                    "https://example.test/",
                    "target-aux",
                ),
                Some(shared.clone()),
            )
            .unwrap();
        expire_tabs(&sessions, &[("one", "main")]).await;

        let error = sessions
            .set_title("one", "main", Some("too late".to_owned()))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert_eq!(shared.close_count(), 0);
        assert_eq!(dialogs.len("one"), 1);
        assert_eq!(sessions.info("one", "aux").await.unwrap().tab, "aux");

        assert_eq!(sessions.close_all().await.unwrap(), 1);
        assert_eq!(dialogs.len("one"), 0);
        assert_eq!(shared.close_count(), 1);
    }

    #[tokio::test]
    async fn sweep_preserves_live_shared_transports_and_active_namespace_dialogs() {
        let sessions = BrowserSessionManager::new(Duration::from_millis(5));
        let shared = Arc::new(CountingTransport::default());
        let expiring = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", shared.clone())
            .await
            .unwrap();
        sessions
            .open_session("one", "aux", shared.clone())
            .await
            .unwrap();
        sessions
            .open_session("two", "main", expiring.clone())
            .await
            .unwrap();
        expire_tabs(&sessions, &[("one", "main"), ("two", "main")]).await;

        let dialogs = sessions.dialog_registry();
        for (session_id, transport) in [
            ("one", Arc::clone(&shared) as Arc<dyn CdpTransport>),
            ("two", Arc::clone(&expiring) as Arc<dyn CdpTransport>),
        ] {
            dialogs
                .enqueue_with_transport(
                    session_id,
                    crate::PendingDialog::new(
                        "dialog",
                        "alert",
                        "Waiting",
                        "",
                        "https://example.test/",
                        "target",
                    ),
                    Some(transport),
                )
                .unwrap();
        }

        assert_eq!(sessions.cleanup_expired().await.unwrap(), 2);
        assert_eq!(shared.close_count(), 0);
        assert_eq!(expiring.close_count(), 1);
        assert_eq!(dialogs.len("one"), 1);
        assert_eq!(dialogs.len("two"), 0);
        assert_eq!(sessions.list_sessions("one").await.len(), 1);

        assert_eq!(sessions.close_all().await.unwrap(), 1);
        assert_eq!(shared.close_count(), 1);
    }

    #[tokio::test]
    async fn shared_transports_are_deduplicated_during_close_all_and_sweep() {
        let sessions = BrowserSessionManager::default();
        let shared = Arc::new(CountingTransport::default());
        for tab in ["main", "aux"] {
            sessions
                .open_session("one", tab, shared.clone())
                .await
                .unwrap();
        }
        assert_eq!(sessions.close_all().await.unwrap(), 2);
        assert_eq!(shared.close_count(), 1);

        let sessions = BrowserSessionManager::default();
        let shared = Arc::new(CloseAwareTransport::default());
        for tab in ["main", "aux"] {
            sessions
                .open_session("one", tab, shared.clone())
                .await
                .unwrap();
        }
        shared.peer_close();
        assert_eq!(sessions.cleanup_expired().await.unwrap(), 2);
        assert_eq!(shared.close_count(), 1);
    }

    #[tokio::test]
    async fn invalid_open_does_not_sweep_before_name_validation() {
        let sessions = BrowserSessionManager::new(Duration::from_millis(5));
        let existing = Arc::new(CountingTransport::default());
        sessions
            .open_session("one", "main", existing.clone())
            .await
            .unwrap();
        expire_tabs(&sessions, &[("one", "main")]).await;

        let rejected = Arc::new(CountingTransport::default());
        let error = sessions
            .open_session("bad namespace", "main", rejected.clone())
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(rejected.close_count(), 1);
        assert_eq!(existing.close_count(), 0);
        assert_eq!(sessions.sessions.read().await.len(), 1);

        assert_eq!(sessions.cleanup_expired().await.unwrap(), 1);
        assert_eq!(existing.close_count(), 1);
    }

    #[test]
    fn whitespace_cannot_hide_embedded_url_credentials() {
        for separator in ['\t', '\n', '\r', '\u{a0}'] {
            let raw = format!(
                "https://first.test/{separator}https://alice:s3cr3t@second.test/cb?code=secret#frag"
            );
            let expected = format!("https://first.test/{separator}https://second.test/cb");
            assert_eq!(strip_url_sensitive_parts(&raw), expected);
        }
    }

    #[test]
    fn redaction_and_history_inputs_are_bounded_before_processing() {
        let oversized = "é".repeat(MAX_REDACTION_INPUT_BYTES);
        assert!(oversized.len() > MAX_REDACTION_INPUT_BYTES);
        let redacted = redact_session_text(&oversized);
        assert!(redacted.len() <= MAX_SESSION_TEXT_BYTES);
        assert!(redacted.is_char_boundary(redacted.len()));
        assert!(redacted.chars().all(|character| character == 'é'));

        let oversized_url = format!(
            "https://example.test/{}",
            "x".repeat(MAX_REDACTION_INPUT_BYTES)
        );
        assert!(oversized_url.len() > MAX_REDACTION_INPUT_BYTES);
        let error = sanitize_history_url(&oversized_url).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("65536"), "{error}");
    }

    #[test]
    fn configured_viewports_are_clamped_to_supported_bounds() {
        for (configured, expected) in [
            (
                Viewport {
                    width: 0,
                    height: 0,
                },
                Viewport {
                    width: 1,
                    height: 1,
                },
            ),
            (
                Viewport {
                    width: u32::MAX,
                    height: u32::MAX,
                },
                Viewport {
                    width: MAX_VIEWPORT_DIMENSION,
                    height: MAX_VIEWPORT_DIMENSION,
                },
            ),
            (
                Viewport {
                    width: 640,
                    height: 480,
                },
                Viewport {
                    width: 640,
                    height: 480,
                },
            ),
        ] {
            let sessions = BrowserSessionManager::with_config(SessionConfig {
                viewport: configured,
                ..SessionConfig::default()
            });
            assert_eq!(sessions.config.viewport, expected);
        }
    }

    #[test]
    fn viewport_and_dialog_deserialization_validate_and_sanitize() {
        let viewport = Viewport::new(800, 600).unwrap();
        let serialized = serde_json::to_value(viewport).unwrap();
        let decoded: Viewport = serde_json::from_value(serialized).unwrap();
        assert_eq!(decoded, viewport);
        for invalid in [
            json!({"width": 0, "height": 100}),
            json!({"width": 100, "height": MAX_VIEWPORT_DIMENSION + 1}),
        ] {
            assert!(serde_json::from_value::<Viewport>(invalid).is_err());
        }

        let dialog: DialogState = serde_json::from_value(json!({
            "open": true,
            "kind": "k".repeat(MAX_SESSION_TEXT_BYTES * 2),
            "message": "Open https://alice:s3cr3t@example.test/cb?code=secret#frag",
            "default_prompt": "password=hunter2secret"
        }))
        .unwrap();
        assert!(dialog.open);
        assert_eq!(
            dialog.kind.as_deref().map(str::len),
            Some(MAX_SESSION_TEXT_BYTES)
        );
        assert_eq!(
            dialog.message.as_deref(),
            Some("Open https://example.test/cb")
        );
        let prompt = dialog.default_prompt.as_deref().unwrap();
        assert!(!prompt.contains("hunter2secret"), "{prompt}");
        assert!(prompt.contains("[REDACTED]"), "{prompt}");

        let ordinary = DialogState {
            open: true,
            kind: Some("confirm".to_owned()),
            message: Some("Continue?".to_owned()),
            default_prompt: None,
        };
        let serialized = serde_json::to_value(&ordinary).unwrap();
        let decoded: DialogState = serde_json::from_value(serialized).unwrap();
        assert_eq!(decoded, ordinary);
    }

    #[test]
    fn session_info_deserialization_validates_names_and_sanitizes_metadata() {
        let ordinary = BrowserSessionInfo {
            session_id: "one".to_owned(),
            tab: "main".to_owned(),
            url_history: vec![
                "https://example.test/start".to_owned(),
                "about:blank".to_owned(),
            ],
            last_title: Some("Quarterly report".to_owned()),
            dialog: DialogState {
                open: true,
                kind: Some("confirm".to_owned()),
                message: Some("Continue?".to_owned()),
                default_prompt: None,
            },
            viewport: Viewport::new(800, 600).unwrap(),
            created_at: OffsetDateTime::UNIX_EPOCH,
            last_activity: OffsetDateTime::UNIX_EPOCH,
        };
        let serialized = serde_json::to_value(&ordinary).unwrap();
        let decoded: BrowserSessionInfo = serde_json::from_value(serialized.clone()).unwrap();
        assert_eq!(decoded, ordinary);

        let mut crafted = serialized.clone();
        crafted["url_history"] = json!([
            "https://alice:s3cr3t@example.test/cb?code=secret#frag",
            "about:blank"
        ]);
        crafted["last_title"] =
            json!("Continue https://alice:s3cr3t@example.test/cb?code=secret#frag");
        crafted["dialog"]["message"] = json!("password=hunter2secret");
        let decoded: BrowserSessionInfo = serde_json::from_value(crafted).unwrap();
        assert_eq!(
            decoded.url_history,
            ["https://example.test/cb", "about:blank"]
        );
        assert_eq!(
            decoded.last_title.as_deref(),
            Some("Continue https://example.test/cb")
        );
        assert!(
            !decoded
                .dialog
                .message
                .as_deref()
                .unwrap()
                .contains("hunter2secret")
        );

        for (field, value) in [("session_id", "bad namespace"), ("tab", "bad/name")] {
            let mut invalid = serialized.clone();
            invalid[field] = json!(value);
            assert!(
                serde_json::from_value::<BrowserSessionInfo>(invalid).is_err(),
                "invalid {field} must be rejected"
            );
        }

        let mut invalid = serialized;
        invalid["url_history"] = json!([format!(
            "https://example.test/{}",
            "x".repeat(MAX_REDACTION_INPUT_BYTES)
        )]);
        assert!(serde_json::from_value::<BrowserSessionInfo>(invalid).is_err());
    }

    #[test]
    fn deserialized_history_lookalike_urls_are_scrubbed() {
        let ordinary = BrowserSessionInfo {
            session_id: "one".to_owned(),
            tab: "main".to_owned(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: Viewport::default(),
            created_at: OffsetDateTime::UNIX_EPOCH,
            last_activity: OffsetDateTime::UNIX_EPOCH,
        };
        let serialized = serde_json::to_value(&ordinary).unwrap();
        // A crafted payload carrying split-userinfo lookalikes (dotted and
        // `localhost` usernames, explicit default ports) loses every raw
        // credential before the history is stored.
        let mut crafted = serialized.clone();
        crafted["url_history"] = json!([
            "https://alice.bob:1234/tok@evil.example.invalid",
            "https://alice:443/tok@evil.example.invalid",
            "http://alice:80/tok@evil.example.invalid",
            "https://localhost:1234/tok@evil.example.invalid",
            "https://alice:1234/tok@evil.example.invalid/@handle"
        ]);
        let decoded: BrowserSessionInfo = serde_json::from_value(crafted).unwrap();
        assert_eq!(
            decoded.url_history,
            [
                "https://evil.example.invalid/",
                "https://evil.example.invalid/",
                "http://evil.example.invalid/",
                "https://evil.example.invalid/",
                "https://evil.example.invalid/@handle",
            ]
        );
        let rendered = format!("{decoded:?}");
        for secret in ["alice", "bob", "tok", "localhost"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
    }

    #[test]
    fn deserialized_history_whatwg_slash_run_lookalikes_are_scrubbed() {
        let ordinary = BrowserSessionInfo {
            session_id: "one".to_owned(),
            tab: "main".to_owned(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: Viewport::default(),
            created_at: OffsetDateTime::UNIX_EPOCH,
            last_activity: OffsetDateTime::UNIX_EPOCH,
        };
        let serialized = serde_json::to_value(&ordinary).unwrap();
        // A crafted payload carrying WHATWG slash and backslash run
        // lookalikes loses every raw credential before the history is
        // stored.
        let mut crafted = serialized.clone();
        crafted["url_history"] = json!([
            r"https:\\alice:1234\tok@evil.example.invalid",
            r"https:/\alice:1234/tok@evil.example.invalid",
            "https:alice:1234/tok@evil.example.invalid"
        ]);
        let decoded: BrowserSessionInfo = serde_json::from_value(crafted).unwrap();
        assert_eq!(
            decoded.url_history,
            [
                "https://evil.example.invalid/",
                "https://evil.example.invalid/",
                "https://evil.example.invalid/"
            ]
        );
        let rendered = format!("{decoded:?}");
        for secret in ["alice", "1234", "tok"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
    }

    #[test]
    fn malformed_continuations_and_backslash_authorities_are_sanitized() {
        assert_eq!(
            strip_url_sensitive_parts("http://example.com ?token=secret"),
            "http://example.com "
        );
        assert_eq!(
            strip_url_sensitive_parts("http://example.com #token=secret"),
            "http://example.com "
        );
        assert_eq!(
            strip_url_sensitive_parts("http://example.com ?"),
            "http://example.com/ ?"
        );
        assert_eq!(
            strip_url_sensitive_parts("http://example.com #"),
            "http://example.com/ #"
        );
        assert_eq!(
            strip_malformed_url_token("http://alice:s3cr3t@example.test:99999\\path?token=secret"),
            "http://example.test:99999\\path"
        );
    }

    #[test]
    fn slash_leading_malformed_url_continuations_are_scrubbed() {
        for raw in [
            "Malformed https://example.com /path?token=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@example.com /path?token=one-time-secret#frag tail",
            "Malformed https://example.com\n/path?token=one-time-secret#frag tail",
            "Malformed https://alice:s3cr3t@example.com\r\n/path?token=one-time-secret#frag tail",
        ] {
            let stripped = strip_url_sensitive_parts(raw);
            for secret in ["alice", "s3cr3t", "token=one-time-secret", "#frag"] {
                assert!(!stripped.contains(secret), "{secret} leaked in {stripped}");
            }
            assert!(stripped.starts_with("Malformed "), "{stripped}");
            assert!(stripped.ends_with(" tail"), "{stripped}");
        }

        // A path continuation without query or fragment data never rejoins.
        assert_eq!(
            strip_url_sensitive_parts("see https://example.com /tmp for details"),
            "see https://example.com/ /tmp for details"
        );

        // Stored session text fields scrub the same split shapes.
        let redacted = redact_session_text("kind https://example.com /path?token=one-time-secret");
        assert!(!redacted.contains("token=one-time-secret"), "{redacted}");
    }

    #[test]
    fn dialog_state_kind_is_redacted_like_message_and_default_prompt() {
        let raw =
            "kind password=hunter2secret https://alice:s3cr3t@example.test/cb?code=secret#frag";
        let dialog: DialogState = serde_json::from_value(json!({
            "open": true,
            "kind": raw,
            "message": raw,
            "default_prompt": raw
        }))
        .unwrap();
        for value in [
            dialog.kind.as_deref(),
            dialog.message.as_deref(),
            dialog.default_prompt.as_deref(),
        ] {
            let value = value.unwrap();
            for secret in ["alice", "s3cr3t", "hunter2secret", "code=secret", "#frag"] {
                assert!(!value.contains(secret), "{secret} leaked in {value:?}");
            }
        }
        assert_eq!(dialog.kind, dialog.message);
        assert_eq!(dialog.message, dialog.default_prompt);

        // Serialization re-redacts a hand-built value that was never sanitized.
        let crafted = DialogState {
            open: true,
            kind: Some(raw.to_owned()),
            message: None,
            default_prompt: None,
        };
        let serialized = serde_json::to_value(&crafted).unwrap();
        let rendered = serialized.to_string();
        for secret in ["hunter2secret", "s3cr3t", "code=secret"] {
            assert!(!rendered.contains(secret), "{secret} leaked in {rendered}");
        }
    }

    #[test]
    fn malformed_url_userinfo_split_by_url_delimiters_never_leaks() {
        // A password containing `@`, `/`, `?`, or `#` splits the userinfo away
        // from its host marker, so only the text after the last `@` survives
        // and a token without any `@` keeps nothing but the scheme.
        for (malformed, expected) in [
            (
                "https://user:pass/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://user:pass?tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://user:pass#tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://user:p@ss/w@host.example.invalid/cb",
                "https://host.example.invalid/cb",
            ),
            ("https://user:secret_pass", "https://"),
        ] {
            let stripped = strip_malformed_url_token(malformed);
            assert_eq!(stripped, expected, "{malformed}");
            for secret in ["user", "pass", "tok", "p@ss", "secret_pass"] {
                assert!(!stripped.contains(secret), "{secret} leaked in {stripped}");
            }
        }

        // Embedded malformed tokens with the same shapes never leak either.
        for (raw, expected) in [
            (
                "visit https://user:pass/tok@evil.example.invalid now",
                "visit https://evil.example.invalid now",
            ),
            (
                "visit https://user:pass?tok@evil.example.invalid now",
                "visit https://evil.example.invalid now",
            ),
            (
                "visit https://user:pass#tok@evil.example.invalid now",
                "visit https://evil.example.invalid now",
            ),
            ("oops https://user:secret_pass here", "oops https:// here"),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
        }

        // A password containing both `@` and `/` rejoins across the split and
        // drops everything before the last `@` of the damaged token.
        assert_eq!(
            strip_url_sensitive_parts(
                "Malformed https://user:p@ss w@host.example/cb?code=one-time-secret#frag tail"
            ),
            "Malformed https://host.example/cb tail"
        );

        // Numeric ports and bracketed IPv6 literals keep their authority
        // text: only non-numeric `:...` tails or an `@` later in the token
        // fail closed.
        assert_eq!(
            strip_malformed_url_token("https://example.test:99999/cb"),
            "https://example.test:99999/cb"
        );
        assert_eq!(
            strip_malformed_url_token("https://[::1:zz]/cb"),
            "https://[::1:zz]/cb"
        );
    }

    #[test]
    fn numeric_and_multi_colon_passwords_never_leak_split_userinfo() {
        // Passwords that are all digits or carry a second colon defeat
        // numeric port parsing, and an `@` behind a slash or query marker
        // hides the host marker, so every malformed shape must fail closed
        // like any other split userinfo: only the host-like tail survives.
        for (raw, expected) in [
            (
                "https://alice:99999/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:secret:1234/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:99999?tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
        ] {
            assert_eq!(strip_malformed_url_token(raw), expected, "{raw}");
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
            assert_eq!(
                strip_url_sensitive_parts(&format!("see {raw} now")),
                format!("see {expected} now"),
                "{raw}"
            );
            for secret in ["alice", "99999", "secret", "1234", "tok"] {
                assert!(!expected.contains(secret), "{secret} leaked in {expected}");
            }
        }

        // A lookalike that parses as host `alice`, port `1234`, and a path
        // carrying `tok@...` is stripped the same fail-closed way, both as a
        // standalone URL and embedded in prose.
        let lookalike = "https://alice:1234/tok@evil.example.invalid";
        assert_eq!(
            strip_url_sensitive_parts(lookalike),
            "https://evil.example.invalid"
        );
        assert_eq!(
            strip_url_sensitive_parts("see https://alice:1234/tok@evil.example.invalid now"),
            "see https://evil.example.invalid now"
        );
        let stripped = strip_url_sensitive_parts(lookalike);
        for secret in ["alice", "1234", "tok"] {
            assert!(!stripped.contains(secret), "{secret} leaked in {stripped}");
        }

        // Genuine `host:port` URLs keep their authority and `@`-bearing
        // paths: dotted hosts, `localhost`, bracketed IPv6 literals, and
        // `path/@handle` segments are never split userinfo.
        for (raw, expected) in [
            (
                "https://example.test:8080/path/@handle",
                "https://example.test:8080/path/@handle",
            ),
            ("https://[::1]:8080/path", "https://[::1]:8080/path"),
            (
                "https://localhost:8080/path/@handle",
                "https://localhost:8080/path/@handle",
            ),
            (
                "https://example.test:99999/path",
                "https://example.test:99999/path",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
        }
    }

    #[test]
    fn default_port_dotted_and_localhost_lookalikes_are_stripped() {
        // The parser normalizes default ports (`:443`, `:80`) to `None` and
        // dotted or `localhost` usernames read as host shapes, so detection
        // inspects the raw authority instead: every lookalike still fails
        // closed to the host-like text after the last `@`, both standalone
        // and embedded in prose, including when the `@` hides behind a query
        // or fragment marker.
        for (raw, expected) in [
            (
                "https://alice:443/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "http://alice:80/tok@evil.example.invalid",
                "http://evil.example.invalid",
            ),
            (
                "https://alice.bob:1234/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://localhost:1234/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:1234?tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:1234#tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:1234/tok@evil.example.invalid/@handle",
                "https://evil.example.invalid/@handle",
            ),
            (
                "https://alice:1234/tok@evil.example.invalid/@handle?token=secret#frag",
                "https://evil.example.invalid/@handle",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
            assert_eq!(
                strip_url_sensitive_parts(&format!("see {raw} now")),
                format!("see {expected} now"),
                "{raw}"
            );
            for secret in ["alice", "bob", "1234", "443", "tok", "localhost"] {
                assert!(!expected.contains(secret), "{secret} leaked in {expected}");
            }
        }

        // Genuine `host:port` URLs keep their `@`-bearing path text even
        // when the port is a normalized default.
        for (raw, expected) in [
            (
                "https://example.test:8080/path/@handle",
                "https://example.test:8080/path/@handle",
            ),
            (
                "https://example.test:443/path/@handle",
                "https://example.test/path/@handle",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
        }
    }

    #[test]
    fn bracketed_ipv6_split_userinfo_lookalikes_are_scrubbed() {
        // The colons of a bracketed IPv6 literal belong to the host, so the
        // explicit numeric port cannot gate the split: with or without a
        // port, an eligible tail `@` alone marks the lookalike and only the
        // host-like text after it survives. Genuine bracketed URLs with no
        // eligible `@` keep their full host, port, and path.
        for (raw, expected) in [
            (
                "https://[2001:db8::1]:8443/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://[2001:db8::1]/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://[2001:db8::1]:8443/tok@evil.example.invalid/@handle",
                "https://evil.example.invalid/@handle",
            ),
            (
                "https://[2001:db8::1]:8443/tok@evil.example.invalid?token=secret#frag",
                "https://evil.example.invalid",
            ),
            (
                "https://[2001:db8::1]:8443/path",
                "https://[2001:db8::1]:8443/path",
            ),
            (
                "https://[2001:db8::1]:8443/path/@handle",
                "https://[2001:db8::1]:8443/path/@handle",
            ),
            ("https://[::1]:8080/path", "https://[::1]:8080/path"),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
            assert_eq!(
                strip_url_sensitive_parts(&format!("see {raw} now")),
                format!("see {expected} now"),
                "{raw}"
            );
            assert!(!expected.contains("tok"), "tok leaked in {expected}");
        }

        // Malformed bracketed literals that fail Url::parse fail closed the
        // same way, while genuine malformed bracketed paths keep their text.
        for (raw, expected) in [
            (
                "https://[::1:zz]/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            ("https://[::1:zz]/tok@", "https://"),
            ("https://[::1:zz]/tok@/path", "https://"),
            ("https://[::1:zz]/tok@?x=1", "https://"),
            ("https://[::1:zz]/tok@#frag", "https://"),
            ("https://[::1:zz]/cb", "https://[::1:zz]/cb"),
            (
                "https://[::1:zz]/path/@handle",
                "https://[::1:zz]/path/@handle",
            ),
        ] {
            assert_eq!(strip_malformed_url_token(raw), expected, "{raw}");
            for secret in ["alice", "tok"] {
                assert!(!expected.contains(secret), "{secret} leaked in {expected}");
            }
        }
        assert_eq!(
            strip_url_sensitive_parts("see https://[::1:zz]/tok@evil.example.invalid now"),
            "see https://evil.example.invalid now"
        );
    }

    #[test]
    fn empty_host_split_userinfo_lookalikes_fail_closed() {
        // An eligible `@` whose host segment is empty still fails closed to
        // the bare scheme prefix, matching strip_malformed_url_token's
        // convention, so zero credential bytes survive, while a genuine
        // `path/@handle` segment and non-empty host splits keep their shape.
        for (raw, expected) in [
            ("https://alice:1234/tok@", "https://"),
            ("https://alice:1234/tok@?x=1", "https://"),
            ("https://alice:1234/tok@#frag", "https://"),
            ("https://alice:1234/tok@/path", "https://"),
            (
                "https://alice:1234/tok@evil.example.invalid/@handle",
                "https://evil.example.invalid/@handle",
            ),
            (
                "https://example.test:8080/path/@handle",
                "https://example.test:8080/path/@handle",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
            assert_eq!(
                strip_url_sensitive_parts(&format!("see {raw} now")),
                format!("see {expected} now"),
                "{raw}"
            );
            for secret in ["alice", "1234", "tok"] {
                assert!(!expected.contains(secret), "{secret} leaked in {expected}");
            }
        }
    }

    #[test]
    fn whatwg_slash_and_backslash_lookalikes_are_scrubbed() {
        // WHATWG special-scheme parsing normalizes any slash and backslash
        // run between the scheme and the authority, so `https:\\`,
        // `https:/\`, `https:\/`, `https:\`, and a bare `https:` all parse
        // as host `alice`, port `1234`, and a path carrying `tok@...`:
        // every variant is a split-userinfo lookalike that fails closed to
        // the normalized scheme prefix and the host-like tail, standalone,
        // embedded in prose, and through the malformed token path alike.
        for (raw, expected) in [
            (
                r"https:\\alice:1234\tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                r"https:/\alice:1234/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                r"https:\/alice:1234/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                r"https:\alice:1234\tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                r"http:\\alice:1234\tok@evil.example.invalid",
                "http://evil.example.invalid",
            ),
            (
                "https:alice:1234/tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
            assert_eq!(
                strip_url_sensitive_parts(&format!("see {raw} now")),
                format!("see {expected} now"),
                "{raw}"
            );
            assert_eq!(strip_malformed_url_token(raw), expected, "{raw}");
            for secret in ["alice", "1234", "tok"] {
                assert!(!expected.contains(secret), "{secret} leaked in {expected}");
            }
        }
    }

    #[test]
    fn query_at_signs_after_a_real_path_never_split_userinfo() {
        // A query or fragment that opens after a non-empty, `@`-free path
        // segment belongs to a genuine URL (userinfo can never span a
        // path), so the authority and path survive with only the query or
        // fragment cut, while an `@` directly after the authority or after
        // a bare `/` still marks a split and fails closed. The email is
        // runtime-joined so the test source carries no literal address.
        let email = ["a", "example.com"].join("@");
        for (raw, expected) in [
            (
                format!("https://example.test:8080/search?email={email}"),
                "https://example.test:8080/search",
            ),
            (
                format!("https://example.test:8080/search?email={email}&more=1"),
                "https://example.test:8080/search",
            ),
            (
                format!("https://example.test:8080/search#email={email}"),
                "https://example.test:8080/search",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(&raw), expected, "{raw}");
            assert_eq!(
                strip_url_sensitive_parts(&format!("see {raw} now")),
                format!("see {expected} now"),
                "{raw}"
            );
        }
        for (raw, expected) in [
            (
                "https://alice:1234?tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:1234#tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
            (
                "https://alice:1234/?tok@evil.example.invalid",
                "https://evil.example.invalid",
            ),
        ] {
            assert_eq!(strip_url_sensitive_parts(raw), expected, "{raw}");
            for secret in ["alice", "1234", "tok"] {
                assert!(!expected.contains(secret), "{secret} leaked in {expected}");
            }
        }
    }

    #[tokio::test]
    async fn close_all_clears_dialog_state_under_the_sessions_lock() {
        let sessions = Arc::new(BrowserSessionManager::default());
        sessions
            .open_session("one", "main", Arc::new(HungTransport))
            .await
            .unwrap();
        let dialogs = sessions.dialog_registry();
        dialogs
            .enqueue(
                "one",
                crate::PendingDialog::new(
                    "stale-dialog",
                    "alert",
                    "Blocked",
                    "",
                    "https://example.test/",
                    "target-stale",
                ),
            )
            .unwrap();
        assert_eq!(dialogs.len("one"), 1);

        let closer = {
            let sessions = Arc::clone(&sessions);
            tokio::spawn(async move { sessions.close_all().await })
        };
        // close_all empties the manager while holding the sessions write
        // lock, so observing the empty map proves its transport and dialog
        // teardown already ran: only the hung transport close is pending.
        while !sessions.sessions.read().await.is_empty() {
            tokio::time::sleep(Duration::from_millis(1)).await;
        }

        // A tab re-opened after the lock was released keeps its freshly
        // queued dialog for the remainder of close_all.
        sessions
            .open_session("one", "fresh", Arc::new(CountingTransport::default()))
            .await
            .unwrap();
        dialogs
            .enqueue(
                "one",
                crate::PendingDialog::new(
                    "fresh-dialog",
                    "alert",
                    "Fresh",
                    "",
                    "https://example.test/",
                    "target-fresh",
                ),
            )
            .unwrap();
        assert_eq!(dialogs.len("one"), 1);

        // close_all ends by timing out on the hung transport, and neither
        // the re-opened tab nor its dialog may be torn down by it.
        let error = closer.await.unwrap().unwrap_err();
        assert!(matches!(error, HermesError::Timeout(_)), "{error}");
        assert_eq!(dialogs.len("one"), 1);
        assert_eq!(sessions.list_sessions("one").await.len(), 1);
    }

    #[test]
    fn url_history_deserialization_is_bounded_and_serialization_pre_truncates() {
        let ordinary = BrowserSessionInfo {
            session_id: "one".to_owned(),
            tab: "main".to_owned(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: Viewport::default(),
            created_at: OffsetDateTime::UNIX_EPOCH,
            last_activity: OffsetDateTime::UNIX_EPOCH,
        };
        let serialized = serde_json::to_value(&ordinary).unwrap();

        // An oversized crafted url_history is truncated to the default bound,
        // dropping the oldest entries exactly like record_navigation overflow.
        let extra = 25;
        let oversized_history = (0..DEFAULT_MAX_URL_HISTORY + extra)
            .map(|index| format!("https://example.test/{index}"))
            .collect::<Vec<_>>();
        let mut crafted = serialized.clone();
        crafted["url_history"] = json!(oversized_history);
        let decoded: BrowserSessionInfo = serde_json::from_value(crafted).unwrap();
        assert_eq!(decoded.url_history.len(), DEFAULT_MAX_URL_HISTORY);
        assert_eq!(
            decoded.url_history.first().unwrap(),
            &format!("https://example.test/{extra}")
        );
        assert_eq!(
            decoded.url_history.last().unwrap(),
            &format!(
                "https://example.test/{}",
                DEFAULT_MAX_URL_HISTORY + extra - 1
            )
        );

        // A hand-built entry larger than the redaction input bound is
        // pre-truncated before stripping and redaction and stays bounded.
        let oversized_url = format!(
            "https://example.test/{}",
            "x".repeat(MAX_REDACTION_INPUT_BYTES)
        );
        let mut crafted_info = ordinary.clone();
        crafted_info.url_history = vec![oversized_url.clone()];
        let rendered = serde_json::to_value(&crafted_info).unwrap();
        let history = rendered["url_history"].as_array().unwrap();
        assert_eq!(history.len(), 1);
        let url = history[0].as_str().unwrap();
        assert!(url.len() <= MAX_HISTORY_URL_BYTES, "{url}");
        assert!(url.starts_with("https://example.test/"), "{url}");
        let redacted = Redactor::redact_text(
            &strip_url_sensitive_parts(truncate_utf8_bounded(
                &oversized_url,
                MAX_REDACTION_INPUT_BYTES,
            )),
            None,
        );
        let expected = truncate_utf8_bounded(&redacted, MAX_HISTORY_URL_BYTES);
        assert_eq!(url, expected);
    }

    #[test]
    fn url_history_serialization_caps_the_serialized_count() {
        let ordinary = BrowserSessionInfo {
            session_id: "one".to_owned(),
            tab: "main".to_owned(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: Viewport::default(),
            created_at: OffsetDateTime::UNIX_EPOCH,
            last_activity: OffsetDateTime::UNIX_EPOCH,
        };
        // A hand-built value with more entries than the default bound
        // serializes only its newest DEFAULT_MAX_URL_HISTORY entries, and
        // deserializing that output round-trips the same newest slice.
        let extra = 25;
        let mut crafted = ordinary;
        crafted.url_history = (0..DEFAULT_MAX_URL_HISTORY + extra)
            .map(|index| format!("https://example.test/{index}"))
            .collect::<Vec<_>>();
        let rendered = serde_json::to_value(&crafted).unwrap();
        let history = rendered["url_history"].as_array().unwrap();
        assert_eq!(history.len(), DEFAULT_MAX_URL_HISTORY);
        assert_eq!(
            history.first().unwrap().as_str().unwrap(),
            &format!("https://example.test/{extra}")
        );
        assert_eq!(
            history.last().unwrap().as_str().unwrap(),
            &format!(
                "https://example.test/{}",
                DEFAULT_MAX_URL_HISTORY + extra - 1
            )
        );
        let decoded: BrowserSessionInfo = serde_json::from_value(rendered).unwrap();
        assert_eq!(decoded.url_history, crafted.url_history[extra..].to_vec());
    }

    #[test]
    fn deserialized_history_rejects_invalid_entries_as_they_stream_in() {
        let ordinary = BrowserSessionInfo {
            session_id: "one".to_owned(),
            tab: "main".to_owned(),
            url_history: Vec::new(),
            last_title: None,
            dialog: DialogState::default(),
            viewport: Viewport::default(),
            created_at: OffsetDateTime::UNIX_EPOCH,
            last_activity: OffsetDateTime::UNIX_EPOCH,
        };
        let serialized = serde_json::to_value(&ordinary).unwrap();
        // Sanitization happens as each entry streams into the bounded ring,
        // so an oversized payload is rejected wholesale even when the
        // invalid entry sits in the region the ring would overflow away: the
        // payload never materializes as an unbounded Vec first.
        let mut urls: Vec<Value> = (0..DEFAULT_MAX_URL_HISTORY + 10)
            .map(|index| json!(format!("https://example.test/{index}")))
            .collect();
        urls[5] = json!("javascript:alert(1)");
        let mut crafted = serialized;
        crafted["url_history"] = Value::Array(urls);
        assert!(serde_json::from_value::<BrowserSessionInfo>(crafted).is_err());
    }
}
