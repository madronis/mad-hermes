//! Asynchronous Chrome DevTools Protocol transport and page operations.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::net::{IpAddr, SocketAddr, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, Weak};
use std::time::Duration;

use async_trait::async_trait;
use base64::Engine as _;
use futures_util::{SinkExt, StreamExt};
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::net::TcpStream;
use tokio::sync::Mutex;
use tokio::time::{Instant, timeout, timeout_at};
use tokio_tungstenite::tungstenite::protocol::{Message, WebSocketConfig};
use tokio_tungstenite::{MaybeTlsStream, WebSocketStream, client_async_with_config};
use url::{Host, Url};

pub use crate::dialog::{DialogQueue, MAX_DIALOG_TEXT_BYTES, MAX_PENDING_DIALOGS, PendingDialog};
use crate::{BrowserUrlPolicy, ValidatedBrowserUrl};

/// Default maximum inbound or outbound CDP message size (4 MiB).
pub const DEFAULT_MAX_PAYLOAD_BYTES: usize = 4 * 1024 * 1024;

/// Default CDP operation and discovery timeout.
pub const DEFAULT_CDP_TIMEOUT: Duration = Duration::from_secs(30);

/// Maximum accepted CDP operation and discovery timeout.
pub const MAX_CDP_TIMEOUT: Duration = Duration::from_secs(300);

/// Maximum length of sanitized diagnostics returned by a CDP peer.
const MAX_CDP_ERROR_CHARS: usize = 1_024;

/// Upper bound applied to closing a CDP target, context, or WebSocket.
pub(crate) const CDP_CLOSE_TIMEOUT: Duration = Duration::from_secs(2);

/// Upper bound applied to validating a paused `Fetch.requestPaused` URL.
const FETCH_POLICY_TIMEOUT: Duration = Duration::from_secs(5);

/// Largest DOM snapshot accepted by the high-level page helpers.
pub const MAX_DOM_SNAPSHOT_CHARS: usize = 1024 * 1024;

/// Additional DOM characters read beyond `max_chars` so secrets straddling
/// the truncation boundary are still fully visible to the redactor.
const DOM_SNAPSHOT_SLICE_HEADROOM: usize = 512;

/// Maximum full-page screenshot clip width in CSS pixels.
const MAX_SCREENSHOT_CLIP_WIDTH: f64 = 4096.0;
/// Maximum full-page screenshot clip height in CSS pixels.
const MAX_SCREENSHOT_CLIP_HEIGHT: f64 = 8192.0;
/// Safe full-page clip width when `Page.getLayoutMetrics` is unavailable.
const FALLBACK_SCREENSHOT_CLIP_WIDTH: f64 = 1280.0;
/// Safe full-page clip height when `Page.getLayoutMetrics` is unavailable.
const FALLBACK_SCREENSHOT_CLIP_HEIGHT: f64 = 720.0;
/// Largest base64 screenshot payload accepted by the page helpers.
const MAX_SCREENSHOT_BASE64_BYTES: usize = DEFAULT_MAX_PAYLOAD_BYTES;
/// PNG file signature at the start of every decoded screenshot.
const PNG_SIGNATURE: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
/// Overall budget for required browser security setup on connect.
const CDP_SECURITY_SETUP_TIMEOUT: Duration = Duration::from_secs(2);

/// CDP method domains whose every method is restricted to transport-internal
/// setup and policy enforcement and must never be reachable through the public
/// `CdpTransport::command` API. These domains expose browser-level control,
/// sandbox escape, credential or file access, interception override,
/// dangerous environment overrides, extension loading, browser storage
/// inspection, JavaScript debugging or profiling control, page overlays, or
/// device and media emulation.
const PRIVILEGED_CDP_DOMAINS: &[&str] = &[
    "ApplicationCache",
    "Audits",
    "Autofill",
    "BackgroundService",
    "BluetoothEmulation",
    "Browser",
    "CacheStorage",
    "Database",
    "Debugger",
    "DeviceAccess",
    "DeviceOrientation",
    "DOMStorage",
    "Emulation",
    "Extensions",
    "FedCm",
    "Fetch",
    "FileSystem",
    "HeapProfiler",
    "HeadlessExperimental",
    "IndexedDB",
    "Inspector",
    "IO",
    "Media",
    "Memory",
    "Overlay",
    "PWA",
    "Preload",
    "Profiler",
    "Schema",
    "Security",
    "ServiceWorker",
    "Storage",
    "SystemInfo",
    "Target",
    "Tethering",
    "Tracing",
    "WebAudio",
    "WebAuthn",
];

/// Individual privileged methods inside otherwise-public domains that can
/// navigate, read or write files, inject scripts, bypass content security
/// policy, access credentials, mutate browser-wide network state, or resume
/// an interception-paused target before the transport arms its guards.
///
/// The `Runtime` entries beyond `runIfWaitingForDebugger` close every public
/// script-execution escape from the CSP-pinned `Runtime.evaluate` path:
/// `callFunctionOn` compiles and invokes an arbitrary function declaration,
/// `compileScript` with `runScript` executes arbitrary compiled source, and
/// `addBinding` installs a persistent native callback a page can call,
/// none of which pass through [`secure_public_cdp_params`]'s
/// `allowUnsafeEvalBlockedByCSP` pinning.
///
/// The `DOM`, `DOMSnapshot`, `Accessibility`, `CSS`, and interception
/// entries return or rewrite whole-document state outside the redacted and
/// bounded snapshot paths: a full outer HTML or accessibility dump bypasses
/// the redaction applied to captured text, `setAttributesAsText` and the
/// `CSS` methods rewrite page content without going through the guarded
/// input paths, `getProperties` enumerates remote object internals, and the
/// interception body readers return response bodies the request path refused
/// to expose.
const PRIVILEGED_CDP_METHODS: &[&str] = &[
    "Page.setDownloadBehavior",
    "Page.setBypassCSP",
    "Page.setInterceptFileChooserDialog",
    "Page.setDocumentContent",
    "Page.addScriptToEvaluateOnNewDocument",
    "Page.addScriptToEvaluateOnLoad",
    "Page.createIsolatedWorld",
    "Page.captureSnapshot",
    "Page.getResourceContent",
    "Page.printToPDF",
    "Page.navigate",
    "Page.navigateToHistoryEntry",
    "Input.dispatchDragEvent",
    "Input.setInterceptDrags",
    "Network.getResponseBody",
    "Network.getAllCookies",
    "Network.getCookies",
    "Network.setCookie",
    "Network.setCookies",
    "Network.deleteCookies",
    "Network.clearBrowserCookies",
    "Network.clearBrowserCache",
    "Network.setCacheDisabled",
    "Network.setRequestInterception",
    "Network.setExtraHTTPHeaders",
    "Network.loadNetworkResource",
    "Runtime.runIfWaitingForDebugger",
    "Runtime.callFunctionOn",
    "Runtime.compileScript",
    "Runtime.runScript",
    "Runtime.addBinding",
    "Runtime.getProperties",
    "DOM.setFileInputFiles",
    "DOM.getFileInfo",
    "DOM.setOuterHTML",
    "DOM.setNodeValue",
    "DOM.setAttributeValue",
    "DOM.setAttributesAsText",
    "DOM.getOuterHTML",
    "DOM.getAttributes",
    "DOMSnapshot.captureSnapshot",
    "Accessibility.getFullAXTree",
    "CSS.setStyleTexts",
    "CSS.addRule",
    "Network.getResponseBodyForInterception",
    "Network.streamResourceContent",
];

/// Largest `expression` accepted from a public `Runtime.evaluate` call.
///
/// It matches the bound on the internal page-ref helpers, which share the
/// public command path, so a caller cannot hand the browser an expression of
/// unbounded size.
const MAX_PUBLIC_EVALUATION_BYTES: usize = MAX_DOM_SNAPSHOT_CHARS * 8 + 64 * 1024;

/// Maximum accepted UTF-8 byte length of a CSS selector passed to the DOM
/// helper path.
const MAX_SELECTOR_BYTES: usize = 4_096;

/// Browser executable suggested when Hermes launches or discovers a browser.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum BrowserBinary {
    /// Chromium open-source browser.
    #[default]
    Chromium,
    /// Google Chrome stable browser.
    GoogleChrome,
    /// Lightpanda headless browser.
    Lightpanda,
}

impl BrowserBinary {
    /// Return the ordinary executable name for this hint.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Chromium => "chromium",
            Self::GoogleChrome => "google-chrome",
            Self::Lightpanda => "lightpanda",
        }
    }
}

/// Configuration for CDP HTTP discovery and WebSocket commands.
///
/// # DNS rebinding mitigation on `Fetch.continueRequest`
///
/// Managed connections ([`CdpClient::connect`] and [`BrowserTool`](crate::BrowserTool))
/// enable both browser-level (`sessionId` omitted) and per-target `Fetch`
/// interception and re-validate every paused request URL (and any 3xx
/// `Location` redirect target) via [`BrowserUrlPolicy::resolve_and_validate_url`]
/// immediately before calling `Fetch.continueRequest`, and pin validated host
/// resolutions in a bounded table: a host that later resolves to a different
/// address set - the signature of a DNS rebinding attack - is refused
/// fail-closed instead of continued. Both a per-registrable-group cap and a
/// global cap fail closed without evicting an existing pin, so a flooding
/// subdomain family cannot exhaust the table for unrelated origins and no
/// pinned host can ever rebind later. CDP's
/// `Fetch.continueRequest` still cannot inject the pinned TCP address into
/// Chromium, so a rebinding server that flips its answer between the very
/// first validation and Chromium's own lookup on that first request remains
/// possible; immunity against that residual first-use window requires
/// launching Chromium with `--host-resolver-rules` or routing browser egress
/// through a DNS-pinning proxy or isolated network namespace.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CdpConfig {
    /// HTTP(S) browser discovery endpoint, normally `http://127.0.0.1:9222`.
    pub endpoint: String,
    /// Deadline applied independently to discovery and each CDP command.
    #[serde(with = "duration_millis")]
    pub timeout: Duration,
    /// Maximum WebSocket message and discovery body size, capped at 4 MiB.
    pub max_payload_bytes: usize,
    /// Whether an administrator-launched browser should run headlessly.
    pub headless: bool,
    /// Browser executable hint retained for launcher integrations.
    pub binary_hint: BrowserBinary,
    /// Retained for configuration compatibility.
    ///
    /// Loopback CDP targets are admitted only when the configured `endpoint`
    /// authority is itself loopback (`127.0.0.0/8`, `::1`, or `localhost`).
    /// A non-loopback endpoint can never use this flag to resolve or pivot onto
    /// host loopback addresses.
    #[serde(default)]
    pub allow_loopback: bool,
}

impl Default for CdpConfig {
    fn default() -> Self {
        Self {
            endpoint: "http://127.0.0.1:9222".to_owned(),
            timeout: DEFAULT_CDP_TIMEOUT,
            max_payload_bytes: DEFAULT_MAX_PAYLOAD_BYTES,
            headless: true,
            binary_hint: BrowserBinary::Chromium,
            allow_loopback: false,
        }
    }
}

impl CdpConfig {
    /// Construct a configuration with safe defaults for `endpoint`.
    #[must_use]
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            ..Self::default()
        }
    }

    /// Validate static configuration fields and the literal endpoint URL.
    ///
    /// DNS resolution and IP admission are performed by [`CdpClient::connect`]
    /// and the discovery methods before any network connection is attempted.
    pub fn validate(&self) -> HermesResult<()> {
        if self.timeout.is_zero() {
            return Err(HermesError::Config(
                "CDP timeout must be greater than zero".to_owned(),
            ));
        }
        if self.timeout > MAX_CDP_TIMEOUT {
            return Err(HermesError::Config(format!(
                "CDP timeout must not exceed {} seconds",
                MAX_CDP_TIMEOUT.as_secs()
            )));
        }
        if self.max_payload_bytes == 0 || self.max_payload_bytes > DEFAULT_MAX_PAYLOAD_BYTES {
            return Err(HermesError::Config(format!(
                "CDP max payload must be between 1 and {DEFAULT_MAX_PAYLOAD_BYTES} bytes"
            )));
        }
        validate_http_endpoint(&self.endpoint).map(|_| ())
    }
}

impl<'de> Deserialize<'de> for CdpConfig {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct RawCdpConfig {
            endpoint: String,
            #[serde(with = "duration_millis")]
            timeout: Duration,
            max_payload_bytes: usize,
            headless: bool,
            binary_hint: BrowserBinary,
            #[serde(default)]
            allow_loopback: bool,
        }

        let raw = RawCdpConfig::deserialize(deserializer)?;
        let config = Self {
            endpoint: raw.endpoint,
            timeout: raw.timeout,
            max_payload_bytes: raw.max_payload_bytes,
            headless: raw.headless,
            binary_hint: raw.binary_hint,
            allow_loopback: raw.allow_loopback,
        };
        config
            .validate()
            .map_err(|error| serde::de::Error::custom(error.to_string()))?;
        Ok(config)
    }
}

/// Browser-level information returned by `/json/version`.
#[derive(Clone, PartialEq, Eq, Deserialize)]
pub struct CdpVersion {
    /// Browser product and version string.
    #[serde(rename = "Browser", default)]
    pub browser: String,
    /// CDP protocol version string.
    #[serde(rename = "Protocol-Version", default)]
    pub protocol_version: String,
    /// Browser-level WebSocket debugger URL.
    #[serde(rename = "webSocketDebuggerUrl", default)]
    pub web_socket_debugger_url: Option<String>,
}

impl std::fmt::Debug for CdpVersion {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CdpVersion")
            .field("browser", &self.browser)
            .field("protocol_version", &self.protocol_version)
            .field(
                "web_socket_debugger_url",
                &self
                    .web_socket_debugger_url
                    .as_deref()
                    .map(redact_web_socket_debugger_url),
            )
            .finish()
    }
}

impl Serialize for CdpVersion {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("CdpVersion", 3)?;
        state.serialize_field("Browser", &self.browser)?;
        state.serialize_field("Protocol-Version", &self.protocol_version)?;
        state.serialize_field(
            "webSocketDebuggerUrl",
            &self
                .web_socket_debugger_url
                .as_deref()
                .map(redact_web_socket_debugger_url),
        )?;
        state.end()
    }
}

impl CdpVersion {
    /// Return the raw browser-level WebSocket debugger URL for transport
    /// origin validation. Display and serialization paths always redact it.
    #[must_use]
    pub fn web_socket_debugger_url(&self) -> Option<&str> {
        self.web_socket_debugger_url.as_deref()
    }
}

/// A page or other target returned by `/json/list`.
#[derive(Clone, PartialEq, Eq, Deserialize)]
pub struct CdpTarget {
    /// Stable browser target identifier.
    pub id: String,
    /// Target kind, usually `page`, `iframe`, `worker`, or `browser`.
    #[serde(rename = "type")]
    pub kind: String,
    /// Last known target title, redacted on ingress and egress.
    #[serde(default, deserialize_with = "deserialize_redacted_target_field")]
    pub title: String,
    /// Last known target URL, stripped of credentials/query/fragment and redacted.
    #[serde(default, deserialize_with = "deserialize_redacted_target_url")]
    pub url: String,
    /// Target-level WebSocket debugger URL.
    ///
    /// Redacted on ingress, serialization, and every debug representation:
    /// credentials, query strings, and fragments are stripped and credential
    /// shapes are replaced before the value is ever retained. Browser-level
    /// connection endpoints come from [`CdpVersion::web_socket_debugger_url`],
    /// which stays raw for origin validation and is never deserialized into a
    /// [`CdpTarget`].
    #[serde(
        rename = "webSocketDebuggerUrl",
        default,
        deserialize_with = "deserialize_redacted_optional_target_field"
    )]
    pub web_socket_debugger_url: Option<String>,
}

impl Serialize for CdpTarget {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeStruct;

        let mut state = serializer.serialize_struct("CdpTarget", 5)?;
        state.serialize_field("id", &self.id)?;
        state.serialize_field("type", &self.kind)?;
        state.serialize_field(
            "title",
            &crate::url_policy::redact_display_text(&self.title),
        )?;
        state.serialize_field("url", &redact_target_url(&self.url))?;
        state.serialize_field(
            "webSocketDebuggerUrl",
            &self
                .web_socket_debugger_url
                .as_deref()
                .map(redact_web_socket_debugger_url),
        )?;
        state.end()
    }
}

impl std::fmt::Debug for CdpTarget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CdpTarget")
            .field("id", &self.id)
            .field("kind", &self.kind)
            .field(
                "title",
                &crate::url_policy::redact_display_text(&self.title),
            )
            .field("url", &redact_target_url(&self.url))
            .field(
                "web_socket_debugger_url",
                &self
                    .web_socket_debugger_url
                    .as_deref()
                    .map(redact_web_socket_debugger_url),
            )
            .finish()
    }
}

/// Strip URL userinfo, query strings, and fragments from target metadata before
/// applying display redaction. A parseable URL is normalized directly,
/// including opaque (`cannot_be_a_base`) URLs such as `about:` or `data:`,
/// whose query and fragment can still carry secrets; prose or a malformed
/// embedded URL still passes through the shared bounded URL stripper.
fn redact_target_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = Url::parse(trimmed).ok().map_or_else(
        || crate::session::strip_url_sensitive_parts(trimmed),
        |mut url| {
            let _ = url.set_username("");
            let _ = url.set_password(None);
            url.set_query(None);
            url.set_fragment(None);
            url.as_str().to_owned()
        },
    );
    crate::url_policy::redact_display_text(&stripped)
}

/// Redact a WebSocket debugger URL for display.
///
/// Only a well-formed `ws`/`wss` URL keeps a sanitized `scheme://host[:port]`
/// origin with userinfo, path, query, and fragment stripped - the
/// `/devtools/page/<uuid>` path carries a per-target capability token and is
/// never retained; every other scheme and every malformed string is replaced
/// wholesale with a redaction placeholder so a foreign or unparsable value is
/// never retained verbatim. Credential shapes are redacted from whatever
/// remains.
fn redact_web_socket_debugger_url(raw: &str) -> String {
    let trimmed = raw.trim();
    let sanitized = if let Ok(mut parsed) = Url::parse(trimmed) {
        if matches!(parsed.scheme(), "ws" | "wss") {
            let _ = parsed.set_username("");
            let _ = parsed.set_password(None);
            parsed.set_path("");
            parsed.set_query(None);
            parsed.set_fragment(None);
            parsed.as_str().to_owned()
        } else {
            "[REDACTED]".to_owned()
        }
    } else {
        strip_malformed_web_socket_url(trimmed)
    };
    crate::url_policy::redact_display_text(&sanitized)
}

/// Fail-closed sanitation for a `ws`/`wss` URL that does not parse.
///
/// Only a recognizable `ws`/`wss` scheme keeps a sanitized origin with
/// userinfo removed and truncation at the first path separator, query, or
/// fragment; strings without a recognized WebSocket scheme are redacted
/// wholesale. WHATWG URL parsing treats `\` as a path separator for special
/// schemes like `ws`/`wss`, so both `/` and `\` truncate the authority.
///
/// Ambiguity is refused rather than guessed at: if the authority-and-path
/// remainder contains both an `@` and a path separator, it is unknowable
/// whether the `@` delimits userinfo or belongs to the path (for example a
/// capability token embedded in `/devtools/browser/...`), so the whole URL is
/// replaced with a redacted placeholder instead of risking a path leak.
fn strip_malformed_web_socket_url(raw: &str) -> String {
    let Some((scheme, rest)) = raw.split_once("://") else {
        return "[REDACTED]".to_owned();
    };
    if !scheme.eq_ignore_ascii_case("ws") && !scheme.eq_ignore_ascii_case("wss") {
        return "[REDACTED]".to_owned();
    }
    let cut = rest.find(['?', '#']).unwrap_or(rest.len());
    let before_query = rest.get(..cut).unwrap_or(rest);
    let has_userinfo_separator = before_query.contains('@');
    let has_path_separator = before_query.contains(['/', '\\']);
    if has_userinfo_separator && has_path_separator {
        return format!("{scheme}://[REDACTED_URL]");
    }
    let authority = if has_userinfo_separator {
        // Userinfo with no path separator: strip everything through the last
        // `@`, which keeps only the host[:port] authority.
        before_query
            .rsplit_once('@')
            .map_or(before_query, |(_, authority)| authority)
    } else {
        let authority_end = before_query.find(['/', '\\']).unwrap_or(before_query.len());
        before_query.get(..authority_end).unwrap_or(before_query)
    };
    format!("{scheme}://{authority}")
}

fn deserialize_redacted_target_field<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    Ok(crate::url_policy::redact_display_text(&value))
}

fn deserialize_redacted_target_url<'de, D>(deserializer: D) -> Result<String, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    Ok(redact_target_url(&value))
}

fn deserialize_redacted_optional_target_field<'de, D>(
    deserializer: D,
) -> Result<Option<String>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = Option::<String>::deserialize(deserializer)?;
    Ok(value.map(|raw| redact_web_socket_debugger_url(&raw)))
}

type CdpSocket = WebSocketStream<MaybeTlsStream<TcpStream>>;
type CdpSocketSink = futures_util::stream::SplitSink<CdpSocket, Message>;
type CdpSocketStream = futures_util::stream::SplitStream<CdpSocket>;
/// One in-flight command: the method is retained with the response sender so
/// the reader can still reap a created target when the caller disappears
/// after the pending entry is claimed but before the response is delivered.
struct PendingCommand {
    method: String,
    session_id: Option<String>,
    sender: tokio::sync::oneshot::Sender<CdpCommandResult<Value>>,
}

type PendingCommands = HashMap<u64, PendingCommand>;

const MAX_IN_FLIGHT_COMMANDS: usize = 128;
const MAX_CHILD_SESSIONS_PER_TARGET: usize = 128;
const MAX_ATTACHED_PARENTS: usize = 128;
const MAX_AUTO_DISMISSED_TARGETS: usize = 128;
const MAX_CONCURRENT_EVENT_TASKS: usize = 64;
const MAX_FETCH_FAIL_FALLBACK_TASKS: usize = 64;
/// Maximum distinct hosts whose resolved addresses stay pinned per
/// connection. Once full, the table refuses every new host fail-closed; an
/// existing pin is never evicted, so a hostname can never rebind to a
/// different address set after its first validated resolution.
const MAX_DNS_PINS: usize = 1024;
/// Maximum distinct hosts a single registrable-host group may pin. This keeps
/// one flooding subdomain family from exhausting [`MAX_DNS_PINS`] and wedging
/// unrelated origins; the group simply fails closed at its own cap.
const MAX_DNS_PINS_PER_GROUP: usize = 64;

/// Monotonic source of per-connection dialog-owner tags. Every [`CdpShared`]
/// connection draws exactly one id, so dialog-registry teardown can be scoped
/// to the closing connection instead of a whole session namespace.
static NEXT_DIALOG_OWNER_ID: AtomicU64 = AtomicU64::new(0);

#[derive(Debug)]
struct OwnedTarget {
    target_id: String,
    browser_context_id: String,
}

struct DialogRegistryBinding {
    session_id: String,
    registry: Weak<crate::dialog::DialogRegistry>,
    /// Dialog-owner tag of the connection that attached this binding, so
    /// [`CdpShared::terminate`] removes only the dialogs this connection
    /// reported and never dialogs queued for a reopened tab sharing the
    /// same session id.
    owner_id: u64,
}

struct CdpShared {
    config: CdpConfig,
    writer: Mutex<Option<CdpSocketSink>>,
    pending: StdMutex<PendingCommands>,
    /// Command ids whose caller future was dropped while the command was still
    /// in flight, mapped to the command method. Bounded by
    /// [`MAX_IN_FLIGHT_COMMANDS`]; lets the reader reconcile a late non-create
    /// reply. `Target.createTarget` cancellations are deliberately tracked in
    /// [`Self::cancelled_create_targets`] instead so this table's cap can never
    /// discard the id of a target that must still be reaped.
    cancelled_commands: StdMutex<HashMap<u64, String>>,
    /// Cancelled `Target.createTarget` command ids, capped separately from
    /// [`Self::cancelled_commands`]. Dedicated tracking guarantees that 128
    /// aborted non-create commands can never evict or suppress a cancelled
    /// target creation before its delayed reply is reaped.
    cancelled_create_targets: StdMutex<HashSet<u64>>,
    next_id: AtomicU64,
    closed: AtomicBool,
    browser_fetch_enabled: AtomicBool,
    browser_fetch_lock: Mutex<()>,
    default_session_id: StdMutex<Option<String>>,
    url_policy: StdMutex<Option<BrowserUrlPolicy>>,
    /// Monotonic policy generation. Bumped whenever the URL policy is replaced
    /// while `dns_pins` is held, so an in-flight navigation or `Fetch` task that
    /// started DNS resolution under an older policy cannot commit stale pins
    /// afterwards. Read it through [`CdpShared::snapshot_url_policy`] while
    /// holding `url_policy`, or under `dns_pins` while committing a pin, but
    /// never after an await: a late read describes a policy that did not
    /// adjudicate the resolution being committed.
    policy_epoch: AtomicU64,
    dialog_queue: StdMutex<DialogQueue>,
    auto_dismissed_dialogs: StdMutex<HashMap<String, u64>>,
    attached_sessions: StdMutex<HashMap<String, BTreeSet<String>>>,
    detached_sessions: StdMutex<BTreeSet<String>>,
    dialog_registry: StdMutex<Option<DialogRegistryBinding>>,
    /// Unique dialog-owner tag of this connection; see
    /// [`NEXT_DIALOG_OWNER_ID`].
    dialog_owner_id: u64,
    next_dialog_id: AtomicU64,
    event_task_permits: Arc<tokio::sync::Semaphore>,
    fetch_fail_fallback_permits: Arc<tokio::sync::Semaphore>,
    dns_pins: StdMutex<BTreeMap<String, BTreeSet<IpAddr>>>,
}

/// A concurrent CDP client with one locked write half and one background reader.
///
/// The writer mutex is held only while encoding and sending a frame. A background
/// reader routes responses by request ID through bounded one-shot channels and
/// dispatches events without awaiting another command's response, so dialog
/// supervision can unblock a suspended `Runtime.evaluate` call.
pub struct CdpClient {
    shared: Arc<CdpShared>,
    default_session_id: Option<String>,
    owned_target: Mutex<Option<OwnedTarget>>,
}

#[derive(Debug)]
struct CdpCommandError {
    error: HermesError,
    request_may_have_been_sent: bool,
    transport_closed: bool,
}

impl CdpCommandError {
    fn before_send(error: impl Into<HermesError>) -> Self {
        Self {
            error: error.into(),
            request_may_have_been_sent: false,
            transport_closed: false,
        }
    }

    fn sent(error: impl Into<HermesError>) -> Self {
        Self {
            error: error.into(),
            request_may_have_been_sent: true,
            transport_closed: false,
        }
    }

    fn transport(error: impl Into<HermesError>) -> Self {
        Self {
            error: error.into(),
            request_may_have_been_sent: true,
            transport_closed: true,
        }
    }

    fn into_error(self) -> HermesError {
        self.error
    }
}

type CdpCommandResult<T> = Result<T, CdpCommandError>;

impl std::fmt::Debug for CdpClient {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("CdpClient")
            .field("config", &self.shared.config)
            .field("next_id", &self.shared.next_id.load(Ordering::Relaxed))
            .field("closed", &self.shared.closed.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl CdpClient {
    /// Discover the browser-level WebSocket (`/json/version`), open it, and
    /// allocate a dedicated incognito browser context and attached target with
    /// flattened session routing and default URL-policy `Fetch` interception
    /// (enabled both at the browser level for ServiceWorkers, SharedWorkers,
    /// popups, and downloads and on the attached target and auto-attached children).
    ///
    /// The discovered `webSocketDebuggerUrl` must target the exact host and
    /// port of the configured endpoint, and loopback is only permitted when
    /// the configured endpoint authority itself is loopback. Closing the
    /// client closes its target,
    /// disposes its browser context, and closes the WebSocket within a bounded
    /// timeout.
    pub async fn connect(config: CdpConfig) -> HermesResult<Self> {
        let mut client =
            Self::connect_browser_with_policy(config, Some(BrowserUrlPolicy::new())).await?;
        let browser_context_id = match create_browser_context(&client).await {
            Ok(id) => id,
            Err(error) => {
                let _ = client.close().await;
                return Err(error);
            }
        };
        let (target_id, session_id) =
            match create_and_attach_target(&client, &browser_context_id, true, false).await {
                Ok(attached) => attached,
                Err(error) => {
                    dispose_context_best_effort(&client, &browser_context_id, None).await;
                    return Err(error);
                }
            };
        *match client.shared.default_session_id.lock() {
            Ok(session) => session,
            Err(poisoned) => poisoned.into_inner(),
        } = Some(session_id.clone());
        client.default_session_id = Some(session_id);
        client.owned_target = Mutex::new(Some(OwnedTarget {
            target_id,
            browser_context_id,
        }));
        Ok(client)
    }

    /// Connect to the browser-level CDP WebSocket advertised by `/json/version`
    /// without creating a browser context or target.
    pub(crate) async fn connect_browser_with_policy(
        config: CdpConfig,
        url_policy: Option<BrowserUrlPolicy>,
    ) -> HermesResult<Self> {
        config.validate()?;
        let socket_url = discover_version(&config)
            .await?
            .web_socket_debugger_url()
            .map(str::to_owned)
            .ok_or_else(|| {
                HermesError::NotFound(
                    "CDP /json/version exposes no browser WebSocket debugger URL".to_owned(),
                )
            })?;
        Self::connect_websocket_inner(config, &socket_url, url_policy).await
    }

    /// Open a validated raw WebSocket without performing HTTP discovery or
    /// creating a browser context.
    ///
    /// Loopback targets are accepted only when the configured endpoint is
    /// itself loopback. The socket URL is additionally pinned to the exact
    /// host and port of the configured endpoint, so a discovery response
    /// pivoting the connection onto another origin - including loopback - is
    /// refused with [`HermesError::Security`] before any network connection is
    /// attempted. Remote targets must pass the same SSRF and resolved-address
    /// validation as other outbound requests. Plain `ws` sockets are connected
    /// to the exact validated addresses. Secure `wss` upgrade is refused
    /// cleanly unless the build supplies a TLS transport.
    ///
    /// The connection always carries a strict [`BrowserUrlPolicy::default`]
    /// URL policy and requires browser-level `Fetch` interception, target
    /// auto-attach, and `Browser.setDownloadBehavior` denial before returning;
    /// any setup failure or timeout refuses the connection fail-closed.
    pub async fn connect_websocket(config: CdpConfig, socket_url: &str) -> HermesResult<Self> {
        Self::connect_websocket_inner(config, socket_url, Some(BrowserUrlPolicy::default())).await
    }

    /// Open a validated raw WebSocket with an explicit navigation URL policy.
    ///
    /// The policy is enforced for both `navigate` pre-validation and browser
    /// `Fetch.requestPaused` events. Browser-level `Fetch` interception,
    /// target auto-attach, and download denial are all required before
    /// returning, like [`CdpClient::connect_websocket`].
    pub async fn connect_websocket_with_policy(
        config: CdpConfig,
        socket_url: &str,
        policy: BrowserUrlPolicy,
    ) -> HermesResult<Self> {
        Self::connect_websocket_inner(config, socket_url, Some(policy)).await
    }

    /// Attach a [`BrowserUrlPolicy`] used to adjudicate `Fetch.requestPaused`
    /// events arriving on this socket (failing closed when violated).
    #[must_use]
    pub fn with_url_policy(self, policy: BrowserUrlPolicy) -> Self {
        // Hold the policy lock across the epoch bump and pin clear so a
        // concurrent `handle_fetch_event` can never observe the new policy
        // without also observing the new generation. Lock order is
        // `url_policy` then `dns_pins` and is the only place both are taken.
        let mut current = match self.shared.url_policy.lock() {
            Ok(current) => current,
            Err(poisoned) => poisoned.into_inner(),
        };
        *current = Some(policy);
        let mut pins = match self.shared.dns_pins.lock() {
            Ok(pins) => pins,
            Err(poisoned) => poisoned.into_inner(),
        };
        self.shared.policy_epoch.fetch_add(1, Ordering::SeqCst);
        pins.clear();
        drop(pins);
        drop(current);
        self
    }

    async fn connect_websocket_inner(
        config: CdpConfig,
        socket_url: &str,
        url_policy: Option<BrowserUrlPolicy>,
    ) -> HermesResult<Self> {
        config.validate()?;
        let socket_url = socket_url.trim();
        let mut websocket = Url::parse(socket_url)
            .map_err(|error| HermesError::Config(format!("invalid CDP WebSocket URL: {error}")))?;
        if websocket.scheme() != "ws" {
            return Err(HermesError::Security(format!(
                "CDP WebSocket scheme '{}' is not supported by the pinned plain transport; use ws:// for a loopback browser",
                websocket.scheme()
            )));
        }
        if !websocket.username().is_empty() || websocket.password().is_some() {
            return Err(HermesError::Security(
                "CDP WebSocket URL must not contain credentials".to_owned(),
            ));
        }
        let endpoint = Url::parse(config.endpoint.as_str())
            .map_err(|error| HermesError::Config(format!("invalid CDP endpoint: {error}")))?;
        pin_websocket_origin(&endpoint, &websocket)?;
        let allow_loopback = websocket_loopback_permitted(&config, &websocket);
        let ws_config = WebSocketConfig::default()
            .max_message_size(Some(config.max_payload_bytes))
            .max_frame_size(Some(config.max_payload_bytes));
        let connect = async {
            websocket.set_scheme("http").map_err(|()| {
                HermesError::Protocol("cannot convert CDP WebSocket URL to HTTP".to_owned())
            })?;
            let checked = resolve_cdp_url(websocket.as_str(), allow_loopback).await?;
            websocket.set_scheme("ws").map_err(|()| {
                HermesError::Protocol("cannot restore CDP WebSocket URL scheme".to_owned())
            })?;
            let stream = TcpStream::connect(checked.addresses())
                .await
                .map_err(|error| {
                    HermesError::Io(std::io::Error::new(
                        error.kind(),
                        format!("CDP WebSocket TCP connection failed: {error}"),
                    ))
                })?;
            let (socket, _) = client_async_with_config(
                websocket.as_str(),
                MaybeTlsStream::Plain(stream),
                Some(ws_config),
            )
            .await
            .map_err(|error| {
                let detail = sanitize_cdp_error_text(&error.to_string());
                HermesError::Protocol(format!("CDP WebSocket handshake failed: {detail}"))
            })?;
            Ok::<CdpSocket, HermesError>(socket)
        };
        let socket = timeout(config.timeout, connect)
            .await
            .map_err(|_| HermesError::Timeout("CDP WebSocket connection".to_owned()))??;
        let (writer, reader) = socket.split();
        let shared = Arc::new(CdpShared {
            config,
            writer: Mutex::new(Some(writer)),
            pending: StdMutex::new(HashMap::new()),
            cancelled_commands: StdMutex::new(HashMap::new()),
            cancelled_create_targets: StdMutex::new(HashSet::new()),
            next_id: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            browser_fetch_enabled: AtomicBool::new(false),
            browser_fetch_lock: Mutex::new(()),
            default_session_id: StdMutex::new(None),
            url_policy: StdMutex::new(Some(url_policy.unwrap_or_default())),
            policy_epoch: AtomicU64::new(0),
            dialog_queue: StdMutex::new(DialogQueue::new()),
            auto_dismissed_dialogs: StdMutex::new(HashMap::new()),
            attached_sessions: StdMutex::new(HashMap::new()),
            detached_sessions: StdMutex::new(BTreeSet::new()),
            dialog_registry: StdMutex::new(None),
            dialog_owner_id: NEXT_DIALOG_OWNER_ID.fetch_add(1, Ordering::SeqCst),
            next_dialog_id: AtomicU64::new(1),
            event_task_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_EVENT_TASKS)),
            fetch_fail_fallback_permits: Arc::new(tokio::sync::Semaphore::new(
                MAX_FETCH_FAIL_FALLBACK_TASKS,
            )),
            dns_pins: StdMutex::new(BTreeMap::new()),
        });
        drop(tokio::spawn(read_socket(reader, Arc::downgrade(&shared))));
        let client = Self {
            shared,
            default_session_id: None,
            owned_target: Mutex::new(None),
        };
        if let Err(error) = client.initialize_websocket_security().await {
            let _ = client.close_socket_by(close_deadline()).await;
            return Err(error);
        }
        Ok(client)
    }

    pub(crate) fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
    }

    /// Return the immutable client configuration.
    #[must_use]
    pub fn config(&self) -> &CdpConfig {
        &self.shared.config
    }

    /// Query `/json/version` using this client's endpoint policy.
    pub async fn discover_version(&self) -> HermesResult<CdpVersion> {
        discover_version(&self.shared.config).await
    }

    /// Query `/json/list` using this client's endpoint policy.
    pub async fn list_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        list_targets(&self.shared.config).await
    }

    /// Send one correlated CDP JSON-RPC command.
    pub async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        <Self as CdpTransport>::command(self, method, params).await
    }

    /// Navigate the connected page.
    pub async fn navigate(&self, url: &str) -> HermesResult<Value> {
        <Self as CdpTransport>::navigate(self, url).await
    }

    /// Evaluate JavaScript with promises awaited and values returned directly.
    pub async fn evaluate_js(&self, expression: &str) -> HermesResult<Value> {
        <Self as CdpTransport>::evaluate_js(self, expression).await
    }

    /// Capture a character-bounded DOM snapshot.
    pub async fn dom_snapshot(&self, max_chars: usize) -> HermesResult<String> {
        <Self as CdpTransport>::dom_snapshot(self, max_chars).await
    }

    /// Capture a PNG screenshot as base64.
    pub async fn screenshot_png_base64(&self, full_page: bool) -> HermesResult<String> {
        <Self as CdpTransport>::screenshot_png_base64(self, full_page).await
    }

    /// Dispatch a primary-button click at viewport coordinates.
    pub async fn click(&self, x: f64, y: f64) -> HermesResult<()> {
        <Self as CdpTransport>::click(self, x, y).await
    }

    /// Scroll a selector into view and click its center.
    pub async fn click_selector(&self, selector: &str) -> HermesResult<()> {
        <Self as CdpTransport>::click_selector(self, selector).await
    }

    /// Insert text into the focused element.
    pub async fn type_text(&self, text: &str) -> HermesResult<()> {
        <Self as CdpTransport>::type_text(self, text).await
    }

    /// Accept or dismiss the current JavaScript dialog.
    pub async fn handle_dialog(&self, accept: bool, prompt_text: Option<&str>) -> HermesResult<()> {
        <Self as CdpTransport>::handle_dialog(self, accept, prompt_text).await
    }

    /// Clone every CDP-reported dialog currently waiting in this client's queue.
    #[must_use]
    pub fn pending_dialogs(&self) -> Vec<PendingDialog> {
        self.shared.pending_dialogs()
    }

    /// Drain every CDP-reported dialog currently waiting in this client's queue.
    pub fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.take_pending_dialogs_for_target(None)
    }

    /// Queue a dialog captured by an out-of-band event source.
    pub fn enqueue_dialog(&self, dialog: PendingDialog) -> HermesResult<()> {
        self.shared.enqueue_dialog(dialog)
    }

    /// Drain dialogs for an owning tab and all of its auto-attached child sessions.
    pub(crate) fn take_pending_dialogs_for_target(
        &self,
        target_id: Option<&str>,
    ) -> Vec<PendingDialog> {
        self.shared.take_pending_dialogs_for_target(target_id)
    }

    pub(crate) fn owns_dialog_target(&self, root: &str, target: &str) -> bool {
        self.shared.owns_dialog_target(root, target)
    }

    pub(crate) fn attach_dialog_registry(
        &self,
        session_id: &str,
        registry: &Arc<crate::dialog::DialogRegistry>,
    ) {
        self.shared.attach_dialog_registry(session_id, registry);
    }

    pub(crate) fn reap_target(&self, root: &str) {
        self.shared.reap_target(root);
    }

    /// Close the WebSocket without terminating other browser targets.
    pub async fn close(&self) -> HermesResult<()> {
        <Self as CdpTransport>::close(self).await
    }

    pub(crate) async fn command_with_session(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
    ) -> HermesResult<Value> {
        self.command_with_session_timeout(session_id, method, params, self.shared.config.timeout)
            .await
    }

    pub(crate) async fn command_with_session_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> HermesResult<Value> {
        self.command_with_session_timeout_no_drop_on_lock_timeout(
            session_id, method, params, budget,
        )
        .await
        .map_err(CdpCommandError::into_error)
    }

    /// Execute one command without holding the writer lock while awaiting its response.
    ///
    /// A writer-acquisition timeout occurs before anything is sent and leaves the
    /// shared socket intact. A send or response timeout closes the connection so
    /// no later caller can observe a response whose outcome was uncertain.
    async fn command_with_session_timeout_no_drop_on_lock_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> CdpCommandResult<Value> {
        self.shared
            .command_with_session_timeout(session_id, method, params, budget)
            .await
    }

    async fn close_socket_by(&self, deadline: Instant) -> HermesResult<()> {
        self.shared.close_socket_by(deadline).await
    }

    /// Send a CDP command for transport-internal setup. Public
    /// [`CdpTransport::command`] rejects privileged methods; this helper is the
    /// only path used for `Fetch.enable`, target auto-attach, and download
    /// denial.
    async fn command_internal(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
    ) -> HermesResult<Value> {
        self.shared
            .command_internal(session_id, method, params)
            .await
    }

    /// Browser-level enforcement installed before a raw WebSocket is handed to
    /// callers. Browser-level `Fetch` interception, target auto-attach, and
    /// download denial are all required fail-closed: any setup error or
    /// timeout refuses the connection.
    async fn initialize_websocket_security(&self) -> HermesResult<()> {
        let setup_budget = self
            .shared
            .config
            .timeout
            .max(Duration::from_millis(500))
            .min(CDP_SECURITY_SETUP_TIMEOUT);
        let setup_deadline = Instant::now()
            .checked_add(setup_budget)
            .unwrap_or_else(Instant::now);
        // Per-command deadlines stay above the overall budget so the outer
        // timeout can abandon a non-responsive peer without terminating the
        // freshly opened socket through the command timeout path.
        let command_budget = setup_budget.saturating_add(Duration::from_secs(1));
        let enable_fetch = self.shared.command_internal_with_budget(
            None,
            "Fetch.enable",
            fetch_enable_params(),
            command_budget,
        );
        match timeout_at(setup_deadline, enable_fetch).await {
            Ok(Ok(_)) => self
                .shared
                .browser_fetch_enabled
                .store(true, Ordering::Release),
            Ok(Err(error)) => {
                tracing::warn!(
                    %error,
                    "failed to enable required browser-level CDP Fetch interception"
                );
                let detail = sanitize_cdp_error_text(&error.to_string());
                return Err(HermesError::Security(format!(
                    "CDP WebSocket requires browser-level Fetch interception: {detail}"
                )));
            }
            Err(_) => {
                tracing::warn!(
                    timeout_ms = setup_budget.as_millis(),
                    "timed out enabling required browser-level CDP Fetch interception"
                );
                return Err(HermesError::Security(
                    "CDP WebSocket timed out enabling required browser-level Fetch interception"
                        .to_owned(),
                ));
            }
        }
        let setup = async {
            if let Err(error) = self
                .shared
                .command_internal_with_budget(
                    None,
                    "Target.setAutoAttach",
                    auto_attach_params(),
                    command_budget,
                )
                .await
            {
                tracing::warn!(
                    %error,
                    "failed to enable required browser-level CDP target auto-attach"
                );
                let detail = sanitize_cdp_error_text(&error.to_string());
                return Err(HermesError::Security(format!(
                    "CDP WebSocket requires browser-level target auto-attach: {detail}"
                )));
            }
            deny_downloads_with_budget(&self.shared, command_budget, None).await
        };
        match timeout_at(setup_deadline, setup).await {
            Ok(Ok(())) => Ok(()),
            Ok(Err(error)) => {
                tracing::warn!(%error, "CDP browser security setup failed");
                Err(error)
            }
            Err(_) => {
                tracing::warn!(
                    timeout_ms = setup_budget.as_millis(),
                    "timed out during required CDP browser security setup"
                );
                Err(HermesError::Security(
                    "CDP WebSocket timed out during required browser security setup".to_owned(),
                ))
            }
        }
    }

    /// Enable browser-level `Fetch` interception (`sessionId` omitted) at most
    /// once per WebSocket connection so targets outside an already-attached page
    /// session cannot issue uninspected requests.
    async fn ensure_browser_fetch_enabled(&self) -> HermesResult<()> {
        if self.shared.browser_fetch_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        let Ok(_guard) = timeout(
            self.shared.config.timeout,
            self.shared.browser_fetch_lock.lock(),
        )
        .await
        else {
            return Err(HermesError::Timeout(
                "CDP command 'Fetch.enable'".to_owned(),
            ));
        };
        if self.shared.browser_fetch_enabled.load(Ordering::Acquire) {
            return Ok(());
        }
        self.command_internal(None, "Fetch.enable", fetch_enable_params())
            .await?;
        self.shared
            .browser_fetch_enabled
            .store(true, Ordering::Release);
        Ok(())
    }
}

/// RAII guard for one in-flight command registered in [`CdpShared::pending`].
///
/// Dropping the guard while the command id is still pending - exactly what
/// happens when the command future is cancelled mid-await - removes the id
/// from the pending map and records the method (bounded), so the
/// [`MAX_IN_FLIGHT_COMMANDS`] limit can never be exhausted by cancelled
/// commands and the reader can reap a late reply. When a response (or an
/// explicit error path) already claimed the id, removal reports `false` and
/// nothing is recorded.
struct PendingCommandGuard<'a> {
    shared: &'a CdpShared,
    id: u64,
    method: &'a str,
}

impl Drop for PendingCommandGuard<'_> {
    fn drop(&mut self) {
        if self.shared.remove_pending(self.id) {
            self.shared.record_cancelled_command(self.id, self.method);
        }
    }
}

impl CdpShared {
    /// Send a CDP command that bypasses the public API's privileged-method
    /// denial. Reserved for transport-managed setup and policy enforcement.
    async fn command_internal(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
    ) -> HermesResult<Value> {
        self.command_internal_with_budget(session_id, method, params, self.config.timeout)
            .await
    }

    async fn command_internal_with_budget(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> HermesResult<Value> {
        self.command_with_session_timeout(session_id, method, params, budget)
            .await
            .map_err(CdpCommandError::into_error)
    }

    /// Snapshot the attached URL policy together with its generation while
    /// holding the policy lock.
    ///
    /// `with_url_policy` replaces the policy and bumps the generation under
    /// that same lock, so the epoch returned here always matches the policy
    /// cloned here. Callers must carry the epoch through their asynchronous
    /// work and hand it back to [`Self::enforce_dns_pin`] or
    /// [`Self::enforce_dns_pins`]; the epoch must never be re-read after a
    /// resolution completes, because it would then describe a policy that did
    /// not adjudicate that resolution.
    fn snapshot_url_policy(&self) -> (u64, Option<BrowserUrlPolicy>) {
        match self.url_policy.lock() {
            Ok(policy) => (self.policy_epoch.load(Ordering::SeqCst), policy.clone()),
            Err(poisoned) => (
                self.policy_epoch.load(Ordering::SeqCst),
                poisoned.into_inner().clone(),
            ),
        }
    }

    async fn validate_navigation_url(&self, url: &str) -> HermesResult<ValidatedBrowserUrl> {
        // Capture the generation together with the policy before the first
        // await. A `with_url_policy` swap that lands while DNS resolution is
        // in flight therefore fails the commit below instead of letting the
        // stale resolution be pinned under the replacement policy.
        let (epoch, policy) = self.snapshot_url_policy();
        let Some(policy) = policy else {
            return Err(HermesError::Security(
                "CDP navigation refused: no browser URL policy is attached".to_owned(),
            ));
        };
        policy.validate_url(url)?;
        let budget = self.config.timeout.min(FETCH_POLICY_TIMEOUT);
        let validated = timeout(budget, policy.resolve_and_validate_url(url))
            .await
            .map_err(|_| HermesError::Timeout("CDP navigation URL validation".to_owned()))??;
        self.commit_navigation_pin(epoch, &validated)?;
        Ok(validated)
    }

    /// Commit the DNS pin for one validated navigation under `expected_epoch`.
    ///
    /// Every refusal is a fail-closed [`HermesError::Security`] and no pin is
    /// inserted. A generation mismatch (the policy was replaced after the
    /// snapshot) is reported separately from a diverted resolution (the host
    /// rebound, or the pin table is saturated), and the generation is only
    /// re-read to label an already-refused commit.
    fn commit_navigation_pin(
        &self,
        expected_epoch: u64,
        validated: &ValidatedBrowserUrl,
    ) -> HermesResult<()> {
        if self.enforce_dns_pin(expected_epoch, validated.url(), validated.addresses()) {
            return Ok(());
        }
        if self.policy_epoch.load(Ordering::SeqCst) != expected_epoch {
            return Err(HermesError::Security(
                "CDP navigation refused: the browser URL policy changed while the destination was being resolved"
                    .to_owned(),
            ));
        }
        Err(HermesError::Security(format!(
            "CDP destination host '{}' resolved differently from its pinned resolution",
            sanitize_cdp_error_text(validated.url().host_str().unwrap_or_default())
        )))
    }

    /// Re-validate a freshly resolved URL against this connection's pinned
    /// resolutions so DNS rebinding cannot bypass the URL policy.
    ///
    /// The first validated resolution of each host pins its resolved address
    /// set for the lifetime of the connection; every later navigation and
    /// paused-request continuation must resolve to exactly the pinned set or
    /// the request is refused fail-closed. Address-set equality ignores
    /// resolver ordering. Empty address sets are accepted only for inline
    /// non-network schemes (`about`, `data`, and `blob`); a network URL that
    /// resolves to no addresses is refused before it can be continued.
    ///
    /// Both a per-group cap and a global cap fail closed without ever evicting
    /// an existing pin. A single registrable-host group may pin at most
    /// [`MAX_DNS_PINS_PER_GROUP`] distinct hosts, so one flooding subdomain
    /// family cannot exhaust the table for unrelated origins; the whole table
    /// may pin at most [`MAX_DNS_PINS`] distinct hosts. Because an inserted pin
    /// is immutable for the connection's lifetime, a hostname can never rebind
    /// to a different address set after its first validated resolution. This
    /// eliminates post-pin rebinding and redirect rebinding within CDP's
    /// protocol surface: `Fetch.continueRequest` takes only a `requestId`,
    /// never a resolved address, so every continued request re-validates
    /// against the pin table first. It cannot close the first-use window,
    /// because a host that flips its DNS answer between the very first
    /// validated resolution and Chromium's own lookup for that first request is
    /// indistinguishable at the protocol level; defense against first-use
    /// resolution relies on Chromium, proxy, or network-layer DNS pinning (for
    /// example `--host-resolver-rules` or a DNS-pinning egress proxy).
    ///
    /// `expected_epoch` is the policy generation captured together with the
    /// policy that produced `addresses` (see [`Self::snapshot_url_policy`]),
    /// never the generation read at commit time. A resolution from an older
    /// generation is refused fail-closed instead of being pinned under the
    /// replacement policy.
    fn enforce_dns_pin(&self, expected_epoch: u64, url: &Url, addresses: &[SocketAddr]) -> bool {
        self.enforce_dns_pins(expected_epoch, std::iter::once((url, addresses)))
    }

    /// Validate and commit a group of related URL resolutions atomically.
    ///
    /// For a redirect chain, every URL must validate before any new pin is
    /// inserted. A failure in any later URL therefore cannot leave an
    /// intermediate redirect origin pinned. `expected_epoch` must match the
    /// current policy generation under the pin lock, so a resolution that
    /// began before `with_url_policy` replaced the policy cannot commit stale
    /// pins.
    fn enforce_dns_pins<'a, I>(&self, expected_epoch: u64, entries: I) -> bool
    where
        I: IntoIterator<Item = (&'a Url, &'a [SocketAddr])>,
    {
        let mut pins = match self.dns_pins.lock() {
            Ok(pins) => pins,
            Err(poisoned) => poisoned.into_inner(),
        };
        if self.policy_epoch.load(Ordering::SeqCst) != expected_epoch {
            tracing::warn!(
                "CDP URL policy changed while a DNS resolution was in flight; refusing to commit stale pins"
            );
            return false;
        }
        let mut proposed: BTreeMap<String, BTreeSet<IpAddr>> = BTreeMap::new();
        let mut group_counts: BTreeMap<String, usize> = BTreeMap::new();
        for key in pins.keys() {
            *group_counts.entry(dns_pin_group(key)).or_default() += 1;
        }
        for (url, addresses) in entries {
            let resolved = addresses
                .iter()
                .map(SocketAddr::ip)
                .collect::<BTreeSet<_>>();
            if resolved.is_empty() {
                if matches!(url.scheme(), "about" | "data" | "blob") {
                    continue;
                }
                tracing::warn!(
                    scheme = %sanitize_cdp_error_text(url.scheme()),
                    "CDP network URL resolved to no addresses; refusing it"
                );
                return false;
            }
            let Some(host) = url.host_str() else {
                return false;
            };
            let key = host.trim_end_matches('.').to_ascii_lowercase();
            let expected = if let Some(proposed) = proposed.get(&key) {
                Some(proposed)
            } else {
                pins.get(&key)
            };
            if let Some(pinned) = expected {
                if *pinned != resolved {
                    return false;
                }
                continue;
            }
            let group = dns_pin_group(&key);
            if group_counts.get(&group).copied().unwrap_or_default() >= MAX_DNS_PINS_PER_GROUP {
                tracing::warn!(
                    host = %sanitize_cdp_error_text(&key),
                    "CDP DNS pin group is at capacity; refusing to pin another host in this group"
                );
                return false;
            }
            if pins.len().saturating_add(proposed.len()) >= MAX_DNS_PINS {
                tracing::warn!(
                    host = %sanitize_cdp_error_text(&key),
                    "CDP DNS pin table is full; refusing to pin an additional host"
                );
                return false;
            }
            *group_counts.entry(group).or_default() += 1;
            proposed.insert(key, resolved);
        }
        pins.extend(proposed);
        true
    }

    /// Remove one pending command, returning `true` when the id was still
    /// registered (i.e. no response had claimed it yet).
    fn remove_pending(&self, id: u64) -> bool {
        let mut pending = match self.pending.lock() {
            Ok(pending) => pending,
            Err(poisoned) => poisoned.into_inner(),
        };
        pending.remove(&id).is_some()
    }

    /// Remember a command whose caller future was dropped mid-flight, so a
    /// late reply can be reconciled (a `Target.createTarget` reply is reaped
    /// by closing the orphaned target). `Target.createTarget` uses its own
    /// bounded table so non-create cancellations can never evict or suppress a
    /// target that must still be reaped.
    fn record_cancelled_command(&self, id: u64, method: &str) {
        if method == "Target.createTarget" {
            let overflow = {
                let mut cancelled = match self.cancelled_create_targets.lock() {
                    Ok(cancelled) => cancelled,
                    Err(poisoned) => poisoned.into_inner(),
                };
                if cancelled.len() >= MAX_IN_FLIGHT_COMMANDS {
                    true
                } else {
                    cancelled.insert(id);
                    false
                }
            };
            if overflow {
                tracing::warn!(
                    "cancelled target-creation table is full; closing the connection rather than leaking a late created target"
                );
                self.terminate(HermesError::Protocol(
                    "CDP cancelled target-creation tracking capacity exhausted".to_owned(),
                ));
            }
            return;
        }
        let mut cancelled = match self.cancelled_commands.lock() {
            Ok(cancelled) => cancelled,
            Err(poisoned) => poisoned.into_inner(),
        };
        if cancelled.len() >= MAX_IN_FLIGHT_COMMANDS {
            return;
        }
        cancelled.insert(id, method.to_owned());
    }

    /// Take the recorded method of a cancelled command, if any.
    fn take_cancelled_command_method(&self, id: u64) -> Option<String> {
        {
            let mut cancelled = match self.cancelled_create_targets.lock() {
                Ok(cancelled) => cancelled,
                Err(poisoned) => poisoned.into_inner(),
            };
            if cancelled.remove(&id) {
                return Some("Target.createTarget".to_owned());
            }
        }
        let mut cancelled = match self.cancelled_commands.lock() {
            Ok(cancelled) => cancelled,
            Err(poisoned) => poisoned.into_inner(),
        };
        cancelled.remove(&id)
    }

    fn fail_pending(&self, error: &CdpCommandError) {
        let socket_stays_open = !self.closed.load(Ordering::SeqCst);
        let commands = {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(poisoned) => poisoned.into_inner(),
            };
            std::mem::take(&mut *pending)
                .into_iter()
                .collect::<Vec<_>>()
        };
        let mut cancelled_overflow = false;
        if socket_stays_open {
            let mut cancelled = match self.cancelled_create_targets.lock() {
                Ok(cancelled) => cancelled,
                Err(poisoned) => poisoned.into_inner(),
            };
            for (id, command) in &commands {
                if command.method != "Target.createTarget" {
                    continue;
                }
                if cancelled.len() >= MAX_IN_FLIGHT_COMMANDS {
                    cancelled_overflow = true;
                    break;
                }
                cancelled.insert(*id);
            }
        }
        for (_, command) in commands {
            let _ = command.sender.send(Err(clone_command_error(error)));
        }
        if cancelled_overflow {
            self.terminate(HermesError::Protocol(
                "CDP cancelled target-creation tracking capacity exhausted".to_owned(),
            ));
        }
    }

    fn terminate(&self, error: HermesError) {
        self.closed.store(true, Ordering::SeqCst);
        self.fail_pending(&CdpCommandError::transport(error));
        if let Ok(mut cancelled) = self.cancelled_commands.lock() {
            cancelled.clear();
        }
        if let Ok(mut cancelled) = self.cancelled_create_targets.lock() {
            cancelled.clear();
        }
        if let Ok(mut sessions) = self.attached_sessions.lock() {
            sessions.clear();
        }
        drop(self.take_pending_dialogs_for_target(None));
        // Taking the binding makes this dialog teardown run at most once per
        // attachment, and removing by owner tag drops exactly the dialogs
        // this connection reported: dialogs queued for a reopened tab that
        // shares the session id stay completely intact, whether or not the
        // session manager already ran its own scoped removal.
        let mut binding = match self.dialog_registry.lock() {
            Ok(binding) => binding,
            Err(poisoned) => poisoned.into_inner(),
        };
        let removed = binding.take();
        drop(binding);
        if let Some(binding) = removed
            && let Some(registry) = binding.registry.upgrade()
        {
            registry.remove_owner(&binding.session_id, binding.owner_id);
        }
        if let Ok(mut writer) = self.writer.try_lock() {
            writer.take();
        }
    }

    async fn command_with_session_timeout(
        &self,
        session_id: Option<&str>,
        method: &str,
        params: Value,
        budget: Duration,
    ) -> CdpCommandResult<Value> {
        if budget.is_zero() {
            return Err(CdpCommandError::before_send(HermesError::Timeout(format!(
                "CDP command '{method}'"
            ))));
        }
        if method.trim().is_empty() || method.len() > 256 {
            return Err(CdpCommandError::before_send(HermesError::Validation(
                "CDP method must contain between 1 and 256 bytes".to_owned(),
            )));
        }
        if self.closed.load(Ordering::SeqCst) {
            return Err(CdpCommandError::before_send(HermesError::Cancelled(
                "CDP WebSocket is already closed".to_owned(),
            )));
        }
        let id = self.next_id.fetch_add(1, Ordering::SeqCst);
        let mut request = json!({"id": id, "method": method, "params": params});
        if let Some(session_id) = session_id {
            request["sessionId"] = Value::String(session_id.to_owned());
        }
        let encoded = serde_json::to_string(&request).map_err(CdpCommandError::before_send)?;
        if encoded.len() > self.config.max_payload_bytes {
            return Err(CdpCommandError::before_send(HermesError::Validation(
                format!(
                    "outbound CDP message exceeds {} bytes",
                    self.config.max_payload_bytes
                ),
            )));
        }
        let deadline = Instant::now()
            .checked_add(budget)
            .unwrap_or_else(Instant::now);
        let (sender, response) = tokio::sync::oneshot::channel();
        {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(poisoned) => poisoned.into_inner(),
            };
            if self.closed.load(Ordering::SeqCst) {
                return Err(CdpCommandError::before_send(HermesError::Cancelled(
                    "CDP WebSocket is already closed".to_owned(),
                )));
            }
            if session_id.is_some_and(|session| self.session_is_detached(session)) {
                return Err(CdpCommandError::before_send(HermesError::Cancelled(
                    "CDP target detached while handling command".to_owned(),
                )));
            }
            if pending.len() >= MAX_IN_FLIGHT_COMMANDS {
                return Err(CdpCommandError::before_send(HermesError::Conflict(
                    "too many concurrent CDP commands".to_owned(),
                )));
            }
            pending.insert(
                id,
                PendingCommand {
                    method: method.to_owned(),
                    session_id: session_id.map(str::to_owned),
                    sender,
                },
            );
        }

        // RAII: if this future is dropped while the command is still in flight
        // (task abort, session-lock timeout, lost connection), the pending
        // entry is removed so repeated cancelled commands can never exhaust
        // the in-flight limit, and the method is recorded so a late reply can
        // be reconciled by the reader instead of leaking a browser target.
        let _pending_guard = PendingCommandGuard {
            shared: self,
            id,
            method,
        };

        let Ok(mut guard) = timeout_at(deadline, self.writer.lock()).await else {
            self.remove_pending(id);
            return Err(CdpCommandError::before_send(HermesError::Timeout(format!(
                "CDP command '{method}'"
            ))));
        };
        if remaining_until(deadline).is_zero() {
            self.remove_pending(id);
            return Err(CdpCommandError::before_send(HermesError::Timeout(format!(
                "CDP command '{method}'"
            ))));
        }
        let Some(socket) = guard.as_mut() else {
            self.remove_pending(id);
            return Err(CdpCommandError::before_send(HermesError::Cancelled(
                "CDP WebSocket is already closed".to_owned(),
            )));
        };
        match timeout_at(deadline, socket.send(Message::Text(encoded.into()))).await {
            Ok(Ok(())) => {}
            Ok(Err(error)) => {
                self.remove_pending(id);
                drop(guard);
                let error = websocket_error(error);
                self.terminate(clone_hermes_error(&error));
                return Err(CdpCommandError::transport(error));
            }
            Err(_) => {
                self.remove_pending(id);
                drop(guard);
                self.terminate(HermesError::Cancelled(
                    "CDP WebSocket closed after a send timeout".to_owned(),
                ));
                return Err(CdpCommandError::sent(HermesError::Timeout(format!(
                    "CDP command '{method}'"
                ))));
            }
        }
        drop(guard);

        match timeout_at(deadline, response).await {
            Ok(Ok(result)) => result,
            Ok(Err(_)) => Err(CdpCommandError::transport(HermesError::Protocol(
                "CDP response channel ended before a response arrived".to_owned(),
            ))),
            Err(_) => {
                self.remove_pending(id);
                self.terminate(HermesError::Cancelled(
                    "CDP WebSocket closed after a command timeout".to_owned(),
                ));
                Err(CdpCommandError::sent(HermesError::Timeout(format!(
                    "CDP command '{method}'"
                ))))
            }
        }
    }

    async fn close_socket_by(&self, deadline: Instant) -> HermesResult<()> {
        self.closed.store(true, Ordering::SeqCst);
        self.fail_pending(&CdpCommandError::transport(HermesError::Cancelled(
            "CDP WebSocket is closed".to_owned(),
        )));
        let socket = match timeout_at(deadline, self.writer.lock()).await {
            Ok(mut guard) => guard.take(),
            Err(_) => {
                return Err(HermesError::Timeout("CDP WebSocket close lock".to_owned()));
            }
        };
        let Some(mut socket) = socket else {
            return Ok(());
        };
        match timeout_at(deadline, socket.close()).await {
            Ok(result) => result.map_err(websocket_error),
            Err(_) => Err(HermesError::Timeout("CDP WebSocket close".to_owned())),
        }
    }
}

/// Second-level labels that, directly under a 2-letter ccTLD, denote a shared
/// public suffix such as `co.uk` or `com.au` rather than a registrable domain.
const COMMON_SHARED_SECOND_LEVEL_LABELS: &[&str] = &[
    "co", "com", "org", "net", "gov", "edu", "ac", "mil", "ne", "or", "go", "gr", "ed", "ad", "lg",
    "sch", "nhs", "police", "mod", "plc", "ltd", "me", "nic", "gob", "jus", "tur", "web", "info",
    "biz", "pro", "nom", "id",
];

/// Multi-tenant cloud/hosting suffixes under which each direct child is an
/// independent registrable origin.
const CLOUD_SHARED_PUBLIC_SUFFIXES: &[&str] = &[
    "github.io",
    "gitlab.io",
    "pages.dev",
    "workers.dev",
    "appspot.com",
    "cloudfront.net",
    "amazonaws.com",
    "azurewebsites.net",
    "herokuapp.com",
    "vercel.app",
    "netlify.app",
    "fly.dev",
    "r2.dev",
    "googleapis.com",
];

/// Approximate registrable-host grouping for the per-group DNS-pin cap.
///
/// This deliberately recognizes only a small built-in set of shared public
/// suffixes rather than adding a public suffix-list dependency. It is used only
/// to bound how many distinct hosts one group may pin; exact pin identity and
/// equality remain per host. Single-label and IP-literal hosts group by
/// themselves.
fn dns_pin_group(host: &str) -> String {
    let normalized = host.trim_end_matches('.').to_ascii_lowercase();
    if normalized.parse::<IpAddr>().is_ok() {
        return normalized;
    }
    let labels = normalized.split('.').collect::<Vec<_>>();
    let len = labels.len();
    if len < 2 {
        return normalized;
    }
    let last = labels[len - 1];
    let second_last = labels[len - 2];
    let trailing_pair = format!("{second_last}.{last}");
    let shared_suffix = len >= 3
        && (CLOUD_SHARED_PUBLIC_SUFFIXES.contains(&trailing_pair.as_str())
            || (last.len() == 2
                && last.bytes().all(|b| b.is_ascii_alphabetic())
                && COMMON_SHARED_SECOND_LEVEL_LABELS.contains(&second_last)));
    let group_start = if shared_suffix { len - 3 } else { len - 2 };
    labels[group_start..].join(".")
}

fn clone_command_error(error: &CdpCommandError) -> CdpCommandError {
    CdpCommandError {
        error: clone_hermes_error(&error.error),
        request_may_have_been_sent: error.request_may_have_been_sent,
        transport_closed: error.transport_closed,
    }
}

fn clone_hermes_error(error: &HermesError) -> HermesError {
    match error {
        HermesError::Config(message) => HermesError::Config(message.clone()),
        HermesError::Io(error) => {
            HermesError::Io(std::io::Error::new(error.kind(), error.to_string()))
        }
        HermesError::Serialization(message) => HermesError::Serialization(message.clone()),
        HermesError::NotFound(message) => HermesError::NotFound(message.clone()),
        HermesError::Security(message) => HermesError::Security(message.clone()),
        HermesError::Provider(message) => HermesError::Provider(message.clone()),
        HermesError::Tool(message) => HermesError::Tool(message.clone()),
        HermesError::Storage(message) => HermesError::Storage(message.clone()),
        HermesError::Conflict(message) => HermesError::Conflict(message.clone()),
        HermesError::Protocol(message) => HermesError::Protocol(message.clone()),
        HermesError::Validation(message) => HermesError::Validation(message.clone()),
        HermesError::Cancelled(message) => HermesError::Cancelled(message.clone()),
        HermesError::Timeout(message) => HermesError::Timeout(message.clone()),
    }
}

impl CdpShared {
    fn pending_dialogs(&self) -> Vec<PendingDialog> {
        match self.dialog_queue.lock() {
            Ok(queue) => queue.snapshot(),
            Err(poisoned) => poisoned.into_inner().snapshot(),
        }
    }

    fn pending_dialogs_for_target(&self, target_id: Option<&str>) -> Vec<PendingDialog> {
        let targets = target_id.map(|target| self.dialog_targets(target));
        self.pending_dialogs()
            .into_iter()
            .filter(|dialog| {
                targets
                    .as_ref()
                    .is_none_or(|targets| targets.contains(&dialog.target_id))
            })
            .collect()
    }

    fn enqueue_dialog(&self, dialog: PendingDialog) -> HermesResult<()> {
        let mut queue = match self.dialog_queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        queue.push(dialog)
    }

    fn dialog_targets(&self, root: &str) -> BTreeSet<String> {
        let sessions = match self.attached_sessions.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        let mut targets = BTreeSet::new();
        let mut pending = vec![root.to_owned()];
        while let Some(target) = pending.pop() {
            if targets.insert(target.clone())
                && let Some(children) = sessions.get(&target)
            {
                pending.extend(children.iter().cloned());
            }
        }
        targets
    }

    fn owns_dialog_target(&self, root: &str, target: &str) -> bool {
        self.dialog_targets(root).contains(target)
    }

    fn take_pending_dialogs_for_target(&self, target_id: Option<&str>) -> Vec<PendingDialog> {
        let targets = target_id.map(|target| self.dialog_targets(target));
        let mut queue = match self.dialog_queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        let all = queue.drain();
        let mut selected = Vec::new();
        for dialog in all {
            if targets
                .as_ref()
                .is_none_or(|targets| targets.contains(&dialog.target_id))
            {
                selected.push(dialog);
            } else if let Err(error) = queue.push(dialog) {
                tracing::warn!(%error, "dropping CDP dialog while restoring a sibling target");
            }
        }
        selected
    }

    fn note_auto_dismissed(&self, target_id: &str) {
        let mut dismissed = match self.auto_dismissed_dialogs.lock() {
            Ok(dismissed) => dismissed,
            Err(poisoned) => poisoned.into_inner(),
        };
        increment_auto_dismissed(&mut dismissed, target_id);
    }

    fn spawn_event_task<F>(&self, task: F) -> bool
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let Ok(permit) = Arc::clone(&self.event_task_permits).try_acquire_owned() else {
            tracing::warn!("CDP event task limit reached; failing closed by dropping the event");
            return false;
        };
        drop(tokio::spawn(async move {
            let _permit = permit;
            task.await;
        }));
        true
    }

    /// Spawn a cleanup task under the event budget first and the bounded
    /// fail-closed fallback budget second. Returns `false` only when both
    /// bounded pools are exhausted.
    fn spawn_event_task_or_fallback<F>(&self, task: F) -> bool
    where
        F: std::future::Future<Output = ()> + Send + 'static,
    {
        let permit = Arc::clone(&self.event_task_permits)
            .try_acquire_owned()
            .or_else(|_| Arc::clone(&self.fetch_fail_fallback_permits).try_acquire_owned());
        let Ok(permit) = permit else {
            return false;
        };
        drop(tokio::spawn(async move {
            let _permit = permit;
            task.await;
        }));
        true
    }

    fn record_dialog_opening(&self, opened: DialogOpenedEvent) -> Option<String> {
        let DialogOpenedEvent {
            dialog_type,
            message,
            default_prompt,
            url,
            session_id,
        } = opened;
        let default_session = match self.default_session_id.lock() {
            Ok(session) => session.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let target_id = session_id
            .filter(|session_id| !session_id.trim().is_empty())
            .or(default_session)
            .unwrap_or_default();
        let sequence = self.next_dialog_id.fetch_add(1, Ordering::SeqCst);
        let dialog = PendingDialog::new(
            format!("d-{sequence}"),
            dialog_type,
            message,
            default_prompt,
            url,
            target_id.clone(),
        );
        let result = {
            let mut queue = match self.dialog_queue.lock() {
                Ok(queue) => queue,
                Err(poisoned) => poisoned.into_inner(),
            };
            queue.push(dialog)
        };
        if let Err(error) = result {
            if target_id.is_empty() {
                tracing::warn!(
                    %error,
                    "auto-dismissing an unqueueable CDP JavaScript dialog with no session"
                );
            } else {
                tracing::warn!(%error, "auto-dismissing an unqueueable CDP JavaScript dialog");
            }
            // The empty target is significant: the caller can still issue a
            // browser-level dismissal and later account for its close event.
            return Some(target_id);
        }
        None
    }

    fn record_dialog_closed(&self, session_id: Option<&str>) {
        let default_session = match self.default_session_id.lock() {
            Ok(session) => session.clone(),
            Err(poisoned) => poisoned.into_inner().clone(),
        };
        let effective_target = session_id
            .filter(|session| !session.trim().is_empty())
            .or(default_session.as_deref())
            .or_else(|| session_id.map(|_| ""))
            .unwrap_or_default();
        let auto_dismissed = {
            let mut dismissed = match self.auto_dismissed_dialogs.lock() {
                Ok(dismissed) => dismissed,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(count) = dismissed.get_mut(effective_target)
                && *count > 0
            {
                *count -= 1;
                if *count == 0 {
                    dismissed.remove(effective_target);
                }
                true
            } else {
                false
            }
        };
        if auto_dismissed {
            return;
        }
        let removed = {
            let mut queue = match self.dialog_queue.lock() {
                Ok(queue) => queue,
                Err(poisoned) => poisoned.into_inner(),
            };
            if effective_target.is_empty() {
                queue.remove_first_matching(|dialog| dialog.target_id.is_empty())
            } else {
                queue.remove_first_matching(|dialog| dialog.target_id == effective_target)
            }
        };
        if let Some(dialog) = removed {
            self.close_registered_dialog(&dialog.target_id);
        } else {
            tracing::debug!(
                session_id = session_id.unwrap_or_default(),
                "CDP dialog closed event matched no queued dialog"
            );
            if !effective_target.is_empty() {
                self.close_registered_dialog(effective_target);
            }
        }
    }

    fn attach_dialog_registry(
        &self,
        session_id: &str,
        registry: &Arc<crate::dialog::DialogRegistry>,
    ) {
        let mut binding = match self.dialog_registry.lock() {
            Ok(binding) => binding,
            Err(poisoned) => poisoned.into_inner(),
        };
        *binding = Some(DialogRegistryBinding {
            session_id: session_id.to_owned(),
            registry: Arc::downgrade(registry),
            owner_id: self.dialog_owner_id,
        });
    }

    fn close_registered_dialog(&self, target_id: &str) {
        let binding = match self.dialog_registry.lock() {
            Ok(binding) => binding,
            Err(poisoned) => poisoned.into_inner(),
        };
        if let Some(binding) = binding.as_ref()
            && let Some(registry) = binding.registry.upgrade()
        {
            registry.close_target(&binding.session_id, target_id);
        }
    }

    fn record_attached_session(&self, parent: Option<&str>, child: &str) {
        let Some(parent) = parent else {
            return;
        };
        let mut sessions = match self.attached_sessions.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        if !sessions.contains_key(parent) && sessions.len() >= MAX_ATTACHED_PARENTS {
            tracing::warn!(parent, "auto-attached CDP parent target limit reached");
            return;
        }
        let children = sessions.entry(parent.to_owned()).or_default();
        if children.contains(child) || children.len() < MAX_CHILD_SESSIONS_PER_TARGET {
            children.insert(child.to_owned());
        } else {
            tracing::warn!(parent, "auto-attached CDP child session limit reached");
        }
    }

    fn session_is_detached(&self, session_id: &str) -> bool {
        let detached = match self.detached_sessions.lock() {
            Ok(detached) => detached,
            Err(poisoned) => poisoned.into_inner(),
        };
        detached.contains(session_id)
    }

    fn record_detached_target(&self, session_id: &str, target_id: Option<&str>) {
        let mut targets = self.dialog_targets(session_id);
        targets.extend(target_id.map(str::to_owned));
        let maximum = MAX_ATTACHED_PARENTS.saturating_mul(MAX_CHILD_SESSIONS_PER_TARGET + 1);
        let overflow = {
            let mut detached = match self.detached_sessions.lock() {
                Ok(detached) => detached,
                Err(poisoned) => poisoned.into_inner(),
            };
            let additions = targets
                .iter()
                .filter(|target| !detached.contains(*target))
                .count();
            let overflow = detached.len().saturating_add(additions) > maximum;
            if !overflow {
                detached.extend(targets.iter().cloned());
            }
            overflow
        };
        if overflow {
            self.terminate(HermesError::Protocol(
                "CDP detached-target tracking capacity exhausted".to_owned(),
            ));
            return;
        }
        self.fail_detached_target_commands(&targets);
        self.reap_target(session_id);
    }

    fn fail_detached_target_commands(&self, targets: &BTreeSet<String>) {
        let commands = {
            let mut pending = match self.pending.lock() {
                Ok(pending) => pending,
                Err(poisoned) => poisoned.into_inner(),
            };
            let ids = pending
                .iter()
                .filter(|(_, command)| {
                    command
                        .session_id
                        .as_deref()
                        .is_some_and(|session| targets.contains(session))
                })
                .map(|(id, _)| *id)
                .collect::<Vec<_>>();
            ids.into_iter()
                .filter_map(|id| pending.remove(&id))
                .collect::<Vec<_>>()
        };
        for command in commands {
            let _ = command
                .sender
                .send(Err(CdpCommandError::sent(HermesError::Cancelled(
                    "CDP target detached while handling command".to_owned(),
                ))));
        }
    }

    fn reap_target(&self, root: &str) {
        let targets = self.dialog_targets(root);
        drop(self.take_pending_dialogs_for_target(Some(root)));
        let mut sessions = match self.attached_sessions.lock() {
            Ok(sessions) => sessions,
            Err(poisoned) => poisoned.into_inner(),
        };
        for target in &targets {
            sessions.remove(target);
        }
        sessions.retain(|_, children| {
            for target in &targets {
                children.remove(target);
            }
            !children.is_empty()
        });
        drop(sessions);
        for target in targets {
            self.close_registered_dialog(&target);
        }
    }
}

/// Record and asynchronously dismiss a dialog that could not be queued.
///
/// The auto-dismissed count is recorded only after the bounded event task is
/// actually spawned, so task-permit exhaustion cannot create a phantom count
/// that later consumes an unrelated dialog-close event.
fn handle_dialog_opened(shared: &Arc<CdpShared>, opened: DialogOpenedEvent) {
    let Some(target_id) = shared.record_dialog_opening(opened) else {
        return;
    };
    let dismiss = dismiss_untracked_dialog(Arc::clone(shared), target_id.clone());
    if shared.spawn_event_task(dismiss) {
        shared.note_auto_dismissed(&target_id);
    } else {
        tracing::warn!("CDP event task limit reached; cannot auto-dismiss an unqueueable dialog");
    }
}

fn increment_auto_dismissed(dismissed: &mut HashMap<String, u64>, target_id: &str) {
    if let Some(count) = dismissed.get_mut(target_id) {
        *count = count.saturating_add(1);
        return;
    }
    dismissed.retain(|_, count| *count > 0);
    if dismissed.len() >= MAX_AUTO_DISMISSED_TARGETS {
        tracing::warn!(
            target_id,
            "auto-dismissed CDP dialog tracking limit reached"
        );
        return;
    }
    dismissed.insert(target_id.to_owned(), 1);
}

/// Best-effort detach of a child session whose mandatory security setup failed.
async fn detach_attached_target_best_effort(shared: &CdpShared, child_session_id: &str) {
    let budget = shared.config.timeout.min(CDP_SECURITY_SETUP_TIMEOUT);
    if let Err(error) = shared
        .command_internal_with_budget(
            None,
            "Target.detachFromTarget",
            json!({"sessionId": child_session_id}),
            budget,
        )
        .await
    {
        tracing::warn!(
            %error,
            child_session_id,
            "failed to detach an unconfigured auto-attached CDP session"
        );
    }
}

async fn configure_attached_target(
    shared: Arc<CdpShared>,
    _parent_session_id: Option<String>,
    child_session_id: String,
    browser_context_id: Option<String>,
) {
    for (method, params) in [
        ("Page.enable", json!({})),
        ("Fetch.enable", fetch_enable_params()),
        ("Target.setAutoAttach", auto_attach_params()),
    ] {
        let result = shared
            .command_internal(Some(&child_session_id), method, params)
            .await;
        if let Err(error) = result {
            tracing::warn!(%error, method, child_session_id, "failed to initialize auto-attached CDP session");
            detach_attached_target_best_effort(&shared, &child_session_id).await;
            shared.reap_target(&child_session_id);
            return;
        }
    }
    // Download denial is required on the child context as well: a failure
    // fails closed by detaching the still-paused child instead of resuming a
    // target whose downloads are not denied.
    if let Err(error) = deny_downloads(&shared, browser_context_id.as_deref()).await {
        tracing::warn!(
            %error,
            child_session_id,
            "failed to deny downloads for an auto-attached CDP session; detaching it"
        );
        detach_attached_target_best_effort(&shared, &child_session_id).await;
        shared.reap_target(&child_session_id);
        return;
    }
    // Sent only after Fetch interception is armed on the child session: any
    // earlier failure must leave the child target paused (fail closed) rather
    // than letting it run without URL-policy request interception.
    let result = shared
        .command_internal(
            Some(&child_session_id),
            "Runtime.runIfWaitingForDebugger",
            json!({}),
        )
        .await;
    if let Err(error) = result {
        tracing::warn!(%error, method = "Runtime.runIfWaitingForDebugger", child_session_id, "failed to initialize auto-attached CDP session; detaching it");
        detach_attached_target_best_effort(&shared, &child_session_id).await;
        shared.reap_target(&child_session_id);
    }
}

fn auto_attach_params() -> Value {
    json!({
        "autoAttach": true,
        "waitForDebuggerOnStart": true,
        "flatten": true,
    })
}

async fn deny_downloads(shared: &CdpShared, browser_context_id: Option<&str>) -> HermesResult<()> {
    deny_downloads_with_budget(shared, shared.config.timeout, browser_context_id).await
}

async fn deny_downloads_with_budget(
    shared: &CdpShared,
    budget: Duration,
    browser_context_id: Option<&str>,
) -> HermesResult<()> {
    let params = match browser_context_id {
        Some(browser_context_id) => {
            json!({"behavior": "deny", "browserContextId": browser_context_id})
        }
        None => json!({"behavior": "deny"}),
    };
    shared
        .command_internal_with_budget(None, "Browser.setDownloadBehavior", params, budget)
        .await
        .map(|_| ())
        .map_err(|error| {
            tracing::warn!(%error, "failed to deny CDP browser downloads");
            let detail = sanitize_cdp_error_text(&error.to_string());
            HermesError::Security(format!("CDP browser download denial is required: {detail}"))
        })
}

fn queue_target_attached_event(
    shared: &Arc<CdpShared>,
    session_id: String,
    parent_session_id: Option<String>,
    browser_context_id: Option<String>,
) -> bool {
    // Record the relationship synchronously so a concurrent close/reap cannot
    // race the spawned setup task. Missing `parentSessionId` means the target is
    // an independent root or sibling tab, never a child of the default tab.
    shared.record_attached_session(parent_session_id.as_deref(), &session_id);
    shared.spawn_event_task(configure_attached_target(
        Arc::clone(shared),
        parent_session_id,
        session_id,
        browser_context_id,
    ))
}

async fn fail_fetch_request_best_effort(
    shared: Arc<CdpShared>,
    session_id: Option<String>,
    request_id: String,
) {
    let result = shared
        .command_with_session_timeout(
            session_id.as_deref(),
            "Fetch.failRequest",
            json!({
                "requestId": request_id,
                "errorReason": "BlockedByClient",
            }),
            shared.config.timeout,
        )
        .await
        .map_err(CdpCommandError::into_error);
    if let Err(error) = result {
        tracing::warn!(
            %error,
            "failed to fail closed a paused CDP request after event task exhaustion"
        );
        shared.terminate(HermesError::Protocol(
            "CDP paused request could not be failed closed".to_owned(),
        ));
    }
}

fn spawn_fetch_fail_fallback(
    shared: &Arc<CdpShared>,
    session_id: Option<String>,
    request_id: String,
) -> bool {
    let Ok(permit) = Arc::clone(&shared.fetch_fail_fallback_permits).try_acquire_owned() else {
        tracing::warn!(
            "CDP paused Fetch fail-closed fallback capacity exhausted; closing connection"
        );
        return false;
    };
    let shared = Arc::clone(shared);
    drop(tokio::spawn(async move {
        let _permit = permit;
        fail_fetch_request_best_effort(shared, session_id, request_id).await;
    }));
    true
}

async fn dismiss_untracked_dialog(shared: Arc<CdpShared>, target_id: String) {
    let result = shared
        .command_with_session_timeout(
            (!target_id.is_empty()).then_some(target_id.as_str()),
            "Page.handleJavaScriptDialog",
            json!({"accept": false}),
            shared.config.timeout,
        )
        .await
        .map_err(CdpCommandError::into_error);
    if let Err(error) = result {
        tracing::warn!(%error, "failed to auto-dismiss an unqueueable CDP JavaScript dialog");
    }
}

async fn resolve_fetch_url_until(
    policy: &BrowserUrlPolicy,
    url: &str,
    deadline: Instant,
) -> Option<ValidatedBrowserUrl> {
    if policy.validate_url(url).is_err() {
        return None;
    }
    let remaining = remaining_until(deadline);
    if remaining.is_zero() {
        return None;
    }
    match timeout(remaining, policy.resolve_and_validate_url(url)).await {
        Ok(Ok(validated)) => Some(validated),
        _ => None,
    }
}

async fn handle_fetch_event(shared: Arc<CdpShared>, paused: FetchPausedEvent) {
    let total_budget = shared.config.timeout.min(FETCH_POLICY_TIMEOUT);
    let deadline = Instant::now()
        .checked_add(total_budget)
        .unwrap_or_else(Instant::now);
    let validation = async {
        // Capture the generation together with the policy while holding the
        // policy lock. `with_url_policy` replaces both under that lock, so the
        // epoch captured here always matches the policy cloned here, and the
        // commit below can never bind this resolution to a later generation.
        let (epoch, policy) = shared.snapshot_url_policy();
        let (Some(policy), Some(url)) = (policy.as_ref(), paused.url.as_deref()) else {
            return false;
        };
        let Some(first) = resolve_fetch_url_until(policy, url, deadline).await else {
            return false;
        };
        let mut validated = vec![first];
        for redirect_url in &paused.redirect_urls {
            let Some(redirect) = resolve_fetch_url_until(policy, redirect_url, deadline).await
            else {
                return false;
            };
            validated.push(redirect);
        }
        shared.enforce_dns_pins(
            epoch,
            validated
                .iter()
                .map(|validated| (validated.url(), validated.addresses())),
        )
    };
    let allowed = timeout_at(deadline, validation).await.unwrap_or(false);
    let (method, params) = if allowed {
        (
            "Fetch.continueRequest",
            json!({"requestId": paused.request_id}),
        )
    } else {
        (
            "Fetch.failRequest",
            json!({
                "requestId": paused.request_id,
                "errorReason": "BlockedByClient",
            }),
        )
    };
    let result = shared
        .command_with_session_timeout(
            paused.session_id.as_deref(),
            method,
            params,
            shared.config.timeout,
        )
        .await
        .map_err(CdpCommandError::into_error);
    if let Err(error) = result {
        tracing::warn!(%error, method, "failed to settle a paused CDP request");
        shared.terminate(HermesError::Protocol(
            "CDP paused request could not be settled".to_owned(),
        ));
    }
}

/// Reconcile a `Target.createTarget` reply whose caller was cancelled mid-await:
/// issue a best-effort `Target.closeTarget` for the created target so the
/// delayed reply can never leave an orphaned browser target behind.
fn reap_cancelled_create_target(shared: &Arc<CdpShared>, result: HermesResult<Value>) {
    let Ok(value) = result else {
        return;
    };
    let Some(target_id) = value
        .get("targetId")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
    else {
        return;
    };
    let reap_shared = Arc::clone(shared);
    let reap = async move {
        if let Err(error) = reap_shared
            .command_internal(None, "Target.closeTarget", json!({ "targetId": target_id }))
            .await
        {
            tracing::warn!(
                %error,
                "failed to close a target created by a cancelled command"
            );
        }
    };
    if !shared.spawn_event_task_or_fallback(reap) {
        tracing::warn!(
            "CDP cleanup capacity exhausted; closing the connection after a cancelled target creation"
        );
        shared.terminate(HermesError::Protocol(
            "CDP cancelled target cleanup capacity exhausted".to_owned(),
        ));
    }
}

/// RAII guard for a target created by [`create_and_attach_target`] that has not
/// yet been handed to the target registry.
///
/// The guard is armed immediately after `Target.createTarget` returns and is
/// disarmed only after attachment and setup finish. Dropping an armed guard -
/// exactly what happens when the attach future is cancelled or an early-return
/// error path runs - spawns a best-effort `Target.closeTarget`, so a target
/// created with a sibling tab already active can never be orphaned.
struct CreatedTargetGuard {
    shared: Arc<CdpShared>,
    target_id: Option<String>,
}

impl CreatedTargetGuard {
    fn arm(shared: Arc<CdpShared>, target_id: String) -> Self {
        Self {
            shared,
            target_id: Some(target_id),
        }
    }

    /// Transfer ownership to the caller once attachment and setup succeeded.
    fn disarm(mut self) {
        self.target_id = None;
    }
}

impl Drop for CreatedTargetGuard {
    fn drop(&mut self) {
        let Some(target_id) = self.target_id.take() else {
            return;
        };
        let shared = Arc::clone(&self.shared);
        let close = async move {
            if let Err(error) = shared
                .command_internal(None, "Target.closeTarget", json!({ "targetId": target_id }))
                .await
            {
                tracing::warn!(
                    %error,
                    "failed to close a target orphaned by a cancelled attach"
                );
            }
        };
        match tokio::runtime::Handle::try_current() {
            Ok(_) => {
                if !self.shared.spawn_event_task_or_fallback(close) {
                    tracing::warn!(
                        "CDP cleanup capacity exhausted; closing the connection after a cancelled attach"
                    );
                    self.shared.terminate(HermesError::Protocol(
                        "CDP created-target cleanup capacity exhausted".to_owned(),
                    ));
                }
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    "created-target guard dropped outside a runtime; closing the connection"
                );
                self.shared.terminate(HermesError::Protocol(
                    "CDP created-target cleanup has no runtime".to_owned(),
                ));
            }
        }
    }
}

async fn read_socket(mut reader: CdpSocketStream, shared: Weak<CdpShared>) {
    loop {
        let inbound = reader.next().await;
        let Some(shared) = shared.upgrade() else {
            return;
        };
        let message = match inbound {
            Some(Ok(message)) => message,
            Some(Err(error)) => {
                shared.terminate(websocket_error(error));
                return;
            }
            None => {
                shared.terminate(HermesError::Protocol(
                    "CDP WebSocket ended before a response arrived".to_owned(),
                ));
                return;
            }
        };
        let text = match message {
            Message::Text(text) => {
                if let Err(error) = ensure_bounded(text.len(), shared.config.max_payload_bytes) {
                    shared.fail_pending(&CdpCommandError::sent(error));
                    continue;
                }
                text.to_string()
            }
            Message::Binary(bytes) => {
                if let Err(error) = ensure_bounded(bytes.len(), shared.config.max_payload_bytes) {
                    shared.fail_pending(&CdpCommandError::sent(error));
                    continue;
                }
                match std::str::from_utf8(&bytes) {
                    Ok(text) => text.to_owned(),
                    Err(error) => {
                        shared.fail_pending(&CdpCommandError::sent(HermesError::Protocol(
                            format!("CDP binary response is not UTF-8: {error}"),
                        )));
                        continue;
                    }
                }
            }
            Message::Ping(payload) => {
                let pong = async {
                    let mut guard = shared.writer.lock().await;
                    let Some(socket) = guard.as_mut() else {
                        return Ok(());
                    };
                    socket
                        .send(Message::Pong(payload))
                        .await
                        .map_err(websocket_error)
                };
                match timeout(shared.config.timeout, pong).await {
                    Ok(Ok(())) => continue,
                    Ok(Err(error)) => shared.terminate(error),
                    Err(_) => {
                        shared.terminate(HermesError::Timeout("CDP WebSocket pong".to_owned()));
                    }
                }
                return;
            }
            Message::Pong(_) | Message::Frame(_) => continue,
            Message::Close(frame) => {
                shared.terminate(websocket_close_error(frame.as_ref()));
                return;
            }
        };
        match parse_socket_message(&text) {
            Ok(SocketMessage::Response { id, result }) => {
                handle_socket_response(&shared, id, result);
            }
            Ok(SocketMessage::Event(InboundMessage::FetchPaused(paused))) => {
                let request_id = paused.request_id.clone();
                let session_id = paused.session_id.clone();
                if !shared.spawn_event_task(handle_fetch_event(Arc::clone(&shared), paused))
                    && !spawn_fetch_fail_fallback(&shared, session_id, request_id)
                {
                    shared.terminate(HermesError::Protocol(
                        "CDP paused Fetch fail-closed fallback capacity exhausted; closing connection"
                            .to_owned(),
                    ));
                    return;
                }
            }
            Ok(SocketMessage::Event(InboundMessage::TargetAttached {
                session_id,
                parent_session_id,
                browser_context_id,
            })) => {
                if !queue_target_attached_event(
                    &shared,
                    session_id,
                    parent_session_id,
                    browser_context_id,
                ) {
                    shared.terminate(HermesError::Protocol(
                        "CDP attached target setup capacity exhausted; closing connection"
                            .to_owned(),
                    ));
                    return;
                }
            }
            Ok(SocketMessage::Event(InboundMessage::TargetDetached {
                session_id,
                target_id,
            })) => {
                shared.record_detached_target(&session_id, target_id.as_deref());
            }
            Ok(SocketMessage::Event(InboundMessage::DialogOpened(opened))) => {
                handle_dialog_opened(&shared, opened);
            }
            Ok(SocketMessage::Event(InboundMessage::DialogClosed { session_id })) => {
                shared.record_dialog_closed(session_id.as_deref());
            }
            Ok(SocketMessage::Event(InboundMessage::Ignored | InboundMessage::Response(_))) => {}
            Err(error) => shared.fail_pending(&CdpCommandError::sent(error)),
        }
    }
}

fn handle_socket_response(shared: &Arc<CdpShared>, id: u64, result: HermesResult<Value>) {
    let pending_command = {
        let mut pending = match shared.pending.lock() {
            Ok(pending) => pending,
            Err(poisoned) => poisoned.into_inner(),
        };
        pending.remove(&id)
    };
    if let Some(PendingCommand { method, sender, .. }) = pending_command {
        if let Err(unsent) = sender.send(result.map_err(CdpCommandError::sent))
            && method == "Target.createTarget"
        {
            // The caller disappeared after this reader claimed the pending id
            // but before it delivered the response, so reclaim the new target.
            reap_cancelled_create_target(shared, unsent.map_err(CdpCommandError::into_error));
        }
    } else if let Some(method) = shared.take_cancelled_command_method(id) {
        if method == "Target.createTarget" {
            reap_cancelled_create_target(shared, result);
        }
    } else if id >= shared.next_id.load(Ordering::SeqCst) {
        shared.fail_pending(&CdpCommandError::sent(HermesError::Protocol(format!(
            "CDP response id {id} does not match any outstanding request"
        ))));
    }
}

/// Object-safe transport shared by real CDP clients and deterministic mocks.
#[async_trait]
pub trait CdpTransport: Send + Sync {
    /// Execute one CDP method and return its `result` object.
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value>;

    /// Create or reopen the named isolated world used by page-ref helpers.
    ///
    /// Real transports route this narrowly scoped operation through the same
    /// internal command path as their other privileged setup. Deterministic
    /// transports inherit this public-command implementation.
    #[doc(hidden)]
    async fn create_page_ref_world(&self, frame_id: &str, world_name: &str) -> HermesResult<u64> {
        let response = self
            .command(
                "Page.createIsolatedWorld",
                page_ref_world_params(frame_id, world_name)?,
            )
            .await?;
        page_ref_context_id(&response)
    }

    /// Evaluate only the bounded page-ref helper source in its isolated world.
    ///
    /// Real CDP transports permit evaluation despite page CSP here because the
    /// source is internal, the context is an isolated world, and replies are
    /// returned by value. The ordinary public `command` path remains CSP-pinned.
    #[doc(hidden)]
    async fn evaluate_page_ref(
        &self,
        expression: &str,
        context_id: Option<i64>,
        await_promise: bool,
    ) -> HermesResult<Value> {
        self.command(
            "Runtime.evaluate",
            page_ref_evaluation_params(expression, context_id, await_promise, false)?,
        )
        .await
    }

    /// Enable focus emulation for reliable page-ref action timing.
    #[doc(hidden)]
    async fn enable_page_ref_focus(&self) -> HermesResult<()> {
        self.command(
            "Emulation.setFocusEmulationEnabled",
            json!({"enabled": true}),
        )
        .await
        .map(|_| ())
    }

    /// Return currently discoverable pages for new-tab change reports.
    ///
    /// Script-only transports default to an empty set and can override this
    /// when tab lifecycle reporting is under test.
    #[doc(hidden)]
    async fn page_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        Ok(Vec::new())
    }

    /// Whether this transport is already closed and cannot accept commands.
    ///
    /// Scripted transports default to alive unless they explicitly track closure.
    fn is_closed(&self) -> bool {
        false
    }

    /// Close this transport. Implementations should make repeated closes harmless.
    async fn close(&self) -> HermesResult<()>;

    /// Drain dialogs captured by native `Page.javascriptDialogOpening` events.
    ///
    /// Scripted transports default to an empty queue; real CDP clients retain
    /// at most [`MAX_PENDING_DIALOGS`] entries per connection.
    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        Vec::new()
    }

    /// Clone dialogs for this target and its children without draining them.
    fn peek_pending_dialogs(&self) -> Vec<PendingDialog> {
        Vec::new()
    }

    /// Return the attached CDP target/session identifier for dialog routing.
    fn dialog_target_id(&self) -> Option<&str> {
        None
    }

    /// Unique identity of the CDP connection that backs this transport.
    ///
    /// The dialog registry tags every queued dialog with it, so a terminating
    /// connection removes only the dialogs it reported and never dialogs
    /// queued for a reopened tab sharing the same session id. Transports
    /// without a shared CDP connection carry no owner.
    fn dialog_owner_id(&self) -> Option<u64> {
        None
    }

    /// Whether this transport owns the root or auto-attached child dialog target.
    fn owns_dialog_target(&self, target_id: &str) -> bool {
        self.dialog_target_id()
            .is_some_and(|owner| owner == target_id)
    }

    /// Respond on the exact root or child session that opened the dialog.
    async fn handle_dialog_for_target(
        &self,
        target_id: &str,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> HermesResult<()> {
        // The default implementation can only forward to the root dialog
        // handler, so it must require an exact root-session match. Transports
        // with auto-attached children override this method and route the child
        // session explicitly.
        if self.dialog_target_id() != Some(target_id) {
            return Err(HermesError::NotFound(
                "dialog does not belong to this CDP target".to_owned(),
            ));
        }
        self.handle_dialog(accept, prompt_text).await
    }

    /// Dismiss a dialog rejected by a bounded queue and track its eventual close event.
    async fn dismiss_overflow_dialog(&self, target_id: &str) -> HermesResult<()> {
        self.handle_dialog_for_target(target_id, false, None).await
    }

    /// Navigate the current page to `url`.
    async fn navigate(&self, url: &str) -> HermesResult<Value> {
        self.command("Page.navigate", json!({"url": url})).await
    }

    /// Evaluate JavaScript and return the complete `Runtime.evaluate` result
    /// with secret patterns redacted recursively from JSON string values.
    ///
    /// The command explicitly pins `allowUnsafeEvalBlockedByCSP` to `false`
    /// because CDP defaults the flag to `true`, which would let the
    /// evaluation bypass a page's content security policy.
    ///
    /// The command also pins `returnByValue` and `awaitPromise`, so the
    /// response carries only the expression's own plain JSON value. A page
    /// answer that cannot be serialized by value - a live object handle,
    /// function, or unresolvable remote object - refuses with the
    /// missing-return-value protocol error instead of returning a non-plain
    /// value, matching the upstream `PageValue` contract that callers refuse
    /// anything but plain JSON data. The expression text itself never
    /// appears in transport diagnostics: failures carry the method name and
    /// the peer's sanitized, bounded error message, and every string in the
    /// response is credential-redacted before it reaches callers, so a
    /// secret-bearing expression can never leak through either path.
    async fn evaluate_js(&self, expression: &str) -> HermesResult<Value> {
        evaluate_js_impl(self, expression, true).await
    }

    /// Return the page DOM redacted and truncated to at most `max_chars`
    /// Unicode characters.
    ///
    /// The in-page JavaScript slice reads at most `max_chars + 512` UTF-16
    /// code units so a multi-megabyte DOM never serializes through V8, and
    /// secrets straddling the truncation boundary are redacted before the
    /// final character bound is applied.
    async fn dom_snapshot(&self, max_chars: usize) -> HermesResult<String> {
        if max_chars == 0 || max_chars > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(format!(
                "DOM snapshot size must be between 1 and {MAX_DOM_SNAPSHOT_CHARS} characters"
            )));
        }
        let expression = dom_snapshot_expression(max_chars);
        let response = evaluate_js_impl(self, &expression, false).await?;
        let html = evaluation_string(&response)?;
        let redacted = Redactor::redact_text(&html, None);
        Ok(truncate_chars(&redacted, max_chars))
    }

    /// Capture a PNG and return its base64 payload without a data-URL prefix.
    ///
    /// Full-page captures query `Page.getLayoutMetrics` and apply a bounded
    /// clip (`width <= 4096`, `height <= 8192`, `scale = 1`) so a page cannot
    /// force an unbounded surface allocation. Base64 alphabet, padding, and
    /// length are validated and only a constant-size prefix is decoded to
    /// verify the decoded PNG signature.
    async fn screenshot_png_base64(&self, full_page: bool) -> HermesResult<String> {
        let params = if full_page {
            let metrics = match self.command("Page.getLayoutMetrics", json!({})).await {
                Ok(metrics) => Some(metrics),
                Err(error) => {
                    if matches!(&error, HermesError::Timeout(_) | HermesError::Cancelled(_)) {
                        return Err(error);
                    }
                    None
                }
            };
            json!({
                "format": "png",
                "fromSurface": true,
                "captureBeyondViewport": true,
                "clip": bounded_full_page_clip(metrics.as_ref()),
            })
        } else {
            json!({
                "format": "png",
                "fromSurface": true,
                "captureBeyondViewport": false,
            })
        };
        let result = self.command("Page.captureScreenshot", params).await?;
        let data = result
            .get("data")
            .and_then(Value::as_str)
            .filter(|data| !data.is_empty())
            .ok_or_else(|| {
                HermesError::Protocol("CDP screenshot response has no PNG data".to_owned())
            })?;
        if data.len() > MAX_SCREENSHOT_BASE64_BYTES {
            return Err(HermesError::Protocol(format!(
                "CDP screenshot base64 payload of {} bytes exceeds the {MAX_SCREENSHOT_BASE64_BYTES}-byte limit",
                data.len()
            )));
        }
        validate_screenshot_png_base64(data)?;
        Ok(data.to_owned())
    }

    /// Dispatch a primary-button click at viewport coordinates.
    async fn click(&self, x: f64, y: f64) -> HermesResult<()> {
        validate_coordinate(x, "x")?;
        validate_coordinate(y, "y")?;
        for event_type in ["mousePressed", "mouseReleased"] {
            self.command(
                "Input.dispatchMouseEvent",
                json!({
                    "type": event_type,
                    "x": x,
                    "y": y,
                    "button": "left",
                    "clickCount": 1
                }),
            )
            .await?;
        }
        Ok(())
    }

    /// Find a CSS selector, scroll it into view, and click its center.
    async fn click_selector(&self, selector: &str) -> HermesResult<()> {
        if selector.len() > MAX_SELECTOR_BYTES {
            return Err(HermesError::Validation(format!(
                "CSS selector must not exceed {MAX_SELECTOR_BYTES} bytes"
            )));
        }
        let raw_selector = selector.trim();
        if raw_selector.is_empty() {
            return Err(HermesError::Validation(
                "CSS selector must not be empty".to_owned(),
            ));
        }
        let encoded = serde_json::to_string(raw_selector)?;
        let expression = format!(
            "(()=>{{const e=document.querySelector({encoded});if(!e)return null;e.scrollIntoView({{block:'center',inline:'center'}});const r=e.getBoundingClientRect();return {{x:r.x+r.width/2,y:r.y+r.height/2}};}})()"
        );
        let response = evaluate_js_impl(self, &expression, false).await?;
        let point = evaluation_value(&response)?;
        if point.is_null() {
            let redacted = crate::url_policy::redact_display_text(raw_selector);
            return Err(HermesError::NotFound(format!(
                "no element matches CSS selector {redacted}"
            )));
        }
        let x = point.get("x").and_then(Value::as_f64).ok_or_else(|| {
            HermesError::Protocol("selector click result has no numeric x coordinate".to_owned())
        })?;
        let y = point.get("y").and_then(Value::as_f64).ok_or_else(|| {
            HermesError::Protocol("selector click result has no numeric y coordinate".to_owned())
        })?;
        self.click(x, y).await
    }

    /// Insert Unicode text into the focused element without synthesizing shortcuts.
    async fn type_text(&self, text: &str) -> HermesResult<()> {
        if text.len() > MAX_DOM_SNAPSHOT_CHARS {
            return Err(HermesError::Validation(
                "browser text input exceeds 1 MiB".to_owned(),
            ));
        }
        self.command("Input.insertText", json!({"text": text}))
            .await?;
        Ok(())
    }

    /// Accept or dismiss a JavaScript alert, confirmation, or prompt.
    async fn handle_dialog(&self, accept: bool, prompt_text: Option<&str>) -> HermesResult<()> {
        let mut params = json!({"accept": accept});
        if accept && let Some(text) = prompt_text {
            params["promptText"] = Value::String(text.to_owned());
        }
        self.command("Page.handleJavaScriptDialog", params).await?;
        Ok(())
    }
}

/// Shared `Runtime.evaluate` implementation whose promise-await behavior is
/// explicit. Synchronous DOM helpers pass `false` so a page-controlled
/// Thenable cannot keep the command pending until transport teardown.
async fn evaluate_js_impl<T>(
    transport: &T,
    expression: &str,
    await_promise: bool,
) -> HermesResult<Value>
where
    T: CdpTransport + ?Sized,
{
    let mut response = transport
        .command(
            "Runtime.evaluate",
            json!({
                "expression": expression,
                "awaitPromise": await_promise,
                "returnByValue": true,
                "userGesture": false,
                "allowUnsafeEvalBlockedByCSP": false
            }),
        )
        .await?;
    redact_json_string_values(&mut response);
    Ok(response)
}

#[async_trait]
impl CdpTransport for CdpClient {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        reject_privileged_cdp_method(method)?;
        let params = secure_public_cdp_params(method, params)?;
        self.command_with_session(self.default_session_id.as_deref(), method, params)
            .await
    }

    async fn evaluate_page_ref(
        &self,
        expression: &str,
        context_id: Option<i64>,
        await_promise: bool,
    ) -> HermesResult<Value> {
        let context_id = context_id.ok_or_else(|| {
            HermesError::Validation("page-ref evaluation requires an isolated world".to_owned())
        })?;
        self.command_with_session(
            self.default_session_id.as_deref(),
            "Runtime.evaluate",
            page_ref_evaluation_params(expression, Some(context_id), await_promise, true)?,
        )
        .await
    }

    async fn create_page_ref_world(&self, frame_id: &str, world_name: &str) -> HermesResult<u64> {
        let response = self
            .command_with_session(
                self.default_session_id.as_deref(),
                "Page.createIsolatedWorld",
                page_ref_world_params(frame_id, world_name)?,
            )
            .await?;
        page_ref_context_id(&response)
    }

    async fn enable_page_ref_focus(&self) -> HermesResult<()> {
        self.command_with_session(
            self.default_session_id.as_deref(),
            "Emulation.setFocusEmulationEnabled",
            json!({"enabled": true}),
        )
        .await
        .map(|_| ())
    }

    async fn page_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        let browser_context_id = self
            .owned_target
            .lock()
            .await
            .as_ref()
            .map(|owned| owned.browser_context_id.clone());
        page_targets_for_context(self, browser_context_id.as_deref()).await
    }

    async fn navigate(&self, url: &str) -> HermesResult<Value> {
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP WebSocket is already closed".to_owned(),
            ));
        }
        let validated = self.shared.validate_navigation_url(url).await?;
        self.command_internal(
            self.default_session_id.as_deref(),
            "Page.navigate",
            json!({"url": validated.as_str()}),
        )
        .await
    }

    fn is_closed(&self) -> bool {
        self.shared.closed.load(Ordering::SeqCst)
            || self
                .default_session_id
                .as_deref()
                .is_some_and(|session| self.shared.session_is_detached(session))
    }

    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.take_pending_dialogs_for_target(None)
    }

    fn peek_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.shared
            .pending_dialogs_for_target(self.default_session_id.as_deref())
    }

    fn dialog_target_id(&self) -> Option<&str> {
        self.default_session_id.as_deref()
    }

    fn dialog_owner_id(&self) -> Option<u64> {
        Some(self.shared.dialog_owner_id)
    }

    fn owns_dialog_target(&self, target_id: &str) -> bool {
        self.default_session_id
            .as_deref()
            .is_some_and(|root| self.shared.owns_dialog_target(root, target_id))
    }

    async fn handle_dialog_for_target(
        &self,
        target_id: &str,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> HermesResult<()> {
        if self.is_closed() || !<Self as CdpTransport>::owns_dialog_target(self, target_id) {
            return Err(HermesError::NotFound(
                "dialog does not belong to this CDP target".to_owned(),
            ));
        }
        let mut params = json!({"accept": accept});
        if accept && let Some(text) = prompt_text {
            params["promptText"] = Value::String(text.to_owned());
        }
        self.command_with_session(Some(target_id), "Page.handleJavaScriptDialog", params)
            .await?;
        Ok(())
    }

    async fn dismiss_overflow_dialog(&self, target_id: &str) -> HermesResult<()> {
        self.shared.note_auto_dismissed(target_id);
        self.handle_dialog_for_target(target_id, false, None).await
    }

    async fn close(&self) -> HermesResult<()> {
        let deadline = close_deadline();
        if let Ok(mut guard) = timeout_at(deadline, self.owned_target.lock()).await
            && let Some(owned) = guard.take()
        {
            drop(guard);
            cleanup_owned_target(
                self,
                Some(&owned.target_id),
                Some(&owned.browser_context_id),
                deadline,
            )
            .await;
        }
        self.close_socket_by(deadline).await
    }
}

fn close_deadline() -> Instant {
    Instant::now()
        .checked_add(CDP_CLOSE_TIMEOUT)
        .unwrap_or_else(Instant::now)
}

fn remaining_until(deadline: Instant) -> Duration {
    deadline.saturating_duration_since(Instant::now())
}

async fn create_browser_context(client: &CdpClient) -> HermesResult<String> {
    let response = client
        .command_with_session(None, "Target.createBrowserContext", json!({}))
        .await?;
    extract_non_empty_id(&response, "browserContextId", "Target.createBrowserContext")
}

fn fetch_enable_params() -> Value {
    json!({
        "patterns": [{"urlPattern": "*", "requestStage": "Request"}],
    })
}

fn is_privileged_cdp_method(method: &str) -> bool {
    let method = method.trim();
    let Some((domain, _)) = method.split_once('.') else {
        return false;
    };
    PRIVILEGED_CDP_DOMAINS
        .iter()
        .any(|blocked| domain.eq_ignore_ascii_case(blocked))
        || PRIVILEGED_CDP_METHODS
            .iter()
            .any(|blocked| method.eq_ignore_ascii_case(blocked))
}

fn reject_privileged_cdp_method(method: &str) -> HermesResult<()> {
    if is_privileged_cdp_method(method) {
        return Err(HermesError::Security(format!(
            "CDP method '{}' is restricted to internal browser transport setup",
            sanitize_cdp_error_text(method.trim())
        )));
    }
    Ok(())
}

fn page_ref_world_params(frame_id: &str, world_name: &str) -> HermesResult<Value> {
    let valid_frame = !frame_id.is_empty()
        && frame_id.len() <= 256
        && frame_id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    let valid_world = !world_name.is_empty()
        && world_name.len() <= 64
        && world_name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'));
    if !valid_frame || !valid_world {
        return Err(HermesError::Validation(
            "page-ref world requires bounded ASCII frame and world identifiers".to_owned(),
        ));
    }
    Ok(json!({
        "frameId": frame_id,
        "worldName": world_name,
    }))
}

fn page_ref_context_id(response: &Value) -> HermesResult<u64> {
    response
        .get("executionContextId")
        .and_then(Value::as_u64)
        .ok_or_else(|| {
            HermesError::Protocol(
                "Page.createIsolatedWorld returned no executionContextId".to_owned(),
            )
        })
}

fn page_ref_evaluation_params(
    expression: &str,
    context_id: Option<i64>,
    await_promise: bool,
    allow_page_csp: bool,
) -> HermesResult<Value> {
    const MAX_PAGE_REF_EXPRESSION_BYTES: usize = MAX_DOM_SNAPSHOT_CHARS * 8 + 64 * 1024;
    if expression.is_empty() || expression.len() > MAX_PAGE_REF_EXPRESSION_BYTES {
        return Err(HermesError::Validation(format!(
            "page-ref expression must contain between 1 and {MAX_PAGE_REF_EXPRESSION_BYTES} bytes"
        )));
    }
    if context_id.is_some_and(|context| context < 0) {
        return Err(HermesError::Validation(
            "page-ref execution context must not be negative".to_owned(),
        ));
    }
    let mut params = json!({
        "expression": expression,
        "returnByValue": true,
        "silent": true,
        "awaitPromise": await_promise,
        "userGesture": false,
        "allowUnsafeEvalBlockedByCSP": allow_page_csp,
    });
    if let Some(context_id) = context_id {
        params["contextId"] = json!(context_id);
    }
    Ok(params)
}

/// Flags of a public `Runtime.evaluate` call that are pinned for every caller.
///
/// Each names a capability the protocol leaves to the caller and that a public
/// evaluation must never switch on: `allowUnsafeEvalBlockedByCSP` runs the
/// expression even where the page's content security policy forbids it,
/// `userGesture` hands the page a user activation that unlocks popups and
/// clipboard writes, and `includeCommandLineAPI` exposes the command line
/// debugging helpers. A public call may leave a flag out or set it to `false`.
const PINNED_PUBLIC_EVALUATION_FLAGS: [&str; 3] = [
    "allowUnsafeEvalBlockedByCSP",
    "userGesture",
    "includeCommandLineAPI",
];

/// Enforce CSP-respecting parameters on public `Runtime.evaluate` commands.
///
/// The flags in [`PINNED_PUBLIC_EVALUATION_FLAGS`] fail closed: an explicit
/// `true` or malformed non-boolean value is refused, and an absent flag is
/// pinned to `false`. The expression itself is bounded to
/// [`MAX_PUBLIC_EVALUATION_BYTES`]. Every other method passes through
/// unchanged.
fn secure_public_cdp_params(method: &str, params: Value) -> HermesResult<Value> {
    if !method.trim().eq_ignore_ascii_case("Runtime.evaluate") {
        return Ok(params);
    }
    let mut fields = match params {
        Value::Object(fields) => fields,
        Value::Null => serde_json::Map::new(),
        _ => {
            return Err(HermesError::Security(
                "CDP Runtime.evaluate parameters must be a JSON object".to_owned(),
            ));
        }
    };
    for flag in PINNED_PUBLIC_EVALUATION_FLAGS {
        match fields.get(flag).cloned() {
            Some(Value::Bool(false)) => {}
            Some(_) => {
                return Err(HermesError::Security(format!(
                    "CDP Runtime.evaluate cannot enable '{flag}'"
                )));
            }
            None => {
                fields.insert(flag.to_owned(), Value::Bool(false));
            }
        }
    }
    if fields
        .get("expression")
        .and_then(Value::as_str)
        .is_some_and(|expression| expression.len() > MAX_PUBLIC_EVALUATION_BYTES)
    {
        return Err(HermesError::Security(format!(
            "CDP Runtime.evaluate expression exceeds the {MAX_PUBLIC_EVALUATION_BYTES}-byte limit"
        )));
    }
    Ok(Value::Object(fields))
}

fn dom_snapshot_slice_expression(char_limit: usize) -> String {
    format!(
        "(()=>{{const h=document.documentElement?document.documentElement.outerHTML:'';return h.length>{char_limit}?h.slice(0,{char_limit}):h;}})()"
    )
}

fn dom_snapshot_expression(max_chars: usize) -> String {
    let limit = max_chars.saturating_add(DOM_SNAPSHOT_SLICE_HEADROOM);
    dom_snapshot_slice_expression(limit)
}

fn dom_snapshot_untruncated_expression(max_chars: usize) -> String {
    let limit = max_chars
        .min(MAX_DOM_SNAPSHOT_CHARS)
        .saturating_add(DOM_SNAPSHOT_SLICE_HEADROOM);
    dom_snapshot_slice_expression(limit)
}

fn bounded_full_page_clip(metrics: Option<&Value>) -> Value {
    let content = metrics.and_then(|value| {
        value
            .get("contentSize")
            .or_else(|| value.get("cssContentSize"))
    });
    let viewport = metrics.and_then(|value| value.get("layoutViewport"));
    let positive = |value: Option<f64>| value.filter(|value| value.is_finite() && *value > 0.0);
    let width = positive(
        content
            .and_then(|size| size.get("width"))
            .and_then(Value::as_f64),
    )
    .or_else(|| {
        positive(
            viewport
                .and_then(|size| size.get("clientWidth"))
                .and_then(Value::as_f64),
        )
    })
    .map_or(FALLBACK_SCREENSHOT_CLIP_WIDTH, |value| {
        value.min(MAX_SCREENSHOT_CLIP_WIDTH)
    });
    let height = positive(
        content
            .and_then(|size| size.get("height"))
            .and_then(Value::as_f64),
    )
    .or_else(|| {
        positive(
            viewport
                .and_then(|size| size.get("clientHeight"))
                .and_then(Value::as_f64),
        )
    })
    .map_or(FALLBACK_SCREENSHOT_CLIP_HEIGHT, |value| {
        value.min(MAX_SCREENSHOT_CLIP_HEIGHT)
    });
    json!({
        "x": 0,
        "y": 0,
        "width": width,
        "height": height,
        "scale": 1,
    })
}

fn validate_screenshot_png_base64(data: &str) -> HermesResult<()> {
    let bytes = data.as_bytes();
    if bytes.is_empty() || !bytes.len().is_multiple_of(4) {
        return Err(HermesError::Protocol(
            "CDP screenshot data is not valid base64: length must be a non-zero multiple of 4"
                .to_owned(),
        ));
    }
    let body_end = if bytes.ends_with(b"==") {
        bytes.len() - 2
    } else if bytes.ends_with(b"=") {
        bytes.len() - 1
    } else {
        bytes.len()
    };
    let base64_value = |byte: u8| match byte {
        b'A'..=b'Z' => Some(byte - b'A'),
        b'a'..=b'z' => Some(byte - b'a' + 26),
        b'0'..=b'9' => Some(byte - b'0' + 52),
        b'+' => Some(62),
        b'/' => Some(63),
        _ => None,
    };
    if body_end == 0
        || !bytes[..body_end]
            .iter()
            .all(|byte| base64_value(*byte).is_some())
    {
        return Err(HermesError::Protocol(
            "CDP screenshot data is not valid base64: invalid alphabet or padding".to_owned(),
        ));
    }
    let padding = bytes.len() - body_end;
    let canonical = bytes
        .get(body_end - 1)
        .and_then(|byte| base64_value(*byte))
        .is_some_and(|last| match padding {
            0 => true,
            1 => last.trailing_zeros() >= 2,
            2 => last.trailing_zeros() >= 4,
            _ => false,
        });
    if !canonical {
        return Err(HermesError::Protocol(
            "CDP screenshot data is not valid base64: non-canonical trailing bits".to_owned(),
        ));
    }
    // Decode only a constant-size prefix (at most 18 bytes) so a multi-MiB
    // screenshot never allocates a second full decoded buffer just to check its
    // PNG signature.
    let prefix = &bytes[..bytes.len().min(24)];
    let decoded = base64::engine::general_purpose::STANDARD
        .decode(prefix)
        .map_err(|error| {
            HermesError::Protocol(format!("CDP screenshot data is not valid base64: {error}"))
        })?;
    if decoded.get(..8) != Some(&PNG_SIGNATURE[..]) {
        return Err(HermesError::Protocol(
            "CDP screenshot data does not contain a PNG signature".to_owned(),
        ));
    }
    Ok(())
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTargetInfos {
    target_infos: Vec<RawTargetInfo>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawTargetInfo {
    target_id: String,
    browser_context_id: Option<String>,
    opener_id: Option<String>,
    #[serde(rename = "type")]
    kind: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    url: String,
}

async fn page_targets_for_context(
    client: &CdpClient,
    browser_context_id: Option<&str>,
) -> HermesResult<Vec<CdpTarget>> {
    let response = client
        .command_with_session(None, "Target.getTargets", json!({}))
        .await?;
    decode_page_targets(response, browser_context_id)
}

fn decode_page_targets(
    response: Value,
    browser_context_id: Option<&str>,
) -> HermesResult<Vec<CdpTarget>> {
    let infos: RawTargetInfos = serde_json::from_value(response).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP Target.getTargets response: {detail}"))
    })?;
    Ok(infos
        .target_infos
        .into_iter()
        .filter(|info| {
            info.kind == "page"
                && browser_context_id
                    .is_none_or(|expected| info.browser_context_id.as_deref() == Some(expected))
        })
        .map(|info| CdpTarget {
            id: info.target_id,
            kind: info.kind,
            title: crate::url_policy::redact_display_text(&info.title),
            url: redact_target_url(&info.url),
            web_socket_debugger_url: None,
        })
        .collect())
}

async fn create_and_attach_target(
    client: &CdpClient,
    browser_context_id: &str,
    enable_fetch: bool,
    recover_lost_create: bool,
) -> HermesResult<(String, String)> {
    if enable_fetch {
        client.ensure_browser_fetch_enabled().await?;
    }
    let targets_before = if recover_lost_create {
        Some(target_snapshot(client, browser_context_id).await?)
    } else {
        None
    };
    let target_id =
        create_target_outcome(client, browser_context_id, targets_before.as_ref()).await?;
    // Arm the guard as soon as the target exists. Every early return from here
    // and every cancellation while awaiting attach/setup drops the guard and
    // spawns a best-effort close, so no caller can leave the target orphaned.
    let target_guard = CreatedTargetGuard::arm(Arc::clone(&client.shared), target_id.clone());
    let attached = client
        .command_internal(
            None,
            "Target.attachToTarget",
            json!({
                "targetId": target_id,
                "flatten": true,
            }),
        )
        .await?;
    let session_id = extract_non_empty_id(&attached, "sessionId", "Target.attachToTarget")?;
    client
        .command_internal(Some(&session_id), "Page.enable", json!({}))
        .await?;
    if enable_fetch {
        client
            .command_internal(Some(&session_id), "Fetch.enable", fetch_enable_params())
            .await?;
        client
            .command_internal(
                Some(&session_id),
                "Target.setAutoAttach",
                auto_attach_params(),
            )
            .await?;
    }
    deny_downloads(&client.shared, Some(browser_context_id)).await?;
    // Attachment and setup finished: ownership transfers to the registry.
    target_guard.disarm();
    Ok((target_id, session_id))
}

/// Return a successfully created target without retrying uncertain creation.
///
/// When the request may have been sent but its outcome is uncertain, recovery
/// only reclaims an attributable new target. The original error is returned and
/// no second target is created or attached.
async fn create_target_outcome(
    client: &CdpClient,
    browser_context_id: &str,
    targets_before: Option<&BTreeSet<String>>,
) -> HermesResult<String> {
    let created = match client
        .command_with_session_timeout_no_drop_on_lock_timeout(
            None,
            "Target.createTarget",
            json!({
                "url": "about:blank",
                "browserContextId": browser_context_id,
            }),
            client.shared.config.timeout,
        )
        .await
    {
        Ok(created) => created,
        Err(error) => {
            if let Some(targets_before) = targets_before
                && error.request_may_have_been_sent
                && (matches!(&error.error, HermesError::Timeout(_)) || error.transport_closed)
            {
                recover_lost_target(client, browser_context_id, targets_before, close_deadline())
                    .await;
            }
            return Err(error.into_error());
        }
    };
    extract_non_empty_id(&created, "targetId", "Target.createTarget")
}

async fn target_snapshot(
    client: &CdpClient,
    browser_context_id: &str,
) -> HermesResult<BTreeSet<String>> {
    let response = client
        .command_with_session(None, "Target.getTargets", json!({}))
        .await?;
    target_ids_for_context(response, browser_context_id)
}

fn target_ids_for_context(
    response: Value,
    browser_context_id: &str,
) -> HermesResult<BTreeSet<String>> {
    let infos: RawTargetInfos = serde_json::from_value(response).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP Target.getTargets response: {detail}"))
    })?;
    let mut seen = BTreeSet::new();
    let mut context_targets = BTreeSet::new();
    for info in infos.target_infos {
        if info.target_id.trim().is_empty() {
            return Err(HermesError::Protocol(
                "CDP Target.getTargets returned an empty targetId".to_owned(),
            ));
        }
        if !seen.insert(info.target_id.clone()) {
            let detail = sanitize_cdp_error_text(&info.target_id);
            return Err(HermesError::Protocol(format!(
                "CDP Target.getTargets returned duplicate targetId '{detail}'"
            )));
        }
        if info.kind == "page"
            && info.browser_context_id.as_deref() == Some(browser_context_id)
            && info.opener_id.as_deref().is_none_or(str::is_empty)
        {
            context_targets.insert(info.target_id);
        }
    }
    Ok(context_targets)
}

fn extract_non_empty_id(response: &Value, field: &str, method: &str) -> HermesResult<String> {
    response
        .get(field)
        .and_then(Value::as_str)
        .filter(|value| !value.trim().is_empty())
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Protocol(format!("CDP {method} response returned no {field}")))
}

enum CleanupClient<'a> {
    Connected(&'a CdpClient),
    Reconnected(Box<CdpClient>),
}

impl CleanupClient<'_> {
    fn as_ref(&self) -> &CdpClient {
        match self {
            Self::Connected(client) => client,
            Self::Reconnected(client) => client,
        }
    }
}

async fn cleanup_connection(client: &CdpClient, deadline: Instant) -> Option<CleanupClient<'_>> {
    if !client.is_closed() {
        return Some(CleanupClient::Connected(client));
    }
    reconnect_cleanup_connection(client, deadline)
        .await
        .map(|client| CleanupClient::Reconnected(Box::new(client)))
}

async fn reconnect_cleanup_connection(client: &CdpClient, deadline: Instant) -> Option<CdpClient> {
    if remaining_until(deadline).is_zero() {
        return None;
    }
    let url_policy = match client.shared.url_policy.lock() {
        Ok(policy) => policy.clone(),
        Err(poisoned) => poisoned.into_inner().clone(),
    };
    let reconnect =
        CdpClient::connect_browser_with_policy(client.shared.config.clone(), url_policy);
    match timeout_at(deadline, reconnect).await {
        Ok(Ok(reconnected)) => Some(reconnected),
        Ok(Err(error)) => {
            tracing::warn!(%error, "failed to reconnect for CDP cleanup");
            None
        }
        Err(_) => {
            tracing::warn!("CDP cleanup reconnect timed out");
            None
        }
    }
}

async fn close_cleanup_connection(connection: CleanupClient<'_>, deadline: Instant) {
    if let CleanupClient::Reconnected(client) = connection
        && let Err(error) = client.close_socket_by(deadline).await
    {
        tracing::warn!(%error, "failed to close reconnected CDP cleanup WebSocket");
    }
}

async fn close_target_on_client(client: &CdpClient, target_id: &str, deadline: Instant) {
    let budget = remaining_until(deadline);
    if budget.is_zero() {
        return;
    }
    // Never tear down the shared multi-tab socket if `Target.closeTarget` only
    // timed out waiting on a sibling tab's lock before anything was sent.
    if let Err(error) = client
        .command_with_session_timeout_no_drop_on_lock_timeout(
            None,
            "Target.closeTarget",
            json!({"targetId": target_id}),
            budget,
        )
        .await
        .map_err(CdpCommandError::into_error)
    {
        tracing::warn!(
            %error,
            target_id = %sanitize_cdp_error_text(target_id),
            "failed to close CDP target"
        );
    }
}

async fn dispose_context_on_client(
    client: &CdpClient,
    browser_context_id: &str,
    deadline: Instant,
) {
    let budget = remaining_until(deadline);
    if budget.is_zero() {
        return;
    }
    if let Err(error) = client
        .command_with_session_timeout(
            None,
            "Target.disposeBrowserContext",
            json!({"browserContextId": browser_context_id}),
            budget,
        )
        .await
    {
        tracing::warn!(%error, browser_context_id = %sanitize_cdp_error_text(browser_context_id), "failed to dispose CDP browser context");
    }
}

async fn cleanup_owned_target(
    client: &CdpClient,
    target_id: Option<&str>,
    browser_context_id: Option<&str>,
    deadline: Instant,
) {
    if remaining_until(deadline).is_zero() {
        return;
    }
    let Some(mut connection) = cleanup_connection(client, deadline).await else {
        return;
    };
    if let Some(target_id) = target_id {
        close_target_on_client(connection.as_ref(), target_id, deadline).await;
    }
    if let Some(browser_context_id) = browser_context_id {
        if connection.as_ref().is_closed() {
            let reconnected = reconnect_cleanup_connection(connection.as_ref(), deadline).await;
            close_cleanup_connection(connection, deadline).await;
            let Some(reconnected) = reconnected else {
                return;
            };
            connection = CleanupClient::Reconnected(Box::new(reconnected));
        }
        dispose_context_on_client(connection.as_ref(), browser_context_id, deadline).await;
    }
    close_cleanup_connection(connection, deadline).await;
}

async fn recover_lost_target(
    client: &CdpClient,
    browser_context_id: &str,
    targets_before: &BTreeSet<String>,
    deadline: Instant,
) {
    let Some(connection) = cleanup_connection(client, deadline).await else {
        return;
    };
    let recovery = connection.as_ref();
    let response = match recovery
        .command_with_session_timeout_no_drop_on_lock_timeout(
            None,
            "Target.getTargets",
            json!({}),
            remaining_until(deadline),
        )
        .await
        .map_err(CdpCommandError::into_error)
    {
        Ok(response) => response,
        Err(error) => {
            tracing::warn!(
                %error,
                browser_context_id = %sanitize_cdp_error_text(browser_context_id),
                "failed to inspect uncertain CDP target creation"
            );
            close_cleanup_connection(connection, deadline).await;
            return;
        }
    };
    let targets_after = match target_ids_for_context(response, browser_context_id) {
        Ok(targets) => targets,
        Err(error) => {
            tracing::warn!(
                %error,
                browser_context_id = %sanitize_cdp_error_text(browser_context_id),
                "cannot attribute uncertain CDP target creation"
            );
            close_cleanup_connection(connection, deadline).await;
            return;
        }
    };
    let new_targets = targets_after.difference(targets_before).collect::<Vec<_>>();
    let [target_id] = new_targets.as_slice() else {
        tracing::warn!(
            browser_context_id = %sanitize_cdp_error_text(browser_context_id),
            new_target_count = new_targets.len(),
            "cannot attribute uncertain CDP target creation; leaving targets untouched"
        );
        close_cleanup_connection(connection, deadline).await;
        return;
    };
    close_target_on_client(recovery, target_id, deadline).await;
    close_cleanup_connection(connection, deadline).await;
}

#[cfg(test)]
async fn close_target_best_effort(client: &CdpClient, target_id: &str, deadline: Instant) {
    cleanup_owned_target(client, Some(target_id), None, deadline).await;
}

async fn dispose_context_best_effort(
    client: &CdpClient,
    browser_context_id: &str,
    target_id: Option<&str>,
) {
    let deadline = close_deadline();
    cleanup_owned_target(client, target_id, Some(browser_context_id), deadline).await;
    if let Err(error) = client.close_socket_by(deadline).await {
        tracing::warn!(%error, browser_context_id = %sanitize_cdp_error_text(browser_context_id), "failed to close CDP browser WebSocket");
    }
}

struct ContextState {
    active_tabs: usize,
    disposed: bool,
}

struct CdpBrowserContext {
    session_id: String,
    browser_context_id: String,
    client: Arc<CdpClient>,
    target_open_lock: Mutex<()>,
    state: StdMutex<ContextState>,
    registry: Weak<BrowserContextRegistry>,
}

impl CdpBrowserContext {
    fn lock_state(&self) -> std::sync::MutexGuard<'_, ContextState> {
        match self.state.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    fn try_reserve_tab(&self) -> bool {
        let mut state = self.lock_state();
        if state.disposed || self.client.is_closed() {
            return false;
        }
        state.active_tabs = state.active_tabs.saturating_add(1);
        true
    }

    /// Release one tab reservation and return `true` if this was the last tab
    /// and the caller must dispose `browser_context_id` and close `client`.
    fn release_tab(self: &Arc<Self>) -> bool {
        let dispose = {
            let mut state = self.lock_state();
            state.active_tabs = state.active_tabs.saturating_sub(1);
            if state.active_tabs == 0 && !state.disposed {
                state.disposed = true;
                true
            } else {
                false
            }
        };
        if dispose && let Some(registry) = self.registry.upgrade() {
            registry.remove_context(&self.session_id, self);
        }
        dispose
    }
}

/// Production tab-ownership integration for [`ExecTabOwnership`](crate::exec_harness::ExecTabOwnership).
///
/// `target_open_lock` serializes creation within the shared browser context,
/// and `target_id` is retained directly from the positive `Target.createTarget`
/// response, never inferred from a target-set difference. `BrowserSessionManager`
/// owns this transport, and the atomic close guard consumes that exact ID at
/// most once, including manual-close and teardown races.
struct CdpTargetTransport {
    context: Arc<CdpBrowserContext>,
    target_id: String,
    cdp_session_id: String,
    closed: AtomicBool,
}

#[async_trait]
impl CdpTransport for CdpTargetTransport {
    async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
        reject_privileged_cdp_method(method)?;
        let params = secure_public_cdp_params(method, params)?;
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        self.context
            .client
            .command_with_session(Some(&self.cdp_session_id), method, params)
            .await
    }

    async fn evaluate_page_ref(
        &self,
        expression: &str,
        context_id: Option<i64>,
        await_promise: bool,
    ) -> HermesResult<Value> {
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        let context_id = context_id.ok_or_else(|| {
            HermesError::Validation("page-ref evaluation requires an isolated world".to_owned())
        })?;
        self.context
            .client
            .command_with_session(
                Some(&self.cdp_session_id),
                "Runtime.evaluate",
                page_ref_evaluation_params(expression, Some(context_id), await_promise, true)?,
            )
            .await
    }

    async fn create_page_ref_world(&self, frame_id: &str, world_name: &str) -> HermesResult<u64> {
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        let response = self
            .context
            .client
            .command_with_session(
                Some(&self.cdp_session_id),
                "Page.createIsolatedWorld",
                page_ref_world_params(frame_id, world_name)?,
            )
            .await?;
        page_ref_context_id(&response)
    }

    async fn enable_page_ref_focus(&self) -> HermesResult<()> {
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        self.context
            .client
            .command_with_session(
                Some(&self.cdp_session_id),
                "Emulation.setFocusEmulationEnabled",
                json!({"enabled": true}),
            )
            .await
            .map(|_| ())
    }

    async fn page_targets(&self) -> HermesResult<Vec<CdpTarget>> {
        page_targets_for_context(&self.context.client, Some(&self.context.browser_context_id)).await
    }

    async fn navigate(&self, url: &str) -> HermesResult<Value> {
        if self.is_closed() {
            return Err(HermesError::Cancelled(
                "CDP target session is already closed".to_owned(),
            ));
        }
        let validated = self
            .context
            .client
            .shared
            .validate_navigation_url(url)
            .await?;
        self.context
            .client
            .command_internal(
                Some(&self.cdp_session_id),
                "Page.navigate",
                json!({"url": validated.as_str()}),
            )
            .await
    }

    fn is_closed(&self) -> bool {
        self.closed.load(Ordering::SeqCst)
            || self.context.client.is_closed()
            || self
                .context
                .client
                .shared
                .session_is_detached(&self.cdp_session_id)
            || self
                .context
                .client
                .shared
                .session_is_detached(&self.target_id)
    }

    fn take_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.context
            .client
            .take_pending_dialogs_for_target(Some(&self.cdp_session_id))
    }

    fn peek_pending_dialogs(&self) -> Vec<PendingDialog> {
        self.context
            .client
            .shared
            .pending_dialogs_for_target(Some(&self.cdp_session_id))
    }

    fn dialog_target_id(&self) -> Option<&str> {
        Some(&self.cdp_session_id)
    }

    fn dialog_owner_id(&self) -> Option<u64> {
        Some(self.context.client.shared.dialog_owner_id)
    }

    fn owns_dialog_target(&self, target_id: &str) -> bool {
        self.context
            .client
            .owns_dialog_target(&self.cdp_session_id, target_id)
    }

    async fn handle_dialog_for_target(
        &self,
        target_id: &str,
        accept: bool,
        prompt_text: Option<&str>,
    ) -> HermesResult<()> {
        if self.is_closed() || !<Self as CdpTransport>::owns_dialog_target(self, target_id) {
            return Err(HermesError::NotFound(
                "dialog does not belong to this CDP target".to_owned(),
            ));
        }
        let mut params = json!({"accept": accept});
        if accept && let Some(text) = prompt_text {
            params["promptText"] = Value::String(text.to_owned());
        }
        self.context
            .client
            .command_with_session(Some(target_id), "Page.handleJavaScriptDialog", params)
            .await?;
        Ok(())
    }

    async fn dismiss_overflow_dialog(&self, target_id: &str) -> HermesResult<()> {
        self.context.client.shared.note_auto_dismissed(target_id);
        self.handle_dialog_for_target(target_id, false, None).await
    }

    async fn close(&self) -> HermesResult<()> {
        if self.closed.swap(true, Ordering::SeqCst) {
            return Ok(());
        }
        self.context.client.reap_target(&self.cdp_session_id);
        // Release the tab reference synchronously before awaiting so a
        // cancelled or timed-out close cannot leak the context entry.
        let dispose_context = self.context.release_tab();
        let deadline = close_deadline();
        cleanup_owned_target(
            &self.context.client,
            Some(&self.target_id),
            dispose_context.then_some(self.context.browser_context_id.as_str()),
            deadline,
        )
        .await;
        if dispose_context {
            return self.context.client.close_socket_by(deadline).await;
        }
        Ok(())
    }
}

/// Manages one isolated incognito CDP `browserContextId` (and browser-level
/// WebSocket) per agent `session_id`, allocating a dedicated attached target
/// for each tab and disposing the context when its last tab closes or expires.
#[derive(Default)]
pub(crate) struct BrowserContextRegistry {
    contexts: StdMutex<HashMap<String, Arc<CdpBrowserContext>>>,
    session_locks: StdMutex<HashMap<String, Weak<Mutex<()>>>>,
}

impl std::fmt::Debug for BrowserContextRegistry {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("BrowserContextRegistry")
            .finish_non_exhaustive()
    }
}

impl BrowserContextRegistry {
    fn session_lock(&self, session_id: &str) -> Arc<Mutex<()>> {
        let mut locks = match self.session_locks.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        locks.retain(|_, weak| weak.strong_count() > 0);
        if let Some(existing) = locks.get(session_id).and_then(Weak::upgrade) {
            return existing;
        }
        let lock = Arc::new(Mutex::new(()));
        locks.insert(session_id.to_owned(), Arc::downgrade(&lock));
        lock
    }

    fn remove_context(&self, session_id: &str, target: &Arc<CdpBrowserContext>) {
        let mut contexts = match self.contexts.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        if contexts
            .get(session_id)
            .is_some_and(|existing| Arc::ptr_eq(existing, target))
        {
            contexts.remove(session_id);
        }
    }

    async fn acquire_context(
        self: &Arc<Self>,
        session_id: &str,
        config: &CdpConfig,
        policy: &BrowserUrlPolicy,
    ) -> HermesResult<(Arc<CdpBrowserContext>, bool)> {
        let lock = self.session_lock(session_id);
        let _guard = timeout(config.timeout, lock.lock())
            .await
            .map_err(|_| HermesError::Timeout("CDP browser context session lock".to_owned()))?;
        {
            let contexts = match self.contexts.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            if let Some(existing) = contexts.get(session_id)
                && existing.try_reserve_tab()
            {
                return Ok((Arc::clone(existing), false));
            }
        }
        let client = Arc::new(
            CdpClient::connect_browser_with_policy(config.clone(), Some(policy.clone())).await?,
        );
        let browser_context_id = match create_browser_context(&client).await {
            Ok(id) => id,
            Err(error) => {
                let _ = client.close_socket_by(close_deadline()).await;
                return Err(error);
            }
        };
        let context = Arc::new(CdpBrowserContext {
            session_id: session_id.to_owned(),
            browser_context_id,
            client,
            target_open_lock: Mutex::new(()),
            state: StdMutex::new(ContextState {
                active_tabs: 1,
                disposed: false,
            }),
            registry: Arc::downgrade(self),
        });
        let mut contexts = match self.contexts.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        };
        contexts.insert(session_id.to_owned(), Arc::clone(&context));
        Ok((context, true))
    }

    pub(crate) async fn open_tab(
        self: &Arc<Self>,
        session_id: &str,
        config: &CdpConfig,
        policy: &BrowserUrlPolicy,
        dialogs: Option<Arc<crate::dialog::DialogRegistry>>,
    ) -> HermesResult<Arc<dyn CdpTransport>> {
        let (context, _) = self.acquire_context(session_id, config, policy).await?;
        if let Some(dialogs) = dialogs {
            context.client.attach_dialog_registry(session_id, &dialogs);
        }
        // The tab reservation stays bound to an RAII guard across both awaits
        // below, so a cancelled `open_tab` future (session-lock timeout, lost
        // connection, or task abort) releases the reservation instead of
        // leaking the tab count and the browser context.
        let reservation = TabReservationGuard::arm(Arc::clone(&context));
        let created = {
            let _open_guard = context.target_open_lock.lock().await;
            create_and_attach_target(&context.client, &context.browser_context_id, true, true).await
        };
        let (target_id, cdp_session_id) = match created {
            Ok(attached) => attached,
            Err(error) => {
                // Disarm first, then release and dispose inline so the
                // reclaim commands are sent before this call returns.
                reservation.disarm();
                if context.release_tab() {
                    dispose_context_best_effort(&context.client, &context.browser_context_id, None)
                        .await;
                }
                return Err(error);
            }
        };
        reservation.disarm();
        Ok(Arc::new(CdpTargetTransport {
            context,
            target_id,
            cdp_session_id,
            closed: AtomicBool::new(false),
        }))
    }
}

/// RAII guard for one tab reservation taken by
/// [`BrowserContextRegistry::open_tab`].
///
/// The guard is armed with the reserved [`CdpBrowserContext`] before
/// `open_tab` awaits the target-open lock and target creation. While armed,
/// dropping it - which is exactly what happens when the `open_tab` future is
/// cancelled mid-await - releases the tab reservation and, when it was the
/// last tab, spawns a best-effort browser-context disposal. `disarm` hands
/// the reservation over to the created [`CdpTargetTransport`] (or to the
/// inline error path) so ownership is transferred exactly once and the guard
/// never double-releases.
struct TabReservationGuard {
    context: Option<Arc<CdpBrowserContext>>,
}

impl TabReservationGuard {
    fn arm(context: Arc<CdpBrowserContext>) -> Self {
        Self {
            context: Some(context),
        }
    }

    /// Consume the guard without releasing the reservation: the caller (the
    /// inline error path or the created [`CdpTargetTransport`]) already holds
    /// the context and takes over the reservation.
    fn disarm(mut self) {
        drop(self.context.take());
    }
}

impl Drop for TabReservationGuard {
    fn drop(&mut self) {
        let Some(context) = self.context.take() else {
            return;
        };
        if !context.release_tab() {
            return;
        }
        let client = Arc::clone(&context.client);
        let browser_context_id = context.browser_context_id.clone();
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                // Detached best-effort disposal: the dropped join handle lets
                // the task run to completion on the current runtime.
                let _disposal = handle.spawn(async move {
                    dispose_context_best_effort(&client, &browser_context_id, None).await;
                });
            }
            Err(error) => {
                tracing::warn!(
                    %error,
                    browser_context_id = %sanitize_cdp_error_text(&browser_context_id),
                    "cancelled tab open dropped outside a runtime; skipping browser context disposal"
                );
            }
        }
    }
}

/// Query browser version information with redirects disabled.
pub async fn discover_version(config: &CdpConfig) -> HermesResult<CdpVersion> {
    let value = discovery_get(config, "/json/version").await?;
    serde_json::from_value(value).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP /json/version response: {detail}"))
    })
}

/// Query browser targets with redirects disabled.
pub async fn list_targets(config: &CdpConfig) -> HermesResult<Vec<CdpTarget>> {
    let value = discovery_get(config, "/json/list").await?;
    serde_json::from_value(value).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP /json/list response: {detail}"))
    })
}

async fn discovery_get(config: &CdpConfig, path: &str) -> HermesResult<Value> {
    config.validate()?;
    let request = async {
        let checked = resolve_cdp_url(&config.endpoint, loopback_permitted(config)).await?;
        let mut request_url = checked.url().clone();
        request_url.set_path(path);
        request_url.set_query(None);
        request_url.set_fragment(None);
        let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
            .redirect(reqwest::redirect::Policy::none())
            .no_proxy()
            .timeout(config.timeout)
            .user_agent(concat!("hermes-browser/", env!("CARGO_PKG_VERSION")));
        if let Some(Host::Domain(domain)) = request_url.host() {
            builder = builder.resolve_to_addrs(domain, checked.addresses());
        }
        let client = builder.build().map_err(|error| {
            let detail = sanitize_cdp_error_text(&error.without_url().to_string());
            HermesError::Provider(format!("cannot construct CDP HTTP client: {detail}"))
        })?;
        let mut response = client
            .get(request_url)
            .send()
            .await
            .map_err(cdp_http_error)?;
        if !response.status().is_success() {
            return Err(HermesError::Protocol(format!(
                "CDP discovery endpoint returned HTTP {}",
                response.status()
            )));
        }
        if response
            .content_length()
            .is_some_and(|length| length > config.max_payload_bytes as u64)
        {
            return Err(HermesError::Protocol(
                "CDP discovery body exceeds configured payload limit".to_owned(),
            ));
        }
        let mut bytes = Vec::new();
        while let Some(chunk) = response.chunk().await.map_err(cdp_http_error)? {
            if bytes.len().saturating_add(chunk.len()) > config.max_payload_bytes {
                return Err(HermesError::Protocol(
                    "CDP discovery body exceeds configured payload limit".to_owned(),
                ));
            }
            bytes.extend_from_slice(&chunk);
        }
        serde_json::from_slice(&bytes).map_err(|error| {
            let detail = sanitize_cdp_error_text(&error.to_string());
            HermesError::Protocol(format!("CDP discovery returned invalid JSON: {detail}"))
        })
    };
    timeout(config.timeout, request)
        .await
        .map_err(|_| HermesError::Timeout("CDP discovery request".to_owned()))?
}

fn sanitize_cdp_error_text(input: &str) -> String {
    sanitize_cdp_error_text_with_secrets(input, None)
}

fn sanitize_cdp_error_text_with_secrets(
    input: &str,
    secrets: Option<&hermes_core::SecretScope>,
) -> String {
    let redacted = Redactor::redact_text(input, secrets);
    redacted
        .chars()
        .filter_map(|character| match character {
            '\r' | '\n' => Some(' '),
            '\t' => Some(character),
            _ if character.is_control() => None,
            _ => Some(character),
        })
        .take(MAX_CDP_ERROR_CHARS)
        .collect()
}

#[allow(clippy::needless_pass_by_value)]
fn cdp_http_error(error: reqwest::Error) -> HermesError {
    let is_timeout = error.is_timeout();
    let is_redirect = error.is_redirect();
    let detail = sanitize_cdp_error_text(&error.without_url().to_string());
    if is_timeout {
        HermesError::Timeout(format!("CDP HTTP discovery: {detail}"))
    } else if is_redirect {
        HermesError::Security(format!("CDP HTTP redirect was refused: {detail}"))
    } else {
        HermesError::Provider(format!("CDP HTTP discovery failed: {detail}"))
    }
}

fn validate_http_endpoint(raw: &str) -> HermesResult<Url> {
    let parsed = SsrfPolicy::validate_url(raw.trim(), true)?;
    if parsed.query().is_some() || parsed.fragment().is_some() {
        return Err(HermesError::Config(
            "CDP endpoint must not include a query string or fragment".to_owned(),
        ));
    }
    Ok(parsed)
}

async fn resolve_cdp_url(raw: &str, allow_loopback: bool) -> HermesResult<ValidatedBrowserUrl> {
    let raw = raw.trim().to_owned();
    crate::url_policy::run_bounded_dns_lookup("CDP", move || {
        resolve_cdp_url_blocking(&raw, allow_loopback)
            .map_err(|error| crate::url_policy::sanitize_url_error(error, &raw))
    })
    .await
}

/// Resolve and validate a CDP HTTP(S) target on a blocking DNS worker.
///
/// Loopback destinations are admitted only when `allow_loopback` is set,
/// which callers derive solely from the configured endpoint authority being
/// loopback (`127.0.0.0/8`, `::1`, or `localhost`). The retained
/// [`CdpConfig::allow_loopback`] flag never grants loopback for a
/// non-loopback endpoint. This prevents a remote discovery response or DNS
/// rebinding from pivoting the connection onto the agent host's loopback
/// interface. All non-loopback destinations must pass
/// [`SsrfPolicy::validate_ip`] on every resolved address, which also rejects
/// private, link-local, and metadata ranges.
fn resolve_cdp_url_blocking(raw: &str, allow_loopback: bool) -> HermesResult<ValidatedBrowserUrl> {
    let url = validate_http_endpoint(raw)?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP endpoint has no usable port".to_owned()))?;
    let addresses = match url.host() {
        Some(Host::Ipv4(address)) => vec![SocketAddr::new(IpAddr::V4(address), port)],
        Some(Host::Ipv6(address)) => vec![SocketAddr::new(IpAddr::V6(address), port)],
        Some(Host::Domain(domain)) => (domain, port)
            .to_socket_addrs()
            .map_err(|error| {
                HermesError::Provider(format!("cannot resolve CDP host '{domain}': {error}"))
            })?
            .collect::<Vec<_>>(),
        None => {
            return Err(HermesError::Security(
                "CDP endpoint has no destination host".to_owned(),
            ));
        }
    };
    if addresses.is_empty() {
        return Err(HermesError::Security(
            "CDP endpoint resolved to no addresses".to_owned(),
        ));
    }
    if addresses.iter().all(|address| address.ip().is_loopback()) {
        if !allow_loopback {
            return Err(HermesError::Security(
                "CDP target resolves to loopback, which the configured endpoint does not permit"
                    .to_owned(),
            ));
        }
    } else {
        for address in &addresses {
            SsrfPolicy::validate_ip(address.ip())?;
        }
    }
    ValidatedBrowserUrl::from_parts(url, addresses)
}

/// Whether the configured endpoint permits loopback destinations.
///
/// Only the endpoint's own literal loopback authority grants loopback: an
/// endpoint such as `http://127.0.0.1:9222` or `http://localhost:9222` is an
/// explicit operator choice to talk to a local browser. Every other endpoint -
/// including remote hostnames that resolve or rebind to loopback - refuses
/// loopback targets even when [`CdpConfig::allow_loopback`] is set.
fn loopback_permitted(config: &CdpConfig) -> bool {
    endpoint_host_is_loopback(&config.endpoint)
}

/// Whether a WebSocket endpoint may resolve to loopback addresses.
///
/// Both the configured CDP endpoint authority and the actual `ws://` URL host
/// must be literal loopback; a non-loopback endpoint can never use
/// `allow_loopback` or a crafted WebSocket URL to pivot onto host loopback.
fn websocket_loopback_permitted(config: &CdpConfig, websocket: &Url) -> bool {
    loopback_permitted(config) && endpoint_host_is_loopback(websocket.as_str())
}

/// Whether the endpoint URL names a loopback destination by its literal
/// authority: a loopback IP literal or a `localhost` hostname.
fn endpoint_host_is_loopback(endpoint: &str) -> bool {
    let Ok(url) = Url::parse(endpoint.trim()) else {
        return false;
    };
    match url.host() {
        Some(Host::Ipv4(address)) => address.is_loopback(),
        Some(Host::Ipv6(address)) => address.is_loopback(),
        Some(Host::Domain(domain)) => {
            let normalized = domain.trim_end_matches('.').to_ascii_lowercase();
            normalized == "localhost" || normalized.ends_with(".localhost")
        }
        None => false,
    }
}

/// Refuse a discovered WebSocket URL that does not target the configured
/// endpoint's exact origin (same host and effective port).
///
/// A compromised or malicious remote CDP endpoint can otherwise steer the
/// WebSocket connection anywhere by returning a crafted
/// `webSocketDebuggerUrl`; pinning the origin closes that redirect channel
/// before DNS resolution or any network connection is attempted.
fn pin_websocket_origin(endpoint: &Url, websocket: &Url) -> HermesResult<()> {
    let expected_scheme = match endpoint.scheme() {
        "http" => "ws",
        "https" => "wss",
        other => {
            return Err(HermesError::Config(format!(
                "CDP endpoint scheme '{other}' is not supported for WebSocket pinning"
            )));
        }
    };
    if websocket.scheme() != expected_scheme {
        return Err(HermesError::Security(format!(
            "CDP WebSocket URL scheme '{}' does not match configured endpoint scheme '{}' (expected '{expected_scheme}')",
            websocket.scheme(),
            endpoint.scheme()
        )));
    }
    let endpoint_port = endpoint
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP endpoint has no usable port".to_owned()))?;
    let websocket_port = websocket
        .port_or_known_default()
        .ok_or_else(|| HermesError::Config("CDP WebSocket URL has no usable port".to_owned()))?;
    if websocket.host() != endpoint.host() || websocket_port != endpoint_port {
        return Err(HermesError::Security(format!(
            "CDP WebSocket URL '{}' does not match the configured endpoint origin '{}'",
            crate::url_policy::sanitize_url_message(websocket.as_str(), websocket.as_str()),
            crate::url_policy::sanitize_url_message(endpoint.as_str(), endpoint.as_str()),
        )));
    }
    Ok(())
}

fn ensure_bounded(actual: usize, maximum: usize) -> HermesResult<()> {
    if actual > maximum {
        return Err(HermesError::Protocol(format!(
            "CDP message of {actual} bytes exceeds {maximum}-byte limit"
        )));
    }
    Ok(())
}

#[allow(clippy::needless_pass_by_value)]
fn websocket_error(error: tokio_tungstenite::tungstenite::Error) -> HermesError {
    let detail = sanitize_cdp_error_text(&error.to_string());
    HermesError::Protocol(format!("CDP WebSocket failure: {detail}"))
}

fn websocket_close_error(
    frame: Option<&tokio_tungstenite::tungstenite::protocol::CloseFrame>,
) -> HermesError {
    let detail = sanitize_cdp_error_text(&format!("{frame:?}"));
    HermesError::Cancelled(format!("CDP WebSocket closed by peer: {detail}"))
}

#[derive(Debug, Deserialize)]
struct RawCdpMessage {
    #[serde(default)]
    id: Option<u64>,
    #[serde(default)]
    method: Option<String>,
    #[serde(rename = "sessionId", default)]
    session_id: Option<String>,
    #[serde(default)]
    params: Option<Value>,
    #[serde(default)]
    result: Option<Value>,
    #[serde(default)]
    error: Option<RawCdpError>,
}

#[derive(Debug)]
struct FetchPausedEvent {
    request_id: String,
    url: Option<String>,
    redirect_urls: Vec<String>,
    session_id: Option<String>,
}

#[derive(Debug)]
struct DialogOpenedEvent {
    dialog_type: String,
    message: String,
    default_prompt: String,
    url: String,
    session_id: Option<String>,
}

#[derive(Debug)]
enum InboundMessage {
    #[cfg_attr(not(test), allow(dead_code))]
    Response(Value),
    FetchPaused(FetchPausedEvent),
    TargetAttached {
        session_id: String,
        parent_session_id: Option<String>,
        browser_context_id: Option<String>,
    },
    TargetDetached {
        session_id: String,
        target_id: Option<String>,
    },
    DialogOpened(DialogOpenedEvent),
    DialogClosed {
        session_id: Option<String>,
    },
    Ignored,
}

#[derive(Debug)]
enum SocketMessage {
    Response {
        id: u64,
        result: HermesResult<Value>,
    },
    Event(InboundMessage),
}

#[derive(Debug, Deserialize)]
struct RawCdpError {
    code: i64,
    message: String,
    #[serde(default)]
    data: Option<Value>,
}

fn parse_socket_message(text: &str) -> HermesResult<SocketMessage> {
    let message: RawCdpMessage = serde_json::from_str(text).map_err(|error| {
        let detail = sanitize_cdp_error_text(&error.to_string());
        HermesError::Protocol(format!("invalid CDP JSON response: {detail}"))
    })?;
    if let Some(id) = message.id {
        if let Some(error) = message.error {
            let details = error
                .data
                .map_or_else(|| "no details".to_owned(), |data| data.to_string());
            let rendered = format!("CDP error {}: {} ({details})", error.code, error.message);
            return Ok(SocketMessage::Response {
                id,
                result: Err(HermesError::Protocol(sanitize_cdp_error_text(&rendered))),
            });
        }
        let result = message.result.ok_or_else(|| {
            HermesError::Protocol(format!(
                "CDP response {id} contains neither result nor error"
            ))
        });
        return Ok(SocketMessage::Response { id, result });
    }
    if message.method.as_deref() == Some("Fetch.requestPaused")
        && let Some(params) = message.params.as_ref()
        && let Some(request_id) = params.get("requestId").and_then(Value::as_str)
    {
        let url = params
            .get("request")
            .and_then(|request| request.get("url"))
            .and_then(Value::as_str)
            .map(str::to_owned);
        let redirect_urls = extract_redirect_urls(params, url.as_deref());
        let session_id = message.session_id.filter(|sid| !sid.trim().is_empty());
        return Ok(SocketMessage::Event(InboundMessage::FetchPaused(
            FetchPausedEvent {
                request_id: request_id.to_owned(),
                url,
                redirect_urls,
                session_id,
            },
        )));
    }
    if message.method.as_deref() == Some("Page.javascriptDialogOpening") {
        let params = message.params.as_ref();
        let session_id = message
            .session_id
            .filter(|session_id| !session_id.trim().is_empty());
        return Ok(SocketMessage::Event(InboundMessage::DialogOpened(
            DialogOpenedEvent {
                dialog_type: params
                    .and_then(|params| params.get("type"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_owned(),
                message: crate::url_policy::redact_display_text(
                    params
                        .and_then(|params| params.get("message"))
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                ),
                default_prompt: crate::url_policy::redact_display_text(
                    params
                        .and_then(|params| params.get("defaultPrompt"))
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                ),
                url: crate::url_policy::redact_display_text(
                    params
                        .and_then(|params| params.get("url"))
                        .and_then(Value::as_str)
                        .unwrap_or_default(),
                ),
                session_id,
            },
        )));
    }
    if message.method.as_deref() == Some("Page.javascriptDialogClosed") {
        return Ok(SocketMessage::Event(InboundMessage::DialogClosed {
            session_id: message
                .session_id
                .filter(|session_id| !session_id.trim().is_empty()),
        }));
    }
    if message.method.as_deref() == Some("Target.attachedToTarget")
        && let Some(child_session_id) = message
            .params
            .as_ref()
            .and_then(|params| params.get("sessionId"))
            .and_then(Value::as_str)
            .filter(|sid| !sid.trim().is_empty())
    {
        let browser_context_id = message
            .params
            .as_ref()
            .and_then(|params| params.get("targetInfo"))
            .and_then(|target_info| target_info.get("browserContextId"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|browser_context_id| !browser_context_id.is_empty())
            .map(str::to_owned);
        return Ok(SocketMessage::Event(InboundMessage::TargetAttached {
            session_id: child_session_id.to_owned(),
            parent_session_id: message
                .session_id
                .filter(|session_id| !session_id.trim().is_empty()),
            browser_context_id,
        }));
    }
    if message.method.as_deref() == Some("Target.detachedFromTarget")
        && let Some(session_id) = message
            .params
            .as_ref()
            .and_then(|params| params.get("sessionId"))
            .and_then(Value::as_str)
            .filter(|session_id| !session_id.trim().is_empty())
    {
        let target_id = message
            .params
            .as_ref()
            .and_then(|params| params.get("targetId"))
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|target_id| !target_id.is_empty())
            .map(str::to_owned);
        return Ok(SocketMessage::Event(InboundMessage::TargetDetached {
            session_id: session_id.to_owned(),
            target_id,
        }));
    }
    Ok(SocketMessage::Event(InboundMessage::Ignored))
}

#[cfg(test)]
fn parse_inbound_message(
    text: &str,
    expected_id: u64,
    ignored_ids: &mut BTreeSet<u64>,
) -> HermesResult<InboundMessage> {
    match parse_socket_message(text)? {
        SocketMessage::Response { id, result } => {
            if id < expected_id || ignored_ids.remove(&id) {
                return Ok(InboundMessage::Ignored);
            }
            if id != expected_id {
                return Err(HermesError::Protocol(format!(
                    "CDP response id {id} does not match outstanding request {expected_id}"
                )));
            }
            result.map(InboundMessage::Response)
        }
        SocketMessage::Event(event) => Ok(event),
    }
}

fn extract_redirect_urls(params: &Value, request_url: Option<&str>) -> Vec<String> {
    let is_redirect = params
        .get("responseStatusCode")
        .and_then(Value::as_u64)
        .is_some_and(|code| (300..400).contains(&code));
    if !is_redirect {
        return Vec::new();
    }
    let Some(headers) = params.get("responseHeaders").and_then(Value::as_array) else {
        return Vec::new();
    };
    let base = request_url.and_then(|url| Url::parse(url).ok());
    let mut targets = Vec::new();
    for entry in headers {
        let is_location = entry
            .get("name")
            .and_then(Value::as_str)
            .is_some_and(|name| name.eq_ignore_ascii_case("location"));
        if !is_location {
            continue;
        }
        if let Some(raw) = entry
            .get("value")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
        {
            let resolved = base
                .as_ref()
                .and_then(|base_url| base_url.join(raw).ok())
                .map_or_else(|| raw.to_owned(), |joined| joined.as_str().to_owned());
            targets.push(resolved);
        }
    }
    targets
}

#[cfg(test)]
fn parse_response(text: &str, expected_id: u64) -> HermesResult<Option<Value>> {
    let mut ignored = BTreeSet::new();
    match parse_inbound_message(text, expected_id, &mut ignored)? {
        InboundMessage::Response(value) => Ok(Some(value)),
        InboundMessage::FetchPaused(_)
        | InboundMessage::TargetAttached { .. }
        | InboundMessage::TargetDetached { .. }
        | InboundMessage::DialogOpened(_)
        | InboundMessage::DialogClosed { .. }
        | InboundMessage::Ignored => Ok(None),
    }
}

fn redact_json_string_values(value: &mut Value) {
    match value {
        Value::String(text) => *text = Redactor::redact_text(text, None),
        Value::Array(values) => values.iter_mut().for_each(redact_json_string_values),
        Value::Object(values) => values.values_mut().for_each(redact_json_string_values),
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn evaluation_value(response: &Value) -> HermesResult<Value> {
    if let Some(details) = response.get("exceptionDetails") {
        let details = sanitize_cdp_error_text(&details.to_string());
        return Err(HermesError::Tool(format!(
            "browser JavaScript evaluation failed: {details}"
        )));
    }
    response
        .get("result")
        .and_then(|result| result.get("value"))
        .cloned()
        .ok_or_else(|| {
            HermesError::Protocol(
                "CDP evaluation response contains no return-by-value value".to_owned(),
            )
        })
}

fn evaluation_string(response: &Value) -> HermesResult<String> {
    evaluation_value(response)?
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| HermesError::Protocol("CDP evaluation did not return a string".to_owned()))
}

fn validate_coordinate(value: f64, name: &str) -> HermesResult<()> {
    if !value.is_finite() || value < 0.0 {
        return Err(HermesError::Validation(format!(
            "browser {name} coordinate must be finite and non-negative"
        )));
    }
    Ok(())
}

/// Fetch the page DOM with an in-page slice so a multi-megabyte document is
/// never serialized through V8, while leaving enough headroom above
/// `max_chars` for secrets straddling the truncation boundary to be redacted in
/// full before truncation.
///
/// The in-page expression slices to
/// `max_chars.min(MAX_DOM_SNAPSHOT_CHARS) + DOM_SNAPSHOT_SLICE_HEADROOM` UTF-16
/// code units. The returned HTML is additionally rejected with
/// [`HermesError::Protocol`] when it exceeds `max_raw_bytes`, bounding memory
/// and CPU before any caller-side redaction scan or truncation clone can run.
pub(crate) async fn dom_snapshot_untruncated(
    transport: &dyn CdpTransport,
    max_chars: usize,
    max_raw_bytes: usize,
) -> HermesResult<String> {
    let expression = dom_snapshot_untruncated_expression(max_chars);
    let response = evaluate_js_impl(transport, &expression, false).await?;
    let html = evaluation_string(&response)?;
    if html.len() > max_raw_bytes {
        return Err(HermesError::Protocol(format!(
            "DOM snapshot of {} bytes exceeds the {max_raw_bytes}-byte pre-redaction cap",
            html.len()
        )));
    }
    Ok(html)
}

pub(crate) fn truncate_chars_checked(input: &str, maximum: usize) -> (String, bool) {
    const MARKER: &str = "\n…[truncated]";

    let count = input.chars().count();
    if count <= maximum {
        return (input.to_owned(), false);
    }
    let marker_len = MARKER.chars().count();
    if maximum <= marker_len {
        return (MARKER.chars().take(maximum).collect(), true);
    }
    let mut output = input
        .chars()
        .take(maximum.saturating_sub(marker_len))
        .collect::<String>();
    output.push_str(MARKER);
    (output, true)
}

fn truncate_chars(input: &str, maximum: usize) -> String {
    truncate_chars_checked(input, maximum).0
}

mod duration_millis {
    use std::time::Duration;

    use serde::{Deserialize, Deserializer, Serializer};

    pub fn serialize<S>(duration: &Duration, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: Serializer,
    {
        serializer.serialize_u64(duration.as_millis().try_into().unwrap_or(u64::MAX))
    }

    pub fn deserialize<'de, D>(deserializer: D) -> Result<Duration, D::Error>
    where
        D: Deserializer<'de>,
    {
        u64::deserialize(deserializer).map(Duration::from_millis)
    }
}

/// Share a client behind a reference-counted transport trait object.
#[must_use]
pub fn shared_transport(client: CdpClient) -> Arc<dyn CdpTransport> {
    Arc::new(client)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn cdp_config_has_bounded_defaults_and_rejects_bad_endpoints() {
        let config = CdpConfig::default();
        assert_eq!(config.max_payload_bytes, DEFAULT_MAX_PAYLOAD_BYTES);
        assert_eq!(config.binary_hint.as_str(), "chromium");
        for raw in ["file:///tmp/cdp", "http://user:pass@127.0.0.1:9222"] {
            assert!(CdpConfig::new(raw).validate().is_err());
        }
        let mut bad = config;
        bad.max_payload_bytes = DEFAULT_MAX_PAYLOAD_BYTES + 1;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn page_ref_evaluation_is_bounded_without_relaxing_public_csp_params() {
        let internal = page_ref_evaluation_params("H.list()", Some(7), true, true).unwrap();
        assert_eq!(internal["allowUnsafeEvalBlockedByCSP"], true);
        assert_eq!(internal["returnByValue"], true);
        assert_eq!(internal["silent"], true);
        assert_eq!(internal["contextId"], 7);
        assert!(page_ref_evaluation_params("H.list()", Some(-1), true, true).is_err());
        assert!(page_ref_evaluation_params("", Some(7), true, true).is_err());
        let oversized = "x".repeat(9 * 1024 * 1024);
        assert!(page_ref_evaluation_params(&oversized, Some(7), true, true).is_err());
        let public = secure_public_cdp_params("Runtime.evaluate", json!({})).unwrap();
        assert_eq!(public["allowUnsafeEvalBlockedByCSP"], false);
        assert!(
            secure_public_cdp_params(
                "Runtime.evaluate",
                json!({"allowUnsafeEvalBlockedByCSP": true})
            )
            .is_err()
        );
    }

    #[test]
    fn privileged_cdp_methods_cover_transport_bypasses() {
        for method in [
            "Target.sendMessageToTarget",
            "Target.exposeDevToolsProtocol",
            "Target.detachFromTarget",
            "Target.disposeBrowserContext",
            "Security.setIgnoreCertificateErrors",
            "Network.setRequestInterception",
            "Network.setExtraHTTPHeaders",
            "Page.setDocumentContent",
            "Page.addScriptToEvaluateOnNewDocument",
            "Page.setBypassCSP",
            "Network.getResponseBody",
            "Fetch.getResponseBody",
            "Fetch.enable",
            "Fetch.fulfillRequest",
            "Fetch.continueRequest",
            "Page.getResourceContent",
            "Page.printToPDF",
            "Runtime.runIfWaitingForDebugger",
            "Browser.getVersion",
            "Browser.setWindowBounds",
            "Browser.crash",
            "Storage.getCookies",
            "Storage.getUsage",
            "SystemInfo.getInfo",
            "Emulation.setDeviceMetricsOverride",
            "Emulation.setScriptExecutionDisabled",
            "Tracing.start",
            "Audits.getEncodedResponse",
            "IO.read",
            "FileSystem.disable",
            "Tethering.bind",
            "WebAuthn.getCredentials",
        ] {
            let error = reject_privileged_cdp_method(method).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{method}: {error}"
            );
        }
    }

    #[test]
    fn privileged_cdp_methods_block_csp_pinning_bypasses_of_runtime_evaluate() {
        // Every sibling script-execution method that would escape the
        // `allowUnsafeEvalBlockedByCSP` pinning of public `Runtime.evaluate`
        // is refused, as is the debug-frame evaluator behind the already
        // privileged Debugger domain.
        for method in [
            "Runtime.callFunctionOn",
            "Runtime.compileScript",
            "Runtime.runScript",
            "runtime.CALLFUNCTIONON",
            "runtime.compilescript",
            "Debugger.evaluateOnCallFrame",
        ] {
            let error = reject_privileged_cdp_method(method).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{method}: {error}"
            );
        }
        // The pinned `Runtime.evaluate` path itself stays reachable and
        // keeps its CSP flag enforced by `secure_public_cdp_params`.
        assert!(reject_privileged_cdp_method("Runtime.evaluate").is_ok());
        let pinned = secure_public_cdp_params(
            "Runtime.callFunctionOn",
            json!({"functionDeclaration": "()=>1"}),
        )
        .unwrap();
        assert!(
            pinned.get("allowUnsafeEvalBlockedByCSP").is_none(),
            "non-evaluate methods pass through unpinned, so they must be blocked by the privileged list instead"
        );
    }

    #[test]
    fn legitimate_public_cdp_methods_stay_reachable() {
        for method in [
            "Page.captureScreenshot",
            "Page.getLayoutMetrics",
            "Page.stopLoading",
            "Page.handleJavaScriptDialog",
            "Page.reload",
            "Runtime.evaluate",
            "Input.insertText",
            "Input.dispatchMouseEvent",
            "Input.dispatchKeyEvent",
            "DOM.getDocument",
            "Network.responseReceived",
            "Hermes.ping",
            "browser-variant.Method",
        ] {
            assert!(
                reject_privileged_cdp_method(method).is_ok(),
                "{method} must stay reachable through the public command API"
            );
        }
    }

    #[test]
    fn privileged_domain_matching_requires_the_domain_boundary() {
        assert!(is_privileged_cdp_method("IO.read"));
        assert!(is_privileged_cdp_method("io.Read"));
        assert!(!is_privileged_cdp_method("IOX.read"));
        assert!(!is_privileged_cdp_method("Browser"));
        assert!(!is_privileged_cdp_method(""));
        assert!(is_privileged_cdp_method("Page.navigate"));
        assert!(!is_privileged_cdp_method("Page.navigateCustom"));
    }

    #[test]
    fn privileged_cdp_domains_cover_extension_storage_debugger_and_profiler_bypasses() {
        for method in [
            "Extensions.loadUnpacked",
            "CacheStorage.requestCachedResponse",
            "IndexedDB.requestDatabase",
            "DOMStorage.enable",
            "Database.executeSQL",
            "ServiceWorker.startWorker",
            "BackgroundService.startObserving",
            "Autofill.enable",
            "DeviceAccess.enable",
            "DeviceOrientation.setDeviceOrientationOverride",
            "FedCm.enable",
            "Media.enable",
            "Memory.getBrowserSamplingInterval",
            "Overlay.setShowDebugLogs",
            "PWA.getInstallation",
            "Preload.enable",
            "Profiler.start",
            "HeapProfiler.startTracking",
            "Debugger.enable",
            "Inspector.reload",
            "Schema.getDomains",
            "WebAudio.getRealtimeData",
            "BluetoothEmulation.enable",
        ] {
            let error = reject_privileged_cdp_method(method).unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{method}: {error}"
            );
        }
    }

    #[test]
    fn public_cdp_params_pin_runtime_evaluate_to_csp_respecting_defaults() {
        // An absent flag is pinned to false because CDP defaults it to true.
        let pinned = secure_public_cdp_params(
            "Runtime.evaluate",
            json!({"expression": "1", "awaitPromise": true}),
        )
        .unwrap();
        assert_eq!(pinned["allowUnsafeEvalBlockedByCSP"], false);
        assert_eq!(pinned["expression"], "1");
        assert_eq!(pinned["awaitPromise"], true);
        // Every pinned flag is added as false, including the two that would
        // otherwise hand the page a user activation or the debugging helpers.
        assert_eq!(pinned["userGesture"], false);
        assert_eq!(pinned["includeCommandLineAPI"], false);

        // An explicit false passes through, and other methods are untouched.
        assert_eq!(
            secure_public_cdp_params(
                "Runtime.evaluate",
                json!({"expression": "1", "allowUnsafeEvalBlockedByCSP": false, "userGesture": false, "includeCommandLineAPI": false})
            )
            .unwrap()["includeCommandLineAPI"],
            false
        );
        assert_eq!(
            secure_public_cdp_params("Page.reload", json!({"ignored": true})).unwrap(),
            json!({"ignored": true})
        );
        assert_eq!(
            secure_public_cdp_params("runtime.EVALUATE", Value::Null).unwrap()["allowUnsafeEvalBlockedByCSP"],
            false
        );
        assert_eq!(
            secure_public_cdp_params("runtime.EVALUATE", Value::Null).unwrap()["userGesture"],
            false
        );

        // Explicit, malformed, and non-object attempts fail closed, as does an
        // expression above the public bound.
        let oversized = "x".repeat(MAX_PUBLIC_EVALUATION_BYTES + 1);
        for params in [
            json!({"allowUnsafeEvalBlockedByCSP": true}),
            json!({"allowUnsafeEvalBlockedByCSP": "false"}),
            json!({"allowUnsafeEvalBlockedByCSP": 0}),
            json!({"expression": "1", "userGesture": true}),
            json!({"expression": "1", "userGesture": "false"}),
            json!({"expression": "1", "includeCommandLineAPI": true}),
            json!({"expression": "1", "includeCommandLineAPI": 1}),
            json!({"expression": oversized}),
            json!("expression"),
        ] {
            let error = secure_public_cdp_params("Runtime.evaluate", params).unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
    }

    #[test]
    fn public_command_refuses_whole_document_and_interception_methods() {
        for method in [
            "DOM.setAttributesAsText",
            "DOM.getOuterHTML",
            "DOM.getAttributes",
            "DOMSnapshot.captureSnapshot",
            "Accessibility.getFullAXTree",
            "Runtime.addBinding",
            "Runtime.getProperties",
            "CSS.setStyleTexts",
            "CSS.addRule",
            "Network.getResponseBodyForInterception",
            "Network.streamResourceContent",
        ] {
            assert!(
                is_privileged_cdp_method(method),
                "{method} is not privileged"
            );
            assert!(
                reject_privileged_cdp_method(method).is_err(),
                "{method} was accepted"
            );
            // Letter case is not a way around the list.
            assert!(
                is_privileged_cdp_method(&method.to_ascii_uppercase()),
                "{method} is case sensitive"
            );
        }
        // Neighbouring methods the helpers rely on stay public.
        for method in ["DOM.getDocument", "DOM.querySelector", "Page.reload"] {
            assert!(!is_privileged_cdp_method(method), "{method} is privileged");
        }
    }

    #[tokio::test]
    async fn public_runtime_evaluate_rejects_csp_override_and_pins_the_wire_flag() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let socket_url = server.state.socket_url.clone();
        let client = CdpClient::connect_websocket(server.config(), &socket_url)
            .await
            .unwrap();
        let baseline = server.commands().await.len();

        // An explicit or malformed CSP override flag is refused before
        // anything reaches the CDP peer.
        for params in [
            json!({"expression": "1", "allowUnsafeEvalBlockedByCSP": true}),
            json!({"expression": "1", "allowUnsafeEvalBlockedByCSP": "false"}),
            json!({"expression": "1", "allowUnsafeEvalBlockedByCSP": 1}),
        ] {
            let error = client
                .command("Runtime.evaluate", params)
                .await
                .unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
        assert_eq!(
            server.commands().await.len(),
            baseline,
            "rejected evaluations must never reach the CDP peer"
        );

        // An absent flag is pinned to false on the wire and an explicit
        // false passes through unchanged.
        client
            .command("Runtime.evaluate", json!({"expression": "1"}))
            .await
            .unwrap();
        client
            .command(
                "Runtime.evaluate",
                json!({"expression": "2", "allowUnsafeEvalBlockedByCSP": false}),
            )
            .await
            .unwrap();
        let issued = server.commands().await;
        let evaluations: Vec<&Value> = issued[baseline..]
            .iter()
            .filter(|command| command["method"] == "Runtime.evaluate")
            .collect();
        assert_eq!(evaluations.len(), 2, "{issued:?}");
        assert_eq!(
            evaluations[0]["params"]["allowUnsafeEvalBlockedByCSP"],
            false
        );
        assert_eq!(evaluations[0]["params"]["expression"], "1");
        assert_eq!(
            evaluations[1]["params"]["allowUnsafeEvalBlockedByCSP"],
            false
        );
        assert_eq!(evaluations[1]["params"]["expression"], "2");
        client.close().await.unwrap();
    }

    #[tokio::test]
    async fn evaluate_js_pins_csp_respecting_flag() {
        let transport = RecordingTransport::new(|method, params| {
            assert_eq!(method, "Runtime.evaluate");
            assert_eq!(params["allowUnsafeEvalBlockedByCSP"], false, "{params}");
            Ok(json!({"result": {"type": "number", "value": 42}}))
        });
        let value = transport.evaluate_js("40 + 2").await.unwrap();
        assert_eq!(value["result"]["value"], 42);
    }

    #[test]
    fn dns_pins_refuse_rebinding_and_enforce_a_bounded_table() {
        let shared = shared_for_dialog_routing();
        let epoch = shared.policy_epoch.load(Ordering::SeqCst);
        let url = Url::parse("https://example.test/path").unwrap();
        let first: [SocketAddr; 1] = ["93.184.216.34:443".parse().unwrap()];
        let rebound: [SocketAddr; 1] = ["127.0.0.1:443".parse().unwrap()];
        let rotated: [SocketAddr; 2] = [
            "93.184.216.34:443".parse().unwrap(),
            "8.8.8.8:443".parse().unwrap(),
        ];
        assert!(shared.enforce_dns_pin(epoch, &url, &first));
        assert!(
            !shared.enforce_dns_pin(epoch, &url, &rebound),
            "a rebound resolution must be refused"
        );
        assert!(
            shared.enforce_dns_pin(epoch, &url, &first),
            "the pinned resolution stays allowed"
        );
        assert!(
            !shared.enforce_dns_pin(epoch, &url, &rotated),
            "any changed resolution is refused, including supersets"
        );
        let other = Url::parse("https://other.example.test/").unwrap();
        assert!(shared.enforce_dns_pin(epoch, &other, &rebound));

        let saturated = shared_for_dialog_routing();
        let saturated_epoch = saturated.policy_epoch.load(Ordering::SeqCst);
        for index in 0..MAX_DNS_PINS {
            let url = Url::parse(&format!("https://host{index}.test/")).unwrap();
            assert!(saturated.enforce_dns_pin(saturated_epoch, &url, &first));
        }
        let overflow = Url::parse("https://overflow.test/").unwrap();
        assert!(
            !saturated.enforce_dns_pin(saturated_epoch, &overflow, &first),
            "hosts beyond the global pin cap must be refused, not resolved unpinned"
        );
        {
            let pins = saturated.dns_pins.lock().unwrap();
            assert_eq!(
                pins.len(),
                MAX_DNS_PINS,
                "a refused host must not evict an existing pin"
            );
            assert!(
                pins.contains_key("host0.test"),
                "the first pinned host must survive every later rejection"
            );
        }

        let blank = Url::parse("about:blank").unwrap();
        assert!(shared.enforce_dns_pin(epoch, &blank, &[]));
    }

    #[test]
    fn cdp_config_rejects_timeout_above_upper_bound() {
        let mut config = CdpConfig {
            timeout: MAX_CDP_TIMEOUT,
            ..CdpConfig::default()
        };
        assert!(config.validate().is_ok());

        config.timeout = MAX_CDP_TIMEOUT + Duration::from_millis(1);
        let error = config.validate().unwrap_err();
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(error.to_string().contains("300 seconds"), "{error}");
    }

    #[test]
    fn cdp_errors_are_redacted_sanitized_and_bounded() {
        let payload = json!({
            "id": 7,
            "error": {
                "code": -1,
                "message": "bad\r\n\u{1b}[31m sk-abcdefghijklmnop\u{85}",
                "data": "Bearer abcdefghijklmnop"
            }
        });
        let error = parse_response(&payload.to_string(), 7).unwrap_err();
        assert!(matches!(&error, HermesError::Protocol(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("CDP error -1: bad"), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("sk-abcdefghijklmnop"), "{rendered}");
        assert!(!rendered.contains("Bearer abcdefghijklmnop"), "{rendered}");
        assert!(!rendered.chars().any(char::is_control));

        let payload = json!({
            "id": 7,
            "error": {"code": -1, "message": "é".repeat(3 * 1024)}
        });
        let error = parse_response(&payload.to_string(), 7).unwrap_err();
        if let HermesError::Protocol(rendered) = &error {
            assert_eq!(rendered.chars().count(), MAX_CDP_ERROR_CHARS);
        } else {
            panic!("unexpected error variant: {error}");
        }
    }

    #[test]
    fn websocket_and_close_errors_are_sanitized_and_bounded() {
        let secret = "sk-abcdefghijklmnop";
        let reason = format!("bad\r\n\u{1b}[31m {secret} {}", "é".repeat(3 * 1024));
        let frame = tokio_tungstenite::tungstenite::protocol::CloseFrame {
            code: tokio_tungstenite::tungstenite::protocol::frame::coding::CloseCode::Normal,
            reason: reason.clone().into(),
        };
        let close_error = websocket_close_error(Some(&frame));
        let socket_error = websocket_error(tokio_tungstenite::tungstenite::Error::Io(
            std::io::Error::other(reason),
        ));

        assert!(matches!(&close_error, HermesError::Cancelled(_)));
        assert!(matches!(&socket_error, HermesError::Protocol(_)));
        for error in [&close_error, &socket_error] {
            let rendered = error.to_string();
            assert!(rendered.contains("[REDACTED]"), "{rendered}");
            assert!(!rendered.contains(secret), "{rendered}");
            assert!(!rendered.chars().any(char::is_control), "{rendered:?}");
            assert!(rendered.chars().count() <= MAX_CDP_ERROR_CHARS + 64);
        }
    }

    #[test]
    fn evaluation_exceptions_are_redacted_and_bounded() {
        let secret = "sk-abcdefghijklmnop";
        let response = json!({
            "exceptionDetails": {
                "text": format!("boom\r\n{secret} {}", "x".repeat(3 * 1024))
            }
        });
        let error = evaluation_value(&response).unwrap_err();
        assert!(matches!(&error, HermesError::Tool(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.chars().any(char::is_control));
        assert!(rendered.chars().count() <= MAX_CDP_ERROR_CHARS + 64);
    }

    #[test]
    fn response_correlation_and_errors_are_explicit() {
        let result = parse_response(r#"{"id":7,"result":{"ok":true}}"#, 7)
            .unwrap()
            .unwrap();
        assert_eq!(result, json!({"ok": true}));
        assert!(
            parse_response(r#"{"method":"Runtime.consoleAPICalled"}"#, 7)
                .unwrap()
                .is_none()
        );
        assert!(parse_response(r#"{"id":8,"result":{}}"#, 7).is_err());
        assert!(parse_response(r#"{"id":7,"error":{"code":-1,"message":"bad"}}"#, 7).is_err());
    }

    #[test]
    fn target_snapshots_are_context_scoped_and_validate_ids() {
        let snapshot = json!({
            "targetInfos": [
                {"targetId": "page-a", "type": "page", "browserContextId": "ctx-a"},
                {"targetId": "popup-a", "type": "page", "browserContextId": "ctx-a", "openerId": "page-a"},
                {"targetId": "page-b", "type": "page", "browserContextId": "ctx-b"},
                {"targetId": "worker-a", "type": "worker", "browserContextId": "ctx-a"}
            ]
        });
        let ids = target_ids_for_context(snapshot, "ctx-a").unwrap();
        assert_eq!(ids, BTreeSet::from(["page-a".to_owned()]));

        for malformed in [
            json!({"targetInfos": [{"targetId": "", "type": "page"}]}),
            json!({"targetInfos": [
                {"targetId": "duplicate", "type": "page"},
                {"targetId": "duplicate", "type": "page"}
            ]}),
            json!({"targetInfos": [{"type": "page", "browserContextId": "ctx-a"}]}),
        ] {
            assert!(target_ids_for_context(malformed, "ctx-a").is_err());
        }

        let secret = "sk-abcdefghijklmnop";
        let duplicate = format!("{secret}\r\n\u{1b}[31m{}", "é".repeat(3 * 1024));
        let error = target_ids_for_context(
            json!({"targetInfos": [
                {"targetId": duplicate.clone(), "type": "page"},
                {"targetId": duplicate.clone(), "type": "page"}
            ]}),
            "ctx-a",
        )
        .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains(secret), "{rendered}");
        assert!(!rendered.chars().any(char::is_control), "{rendered:?}");
        assert!(rendered.chars().count() <= MAX_CDP_ERROR_CHARS + 80);
    }

    #[test]
    fn page_target_decoding_keeps_same_context_popups_only() {
        let response = json!({
            "targetInfos": [
                {"targetId": "page-a", "type": "page", "browserContextId": "ctx-a", "title": "Main", "url": "https://example.test/start?secret=hidden"},
                {"targetId": "popup-a", "type": "page", "browserContextId": "ctx-a", "openerId": "page-a", "title": "Popup", "url": "https://example.test/popup"},
                {"targetId": "page-b", "type": "page", "browserContextId": "ctx-b", "title": "Other", "url": "https://other.test/private"},
                {"targetId": "worker-a", "type": "worker", "browserContextId": "ctx-a", "url": "https://example.test/worker"}
            ]
        });
        let pages = decode_page_targets(response, Some("ctx-a")).unwrap();
        assert_eq!(pages.len(), 2);
        assert_eq!(pages[0].id, "page-a");
        assert_eq!(pages[1].id, "popup-a");
        assert_eq!(pages[0].url, "https://example.test/start");
        assert!(!pages.iter().any(|page| page.url.contains("other.test")));
        assert!(pages.iter().all(|page| page.kind == "page"));
    }

    #[test]
    fn detached_target_event_parses_session_and_target_ids() {
        let mut ignored = BTreeSet::new();
        let detached = parse_inbound_message(
            r#"{"method":"Target.detachedFromTarget","params":{"sessionId":"child-1","targetId":"target-1"}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            detached,
            InboundMessage::TargetDetached {
                session_id,
                target_id: Some(target_id),
            } if session_id == "child-1" && target_id == "target-1"
        ));
        let malformed = parse_inbound_message(
            r#"{"method":"Target.detachedFromTarget","params":{"targetId":"target-1"}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(malformed, InboundMessage::Ignored));
    }

    #[test]
    fn detach_fails_only_matching_inflight_commands() {
        let shared = shared_for_dialog_routing();
        shared.record_attached_session(Some("root"), "child");
        let (detached_sender, mut detached_receiver) = tokio::sync::oneshot::channel();
        let (other_sender, _other_receiver) = tokio::sync::oneshot::channel();
        {
            let mut pending = shared.pending.lock().unwrap();
            pending.insert(
                8,
                PendingCommand {
                    method: "Runtime.evaluate".to_owned(),
                    session_id: Some("child".to_owned()),
                    sender: detached_sender,
                },
            );
            pending.insert(
                9,
                PendingCommand {
                    method: "Target.getTargets".to_owned(),
                    session_id: None,
                    sender: other_sender,
                },
            );
        }
        shared.record_detached_target("child", Some("target-1"));
        let error = detached_receiver.try_recv().unwrap().unwrap_err();
        assert!(
            error
                .error
                .to_string()
                .contains("detached while handling command")
        );
        assert!(shared.session_is_detached("child"));
        assert!(shared.session_is_detached("target-1"));
        assert!(shared.pending.lock().unwrap().contains_key(&9));
        assert!(!shared.pending.lock().unwrap().contains_key(&8));
    }

    #[test]
    fn dom_truncation_preserves_utf8_and_limit() {
        let text = truncate_chars(&"é".repeat(100), 20);
        assert_eq!(text.chars().count(), 20);
        assert!(text.contains("truncated"));
    }

    #[test]
    fn cdp_config_defaults_disallow_loopback_for_remote_endpoints() {
        let config = CdpConfig::default();
        assert!(!config.allow_loopback);
        assert!(loopback_permitted(&config));
        let local_ws = Url::parse("ws://127.0.0.1:9222/devtools/browser/1").unwrap();
        assert!(websocket_loopback_permitted(&config, &local_ws));

        let mut remote = CdpConfig::new("http://browser.example.test:9222");
        assert!(!loopback_permitted(&remote));
        remote.allow_loopback = true;
        assert!(
            !loopback_permitted(&remote),
            "allow_loopback must not let a non-loopback endpoint resolve to loopback"
        );
        let remote_ws = Url::parse("ws://browser.example.test:9222/devtools/browser/1").unwrap();
        assert!(!websocket_loopback_permitted(&remote, &remote_ws));
        let pivoted_ws = Url::parse("ws://127.0.0.1:9222/devtools/browser/1").unwrap();
        assert!(!websocket_loopback_permitted(&remote, &pivoted_ws));
    }

    #[test]
    fn endpoint_authority_decides_loopback_permission() {
        for endpoint in [
            "http://127.0.0.1:9222",
            "http://127.8.8.8:9222",
            "http://[::1]:9222",
            "http://localhost:9222",
            "http://browser.localhost:9222",
        ] {
            assert!(endpoint_host_is_loopback(endpoint), "{endpoint}");
        }
        for endpoint in [
            "http://192.168.1.5:9222",
            "http://10.0.0.5:9222",
            "http://browser.example.test:9222",
            "http://127.0.0.1.example.test:9222",
            "http://localhost.example.test:9222",
        ] {
            assert!(!endpoint_host_is_loopback(endpoint), "{endpoint}");
        }
    }

    #[test]
    fn loopback_resolution_requires_explicit_permission() {
        let error = resolve_cdp_url_blocking("http://127.0.0.1:9222/json/list", false).unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let checked = resolve_cdp_url_blocking("http://127.0.0.1:9222/json/list", true).unwrap();
        assert!(checked.addresses().iter().all(|a| a.ip().is_loopback()));
        // The permission only covers loopback: private addresses stay blocked.
        let private = resolve_cdp_url_blocking("http://10.0.0.5:9222/json/list", true).unwrap_err();
        assert!(matches!(private, HermesError::Security(_)), "{private}");
        // Public destinations remain valid without loopback permission.
        let public = resolve_cdp_url_blocking("http://8.8.8.8:9222/json/list", false).unwrap();
        assert_eq!(public.addresses()[0].ip().to_string(), "8.8.8.8");
    }

    #[test]
    fn stale_response_ids_are_skipped_not_fatal() {
        assert!(
            parse_response(r#"{"id":6,"result":{}}"#, 7)
                .unwrap()
                .is_none()
        );
        assert!(
            parse_response(r#"{"id":7,"result":{}}"#, 7)
                .unwrap()
                .is_some()
        );
        // Future or unknown ids still fail loudly: the protocol desynchronized.
        assert!(parse_response(r#"{"id":8,"result":{}}"#, 7).is_err());
    }

    #[test]
    fn target_attached_event_parses_child_session_and_ignores_missing_session_id() {
        let mut ignored = BTreeSet::new();
        let attached = parse_inbound_message(
            r#"{"method":"Target.attachedToTarget","sessionId":"parent-1","params":{"sessionId":"child-1","waitingForDebugger":true,"targetInfo":{"targetId":"child-target","type":"page","browserContextId":"ctx-child"}}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            attached,
            InboundMessage::TargetAttached {
                session_id,
                parent_session_id: Some(parent_session_id),
                browser_context_id: Some(browser_context_id),
            } if session_id == "child-1"
                && parent_session_id == "parent-1"
                && browser_context_id == "ctx-child"
        ));

        let attached_without_context = parse_inbound_message(
            r#"{"method":"Target.attachedToTarget","params":{"sessionId":"child-2","waitingForDebugger":true}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            attached_without_context,
            InboundMessage::TargetAttached {
                session_id,
                parent_session_id: None,
                browser_context_id: None,
            } if session_id == "child-2"
        ));

        for malformed in [
            r#"{"method":"Target.attachedToTarget","params":{}}"#,
            r#"{"method":"Target.attachedToTarget","params":{"sessionId":"   "}}"#,
            r#"{"method":"Target.attachedToTarget"}"#,
        ] {
            let parsed = parse_inbound_message(malformed, 7, &mut ignored).unwrap();
            assert!(
                matches!(parsed, InboundMessage::Ignored),
                "{malformed}: {parsed:?}"
            );
        }
    }

    #[test]
    fn javascript_dialog_events_parse_with_session_and_optional_text() {
        let mut ignored = BTreeSet::new();
        let opened = parse_inbound_message(
            r#"{"method":"Page.javascriptDialogOpening","sessionId":"child-1","params":{"type":"prompt","message":"Name?","defaultPrompt":"Ada","url":"https://example.test/","targetId":"target-1"}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            opened,
            InboundMessage::DialogOpened(DialogOpenedEvent {
                dialog_type,
                message,
                default_prompt,
                url,
                session_id: Some(session_id),
            }) if dialog_type == "prompt"
                && message == "Name?"
                && default_prompt == "Ada"
                && url == "https://example.test/"
                && session_id == "child-1"
        ));

        let opened = parse_inbound_message(
            r#"{"method":"Page.javascriptDialogOpening","params":{"type":"alert","targetId":"target-1"}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            opened,
            InboundMessage::DialogOpened(DialogOpenedEvent {
                dialog_type,
                message,
                default_prompt,
                url,
                session_id: None,
            }) if dialog_type == "alert"
                && message.is_empty()
                && default_prompt.is_empty()
                && url.is_empty()
        ));

        let closed = parse_inbound_message(
            r#"{"method":"Page.javascriptDialogClosed","sessionId":"child-1","params":{"result":true,"userInput":""}}"#,
            7,
            &mut ignored,
        )
        .unwrap();
        assert!(matches!(
            closed,
            InboundMessage::DialogClosed {
                session_id: Some(session_id)
            } if session_id == "child-1"
        ));
    }

    fn shared_for_dialog_routing() -> CdpShared {
        CdpShared {
            config: CdpConfig::default(),
            writer: Mutex::new(None),
            pending: StdMutex::new(HashMap::new()),
            cancelled_commands: StdMutex::new(HashMap::new()),
            cancelled_create_targets: StdMutex::new(HashSet::new()),
            next_id: AtomicU64::new(1),
            closed: AtomicBool::new(false),
            browser_fetch_enabled: AtomicBool::new(false),
            browser_fetch_lock: Mutex::new(()),
            default_session_id: StdMutex::new(None),
            url_policy: StdMutex::new(None),
            policy_epoch: AtomicU64::new(0),
            dialog_queue: StdMutex::new(DialogQueue::new()),
            auto_dismissed_dialogs: StdMutex::new(HashMap::new()),
            attached_sessions: StdMutex::new(HashMap::new()),
            detached_sessions: StdMutex::new(BTreeSet::new()),
            dialog_registry: StdMutex::new(None),
            dialog_owner_id: NEXT_DIALOG_OWNER_ID.fetch_add(1, Ordering::SeqCst),
            next_dialog_id: AtomicU64::new(1),
            event_task_permits: Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_EVENT_TASKS)),
            fetch_fail_fallback_permits: Arc::new(tokio::sync::Semaphore::new(
                MAX_FETCH_FAIL_FALLBACK_TASKS,
            )),
            dns_pins: StdMutex::new(BTreeMap::new()),
        }
    }

    fn queue_dialog(shared: &CdpShared, id: &str, target_id: &str) {
        let mut queue = match shared.dialog_queue.lock() {
            Ok(queue) => queue,
            Err(poisoned) => poisoned.into_inner(),
        };
        queue
            .push(PendingDialog::new(
                id,
                "alert",
                "Queued",
                "",
                "https://example.test/",
                target_id,
            ))
            .unwrap();
    }

    fn dialog_opened_event(session_id: Option<&str>) -> DialogOpenedEvent {
        DialogOpenedEvent {
            dialog_type: "alert".to_owned(),
            message: "Dialog".to_owned(),
            default_prompt: String::new(),
            url: "https://example.test/".to_owned(),
            session_id: session_id.map(str::to_owned),
        }
    }

    #[test]
    fn dialog_closed_without_session_spares_attached_tab_dialogs() {
        let shared = shared_for_dialog_routing();
        shared.record_attached_session(Some("tab-1"), "child-1");
        queue_dialog(&shared, "d-tab", "child-1");
        queue_dialog(&shared, "d-unattributed", "");
        shared.record_dialog_closed(None);
        let remaining = shared.pending_dialogs();
        assert_eq!(remaining.len(), 1, "{remaining:?}");
        assert_eq!(remaining[0].id, "d-tab");

        let direct = shared_for_dialog_routing();
        *direct.default_session_id.lock().unwrap() = Some("session-direct".to_owned());
        queue_dialog(&direct, "d-default", "session-direct");
        direct.record_dialog_closed(None);
        assert_eq!(direct.pending_dialogs(), Vec::<PendingDialog>::new());
    }

    #[test]
    fn dialog_opening_adopts_session_ids_only_never_target_ids() {
        let shared = shared_for_dialog_routing();
        let unattributed = shared.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(unattributed, None);
        let pending = shared.pending_dialogs();
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].target_id, "");

        let direct = shared_for_dialog_routing();
        *direct.default_session_id.lock().unwrap() = Some("session-direct".to_owned());
        let attributed = direct.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(attributed, None);
        let pending = direct.pending_dialogs();
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].target_id, "session-direct");

        let overflow = shared_for_dialog_routing();
        *overflow.default_session_id.lock().unwrap() = Some("session-direct".to_owned());
        for index in 0..MAX_PENDING_DIALOGS {
            queue_dialog(&overflow, &format!("d-{index}"), "session-direct");
        }
        let dismissed = overflow.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(dismissed, Some("session-direct".to_owned()));

        let untracked = shared_for_dialog_routing();
        for index in 0..MAX_PENDING_DIALOGS {
            queue_dialog(&untracked, &format!("d-{index}"), "");
        }
        let sessionless = untracked.record_dialog_opening(dialog_opened_event(None));
        assert_eq!(sessionless, Some(String::new()));
        assert!(
            untracked.auto_dismissed_dialogs.lock().unwrap().is_empty(),
            "recording an opening signal must not count a dismissal before its task is spawned"
        );
    }

    #[test]
    fn attached_sessions_parent_cap_refuses_only_new_parents() {
        let shared = shared_for_dialog_routing();
        for index in 0..MAX_ATTACHED_PARENTS {
            shared.record_attached_session(Some(&format!("parent-{index}")), "child");
        }
        shared.record_attached_session(Some("parent-overflow"), "child");
        {
            let sessions = shared.attached_sessions.lock().unwrap();
            assert_eq!(sessions.len(), MAX_ATTACHED_PARENTS);
            assert!(!sessions.contains_key("parent-overflow"));
        }
        shared.record_attached_session(Some("parent-0"), "child-extra");
        let sessions = shared.attached_sessions.lock().unwrap();
        assert!(
            sessions
                .get("parent-0")
                .is_some_and(|children| children.contains("child-extra"))
        );
    }

    #[test]
    fn auto_dismissed_tracking_is_capped_and_prunes_zero_counts() {
        let shared = shared_for_dialog_routing();
        for index in 0..MAX_AUTO_DISMISSED_TARGETS {
            shared.note_auto_dismissed(&format!("target-{index}"));
        }
        shared.note_auto_dismissed("target-overflow");
        {
            let dismissed = shared.auto_dismissed_dialogs.lock().unwrap();
            assert_eq!(dismissed.len(), MAX_AUTO_DISMISSED_TARGETS);
            assert!(!dismissed.contains_key("target-overflow"));
        }
        shared.record_dialog_closed(Some("target-0"));
        shared.note_auto_dismissed("target-new");
        let dismissed = shared.auto_dismissed_dialogs.lock().unwrap();
        assert!(dismissed.contains_key("target-new"));
        assert!(!dismissed.contains_key("target-0"));
        assert_eq!(dismissed.get("target-1").copied(), Some(1), "{dismissed:?}");
    }

    #[tokio::test]
    async fn context_session_lock_contention_times_out_before_connecting() {
        let registry = Arc::new(BrowserContextRegistry::default());
        let lock = registry.session_lock("contended-session");
        let _guard = lock.lock().await;
        let config = CdpConfig {
            timeout: Duration::from_millis(20),
            ..CdpConfig::default()
        };

        let result = timeout(
            Duration::from_millis(100),
            registry.acquire_context("contended-session", &config, &BrowserUrlPolicy::new()),
        )
        .await
        .expect("contended session lock must respect the configured timeout");
        let Err(error) = result else {
            panic!("contended session unexpectedly acquired a browser context");
        };
        assert!(
            matches!(&error, HermesError::Timeout(message) if message.contains("session lock")),
            "{error}"
        );
    }

    #[tokio::test]
    async fn sibling_tab_lock_timeout_does_not_drop_shared_socket_or_context() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use tokio::sync::Notify;

        #[derive(Clone, Default)]
        struct ServerState {
            commands: Arc<Mutex<Vec<String>>>,
            slow_started: Arc<Notify>,
            release_slow: Arc<Notify>,
        }

        async fn upgrade(
            State(state): State<ServerState>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            ws.on_upgrade(move |socket| serve(socket, state))
        }

        async fn serve(mut socket: WebSocket, state: ServerState) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap().to_owned();
                state.commands.lock().await.push(method.clone());
                if method == "Hermes.slow" {
                    state.slow_started.notify_one();
                    state.release_slow.notified().await;
                }
                let reply = json!({"id": id, "result": {"ok": true}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let state = ServerState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(state.clone());
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let config = CdpConfig::new(format!("http://{address}"));
        let client = Arc::new(
            CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap(),
        );
        let registry = Arc::new(BrowserContextRegistry::default());
        let context = Arc::new(CdpBrowserContext {
            session_id: "sess-1".to_owned(),
            browser_context_id: "ctx-1".to_owned(),
            client: Arc::clone(&client),
            target_open_lock: Mutex::new(()),
            state: StdMutex::new(ContextState {
                active_tabs: 2,
                disposed: false,
            }),
            registry: Arc::downgrade(&registry),
        });
        let tab_a = Arc::new(CdpTargetTransport {
            context: Arc::clone(&context),
            target_id: "target-a".to_owned(),
            cdp_session_id: "sid-a".to_owned(),
            closed: AtomicBool::new(false),
        });

        let tab_a_task = {
            let tab_a = Arc::clone(&tab_a);
            tokio::spawn(async move { tab_a.command("Hermes.slow", json!({})).await })
        };
        state.slow_started.notified().await;

        // Pin only the write half while Tab A awaits its response. Both timed-out
        // operations below must expire before sending without closing the reader.
        let write_guard = client.shared.writer.lock().await;
        let dispose_on_b = context.release_tab();
        assert!(!dispose_on_b);
        close_target_best_effort(
            &client,
            "target-b",
            Instant::now() + Duration::from_millis(50),
        )
        .await;
        // A regular command timing out on lock acquisition must also leave the socket open.
        let lock_err = client
            .command_with_session_timeout(
                Some("sid-b"),
                "Runtime.evaluate",
                json!({}),
                Duration::from_millis(50),
            )
            .await
            .unwrap_err();
        assert!(matches!(lock_err, HermesError::Timeout(_)), "{lock_err}");
        assert!(
            !client.is_closed(),
            "lock-acquisition timeout must not drop the shared multi-tab socket"
        );

        drop(write_guard);

        // Release Tab A's slow command; it succeeds and Tab A's close disposes the context.
        state.release_slow.notify_one();
        let tab_a_result = tab_a_task.await.unwrap().unwrap();
        assert_eq!(tab_a_result, json!({"ok": true}));

        tab_a.close().await.unwrap();
        let commands = state.commands.lock().await.clone();
        assert!(commands.contains(&"Hermes.slow".to_owned()), "{commands:?}");
        assert!(
            commands.contains(&"Target.closeTarget".to_owned()),
            "{commands:?}"
        );
        assert!(
            commands.contains(&"Target.disposeBrowserContext".to_owned()),
            "{commands:?}"
        );
        server_task.abort();
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn terminating_old_transport_spares_reopened_tab_dialogs() {
        use std::sync::atomic::AtomicUsize;

        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use tokio::sync::Notify;

        use crate::session::BrowserSessionManager;

        #[derive(Clone, Default)]
        struct ServerState {
            drop_old: Arc<Notify>,
            connections: Arc<AtomicUsize>,
        }

        async fn upgrade(
            State(state): State<ServerState>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            let is_old = state.connections.fetch_add(1, Ordering::SeqCst) == 0;
            ws.on_upgrade(move |socket| serve(socket, state, is_old))
        }

        // The first connection (the old tab's transport) answers its setup
        // commands and then parks until the test drops it, so the old socket
        // reader can only terminate after the reopened tab has queued its
        // own dialog. Every later connection keeps serving normally.
        async fn serve(mut socket: WebSocket, state: ServerState, is_old: bool) {
            loop {
                let incoming = if is_old {
                    tokio::select! {
                        biased;
                        () = state.drop_old.notified() => break,
                        message = socket.next() => message,
                    }
                } else {
                    socket.next().await
                };
                let Some(Ok(WsMessage::Text(text))) = incoming else {
                    break;
                };
                let request: Value = serde_json::from_str(&text).unwrap();
                let reply = json!({
                    "id": request["id"].as_u64().unwrap(),
                    "result": {"ok": true}
                });
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let state = ServerState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(state.clone());
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let config = CdpConfig::new(format!("http://{address}"));
        let sessions = BrowserSessionManager::default();
        let dialogs = sessions.dialog_registry();

        // The old tab: a real CDP client bound to the shared dialog registry,
        // exactly like a tab opened through the browser context registry.
        let old = Arc::new(
            CdpClient::connect_websocket(config.clone(), &format!("ws://{address}/ws"))
                .await
                .unwrap(),
        );
        old.attach_dialog_registry("one", &dialogs);
        let old_transport: Arc<dyn CdpTransport> = old.clone();
        sessions
            .open_session("one", "main", Arc::clone(&old_transport))
            .await
            .unwrap();
        dialogs
            .enqueue_with_transport(
                "one",
                PendingDialog::new(
                    "old-dialog",
                    "alert",
                    "Old",
                    "",
                    "https://example.test/",
                    "target-old",
                ),
                Some(Arc::clone(&old_transport)),
            )
            .unwrap();

        // The tab reopens under the same session id on a new connection and
        // queues its own dialog before the old transport's socket dies.
        let fresh = Arc::new(
            CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap(),
        );
        fresh.attach_dialog_registry("one", &dialogs);
        let fresh_transport: Arc<dyn CdpTransport> = fresh.clone();
        sessions
            .open_session("one", "fresh", Arc::clone(&fresh_transport))
            .await
            .unwrap();
        dialogs
            .enqueue_with_transport(
                "one",
                PendingDialog::new(
                    "fresh-dialog",
                    "alert",
                    "Fresh",
                    "",
                    "https://example.test/",
                    "target-fresh",
                ),
                Some(Arc::clone(&fresh_transport)),
            )
            .unwrap();
        assert_eq!(dialogs.len("one"), 2);

        // The old socket finally ends, so its reader runs `CdpShared::terminate`
        // and must remove only the old connection's queued dialog.
        state.drop_old.notify_one();
        let deadline = Instant::now() + Duration::from_secs(5);
        while dialogs
            .pending_dialogs("one")
            .iter()
            .any(|dialog| dialog.id == "old-dialog")
            && Instant::now() < deadline
        {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert!(old.is_closed(), "the old transport must terminate");
        let pending = dialogs.pending_dialogs("one");
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert_eq!(pending[0].id, "fresh-dialog");

        // The reopened tab and its dialog stay live in the manager; the old
        // tab is swept away with its closed transport.
        let listed = sessions.list_sessions("one").await;
        assert_eq!(listed.len(), 1, "{listed:?}");
        assert_eq!(listed[0].tab, "fresh");
        server_task.abort();
    }

    #[tokio::test]
    async fn shared_create_lock_timeout_never_runs_lost_target_reclaim() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        type Commands = Arc<Mutex<Vec<String>>>;

        async fn upgrade(
            State(commands): State<Commands>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            ws.on_upgrade(move |mut socket| async move {
                while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                    let request: Value = serde_json::from_str(&text).unwrap();
                    let id = request["id"].as_u64().unwrap();
                    commands
                        .lock()
                        .await
                        .push(request["method"].as_str().unwrap().to_owned());
                    let reply = json!({"id": id, "result": {"ok": true}});
                    if socket
                        .send(WsMessage::Text(reply.to_string().into()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            })
        }

        let commands = Commands::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(Arc::clone(&commands));
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = CdpConfig::new(format!("http://{address}"));
        // The connection and the final ping must fit this limit too, even on a busy machine.
        config.timeout = Duration::from_secs(1);
        let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
            .await
            .unwrap();
        // Drop the recorded browser-level security setup commands so the
        // assertions below observe only commands issued by the tested paths.
        commands.lock().await.clear();
        let error = {
            let _socket_guard = client.shared.writer.lock().await;
            create_target_outcome(&client, "ctx-1", Some(&BTreeSet::new()))
                .await
                .unwrap_err()
        };
        assert!(matches!(&error, HermesError::Timeout(_)), "{error}");
        assert!(error.to_string().contains("Target.createTarget"));
        assert!(!client.is_closed());
        let unexpected = commands
            .lock()
            .await
            .iter()
            .filter(|method| {
                !matches!(
                    method.as_str(),
                    "Fetch.enable" | "Target.setAutoAttach" | "Browser.setDownloadBehavior"
                )
            })
            .cloned()
            .collect::<Vec<_>>();
        assert!(unexpected.is_empty(), "{unexpected:?}");

        client
            .command_with_session(None, "Hermes.ping", json!({}))
            .await
            .unwrap();
        let recorded = commands.lock().await.clone();
        assert!(
            !recorded
                .iter()
                .any(|method| method == "Target.createTarget")
        );
        assert_eq!(recorded.last().map(String::as_str), Some("Hermes.ping"));
        client.close().await.unwrap();
        server_task.abort();
    }

    #[derive(Clone, Copy)]
    enum CreateTargetFailure {
        Timeout,
        Disconnect,
        /// The first `createTarget` replies normally; later ones reply only
        /// after a delay, so a sibling `open_tab` can be cancelled mid-await
        /// and the late reply exercises the orphan-target reap path.
        Delayed,
        /// Every `createTarget` replies normally, but `attachToTarget` replies
        /// only after a delay, so an `open_tab` can be cancelled while the
        /// created target is waiting to attach.
        AttachDelayed,
    }

    #[derive(Clone)]
    struct RecoveryServerState {
        socket_url: String,
        failure: CreateTargetFailure,
        commands: Arc<Mutex<Vec<Value>>>,
        targets: Arc<Mutex<Vec<Value>>>,
        create_target_seen: Arc<tokio::sync::Notify>,
        attach_target_count: Arc<AtomicU64>,
        create_target_count: Arc<AtomicU64>,
    }

    struct RecoveryServer {
        endpoint: String,
        state: RecoveryServerState,
        task: tokio::task::JoinHandle<()>,
    }

    impl RecoveryServer {
        async fn start(failure: CreateTargetFailure) -> Self {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let state = RecoveryServerState {
                socket_url: format!("ws://{address}/devtools/browser/hermes"),
                failure,
                commands: Arc::new(Mutex::new(Vec::new())),
                targets: Arc::new(Mutex::new(Vec::new())),
                create_target_seen: Arc::new(tokio::sync::Notify::new()),
                attach_target_count: Arc::new(AtomicU64::new(0)),
                create_target_count: Arc::new(AtomicU64::new(0)),
            };
            let app = axum::Router::new()
                .route("/json/version", axum::routing::get(recovery_server_version))
                .route(
                    "/devtools/browser/hermes",
                    axum::routing::get(recovery_server_upgrade),
                )
                .with_state(state.clone());
            let task = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            Self {
                endpoint: format!("http://{address}"),
                state,
                task,
            }
        }

        fn config(&self) -> CdpConfig {
            let mut config = CdpConfig::new(self.endpoint.clone());
            config.timeout = Duration::from_secs(1);
            config
        }

        async fn commands(&self) -> Vec<Value> {
            self.state.commands.lock().await.clone()
        }
    }

    impl Drop for RecoveryServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    async fn recovery_server_version(
        axum::extract::State(state): axum::extract::State<RecoveryServerState>,
    ) -> axum::Json<Value> {
        axum::Json(json!({
            "Browser": "HermesRecoveryMock/1.0",
            "Protocol-Version": "1.3",
            "webSocketDebuggerUrl": state.socket_url,
        }))
    }

    async fn recovery_server_upgrade(
        axum::extract::State(state): axum::extract::State<RecoveryServerState>,
        websocket: axum::extract::ws::WebSocketUpgrade,
    ) -> impl axum::response::IntoResponse {
        websocket.on_upgrade(move |socket| serve_recovery_socket(socket, state))
    }

    async fn serve_recovery_socket(
        mut socket: axum::extract::ws::WebSocket,
        state: RecoveryServerState,
    ) {
        use axum::extract::ws::Message as WsMessage;

        while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
            let request: Value = serde_json::from_str(&text).unwrap();
            let id = request["id"].as_u64().unwrap();
            let method = request["method"].as_str().unwrap().to_owned();
            state.commands.lock().await.push(request.clone());
            // A method whose reply never arrives lets tests cancel an in-flight
            // command and leave a recorded cancellation behind.
            if method == "Hermes.never" {
                continue;
            }
            let mut create_target_result: Option<Value> = None;
            let mut delay_reply = false;
            if method == "Target.attachToTarget" {
                state.attach_target_count.fetch_add(1, Ordering::SeqCst);
                if matches!(state.failure, CreateTargetFailure::AttachDelayed) {
                    delay_reply = true;
                }
            }
            if method == "Target.createTarget" {
                let sequence = state.create_target_count.fetch_add(1, Ordering::SeqCst);
                let target_id = if sequence == 0 {
                    "orphan-1".to_owned()
                } else {
                    format!("target-{sequence}")
                };
                state.targets.lock().await.push(json!({
                    "targetId": target_id,
                    "browserContextId": "ctx-1",
                    "type": "page",
                }));
                state.create_target_seen.notify_one();
                create_target_result = Some(json!({"targetId": target_id}));
                if sequence == 0 {
                    match state.failure {
                        CreateTargetFailure::Timeout => continue,
                        CreateTargetFailure::Disconnect => {
                            let _ = socket.send(WsMessage::Close(None)).await;
                            return;
                        }
                        CreateTargetFailure::Delayed | CreateTargetFailure::AttachDelayed => {}
                    }
                } else if matches!(state.failure, CreateTargetFailure::Delayed) {
                    // Reply only after the caller had time to be cancelled
                    // mid-await, so the late reply exercises the reap path.
                    delay_reply = true;
                }
            }
            let result = match method.as_str() {
                "Target.createBrowserContext" => json!({"browserContextId": "ctx-1"}),
                "Target.getTargets" => {
                    json!({"targetInfos": state.targets.lock().await.clone()})
                }
                "Target.createTarget" => {
                    create_target_result.unwrap_or_else(|| json!({"targetId": "target-1"}))
                }
                "Target.attachToTarget" => json!({"sessionId": format!("sid-{id}")}),
                "Target.closeTarget" => {
                    let target_id = request["params"]["targetId"].as_str().unwrap();
                    state
                        .targets
                        .lock()
                        .await
                        .retain(|info| info["targetId"].as_str() != Some(target_id));
                    json!({"success": true})
                }
                _ => json!({}),
            };
            if delay_reply {
                tokio::time::sleep(Duration::from_millis(300)).await;
            }
            let response = json!({"id": id, "result": result});
            if socket
                .send(WsMessage::Text(response.to_string().into()))
                .await
                .is_err()
            {
                break;
            }
        }
    }

    #[tokio::test]
    async fn concurrent_fresh_opens_reclaim_creator_target_after_timeout() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let registry = Arc::new(BrowserContextRegistry::default());
        let first = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("fresh-session", &config, &policy, None)
                    .await
            })
        };
        server.state.create_target_seen.notified().await;

        let second = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("fresh-session", &config, &policy, None)
                    .await
            })
        };
        timeout(Duration::from_millis(500), async {
            loop {
                let sibling_reserved = {
                    let contexts = registry.contexts.lock().unwrap();
                    contexts
                        .get("fresh-session")
                        .is_some_and(|context| context.lock_state().active_tabs == 2)
                };
                if sibling_reserved {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .unwrap();

        let Err(first_error) = first.await.unwrap() else {
            panic!("first open unexpectedly succeeded");
        };
        assert!(
            matches!(first_error, HermesError::Timeout(_)),
            "{first_error}"
        );
        let commands = server.commands().await;
        assert_eq!(
            commands
                .iter()
                .filter(|command| command["method"] == "Target.createBrowserContext")
                .count(),
            1,
            "the sibling must reserve the creator's context: {commands:?}"
        );
        assert!(
            commands.iter().any(|command| {
                command["method"] == "Target.closeTarget"
                    && command["params"]["targetId"] == "orphan-1"
            }),
            "the creator's uncertain target was not reclaimed: {commands:?}"
        );
        drop(second.await.unwrap());
    }

    #[tokio::test]
    async fn cancelled_open_tab_releases_the_tab_reservation() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let registry = Arc::new(BrowserContextRegistry::default());
        let task = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("cancel-session", &config, &policy, None)
                    .await
            })
        };
        server.state.create_target_seen.notified().await;
        let context = {
            let contexts = registry.contexts.lock().unwrap();
            contexts.get("cancel-session").cloned()
        }
        .expect("reserved context must be registered before target creation");

        // Dropping the mid-await future disarms nothing: the armed reservation
        // guard must release the tab on drop without waiting for the reply
        // that never arrives.
        task.abort();
        timeout(Duration::from_secs(2), async {
            while context.lock_state().active_tabs != 0 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("tab reservation must be released after cancellation");
        assert_eq!(context.lock_state().active_tabs, 0);
        let registered = {
            let contexts = registry.contexts.lock().unwrap();
            contexts.get("cancel-session").cloned()
        };
        assert!(
            registered.is_none(),
            "the disposed context must leave the registry"
        );

        // The aborted task either reports cancellation or, if the mock's
        // configured timeout won the race, the expected command timeout.
        match task.await {
            Err(join_error) => assert!(join_error.is_cancelled(), "{join_error}"),
            Ok(Err(HermesError::Timeout(_))) => {}
            Ok(Err(error)) => panic!("unexpected open_tab error: {error}"),
            Ok(Ok(_)) => panic!("open_tab must not succeed against a server that never replies"),
        }
    }

    #[tokio::test]
    async fn cancelled_sibling_open_tab_reaps_the_late_created_target() {
        let server = RecoveryServer::start(CreateTargetFailure::Delayed).await;
        let registry = Arc::new(BrowserContextRegistry::default());
        let config = server.config();
        let policy = BrowserUrlPolicy::new();

        // The first tab opens successfully and keeps the shared context active.
        let first = registry
            .open_tab("sibling-session", &config, &policy, None)
            .await
            .expect("the first tab must open against the delayed-reply mock");
        let context = {
            let contexts = registry.contexts.lock().unwrap();
            contexts.get("sibling-session").cloned()
        }
        .expect("the context must be registered");
        assert_eq!(context.lock_state().active_tabs, 1);

        // The sibling open reserves a second tab on the same context; its
        // createTarget reply is delayed by the mock.
        let second = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("sibling-session", &config, &policy, None)
                    .await
            })
        };
        timeout(Duration::from_secs(2), async {
            while server.state.create_target_count.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the sibling createTarget must reach the server");
        assert_eq!(context.lock_state().active_tabs, 2);

        // Cancel the sibling mid-await: the reservation is released but the
        // context stays alive for the first tab.
        second.abort();
        timeout(Duration::from_secs(2), async {
            while context.lock_state().active_tabs != 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("cancellation must release the sibling tab reservation");
        assert_eq!(context.lock_state().active_tabs, 1);

        // The delayed createTarget reply arrives after cancellation and must be
        // reaped with Target.closeTarget, leaving zero orphaned targets.
        timeout(Duration::from_secs(3), async {
            loop {
                let commands = server.commands().await;
                if commands.iter().any(|command| {
                    command["method"] == "Target.closeTarget"
                        && command["params"]["targetId"] == "target-1"
                }) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the late createTarget reply must be reaped with Target.closeTarget");
        let targets = server.state.targets.lock().await.clone();
        assert!(
            !targets.iter().any(|info| info["targetId"] == "target-1"),
            "no orphan target may remain: {targets:?}"
        );
        assert!(
            targets.iter().any(|info| info["targetId"] == "orphan-1"),
            "the surviving first tab's target must stay: {targets:?}"
        );
        drop(first);
    }

    #[tokio::test]
    async fn cancelled_attach_reaps_created_target_with_sibling_active() {
        let server = RecoveryServer::start(CreateTargetFailure::AttachDelayed).await;
        let registry = Arc::new(BrowserContextRegistry::default());
        let config = server.config();
        let policy = BrowserUrlPolicy::new();

        // The first tab opens successfully and keeps the shared context active.
        let first = registry
            .open_tab("attach-session", &config, &policy, None)
            .await
            .expect("the first tab must open against the delayed-attach mock");
        let context = {
            let contexts = registry.contexts.lock().unwrap();
            contexts.get("attach-session").cloned()
        }
        .expect("the context must be registered");
        assert_eq!(context.lock_state().active_tabs, 1);

        // The sibling target is created successfully, but its attach reply is
        // delayed so the open future can be cancelled mid-attach.
        let second = {
            let registry = Arc::clone(&registry);
            let config = server.config();
            let policy = BrowserUrlPolicy::new();
            tokio::spawn(async move {
                registry
                    .open_tab("attach-session", &config, &policy, None)
                    .await
            })
        };
        timeout(Duration::from_secs(2), async {
            while server.state.attach_target_count.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the sibling attach must reach the server");
        assert_eq!(context.lock_state().active_tabs, 2);

        second.abort();
        timeout(Duration::from_secs(2), async {
            while context.lock_state().active_tabs != 1 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("cancellation must release the sibling tab reservation");
        assert_eq!(context.lock_state().active_tabs, 1);

        // The armed created-target guard must close the target as soon as the
        // attach future is dropped, without waiting for the delayed reply.
        timeout(Duration::from_secs(3), async {
            loop {
                let commands = server.commands().await;
                if commands.iter().any(|command| {
                    command["method"] == "Target.closeTarget"
                        && command["params"]["targetId"] == "target-1"
                }) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("a cancelled attach must reap the created target");
        let targets = server.state.targets.lock().await.clone();
        assert!(
            !targets.iter().any(|info| info["targetId"] == "target-1"),
            "no orphan target may remain: {targets:?}"
        );
        assert!(
            targets.iter().any(|info| info["targetId"] == "orphan-1"),
            "the surviving first tab's target must stay: {targets:?}"
        );
        drop(first);
    }

    #[tokio::test]
    async fn cancelled_create_target_is_reaped_after_non_create_cancellation_table_is_full() {
        let server = RecoveryServer::start(CreateTargetFailure::Delayed).await;
        let policy = BrowserUrlPolicy::new();
        let client = Arc::new(
            CdpClient::connect_browser_with_policy(server.config(), Some(policy))
                .await
                .unwrap(),
        );

        // Saturate the general cancellation table with non-create commands.
        for _ in 0..MAX_IN_FLIGHT_COMMANDS {
            let task = {
                let client = Arc::clone(&client);
                tokio::spawn(async move { client.command("Hermes.never", json!({})).await })
            };
            timeout(Duration::from_secs(2), async {
                while client.shared.pending.lock().unwrap().len() != 1 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("the non-create command must register as pending");
            task.abort();
            timeout(Duration::from_secs(2), async {
                while !client.shared.pending.lock().unwrap().is_empty() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("cancelling must release the pending slot");
            let _ = task.await;
        }
        assert_eq!(
            client.shared.cancelled_commands.lock().unwrap().len(),
            MAX_IN_FLIGHT_COMMANDS
        );

        // The first target opens normally. The second createTarget reply is
        // delayed, so this future is cancelled while it is still in flight.
        let (first_target, _) = create_and_attach_target(&client, "ctx-1", true, true)
            .await
            .unwrap();
        assert_eq!(first_target, "orphan-1");
        let second = {
            let client = Arc::clone(&client);
            tokio::spawn(
                async move { create_and_attach_target(&client, "ctx-1", true, true).await },
            )
        };
        timeout(Duration::from_secs(2), async {
            while server.state.create_target_count.load(Ordering::SeqCst) < 2 {
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
        })
        .await
        .expect("the sibling createTarget must reach the server");
        second.abort();

        // The dedicated target table survives the saturated general table and
        // the late reply still closes the orphaned target.
        timeout(Duration::from_secs(3), async {
            loop {
                let commands = server.commands().await;
                if commands.iter().any(|command| {
                    command["method"] == "Target.closeTarget"
                        && command["params"]["targetId"] == "target-1"
                }) {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the late createTarget reply must still be reaped");
        let targets = server.state.targets.lock().await.clone();
        assert!(
            !targets.iter().any(|info| info["targetId"] == "target-1"),
            "no orphan target may remain: {targets:?}"
        );
        assert_eq!(
            client.shared.cancelled_commands.lock().unwrap().len(),
            MAX_IN_FLIGHT_COMMANDS
        );
    }

    #[tokio::test]
    async fn cancelled_command_future_releases_its_pending_slot() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;
        use tokio::sync::Notify;

        #[derive(Clone, Default)]
        struct ServerState {
            never_seen: Arc<Notify>,
        }

        async fn upgrade(
            State(state): State<ServerState>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            ws.on_upgrade(move |socket| serve(socket, state))
        }

        async fn serve(mut socket: WebSocket, state: ServerState) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap().to_owned();
                if method == "Hermes.never" {
                    state.never_seen.notify_one();
                    continue;
                }
                let reply = json!({"id": id, "result": {"ok": true}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let state = ServerState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(state.clone());
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = CdpConfig::new(format!("http://{address}"));
        config.timeout = Duration::from_secs(30);
        let client = Arc::new(
            CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap(),
        );

        // Cancel far more commands than the in-flight limit: every dropped
        // future must release its pending slot immediately.
        for _ in 0..(MAX_IN_FLIGHT_COMMANDS + 22) {
            let task = {
                let client = Arc::clone(&client);
                tokio::spawn(async move { client.command("Hermes.never", json!({})).await })
            };
            state.never_seen.notified().await;
            timeout(Duration::from_secs(2), async {
                while client.shared.pending.lock().unwrap().len() != 1 {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("the command must register as pending");
            task.abort();
            timeout(Duration::from_secs(2), async {
                while !client.shared.pending.lock().unwrap().is_empty() {
                    tokio::time::sleep(Duration::from_millis(1)).await;
                }
            })
            .await
            .expect("dropping the cancelled future must remove the pending entry");
            let _ = task.await;
        }
        assert!(
            client.shared.cancelled_commands.lock().unwrap().len() <= MAX_IN_FLIGHT_COMMANDS,
            "the cancelled-command table must stay bounded"
        );

        // The pending limit is not exhausted: a live command still succeeds.
        let result = client.command("Hermes.ok", json!({})).await;
        assert!(result.is_ok(), "{result:?}");
        server_task.abort();
    }

    #[tokio::test]
    async fn create_target_peer_disconnect_runs_lost_target_recovery() {
        let server = RecoveryServer::start(CreateTargetFailure::Disconnect).await;
        let client = CdpClient::connect_browser_with_policy(server.config(), None)
            .await
            .unwrap();
        let targets_before = target_snapshot(&client, "ctx-1").await.unwrap();

        let error = create_target_outcome(&client, "ctx-1", Some(&targets_before))
            .await
            .unwrap_err();
        assert!(
            matches!(error, HermesError::Cancelled(_) | HermesError::Protocol(_)),
            "{error}"
        );

        let commands = server.commands().await;
        assert!(
            commands.iter().any(|command| {
                command["method"] == "Target.closeTarget"
                    && command["params"]["targetId"] == "orphan-1"
            }),
            "disconnect skipped lost-target recovery: {commands:?}"
        );
        assert!(server.state.targets.lock().await.is_empty());
    }

    #[test]
    fn pin_websocket_origin_rejects_scheme_downgrade_and_mismatch() {
        let tls_endpoint = Url::parse("https://browser.example.com:9222").unwrap();
        let downgrade = Url::parse("ws://browser.example.com:9222/devtools/browser/1").unwrap();
        let tls_socket = Url::parse("wss://browser.example.com:9222/devtools/browser/1").unwrap();
        assert!(matches!(
            pin_websocket_origin(&tls_endpoint, &downgrade),
            Err(HermesError::Security(_))
        ));
        assert!(pin_websocket_origin(&tls_endpoint, &tls_socket).is_ok());

        let plain_endpoint = Url::parse("http://127.0.0.1:9222").unwrap();
        let upgraded = Url::parse("wss://127.0.0.1:9222/devtools/browser/1").unwrap();
        let plain_socket = Url::parse("ws://127.0.0.1:9222/devtools/browser/1").unwrap();
        assert!(matches!(
            pin_websocket_origin(&plain_endpoint, &upgraded),
            Err(HermesError::Security(_))
        ));
        assert!(pin_websocket_origin(&plain_endpoint, &plain_socket).is_ok());
    }

    type RecordingHandler = Box<dyn Fn(&str, &Value) -> HermesResult<Value> + Send + Sync>;

    struct RecordingTransport {
        handler: RecordingHandler,
        commands: StdMutex<Vec<(String, Value)>>,
    }

    impl RecordingTransport {
        fn new<F>(handler: F) -> Self
        where
            F: Fn(&str, &Value) -> HermesResult<Value> + Send + Sync + 'static,
        {
            Self {
                handler: Box::new(handler),
                commands: StdMutex::new(Vec::new()),
            }
        }

        fn commands(&self) -> Vec<(String, Value)> {
            self.commands.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl CdpTransport for RecordingTransport {
        async fn command(&self, method: &str, params: Value) -> HermesResult<Value> {
            self.commands
                .lock()
                .unwrap()
                .push((method.to_owned(), params.clone()));
            (self.handler)(method, &params)
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }
    }

    #[tokio::test]
    async fn connect_websocket_installs_strict_policy_and_browser_guards() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let socket_url = server.state.socket_url.clone();
        let client = CdpClient::connect_websocket(server.config(), &socket_url)
            .await
            .unwrap();

        let commands = server.commands().await;
        let fetch = commands
            .iter()
            .find(|command| {
                command["method"] == "Fetch.enable" && command.get("sessionId").is_none()
            })
            .unwrap_or_else(|| panic!("missing browser Fetch.enable: {commands:?}"));
        assert_eq!(fetch["params"], fetch_enable_params());
        let auto_attach = commands
            .iter()
            .find(|command| {
                command["method"] == "Target.setAutoAttach" && command.get("sessionId").is_none()
            })
            .unwrap_or_else(|| panic!("missing browser Target.setAutoAttach: {commands:?}"));
        assert_eq!(auto_attach["params"], auto_attach_params());
        let download = commands
            .iter()
            .find(|command| {
                command["method"] == "Browser.setDownloadBehavior"
                    && command.get("sessionId").is_none()
            })
            .unwrap_or_else(|| panic!("missing Browser.setDownloadBehavior: {commands:?}"));
        assert_eq!(download["params"], json!({"behavior": "deny"}));
        assert!(client.shared.url_policy.lock().unwrap().is_some());

        for url in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "data:text/html,hi",
            "chrome://settings",
            "view-source:https://example.test/",
            "http://127.0.0.1:9222/",
            "http://169.254.169.254/latest/meta-data/",
        ] {
            let error = client.navigate(url).await.unwrap_err();
            assert!(matches!(error, HermesError::Security(_)), "{url}: {error}");
        }
        assert!(
            !server
                .commands()
                .await
                .iter()
                .any(|command| command["method"] == "Page.navigate")
        );

        client.navigate("https://8.8.8.8/start").await.unwrap();
        let commands = server.commands().await;
        let navigated = commands
            .iter()
            .find(|command| command["method"] == "Page.navigate")
            .unwrap_or_else(|| panic!("missing Page.navigate: {commands:?}"));
        assert_eq!(navigated["params"]["url"], "https://8.8.8.8/start");

        // A test-local allow-private policy still works without weakening the
        // strict production default installed by connect_websocket.
        let loopback_client = CdpClient::connect_websocket(server.config(), &socket_url)
            .await
            .unwrap()
            .with_url_policy(BrowserUrlPolicy::new_allow_private());
        loopback_client
            .navigate("http://127.0.0.1:9222/")
            .await
            .unwrap();
        assert_eq!(
            server
                .commands()
                .await
                .iter()
                .filter(|command| command["method"] == "Page.navigate")
                .count(),
            2
        );
        client.close().await.unwrap();
        loopback_client.close().await.unwrap();
    }

    #[tokio::test]
    async fn navigate_fails_closed_without_attached_url_policy() {
        let client = CdpClient {
            shared: Arc::new(shared_for_dialog_routing()),
            default_session_id: None,
            owned_target: Mutex::new(None),
        };
        let error = client.navigate("https://8.8.8.8/").await.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error.to_string().contains("no browser URL policy"),
            "{error}"
        );
    }

    #[tokio::test]
    async fn public_command_rejects_privileged_cdp_methods() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let socket_url = server.state.socket_url.clone();
        let client = Arc::new(
            CdpClient::connect_websocket(server.config(), &socket_url)
                .await
                .unwrap(),
        );
        let blocked = [
            ("Fetch.disable", json!({})),
            ("Fetch.enable", fetch_enable_params()),
            ("Page.setDownloadBehavior", json!({"behavior": "allow"})),
            ("Browser.setDownloadBehavior", json!({"behavior": "allow"})),
            ("DOM.setFileInputFiles", json!({"files": []})),
            (
                "Page.setInterceptFileChooserDialog",
                json!({"enabled": false}),
            ),
            ("Page.navigate", json!({"url": "file:///etc/passwd"})),
            ("Page.navigateToHistoryEntry", json!({"entryId": 1})),
            ("Network.getAllCookies", json!({})),
            ("Network.getCookies", json!({})),
            (
                "Network.setCookie",
                json!({"name": "session", "value": "secret", "url": "https://example.test/"}),
            ),
            ("Network.setCookies", json!({"cookies": []})),
            ("Network.deleteCookies", json!({"name": "session"})),
            ("Network.clearBrowserCookies", json!({})),
            ("Storage.getCookies", json!({})),
            ("Storage.setCookies", json!({"cookies": []})),
            ("Storage.clearCookies", json!({})),
            ("Target.createTarget", json!({"url": "about:blank"})),
            ("Target.createBrowserContext", json!({})),
            (
                "Target.attachToTarget",
                json!({"targetId": "t", "flatten": true}),
            ),
            ("Target.attachToBrowserTarget", json!({})),
            ("Target.setAutoAttach", json!({"autoAttach": false})),
            ("Browser.crash", json!({})),
            ("Browser.close", json!({})),
            ("SystemInfo.getInfo", json!({})),
            ("SystemInfo.getProcessInfo", json!({})),
            ("IO.read", json!({"handle": "h"})),
            ("Page.addScriptToEvaluateOnLoad", json!({"source": "0"})),
            ("Page.createIsolatedWorld", json!({"frameId": "frame"})),
            ("Page.captureSnapshot", json!({})),
            ("Input.dispatchDragEvent", json!({"type": "dragEnter"})),
            ("Input.setInterceptDrags", json!({"enabled": true})),
            ("DOM.getFileInfo", json!({"objectId": "node"})),
            ("DOM.setOuterHTML", json!({"nodeId": 1, "outerHTML": "x"})),
            ("DOM.setNodeValue", json!({"nodeId": 1, "value": "x"})),
            (
                "DOM.setAttributeValue",
                json!({"nodeId": 1, "name": "id", "value": "x"}),
            ),
            (
                "Network.loadNetworkResource",
                json!({"url": "https://example.test/"}),
            ),
            ("DOM.setAttributesAsText", json!({"nodeId": 1, "text": "x"})),
            ("DOM.getOuterHTML", json!({"nodeId": 1})),
            ("DOM.getAttributes", json!({"nodeId": 1})),
            ("DOMSnapshot.captureSnapshot", json!({})),
            ("Accessibility.getFullAXTree", json!({})),
            ("Runtime.addBinding", json!({"name": "binding"})),
            ("Runtime.getProperties", json!({"objectId": "object"})),
            ("CSS.setStyleTexts", json!({"edits": []})),
            (
                "CSS.addRule",
                json!({"styleSheetId": "sheet", "ruleText": "x"}),
            ),
            (
                "Network.getResponseBodyForInterception",
                json!({"interceptionId": "id"}),
            ),
            (
                "Network.streamResourceContent",
                json!({"requestId": "request"}),
            ),
        ];
        let baseline = server.commands().await.len();
        for (method, params) in &blocked {
            let error = client.command(method, params.clone()).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{method}: {error}"
            );
        }
        assert_eq!(
            server.commands().await.len(),
            baseline,
            "privileged methods must never reach the CDP peer"
        );

        let registry = Arc::new(BrowserContextRegistry::default());
        let context = Arc::new(CdpBrowserContext {
            session_id: "sess-sec".to_owned(),
            browser_context_id: "ctx-sec".to_owned(),
            client: Arc::clone(&client),
            target_open_lock: Mutex::new(()),
            state: StdMutex::new(ContextState {
                active_tabs: 1,
                disposed: false,
            }),
            registry: Arc::downgrade(&registry),
        });
        let tab = CdpTargetTransport {
            context,
            target_id: "target-sec".to_owned(),
            cdp_session_id: "sid-sec".to_owned(),
            closed: AtomicBool::new(false),
        };
        let error = tab
            .command("Network.getCookies", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let error = tab
            .command("SystemInfo.getInfo", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let error = tab
            .command("Page.navigate", json!({"url": "file:///etc/passwd"}))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let error = tab
            .command("Page.navigate", json!({"url": "https://8.8.8.8/"}))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        let error = tab.navigate("file:///etc/passwd").await.unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert_eq!(server.commands().await.len(), baseline);

        client.command("Page.stopLoading", json!({})).await.unwrap();
        assert_eq!(server.commands().await.len(), baseline + 1);
        client.close().await.unwrap();
    }

    #[tokio::test]
    async fn public_command_cannot_bypass_page_navigation_validation() {
        let server = RecoveryServer::start(CreateTargetFailure::Timeout).await;
        let socket_url = server.state.socket_url.clone();
        let client = CdpClient::connect_websocket(server.config(), &socket_url)
            .await
            .unwrap();
        let baseline = server.commands().await.len();

        for (method, params) in [
            ("Page.navigate", json!({"url": "file:///etc/passwd"})),
            ("Page.navigate", json!({"url": "https://8.8.8.8/"})),
            ("Page.navigateToHistoryEntry", json!({"entryId": 1})),
        ] {
            let error = client.command(method, params).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{method}: {error}"
            );
        }
        assert_eq!(
            server.commands().await.len(),
            baseline,
            "direct Page.navigate commands must never reach the CDP peer"
        );

        // Navigation still works through the validated internal path.
        client.navigate("https://8.8.8.8/start").await.unwrap();
        let commands = server.commands().await;
        assert_eq!(commands.len(), baseline + 1);
        assert_eq!(commands.last().unwrap()["method"], "Page.navigate");
        assert_eq!(
            commands.last().unwrap()["params"]["url"],
            "https://8.8.8.8/start"
        );
        client.close().await.unwrap();
    }

    #[tokio::test]
    async fn dom_snapshot_redacts_secrets_before_truncating_and_slices_in_page() {
        let dom = format!(
            "{} {} {}",
            "a".repeat(39),
            ["sk-", "abcdefghijklmnop"].concat(),
            "b".repeat(39)
        );
        let transport = RecordingTransport::new({
            let dom = dom.clone();
            move |method, _params| match method {
                "Runtime.evaluate" => Ok(json!({
                    "result": {"type": "string", "value": dom.clone()}
                })),
                _ => Ok(json!({})),
            }
        });
        let snapshot = transport.dom_snapshot(45).await.unwrap();
        assert_eq!(snapshot.chars().count(), 45, "{snapshot}");
        assert!(!snapshot.contains("sk-ab"), "{snapshot}");
        assert!(!snapshot.contains("secret"), "{snapshot}");
        let commands = transport.commands();
        let (method, params) = commands.first().expect("missing Runtime.evaluate");
        assert_eq!(method.as_str(), "Runtime.evaluate");
        assert_eq!(params["userGesture"], false);
        let expression = params["expression"].as_str().unwrap();
        assert!(expression.contains("slice(0,557)"), "{expression}");

        let full = transport.dom_snapshot(200).await.unwrap();
        assert_eq!(
            full,
            format!("{} [REDACTED] {}", "a".repeat(39), "b".repeat(39))
        );
    }

    #[tokio::test]
    async fn full_page_screenshot_uses_bounded_clip_and_validates_png_base64() {
        let transport = RecordingTransport::new(|method, _params| match method {
            "Page.getLayoutMetrics" => Ok(json!({
                "contentSize": {"width": 12_000.0, "height": 50_000.0}
            })),
            "Page.captureScreenshot" => Ok(json!({"data": "iVBORw0KGgo="})),
            _ => Ok(json!({})),
        });
        let image = transport.screenshot_png_base64(true).await.unwrap();
        assert_eq!(image, "iVBORw0KGgo=");
        let commands = transport.commands();
        assert_eq!(commands[0].0, "Page.getLayoutMetrics");
        let (method, params) = commands
            .iter()
            .find(|(method, _)| method.as_str() == "Page.captureScreenshot")
            .expect("missing Page.captureScreenshot");
        assert_eq!(method.as_str(), "Page.captureScreenshot");
        assert_eq!(params["captureBeyondViewport"], true);
        assert_eq!(
            params["clip"]["width"].as_f64().unwrap(),
            MAX_SCREENSHOT_CLIP_WIDTH
        );
        assert_eq!(
            params["clip"]["height"].as_f64().unwrap(),
            MAX_SCREENSHOT_CLIP_HEIGHT
        );
        assert_eq!(params["clip"]["scale"].as_f64().unwrap(), 1.0);

        let fallback = RecordingTransport::new(|method, _params| match method {
            "Page.getLayoutMetrics" => Err(HermesError::Protocol("unavailable".to_owned())),
            "Page.captureScreenshot" => Ok(json!({"data": "iVBORw0KGgo="})),
            _ => Ok(json!({})),
        });
        fallback.screenshot_png_base64(true).await.unwrap();
        let fallback_commands = fallback.commands();
        let (_, fallback_params) = fallback_commands
            .iter()
            .find(|(method, _)| method.as_str() == "Page.captureScreenshot")
            .expect("missing fallback Page.captureScreenshot");
        let clip_width = fallback_params["clip"]["width"].as_f64().unwrap();
        let clip_height = fallback_params["clip"]["height"].as_f64().unwrap();
        assert!((1.0..=MAX_SCREENSHOT_CLIP_WIDTH).contains(&clip_width));
        assert!((1.0..=MAX_SCREENSHOT_CLIP_HEIGHT).contains(&clip_height));
        assert_eq!(fallback_params["clip"]["scale"].as_f64().unwrap(), 1.0);

        let non_png = RecordingTransport::new(|method, _params| match method {
            "Page.captureScreenshot" => Ok(json!({"data": "AAAA"})),
            _ => Ok(json!({})),
        });
        let error = non_png.screenshot_png_base64(false).await.unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        for invalid in [
            "AAAA",
            "iVBORw0KGgo",
            "iVBORw0KGgo=!!!!",
            "AAAA====",
            "not base64!",
        ] {
            assert!(
                validate_screenshot_png_base64(invalid).is_err(),
                "{invalid}"
            );
        }
        assert!(validate_screenshot_png_base64("iVBORw0KGgo=").is_ok());
    }

    #[tokio::test]
    async fn permit_exhaustion_fails_closed_paused_fetch_and_avoids_attached_session_leak() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        type Log = Arc<Mutex<Vec<Value>>>;

        async fn upgrade(State(log): State<Log>, ws: WebSocketUpgrade) -> impl IntoResponse {
            ws.on_upgrade(move |socket| serve(socket, log))
        }

        async fn serve(mut socket: WebSocket, log: Log) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap_or_default().to_owned();
                log.lock().await.push(request.clone());
                if method == "Hermes.emitFetch" {
                    let event = json!({
                        "method": "Fetch.requestPaused",
                        "sessionId": "paused-session",
                        "params": {
                            "requestId": "paused-req",
                            "request": {"url": "https://8.8.8.8/allowed", "method": "GET"},
                        },
                    });
                    if socket
                        .send(WsMessage::Text(event.to_string().into()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                if method == "Hermes.emitAttach" {
                    let event = json!({
                        "method": "Target.attachedToTarget",
                        "sessionId": "parent-session",
                        "params": {"sessionId": "child-session", "waitingForDebugger": true},
                    });
                    if socket
                        .send(WsMessage::Text(event.to_string().into()))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                let reply = json!({"id": id, "result": {}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let log: Log = Arc::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(Arc::clone(&log));
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = CdpConfig::new(format!("http://{address}"));
        config.timeout = Duration::from_secs(2);
        let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
            .await
            .unwrap();

        let permits = Arc::clone(&client.shared.event_task_permits);
        let mut held = Vec::new();
        while let Ok(permit) = Arc::clone(&permits).try_acquire_owned() {
            held.push(permit);
        }
        assert_eq!(held.len(), MAX_CONCURRENT_EVENT_TASKS);

        client.command("Hermes.emitFetch", json!({})).await.unwrap();
        let attach_error = client
            .command("Hermes.emitAttach", json!({}))
            .await
            .unwrap_err();
        assert!(
            matches!(
                attach_error,
                HermesError::Cancelled(_) | HermesError::Protocol(_)
            ),
            "permit exhaustion must terminate the connection: {attach_error}"
        );
        assert!(client.is_closed());

        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let has_fail = log.lock().await.iter().any(|request| {
                    request["method"] == "Fetch.failRequest"
                        && request["params"]["requestId"] == "paused-req"
                        && request["params"]["errorReason"] == "BlockedByClient"
                        && request["sessionId"] == "paused-session"
                });
                if has_fail {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();
        assert!(
            client.shared.attached_sessions.lock().unwrap().is_empty(),
            "permit exhaustion must terminate and clear attached-session tracking"
        );

        drop(held);
        assert!(queue_target_attached_event(
            &client.shared,
            "child-2".to_owned(),
            Some("parent-2".to_owned()),
            None,
        ));
        tokio::time::timeout(Duration::from_secs(1), async {
            loop {
                let present = client
                    .shared
                    .attached_sessions
                    .lock()
                    .unwrap()
                    .get("parent-2")
                    .is_some_and(|children| children.contains("child-2"));
                if present {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        client.close().await.unwrap();
        server_task.abort();
    }

    #[test]
    fn cdp_target_redacts_title_and_url_on_serde_roundtrip() {
        let target: CdpTarget = serde_json::from_value(json!({
            "id": "target-1",
            "type": "page",
            "title": "Signed in with password=hunter2secret https://alice:top_secret_pw@example.test/private?token=tok_leak_99#frag",
            "url": "https://alice:top_secret_pw@example.test/private?token=tok_leak_99#frag",
            "webSocketDebuggerUrl": "ws://127.0.0.1:9222/devtools/page/1"
        }))
        .unwrap();
        assert!(target.title.contains("[REDACTED]"), "{}", target.title);
        assert!(
            target.title.contains("https://example.test/private"),
            "{}",
            target.title
        );
        assert_eq!(target.url, "https://example.test/private");
        let rendered = serde_json::to_string(&target).unwrap();
        for secret in ["hunter2secret", "top_secret_pw", "tok_leak_99"] {
            assert!(!rendered.contains(secret), "{secret}: {rendered}");
        }
    }

    #[test]
    fn cdp_target_redacts_web_socket_debugger_url_on_serde_and_debug() {
        let raw = "ws://alice:top_secret_pw@example.test:9222/devtools/sk-abcdefghijklmnop?token=tok_leak_99#frag";
        let target: CdpTarget = serde_json::from_value(json!({
            "id": "target-1",
            "type": "page",
            "title": "Page",
            "url": "https://example.test/",
            "webSocketDebuggerUrl": raw
        }))
        .unwrap();
        // Ingress deserialization already redacts: the retained value never
        // carries credentials, paths, query strings, fragments, or secret
        // shapes.
        assert_eq!(
            target.web_socket_debugger_url.as_deref(),
            Some("ws://example.test:9222/")
        );

        let rendered = serde_json::to_string(&target).unwrap();
        let debug = format!("{target:?}");
        for secret in [
            "alice",
            "top_secret_pw",
            "tok_leak_99",
            "sk-abcdefghijklmnop",
            "#frag",
        ] {
            assert!(!rendered.contains(secret), "{secret}: {rendered}");
            assert!(!debug.contains(secret), "{secret}: {debug}");
        }
        assert!(
            !rendered.contains("/devtools/"),
            "the debugger path must be stripped: {rendered}"
        );
        assert!(rendered.contains("ws://example.test:9222/"), "{rendered}");
        assert!(debug.contains("ws://example.test:9222/"), "{debug}");

        let without_url: CdpTarget = serde_json::from_value(json!({
            "id": "target-2",
            "type": "page"
        }))
        .unwrap();
        assert!(without_url.web_socket_debugger_url.is_none());
        let rendered = serde_json::to_string(&without_url).unwrap();
        assert!(
            rendered.contains("\"webSocketDebuggerUrl\":null"),
            "{rendered}"
        );
    }

    #[test]
    fn web_socket_debugger_url_redaction_fails_closed_on_foreign_and_malformed_schemes() {
        // Any non-ws/wss scheme and any string without a recognized
        // WebSocket scheme is redacted wholesale.
        for raw in [
            "ftp://alice:hunter2secret@host/path?x=1",
            "http://alice:hunter2secret@127.0.0.1:9222/devtools/page/1",
            "https://host/devtools/page/1",
            "file:///etc/passwd",
            "gopher://host:7070/x",
            "not a debugger url",
            "://missing-scheme/path",
            "ws-missing-authority",
            "ftp://host/path",
        ] {
            let rendered = redact_web_socket_debugger_url(raw);
            assert_eq!(rendered, "[REDACTED]", "{raw}: {rendered}");
        }

        // Valid ws/wss URLs keep only a sanitized origin with userinfo,
        // path, query, and fragment stripped: the `/devtools/page/<uuid>`
        // path is a per-target capability token and is never retained.
        for (raw, expected) in [
            (
                "ws://alice:top_secret_pw@example.test:9222/devtools/page/1?token=tok_leak_99#f",
                "ws://example.test:9222/",
            ),
            (
                "wss://example.test/devtools/browser/abc",
                "wss://example.test/",
            ),
            (
                "ws://example.test:9222/devtools/page/6f2c1a4e-9d3b-4c8a-b7e5-1a2b3c4d5e6f",
                "ws://example.test:9222/",
            ),
            ("wss://example.test", "wss://example.test/"),
        ] {
            let rendered = redact_web_socket_debugger_url(raw);
            assert_eq!(rendered, expected, "{raw}: {rendered}");
        }

        // A ws/wss URL too malformed to parse still loses its userinfo,
        // path, query, and fragment. When userinfo and a path separator are
        // both present the `@` is ambiguous, so the whole URL is redacted
        // rather than risking a path capability leak.
        let rendered = redact_web_socket_debugger_url("ws://alice:top_secret_pw@ho st/p?q=1#f");
        assert_eq!(rendered, "ws://[REDACTED_URL]");
        assert!(!rendered.contains("top_secret_pw"), "{rendered}");
        // Without userinfo the path is still truncated at its first `/`,
        // which never aliases the scheme slashes already split off.
        let rendered = redact_web_socket_debugger_url("ws://ho st/devtools/page/1?q=1");
        assert_eq!(rendered, "ws://ho st");
        // WHATWG parsing treats `\` as a path separator for special
        // schemes like ws/wss, so a backslash-delimited debugger path and
        // its target token are stripped just like a slash-delimited one.
        let rendered = redact_web_socket_debugger_url("ws://ho st\\devtools\\page\\target-123");
        assert_eq!(rendered, "ws://ho st");
        assert!(!rendered.contains("devtools"), "{rendered}");
        assert!(!rendered.contains("target-123"), "{rendered}");
        let rendered = redact_web_socket_debugger_url(
            "wss://user:pass@ho st\\devtools\\browser\\secret-id?k=v",
        );
        assert_eq!(rendered, "wss://[REDACTED_URL]");
        assert!(!rendered.contains("user:pass"), "{rendered}");
        assert!(!rendered.contains("devtools"), "{rendered}");
        assert!(!rendered.contains("secret-id"), "{rendered}");
        assert!(!rendered.contains("k=v"), "{rendered}");
    }

    #[tokio::test]
    async fn dom_snapshot_untruncated_slices_in_page_and_enforces_raw_cap() {
        let transport = RecordingTransport::new(|method, _params| match method {
            "Runtime.evaluate" => Ok(json!({
                "result": {"type": "string", "value": "x".repeat(32)}
            })),
            _ => Ok(json!({})),
        });
        let html = dom_snapshot_untruncated(&transport, 45, 1_024)
            .await
            .unwrap();
        assert_eq!(html.len(), 32);
        let commands = transport.commands();
        let (method, params) = commands.first().expect("missing Runtime.evaluate");
        assert_eq!(method.as_str(), "Runtime.evaluate");
        assert_eq!(params["userGesture"], false);
        let expression = params["expression"].as_str().unwrap();
        assert!(
            expression.contains("document.documentElement.outerHTML"),
            "{expression}"
        );
        assert!(expression.contains("slice(0,557)"), "{expression}");

        let clamped = RecordingTransport::new(|method, _params| match method {
            "Runtime.evaluate" => Ok(json!({
                "result": {"type": "string", "value": "x".repeat(32)}
            })),
            _ => Ok(json!({})),
        });
        dom_snapshot_untruncated(&clamped, MAX_DOM_SNAPSHOT_CHARS + 50, 1_024)
            .await
            .unwrap();
        let clamped_commands = clamped.commands();
        let expression = clamped_commands
            .first()
            .expect("missing Runtime.evaluate")
            .1["expression"]
            .as_str()
            .unwrap()
            .to_owned();
        let expected_limit = MAX_DOM_SNAPSHOT_CHARS + DOM_SNAPSHOT_SLICE_HEADROOM;
        let expected_slice = format!("slice(0,{expected_limit})");
        assert!(expression.contains(expected_slice.as_str()), "{expression}");

        let oversized = RecordingTransport::new(|method, _params| match method {
            "Runtime.evaluate" => Ok(json!({
                "result": {"type": "string", "value": "x".repeat(65)}
            })),
            _ => Ok(json!({})),
        });
        let error = dom_snapshot_untruncated(&oversized, 1, 64)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(error.to_string().contains("pre-redaction cap"), "{error}");
    }

    #[tokio::test]
    async fn fetch_fail_fallback_is_bounded_and_closes_connection_under_flood() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        type Log = Arc<Mutex<Vec<Value>>>;

        async fn upgrade(State(log): State<Log>, ws: WebSocketUpgrade) -> impl IntoResponse {
            ws.on_upgrade(move |socket| serve(socket, log))
        }

        async fn serve(mut socket: WebSocket, log: Log) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap_or_default().to_owned();
                log.lock().await.push(request.clone());
                if method == "Hermes.emitFetchFlood" {
                    for index in 0..=MAX_FETCH_FAIL_FALLBACK_TASKS {
                        let event = json!({
                            "method": "Fetch.requestPaused",
                            "sessionId": "paused-session",
                            "params": {
                                "requestId": format!("flood-{index}"),
                                "request": {
                                    "url": "https://8.8.8.8/allowed",
                                    "method": "GET",
                                },
                            },
                        });
                        if socket
                            .send(WsMessage::Text(event.to_string().into()))
                            .await
                            .is_err()
                        {
                            return;
                        }
                    }
                }
                if method == "Fetch.failRequest" {
                    // Keep the fallback task's response pending so its bounded
                    // permit stays occupied during the flood.
                    continue;
                }
                let reply = json!({"id": id, "result": {}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        let log: Log = Arc::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(Arc::clone(&log));
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = CdpConfig::new(format!("http://{address}"));
        config.timeout = Duration::from_secs(2);
        let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
            .await
            .unwrap();

        let permits = Arc::clone(&client.shared.event_task_permits);
        let mut held = Vec::new();
        while let Ok(permit) = Arc::clone(&permits).try_acquire_owned() {
            held.push(permit);
        }
        assert_eq!(held.len(), MAX_CONCURRENT_EVENT_TASKS);
        assert_eq!(
            client
                .shared
                .fetch_fail_fallback_permits
                .available_permits(),
            MAX_FETCH_FAIL_FALLBACK_TASKS
        );

        let result = client.command("Hermes.emitFetchFlood", json!({})).await;
        assert!(
            result.is_err(),
            "fallback capacity exhaustion must fail the in-flight command: {result:?}"
        );
        assert!(
            client.is_closed(),
            "fallback capacity exhaustion must close the CDP connection"
        );

        tokio::time::timeout(Duration::from_secs(3), async {
            loop {
                if client
                    .shared
                    .fetch_fail_fallback_permits
                    .available_permits()
                    == MAX_FETCH_FAIL_FALLBACK_TASKS
                {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("bounded fallback tasks must release permits after connection close");

        let fail_count = log
            .lock()
            .await
            .iter()
            .filter(|request| request["method"] == "Fetch.failRequest")
            .count();
        assert!(
            fail_count <= MAX_FETCH_FAIL_FALLBACK_TASKS,
            "unbounded fallback tasks escaped the cap: {fail_count}"
        );

        drop(held);
        client.close().await.unwrap();
        server_task.abort();
    }

    #[tokio::test]
    async fn websocket_security_setup_failures_fail_closed() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        type Methods = Arc<Mutex<Vec<String>>>;

        async fn upgrade(
            State((failing, methods)): State<(String, Methods)>,
            ws: WebSocketUpgrade,
        ) -> impl IntoResponse {
            ws.on_upgrade(move |socket| serve(socket, failing, methods))
        }

        async fn serve(mut socket: WebSocket, failing: String, methods: Methods) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap().to_owned();
                methods.lock().await.push(method.clone());
                let response = if method == failing {
                    json!({"id": id, "error": {"code": -32601, "message": "denied"}})
                } else {
                    json!({"id": id, "result": {}})
                };
                if socket
                    .send(WsMessage::Text(response.to_string().into()))
                    .await
                    .is_err()
                {
                    break;
                }
            }
        }

        for failing in ["Target.setAutoAttach", "Browser.setDownloadBehavior"] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let methods: Methods = Arc::default();
            let app = Router::new()
                .route("/ws", get(upgrade))
                .with_state((failing.to_owned(), Arc::clone(&methods)));
            let server_task = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });
            let mut config = CdpConfig::new(format!("http://{address}"));
            config.timeout = Duration::from_millis(200);
            let error = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{failing}: {error}"
            );
            let recorded = methods.lock().await.clone();
            assert!(recorded.contains(&failing.to_owned()), "{recorded:?}");
            server_task.abort();
        }
    }

    #[tokio::test]
    async fn dialog_events_redact_message_prompt_and_url_credentials() {
        let raw = json!({
            "method": "Page.javascriptDialogOpening",
            "sessionId": "dialog-session",
            "params": {
                "type": "prompt",
                "message": "password=hunter2secret sk-abcdefghijklmnop",
                "defaultPrompt": "Bearer abcdefghijklmnop",
                "url": "https://alice:top_secret_pw@example.test/private?token=tok_leak_99#frag"
            }
        });
        let parsed = parse_socket_message(&raw.to_string()).unwrap();
        let SocketMessage::Event(InboundMessage::DialogOpened(opened)) = parsed else {
            panic!("unexpected parsed message: {parsed:?}");
        };
        assert!(
            !opened.message.contains("hunter2secret"),
            "{}",
            opened.message
        );
        assert!(!opened.message.contains("sk-abcdef"), "{}", opened.message);
        assert!(
            !opened.default_prompt.contains("abcdefghijklmnop"),
            "{}",
            opened.default_prompt
        );
        assert_eq!(opened.url, "https://example.test/private");

        let shared = shared_for_dialog_routing();
        *shared.default_session_id.lock().unwrap() = Some("dialog-session".to_owned());
        assert_eq!(shared.record_dialog_opening(opened), None);
        let pending = shared.pending_dialogs();
        assert_eq!(pending.len(), 1, "{pending:?}");
        assert!(
            !pending[0].message.contains("hunter2secret"),
            "{}",
            pending[0].message
        );
        assert!(
            !pending[0].default_prompt.contains("abcdefghijklmnop"),
            "{}",
            pending[0].default_prompt
        );
        assert_eq!(pending[0].url, "https://example.test/private");
    }

    #[tokio::test]
    async fn evaluate_js_redacts_nested_strings_and_preserves_other_values() {
        let secret = "sk-abcdefghijklmnop";
        let transport = RecordingTransport::new(move |method, params| {
            assert_eq!(method, "Runtime.evaluate");
            let value = match params["expression"].as_str().unwrap() {
                "secret" => json!(secret),
                "nested" => json!({
                    "token": secret,
                    "array": [secret, {"message": format!("prefix {secret} suffix")}],
                    "count": 7,
                    "enabled": true,
                    "none": null,
                }),
                _ => json!({"text": "ordinary text", "items": [1, false, null]}),
            };
            Ok(json!({"result": {"type": "object", "value": value}}))
        });

        let direct = transport.evaluate_js("secret").await.unwrap();
        assert_eq!(direct["result"]["value"], "[REDACTED]");
        let nested = transport.evaluate_js("nested").await.unwrap();
        assert_eq!(
            nested["result"]["value"],
            json!({
                "token": "[REDACTED]",
                "array": ["[REDACTED]", {"message": "prefix [REDACTED] suffix"}],
                "count": 7,
                "enabled": true,
                "none": null,
            })
        );
        let plain = transport.evaluate_js("plain").await.unwrap();
        assert_eq!(
            plain["result"]["value"],
            json!({"text": "ordinary text", "items": [1, false, null]})
        );
    }

    #[tokio::test]
    async fn evaluate_js_keeps_user_gesture_false_and_selector_errors_are_redacted() {
        let transport = RecordingTransport::new(|method, params| {
            if method != "Runtime.evaluate" {
                return Ok(json!({}));
            }
            if params["expression"]
                .as_str()
                .is_some_and(|expression| expression.contains("document.querySelector"))
            {
                Ok(json!({"result": {"type": "object", "value": null}}))
            } else {
                Ok(json!({"result": {"type": "number", "value": 42}}))
            }
        });
        let value = transport.evaluate_js("40 + 2").await.unwrap();
        assert_eq!(value["result"]["value"], 42);
        let commands = transport.commands();
        assert_eq!(commands[0].0, "Runtime.evaluate");
        assert_eq!(commands[0].1["userGesture"], false);

        let error = transport
            .click_selector("#token=sk-abcdefghijklmnop")
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(!rendered.contains("sk-abcdefghijklmnop"), "{rendered}");
    }

    #[test]
    fn redirect_url_extraction_is_scoped_to_3xx_location_headers() {
        // Non-3xx responses and 3xx responses without headers contribute no
        // redirect targets.
        assert_eq!(
            extract_redirect_urls(
                &json!({
                    "responseStatusCode": 200,
                    "responseHeaders": [{"name": "Location", "value": "https://8.8.8.8/next"}],
                }),
                Some("https://8.8.8.8/hop"),
            ),
            Vec::<String>::new()
        );
        assert_eq!(
            extract_redirect_urls(
                &json!({"responseStatusCode": 302}),
                Some("https://8.8.8.8/hop")
            ),
            Vec::<String>::new()
        );

        // An absolute Location is kept as-is, a relative Location resolves
        // against the paused request URL, and the header name matches
        // case-insensitively.
        let redirected = |value: &str| {
            json!({
                "responseStatusCode": 302,
                "responseHeaders": [{"name": "lOcAtIoN", "value": value}],
            })
        };
        assert_eq!(
            extract_redirect_urls(
                &redirected("http://169.254.169.254/latest"),
                Some("https://8.8.8.8/hop"),
            ),
            vec!["http://169.254.169.254/latest".to_owned()]
        );
        assert_eq!(
            extract_redirect_urls(&redirected("/next"), Some("https://8.8.8.8/hop")),
            vec!["https://8.8.8.8/next".to_owned()]
        );
        // Without a parsable request URL a relative Location is carried raw so
        // the caller still validates it fail-closed.
        assert_eq!(
            extract_redirect_urls(&redirected("/next"), None),
            vec!["/next".to_owned()]
        );

        // Every Location header is collected in order; other headers and empty
        // values are skipped.
        assert_eq!(
            extract_redirect_urls(
                &json!({
                    "responseStatusCode": 307,
                    "responseHeaders": [
                        {"name": "Content-Type", "value": "text/html"},
                        {"name": "Location", "value": ""},
                        {"name": "Location", "value": "/a"},
                        {"name": "location", "value": "b"},
                    ],
                }),
                Some("https://8.8.8.8/hop"),
            ),
            vec![
                "https://8.8.8.8/a".to_owned(),
                "https://8.8.8.8/b".to_owned()
            ]
        );
    }

    #[test]
    fn inbound_message_bounds_fail_closed_above_the_configured_limit() {
        assert!(ensure_bounded(0, 4).is_ok());
        assert!(ensure_bounded(4, 4).is_ok());
        let error = ensure_bounded(5, 4).unwrap_err();
        assert!(matches!(error, HermesError::Protocol(_)), "{error}");
        assert!(
            error.to_string().contains("exceeds 4-byte limit"),
            "{error}"
        );
    }

    #[test]
    fn attached_child_session_cap_refuses_only_new_children() {
        let shared = shared_for_dialog_routing();
        for index in 0..MAX_CHILD_SESSIONS_PER_TARGET {
            shared.record_attached_session(Some("parent"), &format!("child-{index}"));
        }
        // Re-recording an already-tracked child keeps it tracked without
        // growth.
        shared.record_attached_session(Some("parent"), "child-0");
        {
            let sessions = shared.attached_sessions.lock().unwrap();
            let children = sessions.get("parent").unwrap();
            assert_eq!(children.len(), MAX_CHILD_SESSIONS_PER_TARGET);
            assert!(children.contains("child-0"));
        }
        // A new child beyond the cap is refused instead of evicting a tracked
        // sibling, so dialog routing for live children stays exact.
        shared.record_attached_session(Some("parent"), "child-overflow");
        {
            let sessions = shared.attached_sessions.lock().unwrap();
            let children = sessions.get("parent").unwrap();
            assert_eq!(children.len(), MAX_CHILD_SESSIONS_PER_TARGET);
            assert!(!children.contains("child-overflow"));
        }
        // The cap is per parent: a second parent still tracks its own child.
        shared.record_attached_session(Some("parent-2"), "child-a");
        let sessions = shared.attached_sessions.lock().unwrap();
        assert!(
            sessions
                .get("parent-2")
                .is_some_and(|children| children.contains("child-a"))
        );
    }

    #[tokio::test]
    #[allow(clippy::too_many_lines)]
    async fn in_flight_command_cap_fails_closed_and_recovers_after_drain() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        #[derive(Clone, Default)]
        struct HangState {
            commands: Arc<Mutex<Vec<String>>>,
            release: Arc<tokio::sync::Notify>,
        }

        async fn upgrade(
            State(state): State<HangState>,
            websocket: WebSocketUpgrade,
        ) -> impl IntoResponse {
            websocket.on_upgrade(move |socket| serve(socket, state))
        }

        async fn serve(mut socket: WebSocket, state: HangState) {
            let mut hung: Vec<u64> = Vec::new();
            loop {
                let inbound;
                tokio::select! {
                    () = state.release.notified() => {
                        for id in std::mem::take(&mut hung) {
                            let reply = json!({"id": id, "result": {}});
                            if socket
                                .send(WsMessage::Text(reply.to_string().into()))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                        continue;
                    }
                    received = socket.next() => {
                        let Some(Ok(WsMessage::Text(text))) = received else {
                            return;
                        };
                        inbound = text;
                    }
                }
                let Ok(request) = serde_json::from_str::<Value>(&inbound) else {
                    continue;
                };
                let Some(id) = request["id"].as_u64() else {
                    continue;
                };
                let method = request["method"].as_str().unwrap_or_default().to_owned();
                state.commands.lock().await.push(method.clone());
                if method == "Hermes.hang" {
                    hung.push(id);
                    continue;
                }
                let reply = json!({"id": id, "result": {}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }

        let state = HangState::default();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let app = Router::new()
            .route("/ws", get(upgrade))
            .with_state(state.clone());
        let server_task = tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });

        let mut config = CdpConfig::new(format!("http://{address}"));
        config.timeout = Duration::from_secs(30);
        let client = Arc::new(
            CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap(),
        );
        state.commands.lock().await.clear();

        let mut handles = Vec::new();
        for _ in 0..MAX_IN_FLIGHT_COMMANDS {
            let client = Arc::clone(&client);
            handles.push(tokio::spawn(async move {
                client.command("Hermes.hang", json!({})).await
            }));
        }
        // The peer records a hung command only after its pending slot was
        // reserved, so the cap below is hit deterministically.
        tokio::time::timeout(Duration::from_secs(10), async {
            loop {
                let recorded = state
                    .commands
                    .lock()
                    .await
                    .iter()
                    .filter(|method| method.as_str() == "Hermes.hang")
                    .count();
                if recorded >= MAX_IN_FLIGHT_COMMANDS {
                    break;
                }
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .unwrap();

        let error = client
            .command("Page.stopLoading", json!({}))
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Conflict(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains("too many concurrent CDP commands"),
            "{error}"
        );
        assert!(
            !client.is_closed(),
            "the in-flight cap must not close the shared socket"
        );

        // Draining the in-flight commands restores full capacity over the same
        // socket, without a reconnect.
        state.release.notify_one();
        tokio::time::timeout(Duration::from_secs(10), async {
            for handle in handles {
                handle.await.unwrap().unwrap();
            }
        })
        .await
        .unwrap();
        client.command("Page.stopLoading", json!({})).await.unwrap();
        assert!(!client.is_closed());
        client.close().await.unwrap();
        server_task.abort();
    }

    #[tokio::test]
    async fn expanded_privileged_methods_are_blocked_on_public_command() {
        let client = CdpClient {
            shared: Arc::new(shared_for_dialog_routing()),
            default_session_id: None,
            owned_target: Mutex::new(None),
        };
        for method in [
            "Page.addScriptToEvaluateOnLoad",
            "Page.createIsolatedWorld",
            "Page.captureSnapshot",
            "Input.dispatchDragEvent",
            "Input.setInterceptDrags",
            "DOM.getFileInfo",
            "DOM.setOuterHTML",
            "DOM.setNodeValue",
            "DOM.setAttributeValue",
            "Network.loadNetworkResource",
        ] {
            let error = client.command(method, json!({})).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Security(_)),
                "{method}: {error}"
            );
            assert!(
                reject_privileged_cdp_method(method).is_err(),
                "{method} must remain privileged"
            );
        }
        for method in [
            "Page.captureScreenshot",
            "Page.getLayoutMetrics",
            "Runtime.evaluate",
            "Input.insertText",
            "DOM.getDocument",
        ] {
            assert!(reject_privileged_cdp_method(method).is_ok(), "{method}");
        }
    }

    #[test]
    fn cdp_version_redacts_debug_and_serialized_websocket_url() {
        let raw = "ws://example-user:example-password@example.test:9222/devtools/browser/00000000-0000-4000-8000-000000000000";
        let version = CdpVersion {
            browser: "ExampleBrowser/1.0".to_owned(),
            protocol_version: "1.3".to_owned(),
            web_socket_debugger_url: Some(raw.to_owned()),
        };
        assert_eq!(version.web_socket_debugger_url(), Some(raw));
        let debug = format!("{version:?}");
        let serialized = serde_json::to_string(&version).unwrap();
        for rendered in [&debug, &serialized] {
            assert!(!rendered.contains("example-user"), "{rendered}");
            assert!(!rendered.contains("example-password"), "{rendered}");
            assert!(!rendered.contains("00000000-0000-4000"), "{rendered}");
            assert!(!rendered.contains("/devtools/"), "{rendered}");
            assert!(rendered.contains("ws://example.test:9222/"), "{rendered}");
        }
        assert!(
            serialized.contains("\"webSocketDebuggerUrl\""),
            "{serialized}"
        );
    }

    #[test]
    fn dns_pins_fail_closed_on_empty_network_resolutions() {
        let shared = shared_for_dialog_routing();
        let epoch = shared.policy_epoch.load(Ordering::SeqCst);
        for raw in [
            "http://example.test/",
            "https://example.test/",
            "ws://example.test/socket",
            "wss://example.test/socket",
        ] {
            let url = Url::parse(raw).unwrap();
            assert!(
                !shared.enforce_dns_pin(epoch, &url, &[]),
                "empty resolution for {raw} must fail closed"
            );
        }
        for raw in [
            "about:blank",
            "data:text/plain,inline",
            "blob:https://example.test/id",
        ] {
            let url = Url::parse(raw).unwrap();
            assert!(
                shared.enforce_dns_pin(epoch, &url, &[]),
                "inline non-network URL {raw} must be admitted"
            );
        }
    }

    #[test]
    fn cdp_target_url_strips_userinfo_query_and_fragment_on_serde_and_debug() {
        let raw = "https://example-user:example-password@example.test/private/path?token=example-query-token#example-fragment";
        let target = CdpTarget {
            id: "target-url".to_owned(),
            kind: "page".to_owned(),
            title: "Page".to_owned(),
            url: raw.to_owned(),
            web_socket_debugger_url: None,
        };
        let serialized = serde_json::to_string(&target).unwrap();
        let debug = format!("{target:?}");
        for rendered in [&serialized, &debug] {
            for secret in [
                "example-user",
                "example-password",
                "example-query-token",
                "example-fragment",
            ] {
                assert!(!rendered.contains(secret), "{secret}: {rendered}");
            }
            assert!(
                rendered.contains("https://example.test/private/path"),
                "{rendered}"
            );
        }
    }

    #[test]
    fn target_url_strips_query_and_fragment_from_opaque_urls() {
        let about = redact_target_url("about:blank?q=plain-query#plain-fragment");
        assert_eq!(about, "about:blank");
        assert!(!about.contains("plain-query"), "{about}");
        assert!(!about.contains("plain-fragment"), "{about}");

        let data = redact_target_url("data:text/plain,payload?q=plain-query#plain-fragment");
        assert_eq!(data, "data:text/plain,payload");
        assert!(!data.contains("plain-query"), "{data}");
        assert!(!data.contains("plain-fragment"), "{data}");
    }

    #[test]
    fn strip_malformed_websocket_url_fails_closed_on_ambiguous_userinfo_and_path() {
        let capability =
            strip_malformed_web_socket_url("ws://ho st/devtools/browser/x@capability-token");
        assert_eq!(capability, "ws://[REDACTED_URL]");
        assert!(
            !capability.contains("capability-token"),
            "path capability text must not leak: {capability}"
        );

        let credentials = strip_malformed_web_socket_url(
            "ws://user/slash:pass@example.test/devtools/browser/uuid",
        );
        assert_eq!(credentials, "ws://[REDACTED_URL]");
        for secret in ["user", "slash", "pass", "uuid"] {
            assert!(
                !credentials.contains(secret),
                "{secret} must not survive: {credentials}"
            );
        }

        let userinfo_only = strip_malformed_web_socket_url("ws://user:pass@example.test");
        assert_eq!(userinfo_only, "ws://example.test");
        for secret in ["user", "pass"] {
            assert!(
                !userinfo_only.contains(secret),
                "{secret} must not survive: {userinfo_only}"
            );
        }

        let path_only = strip_malformed_web_socket_url("ws://ho st/devtools/browser/uuid");
        assert_eq!(path_only, "ws://ho st");
        assert!(!path_only.contains("uuid"), "{path_only}");
    }

    #[test]
    fn dns_pin_flood_is_capped_per_group_without_evicting_or_wedging_other_groups() {
        let shared = shared_for_dialog_routing();
        let epoch = shared.policy_epoch.load(Ordering::SeqCst);
        let address: SocketAddr = "93.184.216.34:443".parse().unwrap();
        let first = Url::parse("https://first.example.test/").unwrap();
        assert!(shared.enforce_dns_pin(epoch, &first, &[address]));
        // `first.example.test` already occupies one slot in the
        // `example.test` group, so the loop fills the remaining per-group
        // capacity with sibling subdomains.
        for index in 0..(MAX_DNS_PINS_PER_GROUP - 1) {
            let url = Url::parse(&format!("https://host{index}.example.test/")).unwrap();
            assert!(
                shared.enforce_dns_pin(epoch, &url, &[address]),
                "group A host {index} must fit within the per-group cap"
            );
        }
        let flooded = Url::parse("https://overflow.example.test/").unwrap();
        assert!(
            !shared.enforce_dns_pin(epoch, &flooded, &[address]),
            "group A must fail closed at its per-group cap"
        );
        let unrelated = Url::parse("https://unrelated.test/").unwrap();
        assert!(
            shared.enforce_dns_pin(epoch, &unrelated, &[address]),
            "a capped group must not wedge unrelated origins"
        );
        assert!(
            shared.enforce_dns_pin(epoch, &first, &[address]),
            "an existing pin stays valid after unrelated insertions"
        );
        let rebound: SocketAddr = "127.0.0.1:443".parse().unwrap();
        assert!(
            !shared.enforce_dns_pin(epoch, &first, &[rebound]),
            "an existing pin is never evicted or allowed to rebind"
        );
        let pins = shared.dns_pins.lock().unwrap();
        assert!(pins.contains_key("host0.example.test"));
        assert!(pins.contains_key("unrelated.test"));
        assert!(!pins.contains_key("overflow.example.test"));
        assert_eq!(pins.len(), MAX_DNS_PINS_PER_GROUP + 1);
    }

    #[test]
    fn dns_pin_multi_label_public_suffix_groups_distinct_registrable_domains() {
        let shared = shared_for_dialog_routing();
        let epoch = shared.policy_epoch.load(Ordering::SeqCst);
        let address: SocketAddr = "93.184.216.34:443".parse().unwrap();
        for index in 0..MAX_DNS_PINS_PER_GROUP {
            let url = Url::parse(&format!("https://host{index}.attacker.co.uk/")).unwrap();
            assert!(
                shared.enforce_dns_pin(epoch, &url, &[address]),
                "attacker host {index} must fit within its per-group cap"
            );
        }
        let overflow = Url::parse("https://overflow.attacker.co.uk/").unwrap();
        assert!(
            !shared.enforce_dns_pin(epoch, &overflow, &[address]),
            "the attacker.co.uk group must fail closed at its per-group cap"
        );
        let victim = Url::parse("https://victim.co.uk/").unwrap();
        assert!(
            shared.enforce_dns_pin(epoch, &victim, &[address]),
            "a capped attacker.co.uk group must not wedge victim.co.uk"
        );
        let victim_subdomain = Url::parse("https://app.victim.co.uk/").unwrap();
        assert!(
            shared.enforce_dns_pin(epoch, &victim_subdomain, &[address]),
            "a capped attacker.co.uk group must not wedge app.victim.co.uk"
        );
        let pins = shared.dns_pins.lock().unwrap();
        assert!(pins.contains_key("host0.attacker.co.uk"));
        assert!(pins.contains_key("victim.co.uk"));
        assert!(pins.contains_key("app.victim.co.uk"));
        assert!(!pins.contains_key("overflow.attacker.co.uk"));
        assert_eq!(pins.len(), MAX_DNS_PINS_PER_GROUP + 2);
    }

    #[test]
    fn cdp_config_deserialization_runs_validation() {
        let valid: CdpConfig =
            serde_json::from_value(serde_json::to_value(CdpConfig::default()).unwrap()).unwrap();
        assert_eq!(valid, CdpConfig::default());

        let invalid = CdpConfig {
            max_payload_bytes: 0,
            ..CdpConfig::default()
        };
        let raw = serde_json::to_value(&invalid).unwrap();
        let error = serde_json::from_value::<CdpConfig>(raw).unwrap_err();
        assert!(error.to_string().contains("CDP max payload"), "{error}");
    }

    #[test]
    fn with_url_policy_clears_stale_dns_pins() {
        let client = CdpClient {
            shared: Arc::new(shared_for_dialog_routing()),
            default_session_id: None,
            owned_target: Mutex::new(None),
        };
        let url = Url::parse("https://example.test/").unwrap();
        let address: SocketAddr = "93.184.216.34:443".parse().unwrap();
        let epoch = client.shared.policy_epoch.load(Ordering::SeqCst);
        assert!(client.shared.enforce_dns_pin(epoch, &url, &[address]));
        assert!(!client.shared.dns_pins.lock().unwrap().is_empty());
        let client = client.with_url_policy(BrowserUrlPolicy::new());
        assert!(
            client.shared.dns_pins.lock().unwrap().is_empty(),
            "replacing the policy must clear resolutions bound to the old policy"
        );
    }

    #[test]
    fn stale_epoch_dns_pin_commit_fails_closed_after_policy_replacement() {
        let client = CdpClient {
            shared: Arc::new(shared_for_dialog_routing()),
            default_session_id: None,
            owned_target: Mutex::new(None),
        };
        let stale_epoch = client.shared.policy_epoch.load(Ordering::SeqCst);
        let url = Url::parse("https://stale.example.test/").unwrap();
        let address: SocketAddr = "93.184.216.34:443".parse().unwrap();
        let addresses = [address];
        assert!(
            client
                .shared
                .enforce_dns_pins(stale_epoch, [(&url, addresses.as_slice())])
        );
        let client = client.with_url_policy(BrowserUrlPolicy::new());
        assert!(
            client.shared.dns_pins.lock().unwrap().is_empty(),
            "replacing the policy must clear resolutions bound to the old policy"
        );
        assert!(
            !client
                .shared
                .enforce_dns_pins(stale_epoch, [(&url, addresses.as_slice())]),
            "a resolution captured under the old epoch must fail closed"
        );
        assert!(
            client.shared.dns_pins.lock().unwrap().is_empty(),
            "a stale-epoch resolution must not reinsert pins after the policy swap"
        );
        let current_epoch = client.shared.policy_epoch.load(Ordering::SeqCst);
        assert!(
            client
                .shared
                .enforce_dns_pins(current_epoch, [(&url, addresses.as_slice())]),
            "the current epoch may still pin the host"
        );
    }

    /// A navigation that snapshotted the policy before its DNS resolution must
    /// never commit pins once another task replaces the policy. The snapshotted
    /// generation is the only one that may authorize the commit, and the
    /// refusal is a fail-closed `Security` error that inserts nothing.
    #[tokio::test]
    async fn navigation_commit_rejects_resolution_from_a_superseded_policy_generation() {
        let client = CdpClient {
            shared: Arc::new(shared_for_dialog_routing()),
            default_session_id: None,
            owned_target: Mutex::new(None),
        };
        let client = client.with_url_policy(BrowserUrlPolicy::new());
        let (stale_epoch, policy) = client.shared.snapshot_url_policy();
        let policy = policy.unwrap();
        assert_eq!(
            stale_epoch,
            client.shared.policy_epoch.load(Ordering::SeqCst),
            "the snapshot must pair the policy with its own generation"
        );
        let destination = policy.validate_url("https://stale.example.test/").unwrap();
        let validated = ValidatedBrowserUrl::from_parts(
            destination,
            vec!["93.184.216.34:443".parse().unwrap()],
        )
        .unwrap();

        // Another task replaces the policy while the resolution above is in
        // flight, which bumps the generation and clears the pin table.
        let client = client.with_url_policy(BrowserUrlPolicy::new());
        assert_ne!(
            stale_epoch,
            client.shared.policy_epoch.load(Ordering::SeqCst),
            "replacing the policy must advance the generation"
        );

        let error = client
            .shared
            .commit_navigation_pin(stale_epoch, &validated)
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
        assert!(
            error.to_string().contains("policy changed"),
            "a superseded generation must be named as such: {error}"
        );
        {
            let pins = client.shared.dns_pins.lock().unwrap();
            assert!(
                !pins.contains_key("stale.example.test"),
                "a superseded resolution must not pin its host: {pins:?}"
            );
            assert_eq!(pins.len(), 0);
        }

        // Control: the identical resolution commits under the generation that
        // now owns the policy, so the refusal above was the stale generation
        // and not an inadmissible destination.
        let current_epoch = client.shared.policy_epoch.load(Ordering::SeqCst);
        client
            .shared
            .commit_navigation_pin(current_epoch, &validated)
            .unwrap();
        assert!(
            client
                .shared
                .dns_pins
                .lock()
                .unwrap()
                .contains_key("stale.example.test"),
            "the owning generation may pin the same resolution"
        );

        // The replacement generation still admits fresh navigations.
        client
            .shared
            .validate_navigation_url("about:blank")
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn attached_target_without_parent_is_not_default_child() {
        let shared = Arc::new(shared_for_dialog_routing());
        *shared.default_session_id.lock().unwrap() = Some("root-session".to_owned());
        assert!(queue_target_attached_event(
            &shared,
            "sibling-session".to_owned(),
            None,
            None,
        ));
        assert!(
            !shared
                .attached_sessions
                .lock()
                .unwrap()
                .contains_key("root-session"),
            "a target without parentSessionId must not become a default-session child"
        );
        assert!(
            shared.attached_sessions.lock().unwrap().is_empty(),
            "independent siblings carry no parent relationship"
        );
    }

    #[test]
    fn reap_target_prunes_dead_child_ids_from_every_parent() {
        let shared = shared_for_dialog_routing();
        shared.record_attached_session(Some("root"), "child");
        shared.record_attached_session(Some("other"), "child");
        shared.record_attached_session(Some("other"), "live");
        shared.reap_target("root");
        let sessions = shared.attached_sessions.lock().unwrap();
        assert!(!sessions.contains_key("root"));
        assert!(!sessions.contains_key("child"));
        let other = sessions.get("other").expect("live parent must remain");
        assert!(!other.contains("child"));
        assert!(other.contains("live"));
    }

    #[test]
    fn redirect_pin_commit_is_atomic_across_the_chain() {
        let shared = shared_for_dialog_routing();
        let first_url = Url::parse("https://first.example.test/").unwrap();
        let redirect_url = Url::parse("https://redirect.example.test/").unwrap();
        let first: SocketAddr = "93.184.216.34:443".parse().unwrap();
        let rebound: SocketAddr = "127.0.0.1:443".parse().unwrap();
        let first_addresses = [first];
        let rebound_addresses = [rebound];
        let epoch = shared.policy_epoch.load(Ordering::SeqCst);
        assert!(shared.enforce_dns_pin(epoch, &redirect_url, &first_addresses));
        assert!(!shared.enforce_dns_pins(
            epoch,
            [
                (&first_url, first_addresses.as_slice()),
                (&redirect_url, rebound_addresses.as_slice()),
            ],
        ));
        let pins = shared.dns_pins.lock().unwrap();
        assert!(
            !pins.contains_key("first.example.test"),
            "a failed redirect validation must not leave an intermediate pin"
        );
    }

    #[tokio::test]
    async fn fetch_resolution_budget_and_settlement_failure_are_fail_closed() {
        let shared = Arc::new(shared_for_dialog_routing());
        let policy = BrowserUrlPolicy::new();
        let expired =
            resolve_fetch_url_until(&policy, "https://8.8.8.8/resource", Instant::now()).await;
        assert!(expired.is_none());

        handle_fetch_event(
            Arc::clone(&shared),
            FetchPausedEvent {
                request_id: "blocked-request".to_owned(),
                url: Some("https://8.8.8.8/resource".to_owned()),
                redirect_urls: Vec::new(),
                session_id: None,
            },
        )
        .await;
        assert!(
            shared.closed.load(Ordering::SeqCst),
            "a request that cannot be failed closed must terminate the connection"
        );
    }

    #[tokio::test]
    async fn fail_pending_tracks_inflight_create_targets_only_while_open() {
        let shared = shared_for_dialog_routing();
        let (create_sender, mut create_receiver) = tokio::sync::oneshot::channel();
        let (other_sender, _other_receiver) = tokio::sync::oneshot::channel();
        {
            let mut pending = shared.pending.lock().unwrap();
            pending.insert(
                7,
                PendingCommand {
                    method: "Target.createTarget".to_owned(),
                    session_id: None,
                    sender: create_sender,
                },
            );
            pending.insert(
                8,
                PendingCommand {
                    method: "Hermes.ping".to_owned(),
                    session_id: None,
                    sender: other_sender,
                },
            );
        }
        shared.fail_pending(&CdpCommandError::sent(HermesError::Protocol(
            "peer error".to_owned(),
        )));
        assert!(
            matches!(create_receiver.try_recv(), Ok(Err(_))),
            "the createTarget sender must be failed"
        );
        assert!(shared.cancelled_create_targets.lock().unwrap().contains(&7));
        assert!(
            !shared.cancelled_create_targets.lock().unwrap().contains(&8),
            "only cancelled createTarget replies need target reaping"
        );

        let closed = shared_for_dialog_routing();
        let (closed_sender, _closed_receiver) = tokio::sync::oneshot::channel();
        closed.pending.lock().unwrap().insert(
            9,
            PendingCommand {
                method: "Target.createTarget".to_owned(),
                session_id: None,
                sender: closed_sender,
            },
        );
        closed.closed.store(true, Ordering::SeqCst);
        closed.fail_pending(&CdpCommandError::transport(HermesError::Cancelled(
            "closed".to_owned(),
        )));
        assert!(
            !closed.cancelled_create_targets.lock().unwrap().contains(&9),
            "a closed socket must not keep a cancellation table alive"
        );
    }

    #[tokio::test]
    async fn auto_dismissed_dialog_counting_requires_spawn_and_matches_default_close() {
        let shared = Arc::new(shared_for_dialog_routing());
        *shared.default_session_id.lock().unwrap() = Some("root-session".to_owned());
        for index in 0..MAX_PENDING_DIALOGS {
            queue_dialog(&shared, &format!("d-{index}"), "root-session");
        }
        let permits = Arc::clone(&shared.event_task_permits);
        let mut held = Vec::new();
        while let Ok(permit) = Arc::clone(&permits).try_acquire_owned() {
            held.push(permit);
        }
        handle_dialog_opened(&shared, dialog_opened_event(None));
        assert!(
            shared.auto_dismissed_dialogs.lock().unwrap().is_empty(),
            "a failed spawn must not record a phantom auto-dismissed dialog"
        );
        drop(held);
        handle_dialog_opened(&shared, dialog_opened_event(None));
        assert_eq!(
            shared
                .auto_dismissed_dialogs
                .lock()
                .unwrap()
                .get("root-session")
                .copied(),
            Some(1)
        );
        let before = shared.pending_dialogs().len();
        shared.record_dialog_closed(None);
        assert_eq!(
            shared.pending_dialogs().len(),
            before,
            "a session-less close must consume the auto-dismissed count, not a queued dialog"
        );
        assert!(shared.auto_dismissed_dialogs.lock().unwrap().is_empty());
        shared.record_dialog_closed(None);
        assert_eq!(shared.pending_dialogs().len(), before - 1);

        let sessionless = Arc::new(shared_for_dialog_routing());
        for index in 0..MAX_PENDING_DIALOGS {
            queue_dialog(&sessionless, &format!("d-{index}"), "");
        }
        handle_dialog_opened(&sessionless, dialog_opened_event(None));
        assert_eq!(
            sessionless
                .auto_dismissed_dialogs
                .lock()
                .unwrap()
                .get("")
                .copied(),
            Some(1),
            "an empty target still needs close-event accounting"
        );
        let before = sessionless.pending_dialogs().len();
        sessionless.record_dialog_closed(None);
        assert_eq!(sessionless.pending_dialogs().len(), before);
    }

    #[tokio::test]
    async fn cancelled_target_tracking_and_reaping_fail_closed_at_capacity() {
        let shared = shared_for_dialog_routing();
        {
            let mut cancelled = shared.cancelled_create_targets.lock().unwrap();
            for id in 0..MAX_IN_FLIGHT_COMMANDS {
                cancelled.insert(id as u64);
            }
        }
        shared.record_cancelled_command(MAX_IN_FLIGHT_COMMANDS as u64, "Target.createTarget");
        assert!(shared.closed.load(Ordering::SeqCst));

        let reaping = Arc::new(shared_for_dialog_routing());
        let event_permits = Arc::clone(&reaping.event_task_permits);
        let mut held = Vec::new();
        while let Ok(permit) = Arc::clone(&event_permits).try_acquire_owned() {
            held.push(permit);
        }
        reap_cancelled_create_target(&reaping, Ok(json!({"targetId": "orphan-target"})));
        assert!(
            !reaping.closed.load(Ordering::SeqCst),
            "the bounded fallback permit pool must absorb event permit exhaustion"
        );
        drop(held);

        let exhausted = Arc::new(shared_for_dialog_routing());
        let mut event = Vec::new();
        while let Ok(permit) = Arc::clone(&exhausted.event_task_permits).try_acquire_owned() {
            event.push(permit);
        }
        let mut fallback = Vec::new();
        while let Ok(permit) =
            Arc::clone(&exhausted.fetch_fail_fallback_permits).try_acquire_owned()
        {
            fallback.push(permit);
        }
        reap_cancelled_create_target(&exhausted, Ok(json!({"targetId": "orphan-target"})));
        assert!(exhausted.closed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn created_target_guard_cleanup_is_bounded() {
        let live = Arc::new(shared_for_dialog_routing());
        drop(CreatedTargetGuard::arm(
            Arc::clone(&live),
            "live-orphan".to_owned(),
        ));
        assert!(!live.closed.load(Ordering::SeqCst));

        let exhausted = Arc::new(shared_for_dialog_routing());
        let mut event = Vec::new();
        while let Ok(permit) = Arc::clone(&exhausted.event_task_permits).try_acquire_owned() {
            event.push(permit);
        }
        let mut fallback = Vec::new();
        while let Ok(permit) =
            Arc::clone(&exhausted.fetch_fail_fallback_permits).try_acquire_owned()
        {
            fallback.push(permit);
        }
        drop(CreatedTargetGuard::arm(
            Arc::clone(&exhausted),
            "exhausted-orphan".to_owned(),
        ));
        assert!(exhausted.closed.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn synchronous_dom_helpers_do_not_await_promises_and_bound_selectors() {
        let transport = RecordingTransport::new(|method, params| {
            if method != "Runtime.evaluate" {
                return Ok(json!({}));
            }
            assert_eq!(
                params["awaitPromise"], false,
                "synchronous DOM helpers must not await page Thenables: {params}"
            );
            if params["expression"]
                .as_str()
                .is_some_and(|expression| expression.contains("document.querySelector"))
            {
                Ok(json!({"result": {"type": "object", "value": {"x": 4.0, "y": 5.0}}}))
            } else {
                Ok(json!({"result": {"type": "string", "value": "<html></html>"}}))
            }
        });
        transport.dom_snapshot(32).await.unwrap();
        transport.click_selector("#submit").await.unwrap();
        assert!(
            transport
                .commands()
                .iter()
                .filter(|(method, _)| method.as_str() == "Runtime.evaluate")
                .all(|(_, params)| params["awaitPromise"] == false)
        );
        let before = transport.commands().len();
        let too_long = format!("#{}", "a".repeat(MAX_SELECTOR_BYTES));
        let error = transport.click_selector(&too_long).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(transport.commands().len(), before);
        let maximum = format!("#{}", "a".repeat(MAX_SELECTOR_BYTES - 1));
        assert_eq!(maximum.len(), MAX_SELECTOR_BYTES);
        transport.click_selector(&maximum).await.unwrap();
    }

    #[tokio::test]
    async fn default_dialog_handler_requires_exact_target_match() {
        let transport = DefaultDialogTransport {
            target: Some("root-session".to_owned()),
            handled: AtomicBool::new(false),
        };
        let error = transport
            .handle_dialog_for_target("child-session", false, None)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::NotFound(_)), "{error}");
        assert!(!transport.handled.load(Ordering::SeqCst));
        transport
            .handle_dialog_for_target("root-session", false, None)
            .await
            .unwrap();
        assert!(transport.handled.load(Ordering::SeqCst));
    }

    #[tokio::test]
    async fn screenshot_propagates_layout_metric_timeout_and_cancellation() {
        for timeout_case in [true, false] {
            let transport = RecordingTransport::new(move |method, _params| match method {
                "Page.getLayoutMetrics" if timeout_case => {
                    Err(HermesError::Timeout("layout metrics".to_owned()))
                }
                "Page.getLayoutMetrics" => Err(HermesError::Cancelled("layout metrics".to_owned())),
                "Page.captureScreenshot" => {
                    panic!("capture must not run after a terminal layout-metrics error")
                }
                _ => Ok(json!({})),
            });
            let error = transport.screenshot_png_base64(true).await.unwrap_err();
            if timeout_case {
                assert!(matches!(error, HermesError::Timeout(_)), "{error}");
            } else {
                assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
            }
            assert_eq!(transport.commands().len(), 1);
        }
    }

    #[tokio::test]
    async fn failed_child_setup_detaches_the_child_and_records_attachment_first() {
        use axum::Router;
        use axum::extract::State;
        use axum::extract::ws::{Message as WsMessage, WebSocket, WebSocketUpgrade};
        use axum::response::IntoResponse;
        use axum::routing::get;

        type Log = Arc<Mutex<Vec<Value>>>;
        type AppState = (Log, &'static str);

        async fn upgrade(
            State((log, fail_method)): State<AppState>,
            websocket: WebSocketUpgrade,
        ) -> impl IntoResponse {
            websocket.on_upgrade(move |socket| serve(socket, log, fail_method))
        }

        async fn serve(mut socket: WebSocket, log: Log, fail_method: &'static str) {
            while let Some(Ok(WsMessage::Text(text))) = socket.next().await {
                let request: Value = serde_json::from_str(&text).unwrap();
                let id = request["id"].as_u64().unwrap();
                let method = request["method"].as_str().unwrap_or_default().to_owned();
                log.lock().await.push(request.clone());
                if method == "Hermes.emitAttach" {
                    let event = json!({
                        "method": "Target.attachedToTarget",
                        "sessionId": "parent-session",
                        "params": {
                            "sessionId": "child-detach",
                            "waitingForDebugger": true,
                            "targetInfo": {
                                "targetId": "child-target",
                                "type": "page",
                                "browserContextId": "ctx-child"
                            }
                        }
                    });
                    if socket
                        .send(WsMessage::Text(event.to_string().into()))
                        .await
                        .is_err()
                    {
                        return;
                    }
                }
                if method == fail_method
                    && request.get("sessionId").and_then(Value::as_str) == Some("child-detach")
                {
                    let error = json!({
                        "id": id,
                        "error": {"code": -32601, "message": "child setup denied"}
                    });
                    if socket
                        .send(WsMessage::Text(error.to_string().into()))
                        .await
                        .is_err()
                    {
                        return;
                    }
                    continue;
                }
                let reply = json!({"id": id, "result": {}});
                if socket
                    .send(WsMessage::Text(reply.to_string().into()))
                    .await
                    .is_err()
                {
                    return;
                }
            }
        }

        for fail_method in ["Page.enable", "Runtime.runIfWaitingForDebugger"] {
            let log: Log = Arc::default();
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let app = Router::new()
                .route("/ws", get(upgrade))
                .with_state((Arc::clone(&log), fail_method));
            let server_task = tokio::spawn(async move {
                axum::serve(listener, app).await.unwrap();
            });

            let mut config = CdpConfig::new(format!("http://{address}"));
            config.timeout = Duration::from_secs(2);
            let client = CdpClient::connect_websocket(config, &format!("ws://{address}/ws"))
                .await
                .unwrap();
            client
                .command("Hermes.emitAttach", json!({}))
                .await
                .unwrap();
            assert!(
                client
                    .shared
                    .attached_sessions
                    .lock()
                    .unwrap()
                    .get("parent-session")
                    .is_some_and(|children| children.contains("child-detach")),
                "the child relationship must be recorded synchronously"
            );
            tokio::time::timeout(Duration::from_secs(2), async {
                loop {
                    let detached = log.lock().await.iter().any(|request| {
                        request["method"] == "Target.detachFromTarget"
                            && request["params"]["sessionId"] == "child-detach"
                    });
                    let reaped = !client
                        .shared
                        .attached_sessions
                        .lock()
                        .unwrap()
                        .values()
                        .any(|children| children.contains("child-detach"));
                    if detached && reaped {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(5)).await;
                }
            })
            .await
            .unwrap_or_else(|_| {
                panic!(
                    "failed child setup via {fail_method} must detach and reap the child session"
                )
            });
            if fail_method == "Page.enable" {
                assert!(
                    !log.lock().await.iter().any(|request| {
                        request["method"] == "Runtime.runIfWaitingForDebugger"
                            && request["sessionId"] == "child-detach"
                    }),
                    "a child that failed mandatory setup must never be resumed"
                );
            }
            client.close().await.unwrap();
            server_task.abort();
        }
    }

    struct DefaultDialogTransport {
        target: Option<String>,
        handled: AtomicBool,
    }

    #[async_trait]
    impl CdpTransport for DefaultDialogTransport {
        async fn command(&self, _method: &str, _params: Value) -> HermesResult<Value> {
            Ok(json!({}))
        }

        async fn close(&self) -> HermesResult<()> {
            Ok(())
        }

        fn dialog_target_id(&self) -> Option<&str> {
            self.target.as_deref()
        }

        fn owns_dialog_target(&self, _target_id: &str) -> bool {
            true
        }

        async fn handle_dialog(
            &self,
            _accept: bool,
            _prompt_text: Option<&str>,
        ) -> HermesResult<()> {
            self.handled.store(true, Ordering::SeqCst);
            Ok(())
        }
    }
}
