//! Real-profile browser selection, active ownership, and saved-copy cleanup.
//!
//! The selected browser and source profile form one identity. Resolution never
//! falls through from an invalid or unavailable choice to another identity, and
//! saved credential copies are deleted only after fresh, explicit agreement in
//! `config.yaml`, re-confirmed immediately before each copy goes. A copy is
//! taken whole by one atomic move aside before it is erased; one that cannot
//! be moved is marked partial, naming the completion marker it cancels, so a
//! deletion cut short never passes for a complete copy.

use std::collections::BTreeMap;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{ErrorKind, Read as _};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{LazyLock, Mutex};
use std::time::{Duration, Instant, UNIX_EPOCH};

#[cfg(not(unix))]
use std::io::Write as _;

#[cfg(not(unix))]
use std::time::SystemTime;

#[cfg(not(unix))]
use hermes_core::ensure_private_dir;
use hermes_core::paths::user_home_dir;
use hermes_core::{
    BrowserConfig, HermesError, HermesHome, HermesResult, REAL_PROFILE_BROWSER_KEYS,
    normalize_real_profile_browser, normalize_real_profile_pin, open_regular_nofollow,
    reject_yaml_aliases,
};
use serde::{Deserialize, Serialize};
use url::{Host as UrlHost, Url};

#[cfg(unix)]
mod unix_cleanup;

const MAX_CONFIG_BYTES: u64 = 1024 * 1024;
const MAX_LOCAL_STATE_BYTES: u64 = 1024 * 1024;
const MAX_SOURCE_MARKER_BYTES: u64 = 256;
const MAX_PROFILE_ENTRIES: usize = 1024;
const MAX_PROFILE_NAME_CHARS: usize = 256;
const SNAPSHOT_COMPLETE_MARKER: &str = ".hermes-snapshot-complete";
const SNAPSHOT_PARTIAL_MARKER: &str = ".hermes-snapshot-partial";
const COPY_LOCK_SUFFIX: &str = ".hermes-copy.lock";

/// Browser and source-profile settings saved together in `config.yaml`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealProfileChoice {
    /// Explicit stable browser identifier, or `None` for the system default.
    pub browser: Option<String>,
    /// Explicit source directory, or `None` for the browser's last-used profile.
    pub profile: Option<String>,
}

impl RealProfileChoice {
    /// Read both selectors from one typed browser settings value.
    pub fn from_settings(settings: &BrowserConfig) -> HermesResult<Self> {
        Ok(Self {
            browser: settings.normalized_browser()?,
            profile: settings.normalized_pin()?,
        })
    }
}

/// Fully resolved source identity accepted for a real-profile launch.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RealProfileIdentity {
    /// Stable browser identifier.
    pub browser: String,
    /// Chromium source-profile directory name.
    pub profile: String,
}

impl RealProfileIdentity {
    /// Construct an identity without accepting paths or unknown browser identifiers.
    pub fn new(browser: &str, profile: &str) -> HermesResult<Self> {
        let browser = normalize_real_profile_browser(browser)?.ok_or_else(|| {
            HermesError::Validation("a real-profile browser identifier is required".to_owned())
        })?;
        let profile = normalize_real_profile_pin(profile)?.ok_or_else(|| {
            HermesError::Validation("a real-profile source directory is required".to_owned())
        })?;
        Ok(Self { browser, profile })
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SavedConfiguration {
    browser: Option<SavedBrowserSection>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
struct SavedBrowserSection {
    use_real_profile: Option<bool>,
    real_profile_autoclose: Option<bool>,
    real_profile_browser: Option<String>,
    real_profile_pin: Option<String>,
    #[serde(flatten)]
    upstream: BTreeMap<String, serde_json::Value>,
}

impl SavedConfiguration {
    fn into_settings(self) -> BrowserConfig {
        let browser = self.browser.unwrap_or_default();
        BrowserConfig {
            use_real_profile: browser.use_real_profile.unwrap_or(false),
            real_profile_autoclose: browser.real_profile_autoclose.unwrap_or(false),
            real_profile_browser: browser.real_profile_browser.unwrap_or_default(),
            real_profile_pin: browser.real_profile_pin.unwrap_or_default(),
            upstream: browser.upstream,
        }
    }
}

fn read_nofollow_string(path: &Path, limit: u64, label: &str) -> HermesResult<Option<String>> {
    let Some((file, _metadata)) = open_regular_nofollow(path, label, false)? else {
        return Ok(None);
    };
    let mut bytes = Vec::new();
    file.take(limit.saturating_add(1)).read_to_end(&mut bytes)?;
    if (bytes.len() as u64) > limit {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {limit}-byte limit"
        )));
    }
    let text = String::from_utf8(bytes)
        .map_err(|_| HermesError::Validation(format!("{label} must contain valid UTF-8")))?;
    Ok(Some(text))
}

fn parse_saved_configuration(raw: &str) -> HermesResult<SavedConfiguration> {
    if raw.trim().is_empty() {
        return Err(HermesError::Config("config file is blank".to_owned()));
    }
    reject_yaml_aliases(raw)?;
    let document: serde_yaml_ng::Value = serde_yaml_ng::from_str(raw)?;
    if !document.is_mapping() {
        return Err(HermesError::Config(
            "config file must contain a YAML mapping".to_owned(),
        ));
    }
    Ok(serde_yaml_ng::from_value(document)?)
}

/// Load only the real-profile settings, preserving parse and validation failures.
///
/// A missing file is an ordinary unset configuration for browsing and listing,
/// but it is not consent to delete copies; cleanup uses the separate
/// [`confirm_real_profile_consent`] path below.
pub fn load_real_profile_settings(config_path: &Path) -> HermesResult<BrowserConfig> {
    let Some(raw) = read_nofollow_string(config_path, MAX_CONFIG_BYTES, "config file")? else {
        return Ok(BrowserConfig::default());
    };
    if raw.trim().is_empty() {
        return Ok(BrowserConfig::default());
    }
    let settings = parse_saved_configuration(&raw)?.into_settings();
    settings.validate()?;
    Ok(settings)
}

/// Consent state established from one fresh read of `config.yaml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealProfileConsent {
    /// The file contained the explicit YAML boolean `use_real_profile: false`.
    ExplicitlyDisabled,
    /// Real-profile browsing is on and both selectors are valid.
    Enabled(RealProfileChoice),
    /// The file, section, selectors, or boolean could not be established safely.
    Unconfirmed,
}

/// Confirm the persisted consent state without applying defaults to an unreadable file.
///
/// Only a literal YAML boolean false is withdrawn consent. Missing, blank,
/// malformed, wrongly typed, or non-regular files are all [`RealProfileConsent::Unconfirmed`].
#[must_use]
pub fn confirm_real_profile_consent(config_path: &Path) -> RealProfileConsent {
    let saved =
        read_nofollow_string(config_path, MAX_CONFIG_BYTES, "config file").and_then(|raw| {
            raw.map_or_else(
                || Err(HermesError::Config("config file does not exist".to_owned())),
                |raw| parse_saved_configuration(&raw),
            )
        });
    let Ok(saved) = saved else {
        return RealProfileConsent::Unconfirmed;
    };
    let Some(browser) = saved.browser else {
        return RealProfileConsent::Unconfirmed;
    };
    match browser.use_real_profile {
        Some(false) => RealProfileConsent::ExplicitlyDisabled,
        Some(true) => {
            let settings = SavedConfiguration {
                browser: Some(browser),
            }
            .into_settings();
            RealProfileChoice::from_settings(&settings)
                .map_or(RealProfileConsent::Unconfirmed, RealProfileConsent::Enabled)
        }
        None => RealProfileConsent::Unconfirmed,
    }
}

/// Read both saved selectors atomically from one configuration document.
pub fn load_real_profile_choice(config_path: &Path) -> HermesResult<RealProfileChoice> {
    RealProfileChoice::from_settings(&load_real_profile_settings(config_path)?)
}

/// The saved browser settings changed while an operation was using them.
///
/// No browser failed, so none may stand in for the real profile: a caller
/// routing real-profile sessions returns this dedicated error, runs nothing,
/// and asks for a retry instead of falling back to a signed-out browser or
/// blaming the Chromium install.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RealProfileSettingsChanged;

impl RealProfileSettingsChanged {
    /// The routing error for a call that was using the settings.
    ///
    /// Nothing was run, and no stand-in browser may be launched.
    #[must_use]
    pub fn routing_error(&self) -> String {
        format!("The user's browser profile can't be used: {self} Nothing was run.")
    }
}

impl std::fmt::Display for RealProfileSettingsChanged {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "the browser settings changed just now. Retry.")
    }
}

impl std::error::Error for RealProfileSettingsChanged {}

impl From<RealProfileSettingsChanged> for HermesError {
    fn from(error: RealProfileSettingsChanged) -> Self {
        Self::Config(error.routing_error())
    }
}

/// The one process-local record naming which identity a real-profile CDP URL serves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ActiveOwnerRecord {
    cdp_url: String,
    choice: RealProfileChoice,
    identity: RealProfileIdentity,
}

impl ActiveOwnerRecord {
    fn new(
        cdp_url: &str,
        choice: RealProfileChoice,
        identity: RealProfileIdentity,
    ) -> HermesResult<Self> {
        if cdp_url.len() > 2048 || cdp_url.chars().any(char::is_control) {
            return Err(HermesError::Validation(
                "real-profile CDP URL is too long or contains control characters".to_owned(),
            ));
        }
        let parsed = Url::parse(cdp_url).map_err(|_| {
            HermesError::Validation("real-profile CDP URL must be absolute".to_owned())
        })?;
        let loopback = match parsed.host() {
            Some(UrlHost::Domain(host)) => host.eq_ignore_ascii_case("localhost"),
            Some(UrlHost::Ipv4(address)) => address.is_loopback(),
            Some(UrlHost::Ipv6(address)) => address.is_loopback(),
            None => false,
        };
        if !matches!(parsed.scheme(), "http" | "https" | "ws" | "wss")
            || !loopback
            || !parsed.username().is_empty()
            || parsed.password().is_some()
            || parsed.query().is_some()
            || parsed.fragment().is_some()
        {
            return Err(HermesError::Security(
                "real-profile CDP URL must be a credential-free loopback endpoint".to_owned(),
            ));
        }
        Ok(Self {
            cdp_url: cdp_url.to_owned(),
            choice,
            identity,
        })
    }

    /// Loopback CDP URL whose identity this record names.
    #[must_use]
    pub fn cdp_url(&self) -> &str {
        &self.cdp_url
    }

    /// Saved selectors for which the browser was launched.
    #[must_use]
    pub const fn choice(&self) -> &RealProfileChoice {
        &self.choice
    }

    /// Browser and source profile served by this browser.
    #[must_use]
    pub const fn identity(&self) -> &RealProfileIdentity {
        &self.identity
    }
}

fn owner_endpoint_is_live(cdp_url: &str) -> bool {
    let Ok(parsed) = Url::parse(cdp_url) else {
        return false;
    };
    let Some(port) = parsed.port_or_known_default() else {
        return false;
    };
    let probe = |address| TcpStream::connect_timeout(&address, Duration::from_millis(100)).is_ok();
    match parsed.host() {
        Some(UrlHost::Ipv4(address)) => probe(SocketAddr::new(IpAddr::V4(address), port)),
        Some(UrlHost::Ipv6(address)) => probe(SocketAddr::new(IpAddr::V6(address), port)),
        Some(UrlHost::Domain(host)) if host.eq_ignore_ascii_case("localhost") => {
            probe(SocketAddr::new(IpAddr::V6(Ipv6Addr::LOCALHOST), port))
                || probe(SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), port))
        }
        _ => false,
    }
}

impl ActiveOwnerRecord {
    fn is_live(&self) -> bool {
        owner_endpoint_is_live(&self.cdp_url)
    }
}

/// Most records one read of the active owner probes before it returns the
/// latest one as published.
///
/// Each probe runs with the registry lock released, so a publisher can
/// replace a dead owner while it is being probed. The replacement is probed
/// in its turn; the bound keeps a registry under constant replacement from
/// keeping a reader probing without end.
const MAX_CURRENT_PROBES: usize = 4;

/// Mutex-protected replacement of the single active real-profile owner.
#[derive(Debug, Default)]
pub struct ActiveProfileRegistry {
    record: Mutex<Option<ActiveOwnerRecord>>,
}

impl ActiveProfileRegistry {
    /// Lock the record, recovering it if another thread panicked while
    /// holding the lock.
    ///
    /// The record is plain data whose integrity a panic cannot corrupt, and
    /// treating a poisoned lock as "no owner" would let a second browser be
    /// launched over a live one.
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<ActiveOwnerRecord>> {
        self.record
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// Replace any previous owner, never accumulating identities for different launches.
    pub fn publish(
        &self,
        cdp_url: &str,
        choice: RealProfileChoice,
        identity: RealProfileIdentity,
    ) -> HermesResult<()> {
        let record = ActiveOwnerRecord::new(cdp_url, choice, identity)?;
        *self.lock() = Some(record);
        Ok(())
    }

    /// Return the choice served by `cdp_url`, excluding dead or superseded owners.
    #[must_use]
    pub fn choice_for(&self, cdp_url: &str) -> Option<RealProfileChoice> {
        let current = self.current()?;
        (current.cdp_url == cdp_url).then_some(current.choice)
    }

    /// Return the running identity only when it still serves `choice` and is live.
    #[must_use]
    pub fn running_identity(&self, choice: &RealProfileChoice) -> Option<RealProfileIdentity> {
        let current = self.current()?;
        (&current.choice == choice).then_some(current.identity)
    }

    /// Copy the live current record, dropping a verifiably dead owner first.
    ///
    /// Liveness is probed with the lock released: the probe opens a network
    /// connection, and holding the registry for its duration would stall every
    /// publisher and reader. The record is cleared only when it is still the
    /// one that was found dead, so an owner published meanwhile is kept, and
    /// that replacement is then probed in its turn. A reader therefore
    /// never sees "no owner" because the owner it happened to read was
    /// replaced while it was being probed.
    #[must_use]
    pub fn current(&self) -> Option<ActiveOwnerRecord> {
        self.current_with(ActiveOwnerRecord::is_live)
    }

    /// [`Self::current`] with the liveness probe supplied by the caller.
    ///
    /// The probe runs with the lock released, so it may publish to this
    /// registry: a test uses that to interleave a publication with a probe.
    fn current_with(
        &self,
        mut live: impl FnMut(&ActiveOwnerRecord) -> bool,
    ) -> Option<ActiveOwnerRecord> {
        for _ in 0..MAX_CURRENT_PROBES {
            let snapshot = self.lock().clone();
            if snapshot.as_ref().is_some_and(|record| !live(record)) {
                let mut current = self.lock();
                if current.as_ref() == snapshot.as_ref() {
                    // The dead owner is still the current one and is dropped.
                    *current = None;
                    return None;
                }
                // Another thread published a replacement while the stale
                // owner was probed. The replacement is kept and probed in
                // its turn.
                continue;
            }
            return snapshot;
        }
        // Publishers replaced the record throughout every probe. The latest
        // record is returned as published, without a probe of its own: an
        // owner that turns out to be dead costs one refused launch, while a
        // live owner reported missing would cost a second browser on a
        // profile that is in use.
        self.lock().clone()
    }

    /// Clear the owner only when the caller still names its current CDP URL.
    pub fn clear_if_current(&self, cdp_url: &str) -> HermesResult<()> {
        let mut current = self.lock();
        if current
            .as_ref()
            .is_some_and(|record| record.cdp_url == cdp_url)
        {
            *current = None;
        }
        Ok(())
    }
}

static ACTIVE_OWNER: LazyLock<ActiveProfileRegistry> =
    LazyLock::new(ActiveProfileRegistry::default);

/// Publish the process's one real-profile browser identity.
pub fn publish_active_profile(
    cdp_url: &str,
    choice: RealProfileChoice,
    identity: RealProfileIdentity,
) -> HermesResult<()> {
    ACTIVE_OWNER.publish(cdp_url, choice, identity)
}

/// Return the choice represented by `cdp_url`, or `None` for another browser.
#[must_use]
pub fn served_profile_choice(cdp_url: &str) -> Option<RealProfileChoice> {
    ACTIVE_OWNER.choice_for(cdp_url)
}

/// Return the active identity only while it serves exactly `choice`.
#[must_use]
pub fn running_real_profile(choice: &RealProfileChoice) -> Option<RealProfileIdentity> {
    ACTIVE_OWNER.running_identity(choice)
}

/// Clear the active owner when its URL has not already been replaced.
pub fn clear_active_profile(cdp_url: &str) -> HermesResult<()> {
    ACTIVE_OWNER.clear_if_current(cdp_url)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HostPlatform {
    Linux,
    MacOs,
    Windows,
    Unsupported,
}

impl HostPlatform {
    fn detect() -> Self {
        match env::consts::OS {
            "linux" => Self::Linux,
            "macos" => Self::MacOs,
            "windows" => Self::Windows,
            _ => Self::Unsupported,
        }
    }

    const fn label(self) -> &'static str {
        match self {
            Self::Linux => "Linux",
            Self::MacOs => "Darwin",
            Self::Windows => "Windows",
            Self::Unsupported => "unsupported",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum DefaultBrowser {
    Known(String),
    UnsupportedChannel,
    Unsupported,
    Unknown,
}

#[derive(Debug)]
struct BrowserSpec {
    key: &'static str,
    label: &'static str,
    mac_app: &'static str,
    mac_support: &'static [&'static str],
    win_install: &'static [&'static str],
    win_bins: &'static [&'static str],
    win_profile: &'static [&'static str],
    linux_bins: &'static [&'static str],
    linux_paths: &'static [&'static str],
    linux_config: &'static str,
}

const BROWSERS: &[BrowserSpec] = &[
    BrowserSpec {
        key: "chrome",
        label: "Google Chrome",
        mac_app: "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        mac_support: &["Google", "Chrome"],
        win_install: &["Google", "Chrome"],
        win_bins: &["chrome.exe", "chrome"],
        win_profile: &["Google", "Chrome", "User Data"],
        linux_bins: &["google-chrome", "google-chrome-stable"],
        linux_paths: &[
            "/opt/google/chrome/chrome",
            "/usr/bin/google-chrome",
            "/usr/bin/google-chrome-stable",
        ],
        linux_config: "google-chrome",
    },
    BrowserSpec {
        key: "chromium",
        label: "Chromium",
        mac_app: "/Applications/Chromium.app/Contents/MacOS/Chromium",
        mac_support: &["Chromium"],
        win_install: &["Chromium"],
        win_bins: &["chromium.exe", "chrome.exe", "chromium"],
        win_profile: &["Chromium", "User Data"],
        linux_bins: &["chromium-browser", "chromium"],
        linux_paths: &["/usr/bin/chromium-browser", "/usr/bin/chromium"],
        linux_config: "chromium",
    },
    BrowserSpec {
        key: "brave",
        label: "Brave",
        mac_app: "/Applications/Brave Browser.app/Contents/MacOS/Brave Browser",
        mac_support: &["BraveSoftware", "Brave-Browser"],
        win_install: &["BraveSoftware", "Brave-Browser"],
        win_bins: &["brave.exe", "brave"],
        win_profile: &["BraveSoftware", "Brave-Browser", "User Data"],
        linux_bins: &["brave-browser", "brave-browser-stable", "brave"],
        linux_paths: &[
            "/usr/bin/brave-browser",
            "/usr/bin/brave-browser-stable",
            "/usr/bin/brave",
            "/snap/bin/brave",
            "/opt/brave.com/brave/brave-browser",
            "/opt/brave.com/brave/brave",
            "/opt/brave-bin/brave",
        ],
        linux_config: "BraveSoftware/Brave-Browser",
    },
    BrowserSpec {
        key: "brave-origin",
        label: "Brave Origin",
        mac_app: "/Applications/Brave Origin.app/Contents/MacOS/Brave Origin",
        mac_support: &["BraveSoftware", "Brave-Origin"],
        win_install: &["BraveSoftware", "Brave-Origin"],
        win_bins: &["brave-origin.exe", "brave.exe", "brave-origin", "brave"],
        win_profile: &["BraveSoftware", "Brave-Origin", "User Data"],
        linux_bins: &["brave-origin"],
        linux_paths: &[
            "/usr/bin/brave-origin",
            "/opt/brave.com/brave-origin/brave-origin",
        ],
        linux_config: "BraveSoftware/Brave-Origin",
    },
    BrowserSpec {
        key: "edge",
        label: "Microsoft Edge",
        mac_app: "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
        mac_support: &["Microsoft Edge"],
        win_install: &["Microsoft", "Edge"],
        win_bins: &["msedge.exe", "msedge"],
        win_profile: &["Microsoft", "Edge", "User Data"],
        linux_bins: &["microsoft-edge", "microsoft-edge-stable", "msedge"],
        linux_paths: &[
            "/usr/bin/microsoft-edge",
            "/usr/bin/microsoft-edge-stable",
            "/opt/microsoft/msedge/microsoft-edge",
            "/opt/microsoft/msedge/msedge",
        ],
        linux_config: "microsoft-edge",
    },
];

fn browser_spec(key: &str) -> Option<&'static BrowserSpec> {
    BROWSERS.iter().find(|browser| browser.key == key)
}

fn map_linux_default(raw: &str) -> DefaultBrowser {
    const CHANNELS: &[&str] = &[
        "google-chrome-beta",
        "google-chrome-unstable",
        "google-chrome-canary",
        "com.google.chrome.beta",
        "com.google.chrome.dev",
        "com.google.chrome.canary",
        "microsoft-edge-beta",
        "microsoft-edge-dev",
        "microsoft-edge-canary",
        "brave-browser-beta",
        "brave-browser-nightly",
        "brave-browser-dev",
        "brave-origin-beta",
        "brave-origin-nightly",
        "brave-origin-dev",
    ];
    const STABLE: &[(&str, &str)] = &[
        ("brave-origin", "brave-origin"),
        ("google-chrome", "chrome"),
        ("com.google.chrome", "chrome"),
        ("chromium", "chromium"),
        ("brave", "brave"),
        ("microsoft-edge", "edge"),
        ("com.microsoft.edge", "edge"),
        ("msedge", "edge"),
    ];
    let desktop = raw.trim().to_ascii_lowercase();
    if CHANNELS.iter().any(|fragment| desktop.contains(fragment)) {
        return DefaultBrowser::UnsupportedChannel;
    }
    STABLE
        .iter()
        .find(|(fragment, _)| desktop.contains(fragment))
        .map_or(DefaultBrowser::Unsupported, |(_, key)| {
            DefaultBrowser::Known((*key).to_owned())
        })
}

fn map_bundle_identifier(bundle: &str) -> DefaultBrowser {
    const CHANNELS: &[&str] = &[
        "com.google.chrome.beta",
        "com.google.chrome.dev",
        "com.google.chrome.canary",
        "com.microsoft.edgemac.beta",
        "com.microsoft.edgemac.dev",
        "com.microsoft.edgemac.canary",
        "com.brave.browser.beta",
        "com.brave.browser.nightly",
        "com.brave.browser.origin.beta",
        "com.brave.browser.origin.dev",
        "com.brave.browser.origin.nightly",
    ];
    let normalized = bundle.trim().to_ascii_lowercase();
    if CHANNELS.contains(&normalized.as_str()) {
        return DefaultBrowser::UnsupportedChannel;
    }
    let key = match normalized.as_str() {
        "com.google.chrome" => "chrome",
        "com.microsoft.edgemac" => "edge",
        "com.brave.browser" => "brave",
        "com.brave.browser.origin" => "brave-origin",
        "org.chromium.chromium" => "chromium",
        _ => return DefaultBrowser::Unsupported,
    };
    DefaultBrowser::Known(key.to_owned())
}

fn map_windows_progid(raw: &str) -> DefaultBrowser {
    const CHANNELS: &[&str] = &[
        "chromebhtml",
        "chromedhtml",
        "chromesshtml",
        "chromecanaryhtml",
        "msedgebhtml",
        "msedgedhtml",
        "msedgechtml",
        "bravebetahtml",
        "bravenightlyhtml",
        "braveobhtml",
        "braveodhtml",
        "braveoshtm",
    ];
    const STABLE: &[(&str, &str)] = &[
        ("braveohtml", "brave-origin"),
        ("chromehtml", "chrome"),
        ("msedgehtm", "edge"),
        ("bravehtml", "brave"),
        ("chromiumhtm", "chromium"),
    ];
    let progid = raw.trim().to_ascii_lowercase();
    if CHANNELS.iter().any(|channel| progid.starts_with(channel)) {
        return DefaultBrowser::UnsupportedChannel;
    }
    STABLE
        .iter()
        .find(|(prefix, _)| progid.starts_with(prefix))
        .map_or(DefaultBrowser::Unsupported, |(_, key)| {
            DefaultBrowser::Known((*key).to_owned())
        })
}

/// Output of a default-browser probe that finished inside its deadline.
struct ProbeOutput {
    /// Whether the tool exited successfully.
    success: bool,
    /// Bounded standard output of the tool.
    stdout: String,
}

/// Longest a default-browser probe may run before it is ended.
const PROBE_TIMEOUT: Duration = Duration::from_secs(5);

/// Interval between checks on a running probe.
const PROBE_POLL_INTERVAL: Duration = Duration::from_millis(20);

/// Most bytes of a probe's standard output that are kept.
const PROBE_OUTPUT_LIMIT: usize = 64 * 1024;

/// First existing tool among `candidates`, each an absolute path.
fn probe_tool(candidates: &[&str]) -> Option<PathBuf> {
    candidates
        .iter()
        .map(PathBuf::from)
        .find(|candidate| candidate.is_absolute() && candidate.is_file())
}

/// Environment a default-browser probe receives.
///
/// It is rebuilt from a handful of basics instead of inherited: the probe
/// runs inside the user's session, whose environment often carries API keys
/// and tokens that have nothing to do with finding a browser. The search path
/// keeps only absolute entries, so nothing can be resolved from the working
/// directory.
fn probe_environment() -> Vec<(String, std::ffi::OsString)> {
    let mut environment: Vec<(String, std::ffi::OsString)> = Vec::new();
    for key in ["PATH", "HOME", "LANG", "LC_ALL", "LC_CTYPE", "TZ"] {
        let Some(value) = std::env::var_os(key) else {
            continue;
        };
        let value = if key == "PATH" {
            let Some(absolute) = absolute_search_path(&value) else {
                continue;
            };
            absolute
        } else {
            value
        };
        environment.push((key.to_owned(), value));
    }
    #[cfg(windows)]
    for key in ["SYSTEMROOT", "TEMP", "TMP"] {
        if let Some(value) = std::env::var_os(key) {
            environment.push((key.to_owned(), value));
        }
    }
    environment
}

/// Keep only the absolute entries of a `PATH`-style value.
fn absolute_search_path(value: &std::ffi::OsStr) -> Option<std::ffi::OsString> {
    let kept: Vec<PathBuf> = std::env::split_paths(value)
        .filter(|entry| entry.is_absolute())
        .collect();
    (!kept.is_empty())
        .then(|| std::env::join_paths(kept).ok())
        .flatten()
}

/// Read at most `limit` bytes from `reader`.
fn read_capped(
    reader: impl std::io::Read + Send + 'static,
    limit: usize,
) -> std::io::Result<Vec<u8>> {
    let mut captured = Vec::new();
    reader
        .take(limit.saturating_add(1) as u64)
        .read_to_end(&mut captured)?;
    captured.truncate(limit);
    Ok(captured)
}

/// End a probe and every process it started, then reap it.
fn end_probe_process(child: &mut std::process::Child) {
    #[cfg(unix)]
    {
        use rustix::process::{Pid, Signal};

        if let Some(group) = i32::try_from(child.id()).ok().and_then(Pid::from_raw) {
            let _ = rustix::process::kill_process_group(group, Signal::KILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

/// Run a default-browser probe tool under a deadline.
///
/// The tool is started from the absolute path `program`, never looked up on
/// `PATH`, with the environment rebuilt by [`probe_environment`]. Its output
/// is capped, its standard error is discarded, and a tool that has not exited
/// when `timeout` passes is ended together with any process it started.
/// Returns `None` when the tool cannot be run or does not finish in time.
fn run_probe(program: &Path, arguments: &[&str], timeout: Duration) -> Option<ProbeOutput> {
    if !program.is_absolute() || !program.is_file() {
        return None;
    }
    let mut command = Command::new(program);
    command
        .args(arguments)
        .env_clear()
        .envs(probe_environment())
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null());
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        command.process_group(0);
    }
    let mut child = command.spawn().ok()?;
    let stdout = child.stdout.take()?;
    let (sender, receiver) = std::sync::mpsc::channel();
    let _reader = std::thread::Builder::new()
        .name("browser-default-probe".to_owned())
        .spawn(move || {
            let _send_result = sender.send(read_capped(stdout, PROBE_OUTPUT_LIMIT));
        });
    let deadline = Instant::now() + timeout;
    let mut status = None;
    loop {
        match child.try_wait() {
            Ok(Some(exited)) => {
                status = Some(exited);
                break;
            }
            Ok(None) => {}
            Err(_) => break,
        }
        if Instant::now() >= deadline {
            break;
        }
        std::thread::sleep(
            PROBE_POLL_INTERVAL.min(deadline.saturating_duration_since(Instant::now())),
        );
    }
    if status.is_none() {
        end_probe_process(&mut child);
    }
    // The reader meets end of input once every process holding the pipe is
    // gone. Its result is collected with a bound, and the thread is left to
    // finish on its own if a process that escaped the group keeps the pipe.
    let stdout = receiver
        .recv_timeout(PROBE_TIMEOUT)
        .ok()
        .and_then(Result::ok)
        .unwrap_or_default();
    let status = status?;
    Some(ProbeOutput {
        success: status.success(),
        stdout: String::from_utf8_lossy(&stdout).into_owned(),
    })
}

/// Tools that report the default browser on Linux.
const LINUX_DEFAULT_PROBES: &[&str] = &["/usr/bin/xdg-settings", "/bin/xdg-settings"];

/// Tool that reports the default browser on macOS.
const MACOS_DEFAULT_PROBE: &str = "/usr/bin/defaults";

fn detect_linux_default() -> DefaultBrowser {
    let Some(output) = probe_tool(LINUX_DEFAULT_PROBES)
        .and_then(|tool| run_probe(&tool, &["get", "default-web-browser"], PROBE_TIMEOUT))
    else {
        return DefaultBrowser::Unknown;
    };
    if !output.success {
        return DefaultBrowser::Unknown;
    }
    map_linux_default(&output.stdout)
}

const WINDOWS_USER_CHOICE_LATEST: &str =
    r"HKCU\Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoiceLatest";
const WINDOWS_USER_CHOICE_LEGACY: &str =
    r"HKCU\Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice";

fn parse_windows_user_choice(raw: &str) -> Option<DefaultBrowser> {
    raw.lines()
        .find(|line| line.contains("ProgId"))
        .and_then(|line| line.split_whitespace().last())
        .map(map_windows_progid)
}

fn windows_default_from_outputs(latest: Option<&str>, legacy: Option<&str>) -> DefaultBrowser {
    latest
        .and_then(parse_windows_user_choice)
        .or_else(|| legacy.and_then(parse_windows_user_choice))
        .unwrap_or(DefaultBrowser::Unknown)
}

fn query_windows_user_choice(path: &str) -> Option<String> {
    let tool = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|root| root.is_absolute())
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"))
        .join("System32")
        .join("reg.exe");
    let output = run_probe(&tool, &["query", path, "/v", "ProgId"], PROBE_TIMEOUT)?;
    output.success.then_some(output.stdout)
}

fn detect_windows_default() -> DefaultBrowser {
    let latest = query_windows_user_choice(WINDOWS_USER_CHOICE_LATEST);
    let legacy = query_windows_user_choice(WINDOWS_USER_CHOICE_LEGACY);
    windows_default_from_outputs(latest.as_deref(), legacy.as_deref())
}

fn parse_launch_services_default(raw: &str) -> DefaultBrowser {
    let mut http = None;
    let mut https = None;
    for record in raw.split('}') {
        let value_for = |key: &str| {
            record.lines().find_map(|line| {
                let trimmed = line.trim();
                if !trimmed.starts_with(key) {
                    return None;
                }
                trimmed
                    .split_once('=')
                    .map(|(_, value)| value.trim().trim_end_matches(';').trim_matches('"'))
            })
        };
        let Some(scheme) = value_for("LSHandlerURLScheme") else {
            continue;
        };
        let Some(bundle) = value_for("LSHandlerRoleAll") else {
            continue;
        };
        let detected = map_bundle_identifier(bundle);
        match scheme {
            "https" => https = Some(detected),
            "http" => http = Some(detected),
            _ => {}
        }
    }
    https.or(http).unwrap_or(DefaultBrowser::Unknown)
}

fn detect_macos_default() -> DefaultBrowser {
    let tool = Path::new(MACOS_DEFAULT_PROBE);
    let Some(output) = run_probe(
        tool,
        &[
            "read",
            "com.apple.LaunchServices/com.apple.launchservices.secure.plist",
            "LSHandlers",
        ],
        PROBE_TIMEOUT,
    ) else {
        return DefaultBrowser::Unknown;
    };
    if !output.success {
        return DefaultBrowser::Unknown;
    }
    parse_launch_services_default(&output.stdout)
}

fn detect_default(platform: HostPlatform) -> DefaultBrowser {
    match platform {
        HostPlatform::Linux => detect_linux_default(),
        HostPlatform::MacOs => detect_macos_default(),
        HostPlatform::Windows => detect_windows_default(),
        HostPlatform::Unsupported => DefaultBrowser::Unknown,
    }
}

#[derive(Debug)]
struct Host {
    platform: HostPlatform,
    home: PathBuf,
    config_home: PathBuf,
    local_app_data: PathBuf,
    install_roots: Vec<PathBuf>,
    path: Option<OsString>,
    default: DefaultBrowser,
    known_paths: bool,
}

impl Host {
    fn detect() -> HermesResult<Self> {
        let platform = HostPlatform::detect();
        let home = user_home_dir()?;
        let config_home = env::var_os("XDG_CONFIG_HOME")
            .filter(|value| !value.is_empty())
            .map_or_else(|| home.join(".config"), PathBuf::from);
        let local_app_data = env::var_os("LOCALAPPDATA")
            .filter(|value| !value.is_empty())
            .map_or_else(|| home.join("AppData").join("Local"), PathBuf::from);
        let install_roots = ["ProgramFiles", "ProgramFiles(x86)", "LOCALAPPDATA"]
            .into_iter()
            .filter_map(env::var_os)
            .filter(|value| !value.is_empty())
            .map(PathBuf::from)
            .collect();
        Ok(Self {
            platform,
            home,
            config_home,
            local_app_data,
            install_roots,
            path: env::var_os("PATH"),
            default: detect_default(platform),
            known_paths: true,
        })
    }

    fn executable(&self, browser: &BrowserSpec) -> Option<PathBuf> {
        let constants: &[&str] = if self.known_paths {
            match self.platform {
                HostPlatform::Linux => browser.linux_paths,
                HostPlatform::MacOs => std::slice::from_ref(&browser.mac_app),
                HostPlatform::Windows | HostPlatform::Unsupported => &[],
            }
        } else {
            &[]
        };
        for candidate in constants {
            let path = PathBuf::from(candidate);
            if is_plain_executable(&path) {
                return Some(path);
            }
        }
        let names: &[&str] = match self.platform {
            HostPlatform::Linux => browser.linux_bins,
            HostPlatform::Windows => browser.win_bins,
            HostPlatform::MacOs | HostPlatform::Unsupported => &[],
        };
        for directory in self.path.as_deref().into_iter().flat_map(env::split_paths) {
            for name in names {
                let candidate = directory.join(name);
                if is_plain_executable(&candidate) {
                    return Some(candidate);
                }
            }
        }
        if self.platform == HostPlatform::Windows {
            return self.windows_installed_executable(browser);
        }
        None
    }

    fn windows_install_directory(root: &Path, browser: &BrowserSpec) -> PathBuf {
        browser
            .win_install
            .iter()
            .fold(root.to_path_buf(), |path, component| path.join(component))
            .join("Application")
    }

    fn windows_installed_executable(&self, browser: &BrowserSpec) -> Option<PathBuf> {
        for root in &self.install_roots {
            let directory = Self::windows_install_directory(root, browser);
            for executable in browser.win_bins {
                let candidate = directory.join(executable);
                if is_plain_executable(&candidate) {
                    return Some(candidate);
                }
            }
        }
        None
    }

    fn data_dir(&self, browser: &BrowserSpec) -> PathBuf {
        match self.platform {
            HostPlatform::MacOs => self
                .home
                .join("Library")
                .join("Application Support")
                .join(browser.mac_support.join("/")),
            HostPlatform::Windows => self.local_app_data.join(browser.win_profile.join("/")),
            HostPlatform::Linux | HostPlatform::Unsupported => self.linux_data_dir(browser),
        }
    }

    fn linux_data_dir(&self, browser: &BrowserSpec) -> PathBuf {
        let native = self.config_home.join(browser.linux_config);
        let mut candidates = vec![native.clone()];
        if browser.key == "chromium" {
            candidates.push(self.home.join("snap/chromium/common/chromium"));
        } else if browser.key == "brave" {
            candidates.push(
                self.home
                    .join("snap/brave/current/.config/BraveSoftware/Brave-Browser"),
            );
        }
        let flatpak = match browser.key {
            "chrome" => Some("com.google.Chrome"),
            "chromium" => Some("org.chromium.Chromium"),
            "brave" => Some("com.brave.Browser"),
            "edge" => Some("com.microsoft.Edge"),
            _ => None,
        };
        if let Some(flatpak) = flatpak {
            candidates.push(
                self.home
                    .join(".var/app")
                    .join(flatpak)
                    .join("config")
                    .join(browser.linux_config),
            );
        }
        candidates
            .into_iter()
            .find(|path| fs::symlink_metadata(path).is_ok())
            .unwrap_or(native)
    }
}

fn is_plain_executable(path: &Path) -> bool {
    let Ok(metadata) = fs::symlink_metadata(path) else {
        return false;
    };
    if is_link_metadata(&metadata) || !metadata.is_file() {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        metadata.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    {
        true
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DirectoryStatus {
    Missing,
    Readable,
    AccessDenied,
    Rejected,
}

fn inspect_directory(path: &Path) -> DirectoryStatus {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return DirectoryStatus::Missing,
        Err(_) => return DirectoryStatus::AccessDenied,
    };
    if is_link_metadata(&metadata) || !metadata.is_dir() {
        return DirectoryStatus::Rejected;
    }
    match fs::read_dir(path) {
        Ok(_) => DirectoryStatus::Readable,
        Err(_) => DirectoryStatus::AccessDenied,
    }
}

/// One source profile suitable for both display and launch resolution.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RealProfileInfo {
    /// Plain directory name accepted by `browser.real_profile_pin`.
    pub directory: String,
    /// Sanitized display name from Chromium's `Local State`, or the directory name.
    pub name: String,
    /// Whether an unpinned launch would currently select this directory.
    pub last_used: bool,
}

#[derive(Debug, Clone, Default)]
struct SourceProfiles {
    profiles: Vec<RealProfileInfo>,
    last_used: Option<String>,
    last_used_error: Option<String>,
}

fn safe_display_name(raw: Option<&str>, fallback: &str) -> String {
    let Some(raw) = raw.map(str::trim).filter(|name| {
        !name.is_empty()
            && name.chars().count() <= MAX_PROFILE_NAME_CHARS
            && !name.chars().any(char::is_control)
    }) else {
        return fallback.to_owned();
    };
    let name = raw
        .chars()
        .filter(|character| {
            !matches!(
                character,
                '\u{061c}'
                    | '\u{200b}'..='\u{200f}'
                    | '\u{2028}'..='\u{202e}'
                    | '\u{2060}'..='\u{206f}'
                    | '\u{feff}'
                    | '\u{e0000}'..='\u{e007f}'
            )
        })
        .collect::<String>();
    let name = name.trim();
    if name.is_empty() {
        fallback.to_owned()
    } else {
        name.to_owned()
    }
}

fn read_local_state(data_dir: &Path) -> HermesResult<Option<serde_json::Value>> {
    let path = data_dir.join("Local State");
    let Some(raw) = read_nofollow_string(&path, MAX_LOCAL_STATE_BYTES, "browser Local State")?
    else {
        return Ok(None);
    };
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    Ok(Some(serde_json::from_str(raw)?))
}

fn profile_display_names(
    state: Option<&serde_json::Value>,
) -> serde_json::Map<String, serde_json::Value> {
    state
        .and_then(|state| state.get("profile"))
        .and_then(|profile| profile.get("info_cache"))
        .and_then(serde_json::Value::as_object)
        .cloned()
        .unwrap_or_default()
}

fn recorded_last_used(state: Option<&serde_json::Value>) -> HermesResult<Option<String>> {
    let last_used = state
        .and_then(|state| state.get("profile"))
        .and_then(|profile| profile.get("last_used"))
        .and_then(serde_json::Value::as_str);
    match last_used {
        Some(raw) if !raw.trim().is_empty() => normalize_real_profile_pin(raw),
        _ => Ok(None),
    }
}

fn source_profiles(data_dir: &Path) -> SourceProfiles {
    let mut result = SourceProfiles::default();
    let state = read_local_state(data_dir).unwrap_or_else(|_| {
        result.last_used_error = Some(
            "Chromium Local State could not be read safely; pin a profile explicitly".to_owned(),
        );
        None
    });
    let names = profile_display_names(state.as_ref());
    result.last_used = recorded_last_used(state.as_ref()).unwrap_or_else(|_| {
        result.last_used_error = Some(
            "Chromium Local State names an invalid source directory; pin a profile explicitly"
                .to_owned(),
        );
        None
    });
    let Ok(entries) = fs::read_dir(data_dir) else {
        result.last_used_error = Some("the browser profile directory cannot be listed".to_owned());
        return result;
    };
    let mut directories = Vec::new();
    for (index, entry) in entries.enumerate() {
        if index >= MAX_PROFILE_ENTRIES {
            result.last_used_error =
                Some("the browser profile directory has too many entries".to_owned());
            break;
        }
        let Ok(entry) = entry else {
            result.last_used_error =
                Some("a browser profile entry could not be inspected".to_owned());
            continue;
        };
        let Ok(directory) = entry.file_name().into_string() else {
            continue;
        };
        if normalize_real_profile_pin(&directory)
            .ok()
            .flatten()
            .as_deref()
            != Some(directory.as_str())
        {
            continue;
        }
        directories.push((directory, entry.path()));
    }
    directories.sort_by(|left, right| left.0.cmp(&right.0));
    for (directory, path) in directories {
        if inspect_directory(&path) != DirectoryStatus::Readable {
            continue;
        }
        let display = names
            .get(&directory)
            .and_then(|metadata| metadata.get("name"))
            .and_then(serde_json::Value::as_str);
        result.profiles.push(RealProfileInfo {
            name: safe_display_name(display, &directory),
            directory,
            last_used: false,
        });
    }
    for profile in &mut result.profiles {
        profile.last_used = result.last_used.as_deref() == Some(profile.directory.as_str());
    }
    result
}

/// Browser installation and source-profile information shown by the picker.
#[derive(Debug, Clone, Serialize)]
#[allow(clippy::struct_excessive_bools)]
pub struct BrowserCandidate {
    /// Stable browser identifier used in `config.yaml`.
    pub key: String,
    /// Human-readable browser product name.
    pub label: String,
    /// Whether a plain executable accepted by launch discovery exists.
    pub installed: bool,
    /// Whether the native user-data directory is readable and not a symlink.
    pub has_profile: bool,
    /// Whether a data path exists but cannot safely be read.
    pub access_denied: bool,
    /// Whether this browser is the detected system default, even when unusable.
    pub is_system_default: bool,
    /// Whether an unpinned launch could use this browser and one listed profile.
    pub launchable: bool,
    /// Native browser user-data directory, provided for diagnostics only.
    pub data_dir: String,
    /// Readable, plain profile directories accepted by a launch.
    pub profiles: Vec<RealProfileInfo>,
    #[serde(skip)]
    status: DirectoryStatus,
    #[serde(skip)]
    source: SourceProfiles,
}

/// Complete read-only inventory used by the real-profile browser picker.
#[derive(Debug, Clone, Serialize)]
pub struct RealProfileCandidates {
    /// Whether real-profile browsing is implemented on this operating system.
    pub supported: bool,
    /// Host platform name.
    pub platform: String,
    /// Supported system-default browser key, or `None` when none was detected.
    pub detected_default: Option<String>,
    /// Whether the system default is a recognized pre-release channel.
    pub detected_unsupported_channel: bool,
    /// Browser that will actually be reused or launched, never an unusable default.
    pub resolved_browser: Option<String>,
    /// Source profile paired with `resolved_browser`.
    pub resolved_profile: Option<String>,
    /// Saved browser override, if any.
    pub pinned_browser: Option<String>,
    /// Saved source-profile override, if any.
    pub pinned_profile: Option<String>,
    /// Fail-closed resolution error suitable for the picker.
    pub error: Option<String>,
    /// All supported products with explicit usability flags.
    pub browsers: Vec<BrowserCandidate>,
}

fn candidate_for(browser: &BrowserSpec, host: &Host) -> BrowserCandidate {
    let executable = host.executable(browser);
    let data_dir = host.data_dir(browser);
    let status = inspect_directory(&data_dir);
    let source = if status == DirectoryStatus::Readable {
        source_profiles(&data_dir)
    } else {
        SourceProfiles::default()
    };
    let installed = executable.is_some();
    let has_profile = status == DirectoryStatus::Readable;
    let launchable = installed && has_profile && resolve_profile_in(&source, None).is_ok();
    let is_system_default =
        matches!(&host.default, DefaultBrowser::Known(key) if key == browser.key);
    BrowserCandidate {
        key: browser.key.to_owned(),
        label: browser.label.to_owned(),
        installed,
        has_profile,
        access_denied: matches!(
            status,
            DirectoryStatus::AccessDenied | DirectoryStatus::Rejected
        ),
        is_system_default,
        launchable,
        data_dir: data_dir.display().to_string(),
        profiles: source.profiles.clone(),
        status,
        source,
    }
}

fn resolve_profile_in(source: &SourceProfiles, pin: Option<&str>) -> HermesResult<RealProfileInfo> {
    let selected = if let Some(pin) = pin {
        Some(pin.to_owned())
    } else {
        if let Some(error) = &source.last_used_error {
            return Err(HermesError::Config(error.clone()));
        }
        source.last_used.clone()
    };
    let Some(selected) = selected else {
        return Err(HermesError::NotFound(
            "the browser's last-used profile is unknown; choose one explicitly".to_owned(),
        ));
    };
    source
        .profiles
        .iter()
        .find(|profile| profile.directory == selected)
        .cloned()
        .ok_or_else(|| {
            HermesError::NotFound(format!(
                "source profile '{selected}' does not exist as a readable, non-symlink directory"
            ))
        })
}

fn resolve_from_candidates(
    choice: &RealProfileChoice,
    candidates: &RealProfileCandidates,
) -> HermesResult<RealProfileIdentity> {
    if !candidates.supported {
        return Err(HermesError::Validation(
            "real-profile browsing is not supported on this operating system".to_owned(),
        ));
    }
    let browser = if let Some(browser) = &choice.browser {
        browser.clone()
    } else if candidates.detected_unsupported_channel {
        return Err(HermesError::Validation(
            "the system default is an unsupported pre-release Chromium channel; pick a stable browser"
                .to_owned(),
        ));
    } else {
        candidates.detected_default.clone().ok_or_else(|| {
            HermesError::NotFound(
                "no supported Chromium system default was detected; pick an installed browser"
                    .to_owned(),
            )
        })?
    };
    let candidate = candidates
        .browsers
        .iter()
        .find(|candidate| candidate.key == browser)
        .ok_or_else(|| HermesError::Config("the selected browser is not supported".to_owned()))?;
    if !candidate.installed {
        let context = if choice.browser.is_some() {
            "the selected browser"
        } else {
            "the system default browser"
        };
        return Err(HermesError::NotFound(format!(
            "{context}, {label}, is not installed with a launchable plain executable",
            label = candidate.label
        )));
    }
    if candidate.status != DirectoryStatus::Readable {
        return Err(HermesError::NotFound(format!(
            "{label} has no readable, non-symlink user-data directory; launch it once or pick another browser",
            label = candidate.label
        )));
    }
    let profile = resolve_profile_in(&candidate.source, choice.profile.as_deref())?;
    RealProfileIdentity::new(&candidate.key, &profile.directory)
}

fn has_lightpanda_engine(settings: &BrowserConfig) -> bool {
    settings
        .upstream
        .get("engine")
        .and_then(serde_json::Value::as_str)
        .is_some_and(|engine| engine.trim().eq_ignore_ascii_case("lightpanda"))
}

fn build_candidates(settings: &BrowserConfig, host: &Host) -> HermesResult<RealProfileCandidates> {
    let choice = RealProfileChoice::from_settings(settings)?;
    let detected_default = match &host.default {
        DefaultBrowser::Known(key) if browser_spec(key).is_some() => Some(key.clone()),
        _ => None,
    };
    let detected_unsupported_channel = host.default == DefaultBrowser::UnsupportedChannel;
    let browsers = BROWSERS
        .iter()
        .map(|browser| candidate_for(browser, host))
        .collect();
    let mut candidates = RealProfileCandidates {
        supported: host.platform != HostPlatform::Unsupported,
        platform: host.platform.label().to_owned(),
        detected_default,
        detected_unsupported_channel,
        resolved_browser: None,
        resolved_profile: None,
        pinned_browser: choice.browser.clone(),
        pinned_profile: choice.profile.clone(),
        error: None,
        browsers,
    };
    if has_lightpanda_engine(settings) {
        candidates.error = Some(
            "browser.engine conflict: Lightpanda cannot load Chromium source profiles; choose a Chromium engine"
                .to_owned(),
        );
        return Ok(candidates);
    }
    let resolution = resolve_from_candidates(&choice, &candidates);
    match resolution {
        Ok(identity) => {
            candidates.resolved_browser = Some(identity.browser);
            candidates.resolved_profile = Some(identity.profile);
        }
        Err(error) => candidates.error = Some(error.to_string()),
    }
    if let Some(running) = running_real_profile(&choice) {
        candidates.resolved_browser = Some(running.browser);
        candidates.resolved_profile = Some(running.profile);
        candidates.error = None;
    }
    Ok(candidates)
}

/// Discover installed browsers and the exact identity the next launch would accept.
pub fn discover_real_profile_candidates(
    settings: &BrowserConfig,
) -> HermesResult<RealProfileCandidates> {
    let host = Host::detect()?;
    build_candidates(settings, &host)
}

/// Resolve the real-profile identity without substituting another browser or profile.
pub fn resolve_real_profile_identity(
    settings: &BrowserConfig,
) -> HermesResult<RealProfileIdentity> {
    let candidates = discover_real_profile_candidates(settings)?;
    if let Some(identity) = candidates
        .resolved_browser
        .as_deref()
        .zip(candidates.resolved_profile.as_deref())
    {
        return RealProfileIdentity::new(identity.0, identity.1);
    }
    Err(HermesError::NotFound(candidates.error.unwrap_or_else(
        || "no real-profile browser identity could be resolved".to_owned(),
    )))
}

/// Hermes-owned saved profile copies rooted at one profile's `browser-profile` directory.
#[derive(Debug, Clone)]
pub struct ProfileCopyStore {
    root: PathBuf,
}

impl ProfileCopyStore {
    /// Construct a store at an explicit root; operations validate it before every mutation.
    #[must_use]
    pub fn new(root: impl Into<PathBuf>) -> Self {
        Self { root: root.into() }
    }

    /// Construct the conventional saved-copy store below a Hermes profile home.
    #[must_use]
    pub fn for_home(home: &HermesHome) -> Self {
        Self::new(home.root().join("browser-profile"))
    }

    /// Saved-copy root.
    #[must_use]
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Return the source-scoped copy directory, reusing a matching legacy directory.
    ///
    /// A marker that exists but cannot be read proves neither identity nor
    /// emptiness, so it stops resolution instead of permitting a rebuild.
    pub fn copy_dir(&self, browser: &str, source_profile: &str) -> HermesResult<PathBuf> {
        let identity = RealProfileIdentity::new(browser, source_profile)?;
        let own = self.root.join(format!(
            "{browser}@{profile}",
            browser = identity.browser,
            profile = identity.profile
        ));
        match self.snapshot_source(&own)? {
            Some(source) if source == identity.profile => return Ok(own),
            Some(_) => {
                return Err(HermesError::Security(
                    "a source-scoped saved copy has a conflicting completion marker".to_owned(),
                ));
            }
            None => {}
        }
        let legacy = self.root.join(&identity.browser);
        if self.snapshot_source(&legacy)?.as_deref() == Some(identity.profile.as_str()) {
            return Ok(legacy);
        }
        Ok(own)
    }

    fn has_populated_default(copy_dir: &Path) -> bool {
        let default_dir = copy_dir.join("Default");
        if inspect_directory(&default_dir) != DirectoryStatus::Readable {
            return false;
        }
        match fs::read_dir(default_dir) {
            Ok(mut entries) => entries.next().is_some_and(|entry| entry.is_ok()),
            Err(_) => false,
        }
    }

    /// Read and validate a completed marker and its populated `Default/` tree.
    pub fn snapshot_source(&self, copy_dir: &Path) -> HermesResult<Option<String>> {
        match fs::symlink_metadata(&self.root) {
            Ok(metadata) if is_link_metadata(&metadata) || !metadata.is_dir() => {
                return Err(HermesError::Security(
                    "saved profile store is not a plain directory".to_owned(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
        self.validate_copy_path(copy_dir)?;
        match fs::symlink_metadata(copy_dir) {
            Ok(metadata) if is_link_metadata(&metadata) || !metadata.is_dir() => {
                return Err(HermesError::Security(
                    "saved profile copy is not a plain directory".to_owned(),
                ));
            }
            Ok(_) => {}
            Err(error) if error.kind() == ErrorKind::NotFound => return Ok(None),
            Err(error) => return Err(error.into()),
        }
        if !Self::has_populated_default(copy_dir) {
            return Ok(None);
        }
        let Some(raw) = read_nofollow_string(
            &copy_dir.join(SNAPSHOT_COMPLETE_MARKER),
            MAX_SOURCE_MARKER_BYTES,
            "saved profile completion marker",
        )?
        else {
            return Ok(None);
        };
        let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
        let source = normalize_real_profile_pin(raw.trim())?;
        if source.is_some() && snapshot_cut_short(copy_dir)? {
            // a deletion could not finish this copy: the next launch rebuilds
            // it in full instead of treating a half-deleted copy as complete
            return Ok(None);
        }
        Ok(source)
    }

    fn validate_copy_path(&self, copy_dir: &Path) -> HermesResult<()> {
        if copy_dir.parent() != Some(self.root.as_path()) {
            return Err(HermesError::Security(
                "saved profile copy must be a direct child of its store".to_owned(),
            ));
        }
        let Some(name) = copy_dir.file_name().and_then(OsStr::to_str) else {
            return Err(HermesError::Security(
                "saved profile copy name must be valid UTF-8".to_owned(),
            ));
        };
        managed_copy_name(name).map(|_| ()).ok_or_else(|| {
            HermesError::Security("saved profile copy has an unmanaged name".to_owned())
        })
    }
}

/// Identity of the completion marker a partial marker names: its modification
/// time, so a completion marker written since (by a rebuild that knows no
/// partial marker) does not match it.
fn done_marker_version(copy_dir: &Path) -> HermesResult<String> {
    let metadata = match fs::symlink_metadata(copy_dir.join(SNAPSHOT_COMPLETE_MARKER)) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == ErrorKind::NotFound => return Ok("none".to_owned()),
        Err(error) => return Err(error.into()),
    };
    let modified = metadata.modified()?;
    Ok(match modified.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos().to_string(),
        Err(error) => {
            let before_epoch = error.duration().as_nanos();
            format!("-{before_epoch}")
        }
    })
}

/// Whether the completion marker is one a deletion could not remove.
///
/// The partial marker names the exact completion marker it cancels, so a
/// stale partial marker left beside a newer completion marker (written by an
/// older rebuild that knows no partial marker) does not discard that copy.
fn snapshot_cut_short(copy_dir: &Path) -> HermesResult<bool> {
    let Some(raw) = read_nofollow_string(
        &copy_dir.join(SNAPSHOT_PARTIAL_MARKER),
        MAX_SOURCE_MARKER_BYTES,
        "saved profile partial-deletion marker",
    )?
    else {
        return Ok(false);
    };
    let raw = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
    Ok(raw.trim() == done_marker_version(copy_dir)?)
}

/// How one saved-copy store entry is taken out when cleanup deletes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ManagedCopyKind {
    /// A plain directory: taken whole by one atomic move aside, then erased.
    Directory,
    /// A symbolic link or Windows junction: only the link itself ever goes,
    /// never what it points to.
    Link,
    /// A plain file: unlinked.
    File,
}

/// Parsed identity of a managed saved-copy entry name.
#[derive(Debug, Clone)]
struct CopySelection {
    browser: String,
    identity: Option<RealProfileIdentity>,
}

#[derive(Debug, Clone)]
struct ManagedCopy {
    path: PathBuf,
    kind: ManagedCopyKind,
    /// Parsed copy identity when the entry name is a managed copy name.
    selection: Option<CopySelection>,
    #[cfg(unix)]
    store_identity: unix_cleanup::DirectoryIdentity,
    /// Pinned identity of the plain directory; `None` for links and files.
    #[cfg(unix)]
    directory_identity: Option<unix_cleanup::DirectoryIdentity>,
}

fn managed_copy_name(name: &str) -> Option<CopySelection> {
    if REAL_PROFILE_BROWSER_KEYS.contains(&name) {
        return Some(CopySelection {
            browser: name.to_owned(),
            identity: None,
        });
    }
    let (browser, profile) = name.split_once('@')?;
    if profile.contains('@') {
        return None;
    }
    let identity = RealProfileIdentity::new(browser, profile).ok()?;
    Some(CopySelection {
        browser: browser.to_owned(),
        identity: Some(identity),
    })
}

fn copy_lock_name(copy_name: &str) -> String {
    format!(".{copy_name}{COPY_LOCK_SUFFIX}")
}

/// The managed copy name a lock file guards, when `name` is a lock name.
fn lock_guarded_copy_name(name: &str) -> Option<String> {
    let copy_name = name
        .strip_prefix('.')
        .and_then(|stripped| stripped.strip_suffix(COPY_LOCK_SUFFIX))?;
    managed_copy_name(copy_name).map(|_| copy_name.to_owned())
}

fn is_copy_lock_name(name: &str) -> bool {
    lock_guarded_copy_name(name).is_some()
}

/// Why cleanup ran, or why no filesystem mutation was allowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum CleanupDisposition {
    /// A fresh parsed config explicitly said `use_real_profile: false`.
    ExplicitlyDisabled,
    /// A fresh parsed config was on and still had the current choice.
    CurrentChoiceConfirmed,
    /// Consent was absent, unreadable, malformed, or otherwise ambiguous.
    ConsentUnconfirmed,
    /// The saved settings changed to another readable state while the pass
    /// ran: the copies not reached yet were kept, and the caller should
    /// retry instead of treating this as a completed cleanup.
    SettingsChanged,
}

/// One saved copy deliberately left in place and the safety reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct PreservedProfileCopy {
    /// Copy path left untouched, or only marker-invalidated before a failed delete.
    pub path: PathBuf,
    /// Non-secret explanation of the preservation.
    pub reason: String,
}

/// Result of a fail-closed saved-copy cleanup pass.
#[derive(Debug, Clone, Serialize)]
pub struct SnapshotCleanupReport {
    /// Consent basis used by this pass.
    pub disposition: CleanupDisposition,
    /// Copies successfully deleted after reconfirming consent.
    pub deleted: Vec<PathBuf>,
    /// Copies left during a permitted pass; ambiguous consent returns before the store scan.
    pub preserved: Vec<PreservedProfileCopy>,
    /// Whether consent could not be confirmed before any deletion began.
    pub consent_unconfirmed: bool,
}

impl SnapshotCleanupReport {
    /// Whether the saved settings changed while the pass ran.
    ///
    /// Nothing may stand in for the real profile then: the caller retries
    /// (see [`RealProfileSettingsChanged`]) rather than falling back to a
    /// signed-out browser.
    #[must_use]
    pub fn settings_changed(&self) -> bool {
        self.disposition == CleanupDisposition::SettingsChanged
    }
}

#[derive(Debug, Clone)]
enum CleanupPolicy<'a> {
    Disabled,
    Stale {
        choice: &'a RealProfileChoice,
        current: &'a RealProfileIdentity,
    },
}

fn cleanup_disposition(policy: &CleanupPolicy<'_>) -> CleanupDisposition {
    match policy {
        CleanupPolicy::Disabled => CleanupDisposition::ExplicitlyDisabled,
        CleanupPolicy::Stale { .. } => CleanupDisposition::CurrentChoiceConfirmed,
    }
}

/// One fresh consent reading for a cleanup pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConsentReading {
    /// The saved settings still confirm this deletion.
    Confirmed,
    /// The saved settings changed to another readable state: the copies not
    /// reached yet are kept, and the caller should retry.
    Changed,
    /// Consent could not be confirmed: nothing may be deleted.
    Unconfirmed,
}

fn consent_reading(policy: &CleanupPolicy<'_>, config_path: &Path) -> ConsentReading {
    match (policy, confirm_real_profile_consent(config_path)) {
        (CleanupPolicy::Disabled, RealProfileConsent::ExplicitlyDisabled) => {
            ConsentReading::Confirmed
        }
        (CleanupPolicy::Stale { choice, .. }, RealProfileConsent::Enabled(saved_choice)) => {
            if *choice == &saved_choice {
                ConsentReading::Confirmed
            } else {
                ConsentReading::Changed
            }
        }
        (CleanupPolicy::Stale { .. }, RealProfileConsent::ExplicitlyDisabled) => {
            ConsentReading::Changed
        }
        (_, RealProfileConsent::Unconfirmed) => ConsentReading::Unconfirmed,
        (CleanupPolicy::Disabled, RealProfileConsent::Enabled(_)) => ConsentReading::Changed,
    }
}

const SETTINGS_CHANGED_PRESERVED_REASON: &str =
    "the browser settings changed while this cleanup ran; retry";

/// Ask again right before a saved copy goes.
///
/// Records the preservation reason and returns `false` when the answer is no
/// longer a confirmation; the copy itself is left untouched either way.
fn reconfirm_deletion<F>(
    confirm: &F,
    path: &Path,
    preserved: &mut Vec<PreservedProfileCopy>,
    settings_changed: &mut bool,
) -> bool
where
    F: Fn() -> ConsentReading,
{
    let reason = match confirm() {
        ConsentReading::Confirmed => return true,
        ConsentReading::Changed => {
            *settings_changed = true;
            SETTINGS_CHANGED_PRESERVED_REASON
        }
        ConsentReading::Unconfirmed => "config.yaml no longer confirms this deletion",
    };
    preserved.push(PreservedProfileCopy {
        path: path.to_path_buf(),
        reason: reason.to_owned(),
    });
    false
}

#[cfg(unix)]
fn discover_managed_copies(
    root: &Path,
) -> HermesResult<(Vec<ManagedCopy>, Vec<PreservedProfileCopy>)> {
    unix_cleanup::discover(root)
}

#[cfg(not(unix))]
fn discover_managed_copies(
    root: &Path,
) -> HermesResult<(Vec<ManagedCopy>, Vec<PreservedProfileCopy>)> {
    match fs::symlink_metadata(root) {
        Ok(metadata) if is_link_metadata(&metadata) || !metadata.is_dir() => {
            return Err(HermesError::Security(
                "saved profile store is not a plain directory".to_owned(),
            ));
        }
        Ok(_) => ensure_private_dir(root)?,
        Err(error) if error.kind() == ErrorKind::NotFound => {
            return Ok((Vec::new(), Vec::new()));
        }
        Err(error) => return Err(error.into()),
    }
    let mut managed = Vec::new();
    let mut preserved = Vec::new();
    for (index, entry) in fs::read_dir(root)?.enumerate() {
        if index >= MAX_PROFILE_ENTRIES {
            preserved.push(PreservedProfileCopy {
                path: root.to_path_buf(),
                reason: "saved-copy store exceeds its inspection bound".to_owned(),
            });
            break;
        }
        let entry = entry?;
        let path = entry.path();
        let Some(name) = path.file_name().and_then(OsStr::to_str) else {
            preserved.push(PreservedProfileCopy {
                path,
                reason: "non-UTF-8 saved-copy name".to_owned(),
            });
            continue;
        };
        if is_copy_lock_name(name) {
            continue;
        }
        let selection = managed_copy_name(name);
        let metadata = fs::symlink_metadata(&path)?;
        if is_link_metadata(&metadata) {
            managed.push(ManagedCopy {
                path,
                kind: ManagedCopyKind::Link,
                selection,
            });
            continue;
        }
        if metadata.is_dir() {
            managed.push(ManagedCopy {
                path,
                kind: ManagedCopyKind::Directory,
                selection,
            });
            continue;
        }
        if metadata.is_file() {
            managed.push(ManagedCopy {
                path,
                kind: ManagedCopyKind::File,
                selection,
            });
            continue;
        }
        preserved.push(PreservedProfileCopy {
            path,
            reason: "refusing to classify a non-regular saved-copy entry".to_owned(),
        });
    }
    managed.sort_by(|left, right| left.path.cmp(&right.path));
    Ok((managed, preserved))
}

/// Why a saved copy is or is not deletable under the stale-cleanup policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StaleVerdict {
    /// The copy serves the current choice and is kept.
    Current,
    /// The copy is superseded and may be deleted.
    Stale,
    /// Whose copy it is cannot be established, so it is kept.
    Unverifiable,
}

fn unverifiable_copy_reason(copy: &ManagedCopy) -> String {
    match copy.kind {
        ManagedCopyKind::Directory => "not a recognized Hermes real-profile copy".to_owned(),
        ManagedCopyKind::Link => "a linked saved copy cannot be read, so it is kept".to_owned(),
        ManagedCopyKind::File => "a saved-copy store file cannot be read, so it is kept".to_owned(),
    }
}

/// Judge one saved copy against the current identity, never guessing.
///
/// A source-scoped copy is named by the profile inside it, never by how it
/// was chosen, so its name alone settles the question. A legacy copy is named
/// by its browser and completion marker; a linked or non-directory legacy
/// copy cannot be read safely enough to prove it superseded.
fn stale_verdict(copy: &ManagedCopy, current: &RealProfileIdentity) -> HermesResult<StaleVerdict> {
    let Some(selection) = &copy.selection else {
        return Ok(StaleVerdict::Unverifiable);
    };
    if let Some(identity) = &selection.identity {
        return Ok(if identity == current {
            StaleVerdict::Current
        } else {
            StaleVerdict::Stale
        });
    }
    if copy.kind != ManagedCopyKind::Directory {
        return Ok(StaleVerdict::Unverifiable);
    }
    if selection.browser != current.browser {
        return Ok(StaleVerdict::Stale);
    }
    let store = ProfileCopyStore::new(
        copy.path
            .parent()
            .ok_or_else(|| HermesError::Security("saved copy lost its store parent".to_owned()))?,
    );
    let source = store.snapshot_source(&copy.path)?;
    Ok(if source.as_deref() == Some(current.profile.as_str()) {
        StaleVerdict::Current
    } else {
        StaleVerdict::Stale
    })
}

#[cfg(unix)]
fn delete_saved_copy(copy: &ManagedCopy) -> HermesResult<()> {
    unix_cleanup::delete(copy)
}

#[cfg(not(unix))]
fn acquire_copy_lock(copy: &ManagedCopy) -> HermesResult<fs::File> {
    let root = copy
        .path
        .parent()
        .ok_or_else(|| HermesError::Security("saved copy lost its store parent".to_owned()))?;
    let name = copy
        .path
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| HermesError::Security("saved copy name must be valid UTF-8".to_owned()))?;
    let lock_path = root.join(copy_lock_name(name));
    match fs::symlink_metadata(&lock_path) {
        Ok(metadata) if is_link_metadata(&metadata) || !metadata.is_file() => {
            return Err(HermesError::Security(
                "saved-copy lock is not a plain file".to_owned(),
            ));
        }
        Ok(_) => {}
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let lock = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .open(lock_path)?;
    match lock.try_lock() {
        Ok(()) => Ok(lock),
        Err(fs::TryLockError::WouldBlock) => Err(HermesError::Security(
            "saved copy is locked by another Hermes process".to_owned(),
        )),
        Err(fs::TryLockError::Error(error)) => Err(error.into()),
    }
}

#[cfg(not(unix))]
fn delete_saved_copy(copy: &ManagedCopy) -> HermesResult<()> {
    match copy.kind {
        ManagedCopyKind::Link => remove_link_entry(&copy.path),
        ManagedCopyKind::File => fs::remove_file(&copy.path).map_err(HermesError::from),
        ManagedCopyKind::Directory => delete_copy_directory(copy),
    }
}

/// Whether saved-copy metadata describes a link: a symbolic link on every
/// platform, or a Windows junction or directory reparse point as well.
#[cfg(unix)]
fn is_link_metadata(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink()
}

#[cfg(all(not(unix), windows))]
fn is_link_metadata(metadata: &fs::Metadata) -> bool {
    use std::os::windows::fs::MetadataExt as _;

    metadata.file_type().is_symlink() || windows_attributes_are_reparse(metadata.file_attributes())
}

#[cfg(all(not(unix), not(windows)))]
fn is_link_metadata(metadata: &fs::Metadata) -> bool {
    metadata.file_type().is_symlink()
}

#[cfg(any(windows, test))]
const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

#[cfg(any(windows, test))]
const fn windows_attributes_are_reparse(attributes: u32) -> bool {
    attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0
}

/// Remove a linked saved copy: only the link itself goes, never what it
/// points to. Windows directory symlinks and junctions both unlink through
/// `remove_dir`, file symlinks through `remove_file`.
#[cfg(not(unix))]
fn remove_link_entry(path: &Path) -> HermesResult<()> {
    let metadata = fs::symlink_metadata(path)?;
    if !is_link_metadata(&metadata) {
        return Err(HermesError::Security(
            "saved-copy entry is not a link".to_owned(),
        ));
    }
    fs::remove_file(path)
        .or_else(|_| fs::remove_dir(path))
        .map_err(HermesError::from)
}

#[cfg(not(unix))]
const MAX_CLEANUP_DEPTH: usize = 64;

#[cfg(not(unix))]
fn record_cleanup_failure(failure: &mut Option<HermesError>, error: impl Into<HermesError>) {
    if failure.is_none() {
        *failure = Some(error.into());
    }
}

#[cfg(not(unix))]
fn ensure_plain_directory(path: &Path) -> HermesResult<()> {
    let metadata = fs::symlink_metadata(path)?;
    if is_link_metadata(&metadata) || !metadata.is_dir() {
        return Err(HermesError::Security(
            "saved-copy path is not a plain directory".to_owned(),
        ));
    }
    Ok(())
}

/// Remove one entry without ever following a link or junction.
///
/// Every directory is re-checked with `symlink_metadata` immediately before
/// it is entered and immediately before it is removed. A link or junction is
/// unlinked as the link itself, never traversed, and this function never calls
/// `remove_dir_all`.
#[cfg(not(unix))]
fn remove_tree_entry(path: &Path, depth: usize) -> HermesResult<()> {
    let mut failure = None;
    remove_tree_entry_tracking(path, depth, &mut failure);
    match failure {
        Some(error) => Err(error),
        None => Ok(()),
    }
}

#[cfg(not(unix))]
fn remove_tree_entry_tracking(path: &Path, depth: usize, failure: &mut Option<HermesError>) {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            record_cleanup_failure(failure, error);
            return;
        }
    };
    if is_link_metadata(&metadata) {
        if let Err(error) = remove_link_entry(path) {
            record_cleanup_failure(failure, error);
        }
        return;
    }
    if !metadata.is_dir() {
        if let Err(error) = fs::remove_file(path) {
            record_cleanup_failure(failure, error);
        }
        return;
    }
    if depth >= MAX_CLEANUP_DEPTH {
        record_cleanup_failure(
            failure,
            HermesError::Security(
                "saved copy exceeds its directory-depth deletion bound".to_owned(),
            ),
        );
        return;
    }
    match fs::symlink_metadata(path) {
        Ok(metadata) if is_link_metadata(&metadata) => {
            if let Err(error) = remove_link_entry(path) {
                record_cleanup_failure(failure, error);
            }
            return;
        }
        Ok(metadata) if metadata.is_dir() => {}
        Ok(_) => {
            record_cleanup_failure(
                failure,
                HermesError::Security(
                    "saved-copy directory changed before it was entered".to_owned(),
                ),
            );
            return;
        }
        Err(error) => {
            record_cleanup_failure(failure, error);
            return;
        }
    }
    match fs::read_dir(path) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(entry) => {
                        remove_tree_entry_tracking(&entry.path(), depth + 1, failure);
                    }
                    Err(error) => record_cleanup_failure(failure, error),
                }
            }
        }
        Err(error) => record_cleanup_failure(failure, error),
    }
    match fs::symlink_metadata(path) {
        Ok(metadata) if is_link_metadata(&metadata) => {
            if let Err(error) = remove_link_entry(path) {
                record_cleanup_failure(failure, error);
            }
        }
        Ok(metadata) if metadata.is_dir() => {
            if let Err(error) = fs::remove_dir(path) {
                record_cleanup_failure(failure, error);
            }
        }
        Ok(_) => record_cleanup_failure(
            failure,
            HermesError::Security("saved-copy directory changed before it was removed".to_owned()),
        ),
        Err(error) => record_cleanup_failure(failure, error),
    }
}

/// Unmanaged name a copy is moved aside to before erasure, so it is never
/// found half deleted under its managed name.
#[cfg(not(unix))]
fn deletion_aside_path(root: &Path) -> PathBuf {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let count = COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |duration| duration.as_nanos());
    let pid = std::process::id();
    root.join(format!(".deleting-{pid}-{count:x}-{nanos:x}"))
}

/// Write the partial marker first, naming the completion marker it cancels.
///
/// Nothing is deleted when it cannot be written: the copy is left whole for
/// the next cleanup. Creation and replacement never follow a symlink planted
/// at the marker name.
#[cfg(not(unix))]
fn write_partial_marker(copy_dir: &Path) -> HermesResult<String> {
    let version = done_marker_version(copy_dir)?;
    write_partial_marker_content(copy_dir, version.as_bytes())?;
    Ok(version)
}

#[cfg(not(unix))]
fn write_partial_marker_content(copy_dir: &Path, bytes: &[u8]) -> HermesResult<()> {
    ensure_plain_directory(copy_dir)?;
    let partial = copy_dir.join(SNAPSHOT_PARTIAL_MARKER);
    if fs::symlink_metadata(&partial).is_ok() {
        let temp = copy_dir.join(format!(".{SNAPSHOT_PARTIAL_MARKER}.tmp"));
        if fs::symlink_metadata(&temp).is_ok() {
            remove_tree_entry(&temp, 0)?;
        }
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&temp)?;
        file.write_all(bytes)?;
        drop(file);
        return fs::rename(&temp, &partial).map_err(HermesError::from);
    }
    let mut file = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&partial)?;
    file.write_all(bytes).map_err(HermesError::from)
}

/// Delete what can be deleted of a copy that could not be moved aside.
///
/// The partial marker comes first, naming the completion marker it cancels,
/// and is removed last, only after no other entry remains. If any other entry
/// is left, or the marker removal, or the final directory removal fails, the
/// marker stays in place and the error is returned so cleanup reports the
/// copy as preserved, never as deleted.
#[cfg(not(unix))]
fn delete_in_place(copy_dir: &Path) -> HermesResult<()> {
    ensure_plain_directory(copy_dir)?;
    let version = write_partial_marker(copy_dir)?;
    let mut failure = None;
    let entries = fs::read_dir(copy_dir).map_err(HermesError::from)?;
    for entry in entries {
        let entry = match entry {
            Ok(entry) => entry,
            Err(error) => {
                record_cleanup_failure(&mut failure, error);
                continue;
            }
        };
        if entry.file_name() == OsStr::new(SNAPSHOT_PARTIAL_MARKER) {
            continue;
        }
        if let Err(error) = remove_tree_entry(&entry.path(), 0) {
            record_cleanup_failure(&mut failure, error);
        }
    }
    if let Err(error) = ensure_plain_directory(copy_dir) {
        return Err(error);
    }
    let mut other_remains = false;
    match fs::read_dir(copy_dir) {
        Ok(entries) => {
            for entry in entries {
                match entry {
                    Ok(entry) if entry.file_name() != OsStr::new(SNAPSHOT_PARTIAL_MARKER) => {
                        other_remains = true;
                    }
                    Ok(_) => {}
                    Err(error) => {
                        record_cleanup_failure(&mut failure, error);
                        other_remains = true;
                    }
                }
            }
        }
        Err(error) => {
            record_cleanup_failure(&mut failure, error);
            other_remains = true;
        }
    }
    if other_remains {
        let detail = failure.map_or_else(
            || "an entry still remains".to_owned(),
            |error| error.to_string(),
        );
        return Err(HermesError::Storage(format!(
            "the saved copy still has entries after in-place deletion ({detail}); \
             its partial marker is kept"
        )));
    }
    if let Some(error) = failure {
        return Err(error);
    }
    ensure_plain_directory(copy_dir)?;
    if let Err(error) = fs::remove_file(copy_dir.join(SNAPSHOT_PARTIAL_MARKER)) {
        return Err(HermesError::from(error));
    }
    let metadata = fs::symlink_metadata(copy_dir)?;
    if is_link_metadata(&metadata) {
        return remove_link_entry(copy_dir);
    }
    if !metadata.is_dir() {
        return Err(HermesError::Security(
            "saved copy changed before its directory was removed".to_owned(),
        ));
    }
    if let Err(error) = fs::remove_dir(copy_dir) {
        let _unused = write_partial_marker_content(copy_dir, version.as_bytes());
        return Err(HermesError::from(error));
    }
    Ok(())
}

/// Delete a plain-directory saved copy: lock it, refuse live-browser
/// singletons, take it whole with one atomic move aside, then erase it.
#[cfg(not(unix))]
fn delete_copy_directory(copy: &ManagedCopy) -> HermesResult<()> {
    let path = &copy.path;
    let metadata = fs::symlink_metadata(path)?;
    if is_link_metadata(&metadata) || !metadata.is_dir() {
        return Err(HermesError::Security(
            "refusing to delete a saved copy that is not a plain directory".to_owned(),
        ));
    }
    let _lock = acquire_copy_lock(copy)?;
    for name in ["SingletonLock", "SingletonCookie", "SingletonSocket"] {
        match fs::symlink_metadata(path.join(name)) {
            Ok(_) => {
                return Err(HermesError::Security(
                    "saved copy contains an active browser singleton marker".to_owned(),
                ));
            }
            Err(error) if error.kind() == ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    let root = copy
        .path
        .parent()
        .ok_or_else(|| HermesError::Security("saved copy lost its store parent".to_owned()))?;
    let aside = deletion_aside_path(root);
    if fs::rename(path, &aside).is_ok() {
        return remove_tree_entry(&aside, 0).map_err(|error| {
            HermesError::Storage(format!(
                "the saved copy was moved aside but could not be erased ({error}); \
                 it is retried on the next cleanup"
            ))
        });
    }
    // A file in it may be held open: mark it partial, then erase all that can
    // go, so the next launch rebuilds the copy in full.
    delete_in_place(path)
}

/// Remove lock files whose copy no longer exists, then the empty store root.
///
/// Not a tree delete: a copy made since the last confirmation is wanted, so
/// the root only goes when nothing remains inside it. Consent-off cleanup
/// only; a stale-cleanup pass leaves the store in place.
fn retire_empty_store(snapshot_root: &Path) {
    let Ok(metadata) = fs::symlink_metadata(snapshot_root) else {
        return;
    };
    if is_link_metadata(&metadata) || !metadata.is_dir() {
        return;
    }
    let Ok(entries) = fs::read_dir(snapshot_root) else {
        return;
    };
    for entry in entries.flatten() {
        let Ok(name) = entry.file_name().into_string() else {
            continue;
        };
        let Some(copy_name) = lock_guarded_entry_name(&name) else {
            continue;
        };
        if !snapshot_root.join(copy_name).exists() {
            let _unused = fs::remove_file(entry.path());
        }
    }
    let _unused = fs::remove_dir(snapshot_root);
}

/// The store entry name a lock file guards, by the lock naming alone.
///
/// Unlike [`is_copy_lock_name`], the guarded name need not be a managed copy
/// name: a stray entry's lock is swept with it once the entry itself is gone.
fn lock_guarded_entry_name(name: &str) -> Option<String> {
    let copy_name = name
        .strip_prefix('.')
        .and_then(|stripped| stripped.strip_suffix(COPY_LOCK_SUFFIX))?;
    if copy_name.is_empty() {
        return None;
    }
    Some(copy_name.to_owned())
}

/// The report to return before the store scan when the first consent reading
/// is not a confirmation.
fn initial_consent_report<F>(confirm: &F) -> Option<SnapshotCleanupReport>
where
    F: Fn() -> ConsentReading,
{
    let (disposition, consent_unconfirmed) = match confirm() {
        ConsentReading::Confirmed => return None,
        // The saved settings turned back on, or to another choice, while this
        // cleanup's caller was using them: nothing is deleted, and the caller
        // retries instead of standing a signed-out browser in.
        ConsentReading::Changed => (CleanupDisposition::SettingsChanged, false),
        ConsentReading::Unconfirmed => (CleanupDisposition::ConsentUnconfirmed, true),
    };
    Some(SnapshotCleanupReport {
        disposition,
        deleted: Vec::new(),
        preserved: Vec::new(),
        consent_unconfirmed,
    })
}

/// The saved copy the recorded active browser still owns, when one is live.
fn active_owner_copy(store: &ProfileCopyStore) -> HermesResult<Option<PathBuf>> {
    let Some(owner) = ACTIVE_OWNER.current() else {
        return Ok(None);
    };
    store
        .copy_dir(&owner.identity.browser, &owner.identity.profile)
        .map(Some)
}

/// Delete the store entries the policy condemns and return the deleted paths.
///
/// Every deletion asks the consent oracle again immediately beforehand, so a
/// settings change mid-cleanup never deletes the copy that is active again.
fn sweep_saved_copies<F, D>(
    policy: &CleanupPolicy<'_>,
    confirm: &F,
    copies: &[ManagedCopy],
    active_copy: Option<&Path>,
    preserved: &mut Vec<PreservedProfileCopy>,
    settings_changed: &mut bool,
    delete: &D,
) -> Vec<PathBuf>
where
    F: Fn() -> ConsentReading,
    D: Fn(&ManagedCopy) -> HermesResult<()>,
{
    let mut deleted = Vec::new();
    let mut failed = Vec::new();
    for copy in copies {
        if let CleanupPolicy::Stale { current, .. } = policy {
            match stale_verdict(copy, current) {
                Ok(StaleVerdict::Current) => continue,
                Ok(StaleVerdict::Stale) => {}
                Ok(StaleVerdict::Unverifiable) => {
                    preserved.push(PreservedProfileCopy {
                        path: copy.path.clone(),
                        reason: unverifiable_copy_reason(copy),
                    });
                    continue;
                }
                Err(error) => {
                    preserved.push(PreservedProfileCopy {
                        path: copy.path.clone(),
                        reason: error.to_string(),
                    });
                    continue;
                }
            }
        }
        if active_copy == Some(copy.path.as_path()) {
            preserved.push(PreservedProfileCopy {
                path: copy.path.clone(),
                reason: "the recorded active browser still owns this copy".to_owned(),
            });
            continue;
        }
        // Ask again right before each saved copy goes, so turning real-profile
        // browsing back on, or switching back to a profile, mid-cleanup never
        // deletes the copy that is active again.
        if !reconfirm_deletion(confirm, &copy.path, preserved, settings_changed) {
            continue;
        }
        match delete(copy) {
            Ok(()) => deleted.push(copy.path.clone()),
            Err(error) => failed.push((copy, error)),
        }
    }
    // A file held only for a moment is gone the second time: one retry per
    // failed entry, asked to confirm again first.
    for (copy, first_error) in failed {
        if fs::symlink_metadata(&copy.path).is_err() {
            // It went from its managed name (moved aside) but could not be
            // erased; the leftover aside is swept on the next cleanup.
            preserved.push(PreservedProfileCopy {
                path: copy.path.clone(),
                reason: first_error.to_string(),
            });
            continue;
        }
        if !reconfirm_deletion(confirm, &copy.path, preserved, settings_changed) {
            continue;
        }
        match delete(copy) {
            Ok(()) => deleted.push(copy.path.clone()),
            Err(error) => preserved.push(PreservedProfileCopy {
                path: copy.path.clone(),
                reason: error.to_string(),
            }),
        }
    }
    deleted
}

fn cleanup_with_policy<F>(
    snapshot_root: &Path,
    policy: &CleanupPolicy<'_>,
    confirm: &F,
) -> SnapshotCleanupReport
where
    F: Fn() -> ConsentReading,
{
    let disposition = cleanup_disposition(policy);
    if let Some(report) = initial_consent_report(confirm) {
        return report;
    }
    let store = ProfileCopyStore::new(snapshot_root);
    let (copies, mut preserved) = match discover_managed_copies(snapshot_root) {
        Ok(copies) => copies,
        Err(error) => {
            return SnapshotCleanupReport {
                disposition,
                deleted: Vec::new(),
                preserved: vec![PreservedProfileCopy {
                    path: snapshot_root.to_path_buf(),
                    reason: error.to_string(),
                }],
                consent_unconfirmed: false,
            };
        }
    };
    let active_copy = match active_owner_copy(&store) {
        Ok(path) => path,
        Err(error) => {
            let reason = error.to_string();
            preserved.extend(copies.into_iter().map(|copy| PreservedProfileCopy {
                path: copy.path,
                reason: reason.clone(),
            }));
            return SnapshotCleanupReport {
                disposition,
                deleted: Vec::new(),
                preserved,
                consent_unconfirmed: false,
            };
        }
    };
    let mut settings_changed = false;
    let deleted = sweep_saved_copies(
        policy,
        confirm,
        &copies,
        active_copy.as_deref(),
        &mut preserved,
        &mut settings_changed,
        &delete_saved_copy,
    );
    let disposition = if settings_changed {
        CleanupDisposition::SettingsChanged
    } else {
        disposition
    };
    if matches!(policy, CleanupPolicy::Disabled) && !settings_changed {
        // Consent-off also removes stray files and links from the store,
        // whose leftover entries would read as kept copies; the store root
        // goes only when nothing remains inside it.
        retire_empty_store(snapshot_root);
    }
    SnapshotCleanupReport {
        disposition,
        deleted,
        preserved,
        consent_unconfirmed: false,
    }
}

/// Delete managed saved copies only when a parsed config explicitly says off.
///
/// Each deletion re-reads the file right before the copy goes, and strays in
/// the store are removed with the copies. An unreadable, malformed, missing,
/// blank, enabled, or merely defaulted config performs no deletion and
/// returns `consent_unconfirmed: true` before the store scan; an enabled
/// config is reported as [`CleanupDisposition::SettingsChanged`] instead.
#[must_use]
pub fn cleanup_real_profile_snapshots(
    config_path: &Path,
    snapshot_root: &Path,
) -> SnapshotCleanupReport {
    let policy = CleanupPolicy::Disabled;
    let confirm = || consent_reading(&policy, config_path);
    cleanup_with_policy(snapshot_root, &policy, &confirm)
}

/// Delete only copies superseded by `current` while config still has `choice` on.
///
/// The currently selected copy and the one active-owner record are retained.
/// Every stale deletion independently reconfirms the saved choice; one that
/// changed mid-pass keeps the copies not reached yet.
#[must_use]
pub fn cleanup_stale_real_profile_snapshots(
    config_path: &Path,
    snapshot_root: &Path,
    choice: &RealProfileChoice,
    current: &RealProfileIdentity,
) -> SnapshotCleanupReport {
    let policy = CleanupPolicy::Stale { choice, current };
    let confirm = || consent_reading(&policy, config_path);
    cleanup_with_policy(snapshot_root, &policy, &confirm)
}

/// What a browser-backed call may do after preparing the real-profile route.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RealProfileRoute {
    /// Saved settings explicitly turn real-profile browsing off.
    Disabled,
    /// Saved settings name this identity, ready for the caller to launch.
    Ready(RealProfileIdentity),
    /// Saved settings turn real profile on, but no single identity resolved.
    Unavailable,
}

fn settings_changed_routing_error() -> HermesError {
    RealProfileSettingsChanged.into()
}

/// Run the saved-copy cleanup a real-profile launch needs, then re-confirm
/// the saved settings.
///
/// A settings change reported by cleanup or found when the settings are read
/// again returns [`RealProfileSettingsChanged`] as a configuration error, so
/// the caller aborts without launching or falling back to a signed-out
/// browser. Nothing is launched here.
pub fn prepare_real_profile_route(
    config_path: &Path,
    snapshot_root: &Path,
) -> HermesResult<RealProfileRoute> {
    prepare_real_profile_route_with_hook(config_path, snapshot_root, || {})
}

fn prepare_real_profile_route_with_hook<H>(
    config_path: &Path,
    snapshot_root: &Path,
    after_cleanup: H,
) -> HermesResult<RealProfileRoute>
where
    H: FnOnce(),
{
    let settings = load_real_profile_settings(config_path)?;
    if !settings.use_real_profile {
        let report = cleanup_real_profile_snapshots(config_path, snapshot_root);
        after_cleanup();
        if report.settings_changed() {
            return Err(settings_changed_routing_error());
        }
        let latest = load_real_profile_settings(config_path)?;
        if latest.use_real_profile {
            return Err(settings_changed_routing_error());
        }
        return Ok(RealProfileRoute::Disabled);
    }
    let choice = RealProfileChoice::from_settings(&settings)?;
    let identity = resolve_real_profile_identity(&settings).ok();
    let cleanup_changed = identity.as_ref().is_some_and(|identity| {
        cleanup_stale_real_profile_snapshots(config_path, snapshot_root, &choice, identity)
            .settings_changed()
    });
    after_cleanup();
    if cleanup_changed {
        return Err(settings_changed_routing_error());
    }
    let latest = load_real_profile_settings(config_path)?;
    if !latest.use_real_profile {
        return Err(settings_changed_routing_error());
    }
    if RealProfileChoice::from_settings(&latest)? != choice {
        return Err(settings_changed_routing_error());
    }
    Ok(identity.map_or(RealProfileRoute::Unavailable, RealProfileRoute::Ready))
}

/// Prepare the route for one Hermes profile home.
pub fn ensure_real_profile_route(home: &HermesHome) -> HermesResult<RealProfileRoute> {
    let store = ProfileCopyStore::for_home(home);
    prepare_real_profile_route(&home.config_file(), store.root())
}

/// Prepare the route and call `launch` only when the same settings still
/// confirm one identity.
///
/// A settings change during preparation returns the dedicated retry error
/// before `launch` runs, so a caller cannot fall back to another browser.
pub fn route_real_profile_launch<T, F>(
    config_path: &Path,
    snapshot_root: &Path,
    launch: F,
) -> HermesResult<Option<T>>
where
    F: FnOnce(&RealProfileIdentity) -> HermesResult<T>,
{
    route_real_profile_launch_with_hook(config_path, snapshot_root, launch, || {})
}

fn route_real_profile_launch_with_hook<T, F, H>(
    config_path: &Path,
    snapshot_root: &Path,
    launch: F,
    after_cleanup: H,
) -> HermesResult<Option<T>>
where
    F: FnOnce(&RealProfileIdentity) -> HermesResult<T>,
    H: FnOnce(),
{
    match prepare_real_profile_route_with_hook(config_path, snapshot_root, after_cleanup)? {
        RealProfileRoute::Ready(identity) => launch(&identity).map(Some),
        RealProfileRoute::Disabled => Ok(None),
        RealProfileRoute::Unavailable => Err(HermesError::NotFound(
            "no single real-profile browser identity could be resolved; Nothing was run."
                .to_owned(),
        )),
    }
}

// ---------------------------------------------------------------------------
// Wave 63A: the environment of the browser processes Hermes starts, and the
// Chromium sandbox launch policy.
//
// The shared child policy keeps the user's `AWS_*` variables for the terminal.
// A browser runs web pages and has no use for them, so the whole prefix goes:
// the credential variables have many names. And a host on which Chromium
// cannot start its own sandbox either gets `--no-sandbox` added for it
// (`auto`) or gets the reason instead of a browser (`required`).
// ---------------------------------------------------------------------------

/// The environment a browser child (`chromium`, `lightpanda serve`) runs with.
///
/// `source` without every `AWS_*` variable, compared ASCII-case-insensitively
/// the way a Windows environment block folds names.
#[must_use]
pub fn browser_process_env(source: &BTreeMap<String, String>) -> BTreeMap<String, String> {
    source
        .iter()
        .filter(|(name, _)| !name.to_ascii_uppercase().starts_with("AWS_"))
        .map(|(name, value)| (name.clone(), value.clone()))
        .collect()
}

/// How the `browser.chromium_sandbox` setting reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ChromiumSandboxSetting {
    /// Add `--no-sandbox` where Chromium cannot start without it.
    #[default]
    Auto,
    /// Never start a Chromium without its own sandbox: such a host gets the
    /// reason instead of a browser.
    Required,
}

/// Read a `browser.chromium_sandbox` value.
///
/// `auto` (the default, as are a blank and whitespace-only value) and
/// `required` are the spellings; anything else reads as `required`, because
/// someone set the key to get away from the default.
#[must_use]
pub fn parse_chromium_sandbox_setting(value: Option<&str>) -> ChromiumSandboxSetting {
    let choice = match value {
        Some(raw) if !raw.trim().is_empty() => raw.trim().to_ascii_lowercase(),
        _ => "auto".to_owned(),
    };
    if choice != "auto" && choice != "required" {
        tracing::warn!(
            value = %value.unwrap_or(""),
            "Unknown browser.chromium_sandbox (valid: auto, required), using 'required'"
        );
    }
    if choice == "auto" {
        ChromiumSandboxSetting::Auto
    } else {
        ChromiumSandboxSetting::Required
    }
}

/// Whether Chromium reads `arg` as `--no-sandbox`.
///
/// One dash works too, a value is ignored (`=0` still turns the sandbox off),
/// and on Windows so do a `/` prefix and any letter case.
#[must_use]
pub fn is_no_sandbox_switch(arg: &str, windows: bool) -> bool {
    let ends = |rest: &str| rest.is_empty() || rest.starts_with('=');
    if windows {
        let lowered = arg.to_ascii_lowercase();
        return ["--no-sandbox", "-no-sandbox", "/no-sandbox"]
            .iter()
            .any(|prefix| lowered.strip_prefix(prefix).is_some_and(ends));
    }
    ["--no-sandbox", "-no-sandbox"]
        .iter()
        .any(|prefix| arg.strip_prefix(prefix).is_some_and(ends))
}

/// The refusal for a launch that `browser.chromium_args` would start with
/// `--no-sandbox` under `browser.chromium_sandbox: required`; asked before
/// anything is prepared or started. A caller's `extra_args` are Hermes's own
/// and are not read here.
#[must_use]
pub fn chromium_args_no_sandbox_refusal(
    configured_args: &[String],
    setting: ChromiumSandboxSetting,
) -> Option<String> {
    let windows = cfg!(windows);
    let configured = configured_args
        .iter()
        .any(|arg| is_no_sandbox_switch(arg, windows));
    if configured && setting == ChromiumSandboxSetting::Required {
        return Some(
            "browser.chromium_sandbox is 'required', so Hermes does not start Chromium with \
             --no-sandbox. Remove that flag from browser.chromium_args, or set \
             browser.chromium_sandbox: auto."
                .to_owned(),
        );
    }
    None
}

/// The host facts a sandbox-bypass decision reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ChromiumSandboxFacts {
    /// The process runs as root (`geteuid() == 0`).
    pub euid_is_root: bool,
    /// The process runs inside a Docker container.
    pub running_in_docker: bool,
    /// The kernel refuses the unprivileged user namespaces the sandbox needs.
    pub user_namespaces_refused: bool,
}

/// Whether Chromium needs `--no-sandbox` to start reliably on this host.
///
/// Root, Docker, or a kernel without usable user namespaces each refuse the
/// sandbox's namespaces. Under `browser.chromium_sandbox: required` the answer
/// is always no: the operator would rather have no browser than one without
/// its sandbox.
#[must_use]
pub fn needs_chromium_sandbox_bypass(
    setting: ChromiumSandboxSetting,
    facts: &ChromiumSandboxFacts,
) -> bool {
    if setting == ChromiumSandboxSetting::Required {
        return false;
    }
    facts.euid_is_root || facts.running_in_docker || facts.user_namespaces_refused
}

/// Probe the host facts on Unix: root, a Docker container, and the
/// unprivileged-user-namespaces limit.
#[cfg(unix)]
#[must_use]
pub fn detect_chromium_sandbox_facts() -> ChromiumSandboxFacts {
    let euid_is_root = rustix::process::geteuid().as_raw() == 0;
    let running_in_docker = std::path::Path::new("/.dockerenv").is_file()
        || fs::read_to_string("/proc/1/cgroup")
            .is_ok_and(|cgroup| cgroup.contains("docker") || cgroup.contains("containerd"));
    let user_namespaces_refused = fs::read_to_string("/proc/sys/user/max_user_namespaces")
        .is_ok_and(|limit| limit.trim() == "0");
    ChromiumSandboxFacts {
        euid_is_root,
        running_in_docker,
        user_namespaces_refused,
    }
}

/// Probe the host facts off Unix: Windows Chromium never needs the bypass.
#[cfg(not(unix))]
#[must_use]
pub fn detect_chromium_sandbox_facts() -> ChromiumSandboxFacts {
    ChromiumSandboxFacts::default()
}

/// Chromium's own words for a sandbox it will not start without: no user
/// namespaces, a helper that is not setuid root, root, namespaces a container
/// policy refuses, or that AppArmor does (`credentials.cc` with errno 1 or 13;
/// other errors there, such as a process limit, are not the sandbox's). Its
/// logs mention the sandbox in harmless lines too.
const SANDBOX_REFUSED_MARKERS: &[&[u8]] = &[
    b"No usable sandbox",
    b"SUID sandbox helper",
    b"without --no-sandbox",
    b"Failed to move to new namespace",
];

/// Whether Chromium's whole startup log says it refused to start for its
/// sandbox: the stack trace it prints after that is longer than the tail an
/// error quotes.
#[must_use]
pub fn launch_log_names_sandbox(log: &[u8]) -> bool {
    if SANDBOX_REFUSED_MARKERS
        .iter()
        .any(|marker| contains_subslice(log, marker))
    {
        return true;
    }
    // `FATAL:...credentials.cc... (1|13)` - AppArmor refusing the sandbox.
    // `FATAL:`, the file name, and the errno stay on one line: a stack trace
    // after an unrelated error is not this refusal.
    for line in log.split(|byte| *byte == b'\n') {
        let Some(fatal) = find_subslice(line, b"FATAL:") else {
            continue;
        };
        let after = &line[fatal + b"FATAL:".len()..];
        let Some(credentials) = find_subslice(after, b"credentials.cc") else {
            continue;
        };
        if after[..credentials]
            .iter()
            .any(|byte| *byte == b']' || byte.is_ascii_whitespace())
        {
            continue;
        }
        let tail = &after[credentials + b"credentials.cc".len()..];
        if contains_subslice(tail, b"(1)") || contains_subslice(tail, b"(13)") {
            return true;
        }
    }
    false
}

/// Whether `haystack` contains `needle`.
fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    find_subslice(haystack, needle).is_some()
}

/// The offset of `needle` in `haystack`, or `None`.
fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    (0..=haystack.len() - needle.len()).find(|&at| &haystack[at..at + needle.len()] == needle)
}

/// The startup-failure hint for one exited Chromium under the active setting.
///
/// Under `required` a log that names the sandbox says so plainly; without the
/// setting, a sandbox-named tail suggests the bypass flag.
#[must_use]
pub fn sandbox_exit_hint(tail: &str, log: &[u8], setting: ChromiumSandboxSetting) -> String {
    if setting == ChromiumSandboxSetting::Required {
        if launch_log_names_sandbox(log) {
            return " Chromium's sandbox could not start, and browser.chromium_sandbox is \
                    'required', so it was not started without one. Run Hermes as a non-root \
                    user on a host that allows unprivileged user namespaces, or set \
                    browser.chromium_sandbox: auto."
                .to_owned();
        }
        return String::new();
    }
    if tail.to_ascii_lowercase().contains("sandbox") {
        return " Chromium's sandbox could not start; add --no-sandbox to browser.chromium_args."
            .to_owned();
    }
    String::new()
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::fs;
    use std::time::SystemTime;

    use serde_json::json;
    use tempfile::{TempDir, tempdir};

    use super::*;

    fn write_executable(path: &Path) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(path, b"test browser").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let mut permissions = fs::metadata(path).unwrap().permissions();
            permissions.set_mode(0o700);
            fs::set_permissions(path, permissions).unwrap();
        }
    }

    struct Fixture {
        tempdir: TempDir,
        host: Host,
        bin_dir: PathBuf,
    }

    impl Fixture {
        fn new(default: DefaultBrowser) -> Self {
            let tempdir = tempdir().unwrap();
            let home = tempdir.path().join("home");
            let config_home = tempdir.path().join("config");
            let local_app_data = tempdir.path().join("local");
            let bin_dir = tempdir.path().join("bin");
            for path in [&home, &config_home, &local_app_data, &bin_dir] {
                fs::create_dir_all(path).unwrap();
            }
            let host = Host {
                platform: HostPlatform::Linux,
                home,
                config_home,
                local_app_data,
                install_roots: Vec::new(),
                path: Some(bin_dir.as_os_str().to_owned()),
                default,
                known_paths: false,
            };
            Self {
                tempdir,
                host,
                bin_dir,
            }
        }

        fn install(&self, browser: &str) {
            let spec = browser_spec(browser).unwrap();
            write_executable(&self.bin_dir.join(spec.linux_bins[0]));
        }

        fn data_dir(&self, browser: &str) -> PathBuf {
            self.host.data_dir(browser_spec(browser).unwrap())
        }

        fn add_profiles(&self, browser: &str, profiles: &[&str]) -> PathBuf {
            let data_dir = self.data_dir(browser);
            for profile in profiles {
                fs::create_dir_all(data_dir.join(profile)).unwrap();
            }
            data_dir
        }

        fn candidates(&self, settings: &BrowserConfig) -> RealProfileCandidates {
            build_candidates(settings, &self.host).unwrap()
        }
    }

    fn settings(browser: &str, profile: &str, enabled: bool) -> BrowserConfig {
        BrowserConfig {
            use_real_profile: enabled,
            real_profile_browser: browser.to_owned(),
            real_profile_pin: profile.to_owned(),
            ..BrowserConfig::default()
        }
    }

    fn saved_copy(root: &Path, browser: &str, profile: &str, legacy: bool) -> PathBuf {
        let path = if legacy {
            root.join(browser)
        } else {
            root.join(format!("{browser}@{profile}"))
        };
        fs::create_dir_all(path.join("Default")).unwrap();
        fs::write(path.join("Default/payload"), b"saved-profile-data").unwrap();
        fs::write(path.join(SNAPSHOT_COMPLETE_MARKER), profile).unwrap();
        fs::write(path.join("payload"), b"saved-profile-data").unwrap();
        path
    }

    #[cfg(unix)]
    fn set_mode(path: &Path, mode: u32) {
        use std::os::unix::fs::PermissionsExt as _;

        fs::set_permissions(path, fs::Permissions::from_mode(mode)).unwrap();
    }

    #[cfg(unix)]
    fn running_as_root() -> bool {
        rustix::process::geteuid().as_raw() == 0
    }

    #[test]
    fn windows_reparse_attribute_bits_are_detected() {
        assert!(windows_attributes_are_reparse(0x0400));
        assert!(windows_attributes_are_reparse(0x0400 | 0x0010));
        assert!(!windows_attributes_are_reparse(0x0200));
    }

    #[cfg(unix)]
    #[test]
    fn unresolved_last_used_symlink_never_falls_back_to_default() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.install("chrome");
        let data_dir = fixture.add_profiles("chrome", &["Default"]);
        let outside = fixture.tempdir.path().join("outside-profile");
        fs::create_dir(&outside).unwrap();
        symlink(&outside, data_dir.join("Profile 2")).unwrap();
        fs::write(
            data_dir.join("Local State"),
            json!({"profile": {"last_used": "Profile 2"}}).to_string(),
        )
        .unwrap();

        let info = fixture.candidates(&BrowserConfig::default());
        assert_ne!(info.resolved_profile.as_deref(), Some("Default"));
        assert_eq!(info.resolved_profile, None);
        assert_eq!(
            info.browsers[0].source.last_used.as_deref(),
            Some("Profile 2")
        );
        assert_eq!(info.browsers[0].profiles[0].directory, "Default");
        assert!(!info.browsers[0].profiles[0].last_used);
    }

    #[test]
    fn exclusive_copy_lock_preserves_marker_and_directory_until_released() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        let lock_path = root.join(copy_lock_name("chrome@Default"));
        let lock = fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(lock_path)
            .unwrap();
        lock.try_lock().unwrap();

        let refused = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(refused.deleted, Vec::<PathBuf>::new());
        assert_eq!(refused.preserved.len(), 1);
        assert!(copy.exists());
        assert!(copy.join(SNAPSHOT_COMPLETE_MARKER).exists());

        drop(lock);
        let deleted = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(deleted.deleted, vec![copy]);
    }

    #[test]
    fn chromium_singleton_marker_prevents_marker_invalidation_and_deletion() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        fs::write(copy.join("SingletonLock"), b"browser-pid").unwrap();

        let report = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(report.deleted, Vec::<PathBuf>::new());
        assert_eq!(report.preserved.len(), 1);
        assert!(copy.exists());
        assert!(copy.join(SNAPSHOT_COMPLETE_MARKER).exists());
    }

    #[cfg(unix)]
    #[test]
    fn discovered_copy_replaced_by_symlink_cannot_delete_its_target() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        let (mut copies, preserved) = discover_managed_copies(&root).unwrap();
        assert_eq!(preserved, Vec::<PreservedProfileCopy>::new());
        assert_eq!(copies.len(), 1);
        let managed = copies.remove(0);
        let relocated = tempdir.path().join("relocated-copy");
        fs::rename(&copy, relocated).unwrap();
        let outside = tempdir.path().join("outside-copy");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join(SNAPSHOT_COMPLETE_MARKER), "Default").unwrap();
        fs::write(outside.join("payload"), b"outside").unwrap();
        symlink(&outside, &copy).unwrap();

        assert!(delete_saved_copy(&managed).is_err());
        assert!(outside.join(SNAPSHOT_COMPLETE_MARKER).exists());
        assert!(outside.join("payload").exists());
    }

    #[cfg(unix)]
    #[test]
    fn discovered_store_replaced_by_symlink_cannot_delete_its_target() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let root = tempdir.path().join("browser-profile");
        let _copy = saved_copy(&root, "chrome", "Default", false);
        let (mut copies, _) = discover_managed_copies(&root).unwrap();
        let managed = copies.remove(0);
        let relocated_root = tempdir.path().join("relocated-store");
        fs::rename(&root, &relocated_root).unwrap();
        symlink(&relocated_root, &root).unwrap();

        assert!(delete_saved_copy(&managed).is_err());
        assert!(
            relocated_root
                .join("chrome@Default")
                .join(SNAPSHOT_COMPLETE_MARKER)
                .exists()
        );
        assert!(
            relocated_root
                .join("chrome@Default/Default/payload")
                .exists()
        );
    }

    #[cfg(unix)]
    #[test]
    fn recursive_delete_unlinks_nested_symlink_without_following_it() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        let outside = tempdir.path().join("outside-tree");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("payload"), b"outside").unwrap();
        symlink(&outside, copy.join("Default/linked-tree")).unwrap();

        let report = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(report.deleted.len(), 1);
        assert!(outside.join("payload").exists());
    }

    #[test]
    fn completion_marker_requires_a_populated_plain_default_directory() {
        let tempdir = tempdir().unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = root.join("chrome@Default");
        fs::create_dir_all(&copy).unwrap();
        fs::write(copy.join(SNAPSHOT_COMPLETE_MARKER), "Default").unwrap();
        let store = ProfileCopyStore::new(&root);
        assert_eq!(store.snapshot_source(&copy).unwrap(), None);

        fs::create_dir(copy.join("Default")).unwrap();
        assert_eq!(store.snapshot_source(&copy).unwrap(), None);
        fs::write(copy.join("Default/Preferences"), b"{}").unwrap();
        assert_eq!(
            store.snapshot_source(&copy).unwrap().as_deref(),
            Some("Default")
        );
    }

    #[test]
    fn a_partial_marker_cancels_only_the_done_marker_it_names() {
        let tempdir = tempdir().unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        let store = ProfileCopyStore::new(&root);
        let version = done_marker_version(&copy).unwrap();

        // A deletion could not finish this copy: it no longer passes for
        // complete, so the next launch rebuilds it in full.
        fs::write(copy.join(SNAPSHOT_PARTIAL_MARKER), &version).unwrap();
        assert_eq!(store.snapshot_source(&copy).unwrap(), None);

        // A completion marker written since (by an older rebuild that knows
        // no partial marker) is NOT cancelled by the stale partial marker.
        let marker = copy.join(SNAPSHOT_COMPLETE_MARKER);
        fs::write(&marker, "Default").unwrap();
        let file = fs::OpenOptions::new().append(true).open(&marker).unwrap();
        file.set_times(
            fs::FileTimes::new().set_modified(SystemTime::now() + Duration::from_secs(3600)),
        )
        .unwrap();
        assert_eq!(
            store.snapshot_source(&copy).unwrap().as_deref(),
            Some("Default")
        );

        // A partial marker naming no known completion marker cancels nothing.
        fs::write(copy.join(SNAPSHOT_PARTIAL_MARKER), "not-a-version").unwrap();
        assert_eq!(
            store.snapshot_source(&copy).unwrap().as_deref(),
            Some("Default")
        );
    }

    #[test]
    fn a_partly_deleted_legacy_copy_does_not_pass_for_complete() {
        let tempdir = tempdir().unwrap();
        let root = tempdir.path().join("browser-profile");
        let legacy = saved_copy(&root, "chrome", "Default", true);
        let version = done_marker_version(&legacy).unwrap();
        fs::write(legacy.join(SNAPSHOT_PARTIAL_MARKER), &version).unwrap();
        let store = ProfileCopyStore::new(&root);

        assert_eq!(store.snapshot_source(&legacy).unwrap(), None);
        // The cut-short legacy copy is not reused as the profile's copy.
        assert_eq!(
            store.copy_dir("chrome", "Default").unwrap(),
            root.join("chrome@Default")
        );
        // A later stale cleanup deletes it instead of treating it as the
        // current profile's complete copy.
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Profile 2\n",
        )
        .unwrap();
        let choice = RealProfileChoice {
            browser: Some("chrome".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let identity = RealProfileIdentity::new("chrome", "Profile 2").unwrap();
        let report = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);
        assert_eq!(report.deleted, vec![legacy]);
    }

    #[test]
    fn ipv6_loopback_is_parsed_by_host_type_and_other_hosts_fail_closed() {
        let record = ActiveOwnerRecord::new(
            "http://[::1]:9223/devtools/browser/one",
            RealProfileChoice::default(),
            RealProfileIdentity::new("chrome", "Default").unwrap(),
        )
        .unwrap();
        assert_eq!(record.cdp_url(), "http://[::1]:9223/devtools/browser/one");
        assert!(
            ActiveOwnerRecord::new(
                "http://[2001:db8::1]:9223/devtools/browser/one",
                RealProfileChoice::default(),
                RealProfileIdentity::new("chrome", "Default").unwrap(),
            )
            .is_err()
        );
    }

    #[test]
    fn lightpanda_engine_conflict_clears_resolution_after_yaml_round_trip() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Default\n  engine: LiGhTpAnDa\n",
        )
        .unwrap();
        let settings = load_real_profile_settings(&config).unwrap();
        assert_eq!(
            settings
                .upstream
                .get("engine")
                .and_then(serde_json::Value::as_str),
            Some("LiGhTpAnDa")
        );
        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        assert!(fixture.tempdir.path().is_dir());
        fixture.install("chrome");
        fixture.add_profiles("chrome", &["Default"]);

        let info = fixture.candidates(&settings);
        assert_eq!(info.resolved_browser, None);
        assert_eq!(info.resolved_profile, None);
        assert!(
            info.error
                .as_deref()
                .is_some_and(|error| error.contains("engine conflict"))
        );
    }

    #[test]
    fn windows_install_roots_and_every_candidate_binary_are_checked() {
        let tempdir = tempdir().unwrap();
        let install_root = tempdir.path().join("Program Files");
        let chromium = browser_spec("chromium").unwrap();
        let chromium_install = Host::windows_install_directory(&install_root, chromium);
        assert_eq!(chromium_install, install_root.join("Chromium/Application"));
        let chromium_executable = chromium_install.join("chrome.exe");
        write_executable(&chromium_executable);
        let origin = browser_spec("brave-origin").unwrap();
        let install_dir = Host::windows_install_directory(&install_root, origin);
        let origin_executable = install_dir.join("brave.exe");
        write_executable(&origin_executable);
        let mut fixture = Fixture::new(DefaultBrowser::Unknown);
        fixture.host.install_roots = vec![install_root];

        assert_eq!(
            fixture.host.windows_installed_executable(chromium),
            Some(chromium_executable)
        );
        assert_eq!(
            fixture.host.windows_installed_executable(origin),
            Some(origin_executable)
        );
    }

    #[test]
    fn windows_user_choice_latest_wins_and_legacy_is_only_a_fallback() {
        let latest = "HKEY_CURRENT_USER\\TestLatest\n    ProgId    REG_SZ    BraveOHTML.Document\n";
        let legacy = "HKEY_CURRENT_USER\\TestLegacy\n    ProgId    REG_SZ    ChromeHTML.Document\n";
        assert_eq!(
            windows_default_from_outputs(Some(latest), Some(legacy)),
            DefaultBrowser::Known("brave-origin".to_owned())
        );
        assert_eq!(
            windows_default_from_outputs(Some("no program identifier"), Some(legacy)),
            DefaultBrowser::Known("chrome".to_owned())
        );
        assert!(WINDOWS_USER_CHOICE_LATEST.ends_with("UserChoiceLatest"));
        assert!(WINDOWS_USER_CHOICE_LEGACY.ends_with("UserChoice"));
    }

    #[test]
    fn dead_owner_record_cannot_override_profile_resolution() {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        let cdp_url = format!("http://{address}");
        let registry = ActiveProfileRegistry::default();
        let choice = RealProfileChoice::default();
        let identity = RealProfileIdentity::new("chrome", "Default").unwrap();
        registry
            .publish(&cdp_url, choice.clone(), identity.clone())
            .unwrap();
        assert_eq!(registry.running_identity(&choice), Some(identity));

        drop(listener);
        assert_eq!(registry.running_identity(&choice), None);
        assert_eq!(registry.choice_for(&cdp_url), None);
        assert!(registry.current().is_none());
    }

    #[test]
    fn registry_keeps_a_live_owner_after_another_reader_poisoned_the_lock() {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let registry = std::sync::Arc::new(ActiveProfileRegistry::default());
        let choice = RealProfileChoice::default();
        let identity = RealProfileIdentity::new("chrome", "Default").unwrap();
        registry
            .publish(
                &format!("http://{}", listener.local_addr().unwrap()),
                choice.clone(),
                identity.clone(),
            )
            .unwrap();

        // A thread that panicked while holding the lock leaves it poisoned.
        // The record it held still names a live browser, so readers recover it
        // instead of concluding that no browser is running.
        let poisoned = std::sync::Arc::clone(&registry);
        let panic = std::thread::spawn(move || {
            let _guard = poisoned.record.lock().unwrap();
            panic!("poison the active browser registry");
        });
        assert!(panic.join().is_err());
        assert_eq!(registry.running_identity(&choice), Some(identity));
        assert!(
            registry
                .publish(
                    &format!("http://{}", listener.local_addr().unwrap()),
                    choice.clone(),
                    RealProfileIdentity::new("brave", "Default").unwrap()
                )
                .is_ok()
        );
        assert!(registry.clear_if_current("http://other.invalid:1").is_ok());
        assert!(registry.running_identity(&choice).is_some());
    }

    /// Loopback CDP URL whose endpoint accepted no connection when it was
    /// made: a listener took the port and released it again.
    fn closed_cdp_url() -> String {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let address = listener.local_addr().unwrap();
        drop(listener);
        format!("http://{address}")
    }

    #[test]
    fn a_replacement_published_during_a_stale_owner_probe_is_returned() {
        let listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let live_url = format!("http://{}", listener.local_addr().unwrap());
        let registry = ActiveProfileRegistry::default();
        let choice = RealProfileChoice::default();
        let stale = RealProfileIdentity::new("chrome", "Default").unwrap();
        let replacement = RealProfileIdentity::new("brave", "Default").unwrap();
        registry
            .publish(&closed_cdp_url(), choice.clone(), stale.clone())
            .unwrap();

        // The first probe finds the recorded owner dead, and before it
        // answers, another thread publishes a live owner in its place.
        let mut probes = 0_usize;
        let current = registry.current_with(|record| {
            probes += 1;
            if record.identity == stale {
                registry
                    .publish(&live_url, choice.clone(), replacement.clone())
                    .unwrap();
                return false;
            }
            record.is_live()
        });
        assert_eq!(probes, 2, "the replacement was not probed in its turn");
        assert_eq!(
            current.map(|record| record.identity),
            Some(replacement.clone()),
            "the live replacement was hidden by the stale answer"
        );
        // The replacement survives as the current owner.
        assert_eq!(registry.running_identity(&choice), Some(replacement));
        assert_eq!(registry.choice_for(&live_url), Some(choice));
    }

    #[test]
    fn a_stale_owner_that_nothing_replaced_is_still_dropped() {
        let registry = ActiveProfileRegistry::default();
        let choice = RealProfileChoice::default();
        registry
            .publish(
                &closed_cdp_url(),
                choice.clone(),
                RealProfileIdentity::new("chrome", "Default").unwrap(),
            )
            .unwrap();
        let mut probes = 0_usize;
        assert!(
            registry
                .current_with(|record| {
                    probes += 1;
                    record.is_live()
                })
                .is_none()
        );
        assert_eq!(probes, 1, "an unchanged stale owner is probed once");
        assert!(registry.current().is_none());
    }

    #[test]
    fn an_owner_replaced_throughout_every_probe_is_returned_as_published() {
        let registry = ActiveProfileRegistry::default();
        let choice = RealProfileChoice::default();
        let identity = RealProfileIdentity::new("chrome", "Default").unwrap();
        registry
            .publish(&closed_cdp_url(), choice.clone(), identity.clone())
            .unwrap();

        // Every probe finds its record dead, and every time another thread
        // has published a replacement by the time the probe answers.
        let mut probes = 0_usize;
        let current = registry.current_with(|record| {
            probes += 1;
            assert_eq!(record.identity, identity);
            registry
                .publish(&closed_cdp_url(), choice.clone(), identity.clone())
                .unwrap();
            false
        });
        assert_eq!(probes, MAX_CURRENT_PROBES);
        assert!(
            current.is_some(),
            "an owner that could not be probed was reported missing"
        );
        // Left alone, the next read drops the stale owner as usual.
        assert!(registry.current().is_none());
        assert_eq!(probes, MAX_CURRENT_PROBES);
    }

    #[cfg(unix)]
    #[test]
    fn default_browser_probe_is_bounded_and_ended_at_its_deadline() {
        let shell = PathBuf::from("/bin/sh");
        if !shell.is_file() {
            return;
        }
        let output = run_probe(&shell, &["-c", "printf probe-ok"], PROBE_TIMEOUT).unwrap();
        assert!(output.success);
        assert_eq!(output.stdout, "probe-ok");

        let output = run_probe(
            &shell,
            &["-c", "head -c 70000 /dev/zero | tr '\\0' x"],
            PROBE_TIMEOUT,
        )
        .unwrap();
        assert_eq!(output.stdout.len(), PROBE_OUTPUT_LIMIT);

        let started = Instant::now();
        assert!(run_probe(&shell, &["-c", "sleep 20"], Duration::from_millis(200)).is_none());
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "a stalled probe was not ended: {:?}",
            started.elapsed()
        );

        // A relative name, or a path that is not a file, is never run.
        assert!(run_probe(Path::new("sh"), &["-c", "printf nope"], PROBE_TIMEOUT).is_none());
        assert!(run_probe(Path::new("/nonexistent/sh"), &["-c"], PROBE_TIMEOUT).is_none());
    }

    #[test]
    fn probe_environment_keeps_only_absolute_search_path_entries() {
        #[cfg(windows)]
        let (first, second) = (Path::new(r"C:\Windows\System32"), Path::new(r"C:\Windows"));
        #[cfg(not(windows))]
        let (first, second) = (Path::new("/usr/bin"), Path::new("/bin"));
        let mixed =
            std::env::join_paths([first, Path::new("relative"), Path::new("."), second]).unwrap();
        assert_eq!(
            absolute_search_path(mixed.as_os_str()),
            Some(std::env::join_paths([first, second]).unwrap())
        );
        let relative = std::env::join_paths([Path::new("relative"), Path::new(".")]).unwrap();
        assert_eq!(absolute_search_path(relative.as_os_str()), None);
        assert_eq!(absolute_search_path(std::ffi::OsStr::new("")), None);
    }

    #[test]
    fn uninstalled_default_is_detected_but_never_resolved_as_in_use() {
        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.add_profiles("chrome", &["Default"]);
        let info = fixture.candidates(&BrowserConfig::default());
        assert_eq!(info.detected_default.as_deref(), Some("chrome"));
        assert_eq!(info.resolved_browser, None);
        assert_eq!(info.resolved_profile, None);
        let chrome = &info.browsers[0];
        assert!(chrome.is_system_default);
        assert!(!chrome.installed);
        assert!(chrome.has_profile);
        assert!(!chrome.launchable);
        assert!(
            info.error
                .as_deref()
                .is_some_and(|error| error.contains("system default"))
        );

        fixture.install("chrome");
        let installed = fixture.candidates(&BrowserConfig::default());
        assert_eq!(installed.resolved_browser, None);
        assert_eq!(installed.resolved_profile, None);
        assert!(
            installed
                .error
                .as_deref()
                .is_some_and(|error| error.contains("last-used profile is unknown"))
        );
    }

    #[test]
    fn missing_local_state_never_infers_default_as_last_used() {
        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.install("chrome");
        fixture.add_profiles("chrome", &["Default"]);

        let info = fixture.candidates(&BrowserConfig::default());
        assert_eq!(info.resolved_browser, None);
        assert_eq!(info.resolved_profile, None);
        assert_eq!(info.browsers[0].source.last_used, None);
        assert!(!info.browsers[0].profiles[0].last_used);
        assert!(!info.browsers[0].launchable);
    }

    #[test]
    fn missing_blank_or_non_string_last_used_never_infers_default() {
        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.install("chrome");
        let data_dir = fixture.add_profiles("chrome", &["Default"]);
        let states = [
            json!({"profile": {}}),
            json!({"profile": {"last_used": null}}),
            json!({"profile": {"last_used": ""}}),
            json!({"profile": {"last_used": " \t "}}),
            json!({"profile": {"last_used": 123}}),
        ];

        for state in states {
            fs::write(data_dir.join("Local State"), state.to_string()).unwrap();
            let info = fixture.candidates(&BrowserConfig::default());
            assert_eq!(info.resolved_browser, None, "state {state}");
            assert_eq!(info.resolved_profile, None, "state {state}");
            assert_eq!(info.browsers[0].source.last_used, None, "state {state}");
            assert!(
                info.browsers[0]
                    .profiles
                    .iter()
                    .all(|profile| !profile.last_used),
                "state {state}"
            );
            assert!(!info.browsers[0].launchable, "state {state}");
        }
    }

    #[test]
    fn explicit_last_used_or_profile_pin_resolves_default() {
        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.install("chrome");
        let data_dir = fixture.add_profiles("chrome", &["Default"]);
        let local_state = data_dir.join("Local State");
        fs::write(
            &local_state,
            json!({"profile": {"last_used": "Default"}}).to_string(),
        )
        .unwrap();

        let recorded = fixture.candidates(&BrowserConfig::default());
        assert_eq!(recorded.resolved_browser.as_deref(), Some("chrome"));
        assert_eq!(recorded.resolved_profile.as_deref(), Some("Default"));
        assert!(recorded.browsers[0].profiles[0].last_used);

        fs::remove_file(local_state).unwrap();
        let pinned = fixture.candidates(&settings("chrome", "Default", true));
        assert_eq!(pinned.resolved_browser.as_deref(), Some("chrome"));
        assert_eq!(pinned.resolved_profile.as_deref(), Some("Default"));
        assert_eq!(pinned.browsers[0].source.last_used, None);
        assert!(!pinned.browsers[0].profiles[0].last_used);
    }

    #[test]
    fn display_names_strip_separators_and_format_controls() {
        assert_eq!(
            safe_display_name(Some("Per\u{202e}son\u{2028}al\u{2029}\u{2066}"), "Default"),
            "Personal"
        );
        assert_eq!(
            safe_display_name(Some("\u{202e}\u{2028}\u{2029}\u{2066}"), "Default"),
            "Default"
        );
        assert_eq!(
            safe_display_name(Some("Per\u{200b}son\u{e0020}al"), "Default"),
            "Personal"
        );
    }

    #[test]
    fn pinned_unavailable_browser_never_falls_back_to_the_default() {
        let fixture = Fixture::new(DefaultBrowser::Known("chromium".to_owned()));
        fixture.install("chromium");
        fixture.add_profiles("chromium", &["Default"]);
        let info = fixture.candidates(&settings("brave", "Profile 2", true));
        assert_eq!(info.detected_default.as_deref(), Some("chromium"));
        assert_eq!(info.resolved_browser, None);
        assert_eq!(info.pinned_browser.as_deref(), Some("brave"));
        assert_eq!(info.pinned_profile.as_deref(), Some("Profile 2"));

        fixture.install("brave");
        let no_profile = fixture.candidates(&settings("brave", "Profile 2", true));
        assert_eq!(no_profile.resolved_browser, None);
        assert!(
            no_profile
                .error
                .as_deref()
                .is_some_and(|error| error.contains("no readable"))
        );
    }

    #[test]
    fn listing_and_resolution_share_the_same_safe_profile_set() {
        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.install("chrome");
        let data_dir = fixture.add_profiles("chrome", &["Default", "Profile 2"]);
        fs::create_dir(data_dir.join("Profile not-a-number")).unwrap();
        fs::write(data_dir.join("Profile 3"), b"not a directory").unwrap();
        fs::write(
            data_dir.join("Local State"),
            json!({
                "profile": {
                    "last_used": "Profile 2",
                    "info_cache": {
                        "Default": {"name": "Personal"},
                        "Profile 2": {"name": "unsafe\nname"}
                    }
                }
            })
            .to_string(),
        )
        .unwrap();
        let info = fixture.candidates(&BrowserConfig::default());
        let chrome = &info.browsers[0];
        assert_eq!(chrome.profiles.len(), 2);
        assert_eq!(chrome.profiles[0].directory, "Default");
        assert_eq!(chrome.profiles[0].name, "Personal");
        assert_eq!(chrome.profiles[1].directory, "Profile 2");
        assert_eq!(chrome.profiles[1].name, "Profile 2");
        assert!(chrome.profiles[1].last_used);
        assert_eq!(info.resolved_profile.as_deref(), Some("Profile 2"));
        assert!(chrome.launchable);
    }

    #[test]
    fn explicit_pin_can_survive_an_unreadable_last_used_record() {
        let fixture = Fixture::new(DefaultBrowser::Unknown);
        fixture.install("chrome");
        let data_dir = fixture.add_profiles("chrome", &["Default", "Profile 2"]);
        fs::write(data_dir.join("Local State"), b"not-json").unwrap();
        let unpinned = fixture.candidates(&BrowserConfig::default());
        assert_eq!(unpinned.resolved_browser, None);
        assert_eq!(unpinned.browsers[0].profiles.len(), 2);

        let pinned = fixture.candidates(&settings("chrome", "Profile 2", true));
        assert_eq!(pinned.resolved_browser.as_deref(), Some("chrome"));
        assert_eq!(pinned.resolved_profile.as_deref(), Some("Profile 2"));
    }

    #[test]
    fn pre_release_default_cannot_be_normalized_to_a_stable_browser() {
        assert_eq!(
            map_linux_default("google-chrome-beta.desktop"),
            DefaultBrowser::UnsupportedChannel
        );
        assert_eq!(
            map_windows_progid("ChromeBHTML.XYZ"),
            DefaultBrowser::UnsupportedChannel
        );
        assert_eq!(
            map_bundle_identifier("com.brave.browser.origin"),
            DefaultBrowser::Known("brave-origin".to_owned())
        );
        let fixture = Fixture::new(DefaultBrowser::UnsupportedChannel);
        fixture.install("chrome");
        fixture.add_profiles("chrome", &["Default"]);
        let info = fixture.candidates(&BrowserConfig::default());
        assert!(info.detected_unsupported_channel);
        assert_eq!(info.detected_default, None);
        assert_eq!(info.resolved_browser, None);
    }

    #[test]
    fn macos_https_handler_wins_over_another_scheme() {
        let output = r#"(
    {
        LSHandlerRoleAll = "com.brave.browser";
        LSHandlerURLScheme = http;
    },
    {
        LSHandlerRoleAll = "com.google.chrome";
        LSHandlerURLScheme = https;
    }
)"#;
        assert_eq!(
            parse_launch_services_default(output),
            DefaultBrowser::Known("chrome".to_owned())
        );
    }

    #[test]
    fn copy_names_are_source_scoped_and_legacy_reuse_requires_an_exact_marker() {
        let tempdir = tempdir().unwrap();
        let root = tempdir.path().join("browser-profile");
        let store = ProfileCopyStore::new(&root);
        assert_eq!(
            store.copy_dir("chrome", "Profile 2").unwrap(),
            root.join("chrome@Profile 2")
        );
        assert!(store.copy_dir("chrome", "..").is_err());
        assert!(store.copy_dir("chrome", "Default/Profile 2").is_err());
        assert!(store.copy_dir("chrome", "Profile 2\\..").is_err());
        assert!(store.copy_dir("chrome", "Profile\n2").is_err());
        assert!(store.copy_dir("unknown", "Default").is_err());

        let legacy = saved_copy(&root, "chrome", "Default", true);
        assert_eq!(store.copy_dir("chrome", "Default").unwrap(), legacy);
        assert_eq!(
            store.copy_dir("chrome", "Profile 2").unwrap(),
            root.join("chrome@Profile 2")
        );
        assert!(
            store
                .snapshot_source(&root.join("nested/chrome@Default"))
                .is_err()
        );

        let conflicting = root.join("chrome@Profile 2");
        fs::create_dir_all(conflicting.join("Default")).unwrap();
        fs::write(conflicting.join("Default/Preferences"), b"{}").unwrap();
        fs::write(conflicting.join(SNAPSHOT_COMPLETE_MARKER), "Default").unwrap();
        assert!(store.copy_dir("chrome", "Profile 2").is_err());
    }

    #[test]
    fn malformed_or_missing_config_never_permits_saved_copy_deletion() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        let payload = copy.join("payload");
        let ambiguous = [
            "browser: [\n",
            "",
            "{}\n",
            "browser: {}\n",
            "browser:\n  use_real_profile: null\n",
            "browser:\n  use_real_profile: 'false'\n",
            "browser:\n  use_real_profile: off\n",
            "browser: not-a-map\n",
        ];
        for raw in ambiguous {
            fs::write(&config, raw).unwrap();
            let report = cleanup_real_profile_snapshots(&config, &root);
            assert!(report.consent_unconfirmed, "config {raw:?}");
            assert_eq!(report.deleted.len(), 0, "config {raw:?}");
            assert_eq!(report.disposition, CleanupDisposition::ConsentUnconfirmed);
            assert!(payload.exists(), "config {raw:?}");
            assert!(copy.join(SNAPSHOT_COMPLETE_MARKER).exists());
        }
        fs::remove_file(&config).unwrap();
        let missing = cleanup_real_profile_snapshots(&config, &root);
        assert!(missing.consent_unconfirmed);
        assert_eq!(missing.deleted.len(), 0);
        assert!(payload.exists());
    }

    #[test]
    fn turning_it_off_removes_every_entry_of_the_store() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: false\n  real_profile_pin: ../still-irrelevant-to-consent\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let chrome = saved_copy(&root, "chrome", "Default", false);
        let brave = saved_copy(&root, "brave", "Profile 2", false);
        let legacy = saved_copy(&root, "chromium", "Default", true);
        let stray = root.join("do-not-touch");
        fs::create_dir(&stray).unwrap();
        fs::write(stray.join("payload"), b"stray").unwrap();
        fs::write(root.join(".DS_Store"), b"stray file").unwrap();

        let report = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(report.deleted.len(), 5);
        assert!(!report.consent_unconfirmed);
        assert_eq!(report.disposition, CleanupDisposition::ExplicitlyDisabled);
        assert!(!chrome.exists());
        assert!(!brave.exists());
        assert!(!legacy.exists());
        assert!(!stray.exists());
        assert!(!root.join(".DS_Store").exists());
        assert_eq!(report.preserved.len(), 0);
        // Not a tree delete, but nothing was wanted anymore: the store root
        // itself goes once no entry remains inside it.
        assert!(!root.exists());
    }

    #[test]
    fn a_settings_change_during_cleanup_keeps_the_copies_left() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let first = saved_copy(&root, "chrome", "Default", false);
        let second = saved_copy(&root, "chrome", "Profile 2", false);
        let policy = CleanupPolicy::Disabled;
        // The user turns real-profile browsing back on while the cleanup runs:
        // right after the first copy goes, config.yaml says on again.
        let confirm = || {
            if !first.join("Default/payload").exists() {
                fs::write(&config, "browser:\n  use_real_profile: true\n").unwrap();
            }
            consent_reading(&policy, &config)
        };

        let report = cleanup_with_policy(&root, &policy, &confirm);

        assert_eq!(report.deleted, vec![first]);
        assert!(second.join("Default/payload").exists());
        assert!(report.preserved.iter().any(|kept| kept.path == second));
        assert!(report.settings_changed());
        assert_eq!(report.disposition, CleanupDisposition::SettingsChanged);
        assert_eq!(
            RealProfileSettingsChanged.routing_error(),
            "The user's browser profile can't be used: the browser settings \
             changed just now. Retry. Nothing was run."
        );
    }

    #[test]
    fn a_settings_change_during_route_preparation_returns_retry_and_launches_nothing() {
        use std::cell::Cell;

        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  \
             real_profile_pin: Default\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let launches = Cell::new(0_u32);
        let result = route_real_profile_launch_with_hook(
            &config,
            &root,
            |_identity| -> HermesResult<()> {
                launches.set(launches.get() + 1);
                Ok(())
            },
            || {
                fs::write(
                    &config,
                    "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  \
                     real_profile_pin: Profile 2\n",
                )
                .unwrap();
            },
        );

        let error = result.unwrap_err();
        assert!(matches!(
            error,
            HermesError::Config(message) if message == RealProfileSettingsChanged.routing_error()
        ));
        assert_eq!(
            launches.get(),
            0,
            "a settings change must launch zero browsers"
        );
    }

    #[cfg(not(unix))]
    #[test]
    fn non_unix_delete_in_place_removes_the_partial_marker_last_and_the_copy_directory() {
        let tempdir = tempdir().unwrap();
        let copy = tempdir.path().join("chrome@Default");
        fs::create_dir_all(copy.join("Default")).unwrap();
        fs::write(copy.join("Default/payload"), b"saved-profile-data").unwrap();
        fs::write(copy.join("payload"), b"saved-profile-data").unwrap();
        fs::write(copy.join(SNAPSHOT_COMPLETE_MARKER), "Default").unwrap();

        delete_in_place(&copy).expect("in-place deletion");

        assert!(!copy.exists());
        assert!(!copy.join(SNAPSHOT_PARTIAL_MARKER).exists());
    }

    #[cfg(not(unix))]
    #[test]
    fn non_unix_delete_in_place_keeps_the_partial_marker_when_a_file_is_held() {
        let tempdir = tempdir().unwrap();
        let copy = tempdir.path().join("chrome@Default");
        fs::create_dir_all(copy.join("Default")).unwrap();
        fs::write(copy.join("Default/payload"), b"saved-profile-data").unwrap();
        fs::write(copy.join(SNAPSHOT_COMPLETE_MARKER), "Default").unwrap();
        let held = copy.join("held-file");
        fs::write(&held, b"held").unwrap();
        #[cfg(windows)]
        let held_handle = {
            use std::os::windows::fs::OpenOptionsExt;

            fs::OpenOptions::new()
                .read(true)
                .write(true)
                .share_mode(0)
                .open(&held)
                .unwrap()
        };
        #[cfg(not(windows))]
        {
            let mut permissions = fs::metadata(&held).unwrap().permissions();
            permissions.set_readonly(true);
            fs::set_permissions(&held, permissions).unwrap();
        }

        assert!(
            delete_in_place(&copy).is_err(),
            "a held entry must fail in-place deletion, not report success"
        );
        assert!(copy.join(SNAPSHOT_PARTIAL_MARKER).exists());
        assert!(held.exists());

        #[cfg(windows)]
        drop(held_handle);
        #[cfg(not(windows))]
        {
            let mut permissions = fs::metadata(&held).unwrap().permissions();
            permissions.set_readonly(false);
            fs::set_permissions(&held, permissions).unwrap();
        }
    }

    #[test]
    fn a_config_turned_back_on_before_the_pass_deletes_nothing_and_reports_retry() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: true\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);

        let report = cleanup_real_profile_snapshots(&config, &root);

        // The caller saw consent off moments ago: an enabled config means the
        // settings changed, so nothing is deleted and the store is never even
        // listed. No browser may stand in for the real profile: retry.
        assert_eq!(report.deleted, Vec::<PathBuf>::new());
        assert_eq!(report.preserved, Vec::<PreservedProfileCopy>::new());
        assert!(!report.consent_unconfirmed);
        assert!(report.settings_changed());
        assert_eq!(report.disposition, CleanupDisposition::SettingsChanged);
        assert!(copy.join("Default/payload").exists());
        assert!(!root.join(copy_lock_name("chrome@Default")).exists());
    }

    #[test]
    fn consent_turned_off_before_a_stale_pass_keeps_every_copy_and_reports_retry() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let superseded = saved_copy(&root, "chrome", "Default", false);
        let choice = RealProfileChoice {
            browser: Some("chrome".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let identity = RealProfileIdentity::new("chrome", "Profile 2").unwrap();

        let report = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);

        // The pass premised an enabled config still holding this choice: an
        // explicitly disabled one is a change, not a completed cleanup.
        assert_eq!(report.deleted, Vec::<PathBuf>::new());
        assert_eq!(report.preserved, Vec::<PreservedProfileCopy>::new());
        assert!(!report.consent_unconfirmed);
        assert!(report.settings_changed());
        assert_eq!(report.disposition, CleanupDisposition::SettingsChanged);
        assert!(superseded.join("Default/payload").exists());
    }

    #[test]
    fn an_unreadable_config_mid_pass_keeps_the_copies_left_without_reporting_a_change() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let first = saved_copy(&root, "chrome", "Default", false);
        let second = saved_copy(&root, "chrome", "Profile 2", false);
        let policy = CleanupPolicy::Disabled;
        // The config breaks while the cleanup runs: nothing further may be
        // deleted, but a file that cannot be read is not proof it changed.
        let confirm = || {
            if !first.join("Default/payload").exists() {
                fs::write(&config, "browser: [\n").unwrap();
            }
            consent_reading(&policy, &config)
        };

        let report = cleanup_with_policy(&root, &policy, &confirm);

        assert_eq!(report.deleted, vec![first]);
        assert!(second.join("Default/payload").exists());
        assert!(report.preserved.iter().any(|kept| kept.path == second));
        assert!(!report.settings_changed());
        assert_eq!(report.disposition, CleanupDisposition::ExplicitlyDisabled);
    }

    #[cfg(unix)]
    #[test]
    fn a_copy_moved_aside_but_not_erased_is_swept_whole_by_the_next_cleanup() {
        if running_as_root() {
            // Root ignores file modes, so an unerasable directory cannot be simulated.
            return;
        }
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        // The copy can be taken whole by one move aside, but the held
        // directory inside it cannot be erased with it.
        set_mode(&copy.join("Default"), 0o500);

        let report = cleanup_real_profile_snapshots(&config, &root);

        assert_eq!(report.deleted, Vec::<PathBuf>::new());
        assert_eq!(report.preserved.len(), 1);
        assert_eq!(report.preserved[0].path, copy);
        assert!(report.preserved[0].reason.contains("moved aside"));
        assert!(!copy.exists());
        let aside = fs::read_dir(&root)
            .unwrap()
            .flatten()
            .map(|entry| entry.path())
            .find(|path| {
                path.file_name()
                    .and_then(OsStr::to_str)
                    .is_some_and(|name| name.starts_with(".deleting-"))
            })
            .unwrap();
        assert!(aside.join("Default/payload").exists());
        set_mode(&aside.join("Default"), 0o700);

        let retried = cleanup_real_profile_snapshots(&config, &root);

        // The leftover aside is an unmanaged store entry: consent-off cleanup
        // sweeps it whole, and nothing wanted is lost with the store root.
        assert_eq!(retried.deleted, vec![aside]);
        assert_eq!(retried.preserved, Vec::<PreservedProfileCopy>::new());
        assert!(!root.exists());
    }

    #[test]
    fn switching_back_while_unused_copies_go_keeps_the_rest() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Profile 2\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let current = saved_copy(&root, "chrome", "Profile 2", false);
        let other_browser = saved_copy(&root, "brave", "Default", false);
        let switched_back = saved_copy(&root, "chrome", "Default", false);
        let choice = RealProfileChoice {
            browser: Some("chrome".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let identity = RealProfileIdentity::new("chrome", "Profile 2").unwrap();
        let policy = CleanupPolicy::Stale {
            choice: &choice,
            current: &identity,
        };
        // The saved choice switches back to Default right after the first
        // unused copy goes, so the rest is the one now chosen.
        let confirm = || {
            if !other_browser.join("Default/payload").exists() {
                fs::write(
                    &config,
                    "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Default\n",
                )
                .unwrap();
            }
            consent_reading(&policy, &config)
        };

        let report = cleanup_with_policy(&root, &policy, &confirm);

        assert_eq!(report.deleted, vec![other_browser]);
        assert!(current.join("Default/payload").exists());
        assert!(switched_back.join("Default/payload").exists());
        assert!(
            report
                .preserved
                .iter()
                .any(|kept| kept.path == switched_back)
        );
        assert_eq!(report.disposition, CleanupDisposition::SettingsChanged);
    }

    #[test]
    fn a_stale_pass_never_removes_the_store_root() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Profile 2\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let stale = saved_copy(&root, "brave", "Default", false);
        let choice = RealProfileChoice {
            browser: Some("chrome".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let identity = RealProfileIdentity::new("chrome", "Profile 2").unwrap();

        let report = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);

        assert_eq!(report.deleted, vec![stale]);
        // Retiring the store root is reserved for consent-off cleanup: a copy
        // made after this pass must not lose its store, so the root stays
        // even once every entry inside it is gone.
        assert!(root.exists());
    }

    #[test]
    fn stale_cleanup_preserves_the_exact_current_source_and_config_choice() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Profile 2\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let current = saved_copy(&root, "chrome", "Profile 2", false);
        let older_profile = saved_copy(&root, "chrome", "Default", false);
        let other_browser = saved_copy(&root, "brave", "Default", false);
        let choice = RealProfileChoice {
            browser: Some("chrome".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let identity = RealProfileIdentity::new("chrome", "Profile 2").unwrap();
        let report = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);
        assert_eq!(report.deleted.len(), 2);
        assert!(current.exists());
        assert!(!older_profile.exists());
        assert!(!other_browser.exists());

        let remaining = saved_copy(&root, "chrome", "Default", false);
        fs::write(&config, "browser: [\n").unwrap();
        let refused = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);
        assert!(refused.consent_unconfirmed);
        assert_eq!(refused.deleted.len(), 0);
        assert!(remaining.join("payload").exists());
    }

    #[test]
    fn stale_legacy_copy_checks_browser_as_well_as_profile() {
        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: brave\n  real_profile_pin: Default\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let current = saved_copy(&root, "brave", "Default", false);
        let chrome_legacy = saved_copy(&root, "chrome", "Default", true);
        let choice = RealProfileChoice {
            browser: Some("brave".to_owned()),
            profile: Some("Default".to_owned()),
        };
        let identity = RealProfileIdentity::new("brave", "Default").unwrap();
        let report = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);
        assert!(current.exists());
        assert!(!chrome_legacy.exists());
        assert_eq!(report.deleted, vec![chrome_legacy]);
    }

    #[test]
    fn one_active_owner_record_replaces_and_fences_the_old_identity() {
        let first_listener = std::net::TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
        let first_address = first_listener.local_addr().unwrap();
        let first_url = format!("http://{first_address}");
        let second_listener = std::net::TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).unwrap();
        let second_address = second_listener.local_addr().unwrap();
        let second_url = format!("http://{second_address}/devtools/browser/one");
        let registry = ActiveProfileRegistry::default();
        let first_choice = RealProfileChoice::default();
        let first_identity = RealProfileIdentity::new("chrome", "Default").unwrap();
        registry
            .publish(&first_url, first_choice.clone(), first_identity.clone())
            .unwrap();
        assert_eq!(registry.choice_for(&first_url), Some(first_choice.clone()));
        assert_eq!(
            registry.running_identity(&first_choice),
            Some(first_identity)
        );

        let second_choice = RealProfileChoice {
            browser: Some("brave".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let second_identity = RealProfileIdentity::new("brave", "Profile 2").unwrap();
        registry
            .publish(&second_url, second_choice.clone(), second_identity.clone())
            .unwrap();
        assert_eq!(registry.choice_for(&first_url), None);
        assert_eq!(registry.running_identity(&first_choice), None);
        assert_eq!(
            registry.running_identity(&second_choice),
            Some(second_identity)
        );
        assert!(registry.current().is_some());

        registry.clear_if_current(&first_url).unwrap();
        assert!(registry.current().is_some());
        registry.clear_if_current(&second_url).unwrap();
        assert!(registry.current().is_none());
        assert!(
            registry
                .publish(
                    "http://example.invalid:9222",
                    RealProfileChoice::default(),
                    RealProfileIdentity::new("chrome", "Default").unwrap(),
                )
                .is_err()
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_source_profile_is_neither_listed_nor_resolved() {
        use std::os::unix::fs::symlink;

        let fixture = Fixture::new(DefaultBrowser::Known("chrome".to_owned()));
        fixture.install("chrome");
        let data_dir = fixture.data_dir("chrome");
        let outside = fixture.tempdir.path().join("outside-default");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir(&outside).unwrap();
        symlink(&outside, data_dir.join("Default")).unwrap();
        let info = fixture.candidates(&BrowserConfig::default());
        assert_eq!(info.browsers[0].profiles.len(), 0);
        assert_eq!(info.resolved_browser, None);
        assert!(!info.browsers[0].launchable);
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_copy_root_cannot_delete_the_outside_profile() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let outside = tempdir.path().join("outside-store");
        let outside_copy = saved_copy(&outside, "chrome", "Default", false);
        let linked_root = tempdir.path().join("linked-store");
        symlink(&outside, &linked_root).unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let report = cleanup_real_profile_snapshots(&config, &linked_root);
        assert_eq!(report.deleted.len(), 0);
        assert_eq!(report.preserved.len(), 1);
        assert!(outside_copy.join("payload").exists());
    }

    #[cfg(unix)]
    #[test]
    fn a_linked_copy_loses_only_its_link() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(
            &config,
            "browser:\n  use_real_profile: true\n  real_profile_browser: chrome\n  real_profile_pin: Profile 2\n",
        )
        .unwrap();
        let root = tempdir.path().join("browser-profile");
        let kept = saved_copy(&root, "chrome", "Profile 2", false);
        let linked = root.join("chrome@Default");
        let outside = tempdir.path().join("outside-copy");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("payload"), b"outside").unwrap();
        symlink(&outside, &linked).unwrap();
        let choice = RealProfileChoice {
            browser: Some("chrome".to_owned()),
            profile: Some("Profile 2".to_owned()),
        };
        let identity = RealProfileIdentity::new("chrome", "Profile 2").unwrap();
        let report = cleanup_stale_real_profile_snapshots(&config, &root, &choice, &identity);
        assert_eq!(report.deleted, vec![linked.clone()]);
        assert!(!linked.exists());
        assert!(outside.join("payload").exists());
        assert!(kept.join("Default/payload").exists());
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_config_is_unconfirmed_not_consent_withdrawal() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let real_config = tempdir.path().join("real-config.yaml");
        fs::write(&real_config, "browser:\n  use_real_profile: false\n").unwrap();
        let config = tempdir.path().join("config.yaml");
        symlink(&real_config, &config).unwrap();
        let root = tempdir.path().join("browser-profile");
        let copy = saved_copy(&root, "chrome", "Default", false);
        let report = cleanup_real_profile_snapshots(&config, &root);
        assert!(report.consent_unconfirmed);
        assert_eq!(report.deleted.len(), 0);
        assert!(copy.join("payload").exists());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod launcher_policy_tests {
    use super::*;

    #[test]
    fn browser_process_env_strips_every_aws_spelling() {
        let mut source = BTreeMap::new();
        let synthetic_aws_key = ["AKIA", "SYNTHETIC", "000000"].concat();
        let synthetic_secret = ["synthetic", "-secret"].concat();
        let synthetic_token = ["synthetic", "-token"].concat();
        source.insert("PATH".to_owned(), "/bin".to_owned());
        source.insert("AWS_ACCESS_KEY_ID".to_owned(), synthetic_aws_key);
        source.insert("aws_secret_access_key".to_owned(), synthetic_secret);
        source.insert("AwS_Session_Token".to_owned(), synthetic_token);
        source.insert("AWS_REGION".to_owned(), "us-east-1".to_owned());
        source.insert("AWS_PROFILE".to_owned(), "synthetic".to_owned());

        let env = browser_process_env(&source);
        assert_eq!(env.get("PATH").map(String::as_str), Some("/bin"));
        assert!(
            env.iter()
                .all(|(name, _)| !name.to_ascii_uppercase().starts_with("AWS_"))
        );
        assert_eq!(env.len(), 1);
    }

    #[test]
    fn chromium_sandbox_setting_reads_both_spellings_and_unknown_is_required() {
        assert_eq!(
            parse_chromium_sandbox_setting(None),
            ChromiumSandboxSetting::Auto
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some("")),
            ChromiumSandboxSetting::Auto
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some("   ")),
            ChromiumSandboxSetting::Auto
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some("auto")),
            ChromiumSandboxSetting::Auto
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some(" Auto ")),
            ChromiumSandboxSetting::Auto
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some("required")),
            ChromiumSandboxSetting::Required
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some("REQUIRED")),
            ChromiumSandboxSetting::Required
        );
        assert_eq!(
            parse_chromium_sandbox_setting(Some("maybe")),
            ChromiumSandboxSetting::Required
        );
    }

    #[test]
    fn no_sandbox_switch_reads_one_and_two_dashes_and_windows_slashes() {
        for arg in [
            "--no-sandbox",
            "-no-sandbox",
            "--no-sandbox=0",
            "-no-sandbox=1",
        ] {
            assert!(is_no_sandbox_switch(arg, false), "{arg}");
        }
        assert!(!is_no_sandbox_switch("--sandbox", false));
        assert!(!is_no_sandbox_switch("--no-sandboxing", false));
        assert!(!is_no_sandbox_switch("--no-sandboxed", false));
        // Off Windows Chromium's switch is case-sensitive.
        assert!(!is_no_sandbox_switch("--NO-SANDBOX", false));
        assert!(is_no_sandbox_switch("/NO-SANDBOX", true));
        assert!(is_no_sandbox_switch("--No-Sandbox", true));
        assert!(is_no_sandbox_switch("/no-sandbox=1", true));
        assert!(!is_no_sandbox_switch("/no-sandbox", false));
    }

    #[test]
    fn configured_no_sandbox_refuses_only_under_required() {
        let configured = vec!["--headless".to_owned(), "--no-sandbox".to_owned()];
        assert!(
            chromium_args_no_sandbox_refusal(&configured, ChromiumSandboxSetting::Required)
                .is_some()
        );
        assert!(
            chromium_args_no_sandbox_refusal(&configured, ChromiumSandboxSetting::Auto).is_none()
        );
        let clean = vec!["--headless".to_owned()];
        assert!(
            chromium_args_no_sandbox_refusal(&clean, ChromiumSandboxSetting::Required).is_none()
        );
    }

    #[test]
    fn sandbox_bypass_follows_host_facts_and_the_required_setting() {
        let facts = ChromiumSandboxFacts::default();
        assert!(!needs_chromium_sandbox_bypass(
            ChromiumSandboxSetting::Auto,
            &facts
        ));
        for facts in [
            ChromiumSandboxFacts {
                euid_is_root: true,
                ..ChromiumSandboxFacts::default()
            },
            ChromiumSandboxFacts {
                running_in_docker: true,
                ..ChromiumSandboxFacts::default()
            },
            ChromiumSandboxFacts {
                user_namespaces_refused: true,
                ..ChromiumSandboxFacts::default()
            },
        ] {
            assert!(needs_chromium_sandbox_bypass(
                ChromiumSandboxSetting::Auto,
                &facts
            ));
        }
        let root = ChromiumSandboxFacts {
            euid_is_root: true,
            ..ChromiumSandboxFacts::default()
        };
        assert!(!needs_chromium_sandbox_bypass(
            ChromiumSandboxSetting::Required,
            &root
        ));
    }

    #[test]
    fn launch_log_names_sandbox_reads_chromiums_own_words() {
        assert!(launch_log_names_sandbox(
            b"[123:456] FATAL:sandbox_linux.cc(4) No usable sandbox!"
        ));
        assert!(launch_log_names_sandbox(
            b"The SUID sandbox helper binary was found, but is not configured"
        ));
        assert!(launch_log_names_sandbox(
            b"Running without --no-sandbox is not supported"
        ));
        assert!(launch_log_names_sandbox(
            b"Failed to move to new namespace: ..."
        ));
        assert!(launch_log_names_sandbox(
            b"FATAL:credentials.cc(123) Check failed (1) under an AppArmor restriction"
        ));
        assert!(launch_log_names_sandbox(b"FATAL:credentials.cc(13)"));
        assert!(!launch_log_names_sandbox(b"sandbox initialized fine"));
        // Other credentials.cc errors, such as a process limit, are not the
        // sandbox's.
        assert!(!launch_log_names_sandbox(
            b"FATAL:credentials.cc(7) too many processes"
        ));
        // The FATAL line and the errno must be one line, and credentials.cc
        // without FATAL is no sandbox refusal.
        assert!(!launch_log_names_sandbox(
            b"credentials.cc(1) without FATAL"
        ));
        assert!(!launch_log_names_sandbox(
            b"FATAL:credentials.cc(7) too many processes\nstack trace (1)"
        ));
        assert!(!launch_log_names_sandbox(b""));
    }

    #[test]
    fn sandbox_exit_hint_names_the_setting_under_required_and_the_flag_under_auto() {
        let log = b"FATAL: No usable sandbox";
        assert!(
            sandbox_exit_hint("tail", log, ChromiumSandboxSetting::Required)
                .contains("browser.chromium_sandbox is 'required'")
        );
        assert_eq!(
            sandbox_exit_hint("tail", b"all fine", ChromiumSandboxSetting::Required),
            ""
        );
        assert!(
            sandbox_exit_hint("the sandbox failed", log, ChromiumSandboxSetting::Auto)
                .contains("--no-sandbox")
        );
        assert_eq!(
            sandbox_exit_hint("nothing relevant", log, ChromiumSandboxSetting::Auto),
            ""
        );
    }
}
