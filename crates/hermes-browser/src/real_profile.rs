//! Real-profile browser selection, active ownership, and saved-copy cleanup.
//!
//! The selected browser and source profile form one identity. Resolution never
//! falls through from an invalid or unavailable choice to another identity, and
//! saved credential copies are deleted only after fresh, explicit agreement in
//! `config.yaml`.

use std::collections::BTreeMap;
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs;
use std::io::{ErrorKind, Read as _};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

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

/// Mutex-protected replacement of the single active real-profile owner.
#[derive(Debug, Default)]
pub struct ActiveProfileRegistry {
    record: Mutex<Option<ActiveOwnerRecord>>,
}

impl ActiveProfileRegistry {
    /// Replace any previous owner, never accumulating identities for different launches.
    pub fn publish(
        &self,
        cdp_url: &str,
        choice: RealProfileChoice,
        identity: RealProfileIdentity,
    ) -> HermesResult<()> {
        let record = ActiveOwnerRecord::new(cdp_url, choice, identity)?;
        let mut current = self
            .record
            .lock()
            .map_err(|_| HermesError::Storage("active browser record is poisoned".to_owned()))?;
        *current = Some(record);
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
    #[must_use]
    pub fn current(&self) -> Option<ActiveOwnerRecord> {
        let mut current = self.record.lock().ok()?;
        if current.as_ref().is_some_and(|record| !record.is_live()) {
            *current = None;
        }
        current.clone()
    }

    /// Clear the owner only when the caller still names its current CDP URL.
    pub fn clear_if_current(&self, cdp_url: &str) -> HermesResult<()> {
        let mut current = self
            .record
            .lock()
            .map_err(|_| HermesError::Storage("active browser record is poisoned".to_owned()))?;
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

fn detect_linux_default() -> DefaultBrowser {
    let Ok(output) = Command::new("xdg-settings")
        .arg("get")
        .arg("default-web-browser")
        .output()
    else {
        return DefaultBrowser::Unknown;
    };
    if !output.status.success() {
        return DefaultBrowser::Unknown;
    }
    map_linux_default(&String::from_utf8_lossy(&output.stdout))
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
    let output = Command::new("reg")
        .args(["query", path, "/v", "ProgId"])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    Some(String::from_utf8_lossy(&output.stdout).into_owned())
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
    let Ok(output) = Command::new("defaults")
        .args([
            "read",
            "com.apple.LaunchServices/com.apple.launchservices.secure.plist",
            "LSHandlers",
        ])
        .output()
    else {
        return DefaultBrowser::Unknown;
    };
    if !output.status.success() {
        return DefaultBrowser::Unknown;
    }
    parse_launch_services_default(&String::from_utf8_lossy(&output.stdout))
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
    if metadata.file_type().is_symlink() || !metadata.is_file() {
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
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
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
            "{context}, {}, is not installed with a launchable plain executable",
            candidate.label
        )));
    }
    if candidate.status != DirectoryStatus::Readable {
        return Err(HermesError::NotFound(format!(
            "{} has no readable, non-symlink user-data directory; launch it once or pick another browser",
            candidate.label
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
        let own = self
            .root
            .join(format!("{}@{}", identity.browser, identity.profile));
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
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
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
            Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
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
        normalize_real_profile_pin(raw.trim())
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

#[derive(Debug, Clone)]
struct ManagedCopy {
    path: PathBuf,
    browser: String,
    identity: Option<RealProfileIdentity>,
    #[cfg(unix)]
    store_identity: unix_cleanup::DirectoryIdentity,
    #[cfg(unix)]
    directory_identity: unix_cleanup::DirectoryIdentity,
}

fn managed_copy_name(name: &str) -> Option<(String, Option<RealProfileIdentity>)> {
    if REAL_PROFILE_BROWSER_KEYS.contains(&name) {
        return Some((name.to_owned(), None));
    }
    let (browser, profile) = name.split_once('@')?;
    if profile.contains('@') {
        return None;
    }
    let identity = RealProfileIdentity::new(browser, profile).ok()?;
    Some((browser.to_owned(), Some(identity)))
}

fn copy_lock_name(copy_name: &str) -> String {
    format!(".{copy_name}{COPY_LOCK_SUFFIX}")
}

fn is_copy_lock_name(name: &str) -> bool {
    name.strip_prefix('.')
        .and_then(|name| name.strip_suffix(COPY_LOCK_SUFFIX))
        .is_some_and(|copy_name| managed_copy_name(copy_name).is_some())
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

fn consent_permits(policy: &CleanupPolicy<'_>, config_path: &Path) -> bool {
    match (policy, confirm_real_profile_consent(config_path)) {
        (CleanupPolicy::Disabled, RealProfileConsent::ExplicitlyDisabled) => true,
        (CleanupPolicy::Stale { choice, .. }, RealProfileConsent::Enabled(saved_choice)) => {
            *choice == &saved_choice
        }
        _ => false,
    }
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
        let Some((browser, identity)) = managed_copy_name(name) else {
            preserved.push(PreservedProfileCopy {
                path,
                reason: "not a recognized Hermes real-profile copy".to_owned(),
            });
            continue;
        };
        let file_type = entry.file_type()?;
        if file_type.is_symlink() || !file_type.is_dir() {
            preserved.push(PreservedProfileCopy {
                path,
                reason: "saved copy is not a plain directory".to_owned(),
            });
            continue;
        }
        managed.push(ManagedCopy {
            path,
            browser,
            identity,
        });
    }
    managed.sort_by(|left, right| left.path.cmp(&right.path));
    Ok((managed, preserved))
}

fn copy_matches_identity(copy: &ManagedCopy, current: &RealProfileIdentity) -> HermesResult<bool> {
    if let Some(identity) = &copy.identity {
        return Ok(identity == current);
    }
    if copy.browser != current.browser {
        return Ok(false);
    }
    let source = ProfileCopyStore::new(
        copy.path
            .parent()
            .ok_or_else(|| HermesError::Security("saved copy lost its store parent".to_owned()))?,
    )
    .snapshot_source(&copy.path)?;
    Ok(source.as_deref() == Some(current.profile.as_str()))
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
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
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
    let path = &copy.path;
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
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
    let marker = path.join(SNAPSHOT_COMPLETE_MARKER);
    match fs::symlink_metadata(&marker) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err(HermesError::Security(
                "refusing to delete through an unsafe completion marker".to_owned(),
            ));
        }
        Ok(_) => fs::remove_file(&marker)?,
        Err(error) if error.kind() == ErrorKind::NotFound => {}
        Err(error) => return Err(error.into()),
    }
    let metadata = fs::symlink_metadata(path)?;
    if metadata.file_type().is_symlink() || !metadata.is_dir() {
        return Err(HermesError::Security(
            "saved copy changed while it was being deleted".to_owned(),
        ));
    }
    fs::remove_dir_all(path)?;
    Ok(())
}

fn cleanup_with_policy(
    config_path: &Path,
    snapshot_root: &Path,
    policy: &CleanupPolicy<'_>,
) -> SnapshotCleanupReport {
    let disposition = cleanup_disposition(policy);
    if !consent_permits(policy, config_path) {
        return SnapshotCleanupReport {
            disposition: CleanupDisposition::ConsentUnconfirmed,
            deleted: Vec::new(),
            preserved: Vec::new(),
            consent_unconfirmed: true,
        };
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
    let active = ACTIVE_OWNER.current();
    let active_copy = match active.as_ref() {
        Some(owner) => match store.copy_dir(&owner.identity.browser, &owner.identity.profile) {
            Ok(path) => Some(path),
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
        },
        None => None,
    };
    let mut deleted = Vec::new();
    for copy in copies {
        let current = match policy {
            CleanupPolicy::Disabled => None,
            CleanupPolicy::Stale { current, .. } => Some(*current),
        };
        if let Some(current) = current {
            match copy_matches_identity(&copy, current) {
                Ok(true) => continue,
                Ok(false) => {}
                Err(error) => {
                    preserved.push(PreservedProfileCopy {
                        path: copy.path,
                        reason: error.to_string(),
                    });
                    continue;
                }
            }
        }
        if active_copy.as_deref() == Some(copy.path.as_path()) {
            preserved.push(PreservedProfileCopy {
                path: copy.path,
                reason: "the recorded active browser still owns this copy".to_owned(),
            });
            continue;
        }
        if !consent_permits(policy, config_path) {
            preserved.push(PreservedProfileCopy {
                path: copy.path,
                reason: "config.yaml no longer confirms this deletion".to_owned(),
            });
            continue;
        }
        match delete_saved_copy(&copy) {
            Ok(()) => deleted.push(copy.path),
            Err(error) => preserved.push(PreservedProfileCopy {
                path: copy.path,
                reason: error.to_string(),
            }),
        }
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
/// Each deletion re-reads the file. An unreadable, malformed, missing, blank,
/// enabled, or merely defaulted config performs no deletion and returns
/// `consent_unconfirmed: true` before the store scan.
#[must_use]
pub fn cleanup_real_profile_snapshots(
    config_path: &Path,
    snapshot_root: &Path,
) -> SnapshotCleanupReport {
    cleanup_with_policy(config_path, snapshot_root, &CleanupPolicy::Disabled)
}

/// Delete only copies superseded by `current` while config still has `choice` on.
///
/// The currently selected copy and the one active-owner record are retained.
/// Every stale deletion independently reconfirms the saved choice.
#[must_use]
pub fn cleanup_stale_real_profile_snapshots(
    config_path: &Path,
    snapshot_root: &Path,
    choice: &RealProfileChoice,
    current: &RealProfileIdentity,
) -> SnapshotCleanupReport {
    cleanup_with_policy(
        config_path,
        snapshot_root,
        &CleanupPolicy::Stale { choice, current },
    )
}

#[cfg(test)]
mod tests {
    #![allow(clippy::unwrap_used, clippy::expect_used)]

    use std::fs;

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
        let cdp_url = format!("http://{}", listener.local_addr().unwrap());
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
    fn explicit_boolean_off_permits_only_managed_copy_deletion() {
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
        let unrelated = root.join("do-not-touch");
        fs::create_dir(&unrelated).unwrap();
        fs::write(unrelated.join("payload"), b"unmanaged").unwrap();

        let report = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(report.deleted.len(), 3);
        assert!(!report.consent_unconfirmed);
        assert_eq!(report.disposition, CleanupDisposition::ExplicitlyDisabled);
        assert!(!chrome.exists());
        assert!(!brave.exists());
        assert!(!legacy.exists());
        assert!(unrelated.join("payload").exists());
        assert_eq!(report.preserved.len(), 1);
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
        let first_url = format!("http://{}", first_listener.local_addr().unwrap());
        let second_listener = std::net::TcpListener::bind((Ipv6Addr::LOCALHOST, 0)).unwrap();
        let second_url = format!(
            "http://{}/devtools/browser/one",
            second_listener.local_addr().unwrap()
        );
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
    fn symlinked_copy_entry_is_preserved_without_touching_its_target() {
        use std::os::unix::fs::symlink;

        let tempdir = tempdir().unwrap();
        let outside = tempdir.path().join("outside-copy");
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("payload"), b"outside").unwrap();
        let root = tempdir.path().join("browser-profile");
        fs::create_dir(&root).unwrap();
        symlink(&outside, root.join("chrome@Default")).unwrap();
        let config = tempdir.path().join("config.yaml");
        fs::write(&config, "browser:\n  use_real_profile: false\n").unwrap();
        let report = cleanup_real_profile_snapshots(&config, &root);
        assert_eq!(report.deleted.len(), 0);
        assert_eq!(report.preserved.len(), 1);
        assert!(outside.join("payload").exists());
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
