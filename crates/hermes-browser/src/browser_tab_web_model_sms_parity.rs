//! Wave 48 parity: the Bot Desktop shows the agent's tab, the webapp model pick updates a
//! provider-scoped override, and the SMS card offers the Twilio webhook URL.
//!
//! Three upstream fixes, one module:
//!
//! * Browser (`browser/harness_launcher.py`, `browser/session.py`,
//!   `browser/session_sandbox.py`, `tools/browser_use_cli.py`,
//!   `tools/browser_use_shot.py`): a session records at launch that its browser can only be on
//!   the Bot Desktop screen (`bot_desktop`), `browser_exec` hands the harness the `bot-desktop`
//!   activation mode for it, and the harness then brings the agent's tab to the front on
//!   `goto_url`, `new_tab` and a screenshot of a hidden tab, rechecking the on-disk lease before
//!   every automatic activation. A pinned `browser.user_data_dir`, a real profile, Lightpanda and
//!   a browser opened before the screen came up keep their visible tab; cloud behavior is
//!   unchanged.
//! * Webapp (`hermes_cli/web_routers/tools.py`): `select_toolset_model` also refreshes an
//!   existing `image_gen.<plugin>.model` pin, and `get_toolset_models` reports that scoped value
//!   as the active model.
//! * SMS (`plugins/platforms/sms/adapter.py`, `plugin.yaml`): the Messaging card offers
//!   `SMS_WEBHOOK_URL`, requires `TWILIO_PHONE_NUMBER`, and the save route accepts the URL.
//!
//! Adaptations the port states plainly: the harness runs in one interpreter here, so the daemon
//! transport, the launches and the screen are injected closures; the created-targets log is a
//! parameter instead of a harness-process environment read; and the jpeg-to-png re-encode records
//! its decision because the port bundles no image codec.

#![forbid(unsafe_code)]
#![allow(
    clippy::cognitive_complexity,
    clippy::option_if_let_else,
    clippy::similar_names,
    clippy::struct_excessive_bools,
    clippy::too_many_lines
)]

use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, BTreeSet};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use base64::Engine as _;
use serde_json::{Map, Value, json};
use sha2::{Digest as _, Sha256};

// Bot Desktop tab activation

/// A png capture a hidden tab never answers within, in seconds
/// (`tools.browser_use_shot.PNG_DEADLINE_S`): a visible tab answers well under a second.
pub const PNG_DEADLINE_S: f64 = 10.0;
/// The jpeg fallback deadline, in seconds (`tools.browser_use_shot.JPEG_DEADLINE_S`).
pub const JPEG_DEADLINE_S: f64 = 60.0;
/// The harness process environment variable carrying the created-targets log
/// (`tools.browser_use_shot.CREATED_TARGETS_ENV`).
pub const CREATED_TARGETS_ENV: &str = "HERMES_BROWSER_CREATED_TARGETS_FILE";
/// The harness module invocation `harness_command` replaces
/// (`tools.browser_use_shot._HARNESS_MODULE_ARGS`).
pub const HARNESS_MODULE_ARGS: [&str; 2] = ["-m", "browser_harness.run"];
/// Env sentinel carrying the local browser engine a session drives
/// (`tools.browser_use_cli._BOT_DESKTOP_BROWSER_SENTINEL`).
pub const BOT_DESKTOP_BROWSER_SENTINEL: &str = "_HERMES_BU_BOT_DESKTOP_BROWSER";
/// Env sentinel marking a browser exclusive to one cache key
/// (`tools.browser_use_cli._PRIVATE_BROWSER_SENTINEL`).
pub const PRIVATE_BROWSER_SENTINEL: &str = "_HERMES_BU_PRIVATE_BROWSER";
/// Env sentinel carrying the activation mode `browser_exec` hands the harness
/// (`tools.browser_use_cli._CLOUD_BROWSER_SENTINEL`).
pub const CLOUD_BROWSER_SENTINEL: &str = "_HERMES_BU_CLOUD_BROWSER";
/// Env sentinel carrying the real-profile fallback note
/// (`tools.browser_use_cli._REAL_PROFILE_FALLBACK_SENTINEL`).
pub const REAL_PROFILE_FALLBACK_SENTINEL: &str = "_HERMES_BU_REAL_PROFILE_FALLBACK";

/// Which browser the tabs may be activated on, decided by `browser_exec` from the route it
/// resolved (`tools.browser_use_shot.ACTIVATE_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ActivationMode {
    /// Local, connected or real-profile Chrome: a human may be looking at it.
    Never,
    /// A cloud provider's session whose CDP endpoint Hermes itself resolved.
    Always,
    /// `BU_AUTOSPAWN`: the harness picks the browser (a listening local Chrome wins).
    IfCloud,
    /// The bot's own screen, which people watch and can take over. `browser.session.run_fenced`
    /// refuses new calls during a takeover but does not stop a running one, so the lease is read
    /// again right before each automatic activation; a takeover between that read and Chrome
    /// acting on the command can still see one switch.
    BotDesktop,
}

impl ActivationMode {
    /// The `ACTIVATE_*` mode name the harness receives.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Never => "never",
            Self::Always => "always",
            Self::IfCloud => "if-cloud",
            Self::BotDesktop => "bot-desktop",
        }
    }
}

/// The harness daemon's browser kind, asked per activation for the `if-cloud` mode
/// (`browser_harness.admin.daemon_browser_kind`); an unreachable or older daemon counts as not
/// cloud.
pub type DaemonBrowserKind = Rc<dyn Fn() -> Option<String>>;
/// The per-call decision for one automatic activation.
pub type ActivationCheck = Rc<dyn Fn() -> bool>;

/// The decision for one automatic activation against a known daemon browser kind
/// (`tools.browser_use_shot._activation_check` with the daemon's answer already in hand).
#[must_use]
pub fn activation_allows(mode: ActivationMode, daemon_browser_kind: Option<&str>) -> bool {
    match mode {
        ActivationMode::IfCloud => daemon_browser_kind == Some("cloud"),
        ActivationMode::Always | ActivationMode::BotDesktop => true,
        ActivationMode::Never => false,
    }
}

/// The per-call decision for one automatic activation
/// (`tools.browser_use_shot._activation_check`): `if-cloud` asks the live daemon which browser it
/// drives, `always` and `bot-desktop` always bring the tab to the front, `never` never does.
#[must_use]
pub fn activation_check(
    mode: ActivationMode,
    daemon_browser_kind: DaemonBrowserKind,
) -> ActivationCheck {
    Rc::new(move || activation_allows(mode, daemon_browser_kind().as_deref()))
}

/// Who may drive a profile's Bot Desktop screen (`bots.desktop.lease.Lease.holder`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LeaseHolder {
    /// The agent drives; automatic tab activation may act.
    #[default]
    Agent,
    /// Exactly one human viewer holds the screen.
    Human,
}

/// The on-disk lease record (`bots.desktop.lease.Lease`). Authority lives on disk because the
/// processes that must agree do not share memory; `epoch` increments on every transition so an
/// action admitted under one lease can tell that control changed underneath it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Lease {
    /// Who holds the screen.
    pub holder: LeaseHolder,
    /// The viewer id of a human holder; a capability, so it never leaves the profile.
    pub viewer_id: Option<String>,
    /// Why the takeover happened; the agent's ask stays on screen while the human acts.
    pub reason: String,
    /// Bumped on every transition.
    pub epoch: u64,
}

/// The Bot Desktop lease file of one profile home (`bots.desktop.lease._path` with a `None`
/// profile key).
#[must_use]
pub fn lease_path(home: &Path) -> PathBuf {
    home.join("bot-desktop").join("lease.json")
}

/// Read the lease at `path` (`bots.desktop.lease._read`). No file means the agent holds; a file
/// that exists but cannot be read or parsed fails closed to a human holder, because an unreadable
/// lease must never let the agent act on a screen a human may be using. The next successful write
/// repairs it.
#[must_use]
pub fn read_lease(path: &Path) -> Lease {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Lease::default(),
        Err(_) => {
            return Lease {
                holder: LeaseHolder::Human,
                viewer_id: Some("unreadable-lease".to_owned()),
                reason: "lease file unreadable".to_owned(),
                epoch: 0,
            };
        }
    };
    let corrupt = || Lease {
        holder: LeaseHolder::Human,
        viewer_id: Some("unreadable-lease".to_owned()),
        reason: "lease file corrupt".to_owned(),
        epoch: 0,
    };
    let Ok(record) = serde_json::from_slice::<Value>(strip_bom(&bytes)) else {
        return corrupt();
    };
    let Some(record) = record.as_object() else {
        return corrupt();
    };
    let Some(holder) = record.get("holder").and_then(Value::as_str) else {
        return corrupt();
    };
    let holder = match holder {
        "agent" => LeaseHolder::Agent,
        "human" => LeaseHolder::Human,
        _ => return corrupt(),
    };
    Lease {
        holder,
        viewer_id: record
            .get("viewer_id")
            .and_then(Value::as_str)
            .map(str::to_owned),
        reason: record
            .get("reason")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        epoch: record.get("epoch").and_then(Value::as_u64).unwrap_or(0),
    }
}

/// Whether a human holds the lease (`bots.desktop.lease.human_holds`).
#[must_use]
pub fn human_holds(path: &Path) -> bool {
    read_lease(path).holder == LeaseHolder::Human
}

/// Write the lease through a sibling temp file and an atomic replace
/// (`bots.desktop.lease._write`), created owner-only on POSIX.
fn write_lease(path: &Path, lease: &Lease) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt as _;
            let _ = std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700));
        }
    }
    let holder = match lease.holder {
        LeaseHolder::Agent => "agent",
        LeaseHolder::Human => "human",
    };
    let payload = json!({
        "holder": holder,
        "viewer_id": lease.viewer_id,
        "since": time::OffsetDateTime::now_utc().unix_timestamp(),
        "reason": lease.reason,
        "epoch": lease.epoch,
    });
    let mut tmp = path.to_path_buf();
    tmp.set_extension("json.tmp");
    {
        let mut options = std::fs::OpenOptions::new();
        options.write(true).create(true).truncate(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        let mut file = options.open(&tmp)?;
        file.write_all(payload.to_string().as_bytes())?;
    }
    std::fs::rename(&tmp, path)
}

/// A human `viewer_id` takes control (`bots.desktop.lease.acquire`). Last writer wins: a second
/// viewer evicts the first. The agent's ask stays as the takeover reason, so the human needs it
/// on screen while they act.
pub fn acquire_lease(path: &Path, viewer_id: &str, reason: &str) -> std::io::Result<Lease> {
    let mut lease = read_lease(path);
    if lease.holder == LeaseHolder::Human && lease.viewer_id.as_deref() == Some(viewer_id) {
        return Ok(lease); // already theirs: no epoch bump
    }
    lease.holder = LeaseHolder::Human;
    lease.viewer_id = Some(viewer_id.to_owned());
    reason.clone_into(&mut lease.reason);
    lease.epoch += 1;
    write_lease(path, &lease)?;
    Ok(lease)
}

/// Return control to the agent (`bots.desktop.lease.release`). With `viewer_id` only that holder
/// may release, so a stale viewer closing its window must not yank control from the one who took
/// over after it; a release that changes nothing bumps no epoch.
pub fn release_lease(path: &Path, viewer_id: Option<&str>) -> std::io::Result<Lease> {
    let mut lease = read_lease(path);
    if let Some(viewer_id) = viewer_id
        && lease.holder == LeaseHolder::Human
        && lease.viewer_id.as_deref() != Some(viewer_id)
    {
        return Ok(lease); // ignored: another viewer holds
    }
    if lease.holder == LeaseHolder::Agent {
        return Ok(lease); // already the agent's: no epoch bump
    }
    lease.holder = LeaseHolder::Agent;
    lease.viewer_id = None;
    lease.reason.clear();
    lease.epoch += 1;
    write_lease(path, &lease)?;
    Ok(lease)
}

/// `tools.browser_use_shot._agent_has_screen` for the harness interpreter, which cannot import
/// the lease module: no file means the agent holds the screen; an unknown, unreadable or corrupt
/// lease means a person may. `None` (no lease to recheck) never activates.
#[must_use]
pub fn agent_has_screen(lease_path: Option<&Path>) -> bool {
    let Some(path) = lease_path else {
        return false;
    };
    match std::fs::read(path) {
        // No file yet: the agent holds.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
        // A directory or an unreadable file counts as taken.
        Err(_) => false,
        Ok(bytes) => serde_json::from_slice::<Value>(strip_bom(&bytes))
            .is_ok_and(|record| record.get("holder").and_then(Value::as_str) == Some("agent")),
    }
}

/// Launch keyword arguments for one Chromium launch (`browser.session._launch_target`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct LaunchArgs {
    /// The browser executable the Bot Desktop profile shares with the dock's Browser icon.
    pub executable: Option<String>,
    /// The persistent profile directory, keyed so every cache key shares the one Chromium.
    pub user_data_dir: Option<String>,
    /// Whether the profile is throwaway; the persistent targets pass `false`.
    pub ephemeral: Option<bool>,
    /// Extra Chromium arguments the shared profile needs.
    pub extra_args: Vec<String>,
}

/// The Bot Desktop's shared-profile launch target while its host screen is up
/// (`browser.session._bot_desktop_target`): the agent's Chromium and the dock's Browser icon are
/// the same browser, and a dock instance a human already started is attached, never relaunched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BotDesktopTarget {
    /// The launcher key the shared profile is keyed by.
    pub launcher_key: String,
    /// The launch arguments of the shared profile.
    pub launch_args: LaunchArgs,
}

/// The launch decision for one local Chromium launch (`browser.session._launch_target`):
/// `(launcher key, launch kwargs, shared, bot_desktop)`. A persistent profile (Bot Desktop,
/// `browser.user_data_dir`) is keyed by its dir so every cache key shares the one Chromium's
/// singleton allows on it. `bot_desktop` means that Chromium can only be on the Bot Desktop
/// screen; a pinned `browser.user_data_dir` proves nothing, because the launch may attach to one
/// already open on the user's own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LaunchTarget {
    /// The launcher key the launch is keyed by.
    pub launcher_key: String,
    /// The launch keyword arguments.
    pub launch_args: LaunchArgs,
    /// Whether every cache key shares this browser.
    pub shared: bool,
    /// Whether the browser can only be on the Bot Desktop screen.
    pub bot_desktop: bool,
}

/// The shared Bot Desktop profile launch target while the screen is up; `None` while it is down.
#[must_use]
pub fn bot_desktop_target(
    screen_up: bool,
    profile_dir: &str,
    executable: &str,
    shared_args: &[String],
) -> Option<BotDesktopTarget> {
    if !screen_up {
        return None;
    }
    Some(BotDesktopTarget {
        launcher_key: format!("profile:{profile_dir}"),
        launch_args: LaunchArgs {
            executable: Some(executable.to_owned()),
            user_data_dir: Some(profile_dir.to_owned()),
            ephemeral: Some(false),
            extra_args: shared_args.to_vec(),
        },
    })
}

/// Resolve the launch target for one cache key (`browser.session._launch_target`).
#[must_use]
pub fn launch_target(
    cache_key: &str,
    bot_desktop: Option<BotDesktopTarget>,
    user_data_dir: &str,
) -> LaunchTarget {
    if let Some(bot_desktop) = bot_desktop {
        return LaunchTarget {
            launcher_key: bot_desktop.launcher_key,
            launch_args: bot_desktop.launch_args,
            shared: true,
            // The screen proves the Bot Desktop only when no user_data_dir is pinned: a pinned
            // one may be attached to a Chromium open on the user's own screen.
            bot_desktop: user_data_dir.is_empty(),
        };
    }
    if !user_data_dir.is_empty() {
        return LaunchTarget {
            launcher_key: format!("profile:{user_data_dir}"),
            launch_args: LaunchArgs {
                user_data_dir: Some(user_data_dir.to_owned()),
                ephemeral: Some(false),
                ..LaunchArgs::default()
            },
            shared: true,
            bot_desktop: false,
        };
    }
    LaunchTarget {
        launcher_key: cache_key.to_owned(),
        launch_args: LaunchArgs::default(),
        shared: false,
        bot_desktop: false,
    }
}

/// Feature flags a session record carries (`browser.session._session_record`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionFeatures {
    /// A browser Hermes launched or attached to itself.
    pub local: bool,
    /// The terminal backend's sandbox browser.
    pub sandbox: bool,
    /// The Lightpanda engine.
    pub lightpanda: bool,
    /// The user's own consented Chrome.
    pub real_profile: bool,
    /// A user-supplied CDP override.
    pub cdp_override: bool,
}

/// One browser session record as `browser.session` creates it; the fields the ported behaviors
/// read. `bot_desktop` is recorded at launch: a screen that came up later moves no open browser
/// onto it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct SessionRecord {
    /// The random `<prefix>_<hex10>` log identity.
    pub session_name: String,
    /// The CDP endpoint the session drives.
    pub cdp_url: Option<String>,
    /// The feature flags.
    pub features: SessionFeatures,
    /// The launcher key a local browser was launched under.
    pub launcher_key: Option<String>,
    /// Whether every cache key shares this browser.
    pub shared_profile: bool,
    /// Whether the browser can only be on the Bot Desktop screen.
    pub bot_desktop: bool,
    /// The consent choice the real-profile layer recorded.
    pub real_profile_choice: Option<String>,
    /// Why the real profile fell back to a fresh browser, when it did.
    pub real_profile_unavailable: Option<String>,
}

/// A fresh session record (`browser.session._session_record`).
#[must_use]
pub fn session_record(
    prefix: &str,
    cdp_url: Option<&str>,
    features: SessionFeatures,
) -> SessionRecord {
    let token: String = uuid::Uuid::new_v4()
        .simple()
        .to_string()
        .chars()
        .take(10)
        .collect();
    SessionRecord {
        session_name: format!("{prefix}_{token}"),
        cdp_url: cdp_url.map(str::to_owned),
        features,
        launcher_key: None,
        shared_profile: false,
        bot_desktop: false,
        real_profile_choice: None,
        real_profile_unavailable: None,
    }
}

/// `browser.session._create_chromium_session`: launch the local Chromium and record it. A `fresh`
/// launch is a throwaway profile even where a persistent one is configured, which may be signed
/// in. The launch closure stands in for `browser.launcher.launch_chromium`, which answers with
/// `(cdp_url, error)`.
pub fn create_chromium_session_record(
    cache_key: &str,
    fresh: bool,
    bot_desktop: Option<BotDesktopTarget>,
    user_data_dir: &str,
    launch_chromium: impl FnOnce(&str, &LaunchArgs) -> Result<String, Option<String>>,
) -> Result<SessionRecord, String> {
    let target = if fresh {
        LaunchTarget {
            launcher_key: cache_key.to_owned(),
            launch_args: LaunchArgs::default(),
            shared: false,
            bot_desktop: false,
        }
    } else {
        launch_target(cache_key, bot_desktop, user_data_dir)
    };
    let cdp_url = launch_chromium(&target.launcher_key, &target.launch_args).map_err(|error| {
        error.unwrap_or_else(|| "the local browser could not be started".to_owned())
    })?;
    let mut info = session_record(
        "h",
        Some(&cdp_url),
        SessionFeatures {
            local: true,
            ..SessionFeatures::default()
        },
    );
    info.launcher_key = Some(target.launcher_key);
    info.shared_profile = target.shared;
    info.bot_desktop = target.bot_desktop;
    Ok(info)
}

/// `browser.session_sandbox.create_sandbox_session` for an already-running sandbox browser:
/// attach to its live DevTools endpoint, forward the port, and record the shared session. The
/// record is the Bot Desktop's (`shared_profile` and `bot_desktop` both true), so the harness
/// brings the agent's tab to the front on it. Blind launches (no live endpoint to attach to) stay
/// upstream: the port attaches or refuses.
pub fn create_sandbox_session_record(
    shared_key: &str,
    live_devtools: impl FnOnce() -> Option<(u16, String)>,
    forward_port: impl FnOnce(u16) -> u16,
) -> Result<SessionRecord, String> {
    let Some((port, devtools_path)) = live_devtools() else {
        return Err(
            "the terminal backend's sandbox did not answer whether its browser is running; \
                    try again"
                .to_owned(),
        );
    };
    let local_port = forward_port(port);
    let mut info = session_record(
        "sb",
        Some(&format!("ws://127.0.0.1:{local_port}{devtools_path}")),
        SessionFeatures {
            local: true,
            sandbox: true,
            ..SessionFeatures::default()
        },
    );
    info.shared_profile = true;
    info.launcher_key = Some(shared_key.to_owned());
    info.bot_desktop = true;
    Ok(info)
}

/// `browser.session._create_lightpanda_session`: a Lightpanda session record, never on the Bot
/// Desktop (the engine has no tab activation and no shared profile).
#[must_use]
pub fn lightpanda_session_record(cdp_url: &str) -> SessionRecord {
    session_record(
        "lp",
        Some(cdp_url),
        SessionFeatures {
            local: true,
            lightpanda: true,
            ..SessionFeatures::default()
        },
    )
}

/// `browser.session._create_local_session`'s real-profile record: the user's own Chrome, shared
/// by every key and never moved onto the Bot Desktop. The launcher key and consent choice stay
/// upstream.
#[must_use]
pub fn real_profile_session_record(cdp_url: &str) -> SessionRecord {
    let mut info = session_record(
        "rp",
        Some(cdp_url),
        SessionFeatures {
            local: true,
            real_profile: true,
            ..SessionFeatures::default()
        },
    );
    info.shared_profile = true;
    info
}

/// What `browser.session._create_local_session` resolves for one cache key.
#[derive(Debug, Clone, Default)]
pub struct LocalSessionInput {
    /// The session cache key the launch is keyed by.
    pub cache_key: String,
    /// The hybrid sidecar passes `false`: the user's cookie jar must not reach an arbitrary
    /// internal host the model chose.
    pub allow_real_profile: bool,
    /// `session_real_profile.real_profile_cdp()`: `(cdp_url, error)`.
    pub real_profile_cdp: (Option<String>, Option<String>),
    /// `lightpanda.using_lightpanda_engine()`.
    pub lightpanda_engine: bool,
    /// `desktop_runtime.tool_placement()` is the terminal: the browser runs in the sandbox.
    pub sandbox_placement: bool,
    /// `session_cloud.user_data_dir()`: a pinned `browser.user_data_dir`, empty when unset.
    pub user_data_dir: String,
    /// `bots.desktop.runtime.published_env()` carries a DISPLAY: the Bot Desktop screen is up.
    pub screen_up: bool,
    /// The shared Bot Desktop profile launch target while the screen is up.
    pub bot_desktop: Option<BotDesktopTarget>,
}

/// Local session: the ONE place real profile vs fresh browser is decided
/// (`browser.session._create_local_session`). When the consented profile can't load, the fresh
/// browser carries `real_profile_unavailable` so the first result tells the model it is signed
/// out; the consent-choice bookkeeping stays upstream.
pub fn create_local_session(
    input: &LocalSessionInput,
    launch_lightpanda: impl Fn() -> Result<String, String>,
    launch_chromium: impl Fn(&str, &LaunchArgs) -> Result<String, Option<String>>,
    sandbox_session: impl Fn() -> Result<SessionRecord, String>,
) -> Result<SessionRecord, String> {
    let engine = |fresh: bool| -> Result<SessionRecord, String> {
        if input.lightpanda_engine {
            return Ok(lightpanda_session_record(&launch_lightpanda()?));
        }
        if input.sandbox_placement {
            return sandbox_session();
        }
        create_chromium_session_record(
            &input.cache_key,
            fresh,
            input.bot_desktop.clone(),
            &input.user_data_dir,
            launch_chromium,
        )
    };
    if !input.allow_real_profile {
        return engine(false);
    }
    let (cdp_url, error) = &input.real_profile_cdp;
    if let Some(url) = cdp_url.as_ref().filter(|_| error.is_none()) {
        return Ok(real_profile_session_record(url));
    }
    match error {
        // Consent is off: the record says so, and turning it on replaces this session.
        None => {
            let mut info = engine(false)?;
            info.real_profile_choice = None;
            Ok(info)
        }
        Some(error) => {
            let mut info = engine(true)?;
            info.real_profile_unavailable = Some(error.clone());
            Ok(info)
        }
    }
}

/// Env marks `tools.browser_use_cli._mark_local_browser` exports for a local session browser.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LocalBrowserMarks {
    /// `BOT_DESKTOP_BROWSER_SENTINEL`: the local engine the session drives.
    pub engine: &'static str,
    /// `PRIVATE_BROWSER_SENTINEL`: the browser is exclusive to this cache key, so no own-tab
    /// preamble applies.
    pub private: bool,
    /// `CLOUD_BROWSER_SENTINEL`: the activation mode `browser_exec` hands the harness.
    pub activate: Option<ActivationMode>,
    /// `REAL_PROFILE_FALLBACK_SENTINEL`: the real-profile fallback note, when the session fell
    /// back, so the result reports the browser this call actually drives.
    pub real_profile_fallback: Option<String>,
}

/// Flag a local session browser (`tools.browser_use_cli._mark_local_browser`): it runs on the Bot
/// Desktop display (lease fence), and unless a persistent profile or the real-profile browser is
/// shared by every key, it is exclusive to this key.
#[must_use]
pub fn mark_local_browser(record: &SessionRecord) -> LocalBrowserMarks {
    LocalBrowserMarks {
        engine: if record.features.lightpanda {
            "lightpanda"
        } else {
            "local"
        },
        private: !record.shared_profile && !record.features.real_profile,
        // Recorded at launch: a screen that came up later moves no open browser onto it.
        activate: record.bot_desktop.then_some(ActivationMode::BotDesktop),
        real_profile_fallback: record.real_profile_unavailable.clone(),
    }
}

/// Whether the session's browser is the bot's own local one on the Bot Desktop screen
/// (`browser.session.shares_bot_desktop_browser`): cloud and user-supplied CDP sessions are
/// another browser, and a human lease with the screen already gone still fences.
#[must_use]
pub fn shares_bot_desktop_browser(
    record: &SessionRecord,
    screen_up: bool,
    lease_file: &Path,
) -> bool {
    record.features.local && (screen_up || human_holds(lease_file))
}

/// Run `run` under the Bot Desktop lease fence when the session is the bot's LOCAL browser
/// (`browser.session.run_fenced`). While a human holds the lease every action and read against it
/// is refused (the page may show their credential); the fence brackets the whole run so a
/// takeover mid-command also voids the result.
pub fn run_fenced(
    record: &SessionRecord,
    screen_up: bool,
    lease_file: &Path,
    run: impl FnOnce() -> Value,
) -> Value {
    if !shares_bot_desktop_browser(record, screen_up, lease_file) {
        return run();
    }
    let admitted = read_lease(lease_file);
    if admitted.holder == LeaseHolder::Human {
        return json!({
            "success": false,
            "error": "A human has taken over this desktop (they may be entering a credential). \
                      Screen actions and captures are refused until they hand control back. Tell \
                      the user what you need in your reply.",
            "code": "human_has_control",
        });
    }
    let result = run();
    if read_lease(lease_file).epoch != admitted.epoch {
        return json!({
            "success": false,
            "code": "human_has_control",
            "error": "A human took over the bot's screen while this browser command ran; its \
                      result was discarded, but the action may have taken effect. Tell the user \
                      what you need. Once they hand back control, check the result. Do not repeat \
                      a potentially duplicate action while its outcome is unknown.",
        });
    }
    result
}

/// A CDP request failure the harness helpers handle.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CdpError {
    /// The method did not answer within its response deadline (a hidden tab's png capture, a
    /// reply lost after allocation).
    Timeout,
    /// The endpoint refused the method, or the reply lacked an expected field.
    Rejected(String),
}

/// The result of one CDP or daemon call.
pub type CdpResult = Result<Value, CdpError>;

/// A shared, mutable CDP dispatch: `browser_harness.helpers.cdp`.
#[derive(Clone)]
pub struct CdpDispatch {
    #[allow(clippy::type_complexity)]
    inner: Rc<RefCell<dyn FnMut(&str, &Value) -> CdpResult>>,
}

impl CdpDispatch {
    /// Wrap a dispatch closure.
    pub fn new<F>(dispatch: F) -> Self
    where
        F: FnMut(&str, &Value) -> CdpResult + 'static,
    {
        Self {
            inner: Rc::new(RefCell::new(dispatch)),
        }
    }

    /// Issue one CDP call.
    pub fn call(&self, method: &str, params: &Value) -> CdpResult {
        (self.inner.borrow_mut())(method, params)
    }
}

/// A shared, mutable daemon transport: `browser_harness.helpers._send`.
#[derive(Clone)]
pub struct DaemonSend {
    #[allow(clippy::type_complexity)]
    inner: Rc<RefCell<dyn FnMut(&Value) -> CdpResult>>,
}

impl DaemonSend {
    /// Wrap a transport closure.
    pub fn new<F>(send: F) -> Self
    where
        F: FnMut(&Value) -> CdpResult + 'static,
    {
        Self {
            inner: Rc::new(RefCell::new(send)),
        }
    }

    /// Send one daemon request.
    pub fn call(&self, request: &Value) -> CdpResult {
        (self.inner.borrow_mut())(request)
    }
}

/// The tab the call drives: `browser_harness.helpers.current_tab`.
#[derive(Clone)]
pub struct CurrentTab {
    inner: Rc<dyn Fn() -> Value>,
}

impl CurrentTab {
    /// Wrap a current-tab closure.
    pub fn new<F>(current_tab: F) -> Self
    where
        F: Fn() -> Value + 'static,
    {
        Self {
            inner: Rc::new(current_tab),
        }
    }

    /// Read the current tab.
    pub fn call(&self) -> Value {
        (self.inner)()
    }
}

/// `goto_url(url)` as the helpers module exposes it.
pub type GotoUrlFn = Rc<RefCell<dyn FnMut(&str) -> CdpResult>>;
/// `new_tab(url)` as the helpers module exposes it; `None` opens a blank tab.
pub type NewTabFn = Rc<RefCell<dyn FnMut(Option<&str>) -> CdpResult>>;
/// `capture_screenshot(path, full)` as the helpers module exposes it.
pub type CaptureFn = Rc<RefCell<dyn FnMut(Option<&Path>, bool) -> Result<PathBuf, CdpError>>>;

/// Which module a helper the harness sees came from
/// (`tools.browser_use_shot._is_harness_helper`): a same-named function from the agent's
/// workspace `agent_helpers.py`, loaded into the helpers module at import, is the agent's choice
/// and is left alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HelperSource {
    /// The pinned `browser_harness.helpers` module: the harness's own helper.
    Harness,
    /// The agent's workspace `agent_helpers.py`.
    AgentWorkspace,
}

/// The `browser_harness.helpers` module as the harness interpreter sees it. `install` rebinds the
/// helpers on it before `browser_harness.run` star-imports them, so the agent's code, the
/// harness's step tracer and recorder all see the wrappers.
pub struct HarnessHelpers {
    owner: String,
    state_path: PathBuf,
    cdp_fn: CdpDispatch,
    send_cell: Rc<RefCell<DaemonSend>>,
    current_tab: CurrentTab,
    goto_url_fn: GotoUrlFn,
    goto_url_source: HelperSource,
    new_tab_fn: NewTabFn,
    new_tab_source: HelperSource,
    capture_screenshot_fn: CaptureFn,
    capture_screenshot_source: HelperSource,
}

impl HarnessHelpers {
    /// Build the helpers module the harness ships: `goto_url` navigates the current tab with a
    /// browser-level `Page.navigate`, `new_tab` allocates through the daemon and navigates a tab
    /// it reused, and `capture_screenshot` is the harness's own png capture.
    #[must_use]
    pub fn new(
        owner: &str,
        state_path: PathBuf,
        cdp: CdpDispatch,
        send: DaemonSend,
        current_tab: CurrentTab,
    ) -> Self {
        let send_cell = Rc::new(RefCell::new(send));
        let goto_url_fn: GotoUrlFn = {
            let cdp = cdp.clone();
            Rc::new(RefCell::new(move |url: &str| -> CdpResult {
                // goto_url asks the page nothing: its JS thread may be busy or behind a dialog
                // right after a navigation.
                cdp.call("Page.navigate", &json!({ "url": url }))
            }))
        };
        let new_tab_fn: NewTabFn = {
            let send_cell = Rc::clone(&send_cell);
            let cdp = cdp.clone();
            Rc::new(RefCell::new(move |url: Option<&str>| -> CdpResult {
                let reply = send_cell.borrow().call(&json!({
                    "meta": "new_tab",
                    "url": url.unwrap_or("about:blank"),
                    "reuse": url.is_some(),
                }))?;
                let target = reply.get("target_id").cloned().unwrap_or(Value::Null);
                if url.is_some() && target.is_string() {
                    // The harness navigates a tab it (re)used for a url through goto_url; that
                    // call leaves the activation to `make_new_tab`.
                    cdp.call("Page.navigate", &json!({ "url": url }))?;
                }
                Ok(target)
            }))
        };
        let capture_screenshot_fn: CaptureFn = {
            let cdp = cdp.clone();
            Rc::new(RefCell::new(
                move |path: Option<&Path>, _full: bool| -> Result<PathBuf, CdpError> {
                    // The harness's own capture; `install` replaces it whenever the module ships
                    // the helper, so its exact shape is unobservable in the ported runs.
                    let path = path.map_or_else(default_shot_path, Path::to_path_buf);
                    let reply = cdp.call("Page.captureScreenshot", &json!({ "format": "png" }))?;
                    let data = reply.get("data").and_then(Value::as_str).ok_or_else(|| {
                        CdpError::Rejected("the capture reply carried no data".to_owned())
                    })?;
                    let bytes = decode_base64(data)?;
                    std::fs::write(&path, &bytes)
                        .map_err(|error| CdpError::Rejected(error.to_string()))?;
                    Ok(path)
                },
            ))
        };
        Self {
            owner: owner.to_owned(),
            state_path,
            cdp_fn: cdp,
            send_cell,
            current_tab,
            goto_url_fn,
            goto_url_source: HelperSource::Harness,
            new_tab_fn,
            new_tab_source: HelperSource::Harness,
            capture_screenshot_fn,
            capture_screenshot_source: HelperSource::Harness,
        }
    }

    /// `goto_url(url)`: navigate the current tab.
    pub fn goto_url(&self, url: &str) -> CdpResult {
        (self.goto_url_fn.borrow_mut())(url)
    }

    /// `new_tab(url)`: open (or reuse a blank) tab, navigating a reused one.
    pub fn new_tab(&self, url: Option<&str>) -> CdpResult {
        (self.new_tab_fn.borrow_mut())(url)
    }

    /// `capture_screenshot(path, full)`: save a png of the current viewport.
    pub fn capture_screenshot(&self, path: Option<&Path>, full: bool) -> Result<PathBuf, CdpError> {
        (self.capture_screenshot_fn.borrow_mut())(path, full)
    }

    /// `_send(request)`: the daemon transport, with creation tracking once installed.
    pub fn send_request(&self, request: &Value) -> CdpResult {
        self.send_cell.borrow().call(request)
    }

    /// `cdp(method, **params)`: the agent's own raw CDP calls, which stay unwrapped by the lease.
    pub fn cdp_call(&self, method: &str, params: &Value) -> CdpResult {
        self.cdp_fn.call(method, params)
    }
}

/// The harness's default shot path: the harness's own per-user temp dir upstream, the platform
/// temp dir here.
fn default_shot_path() -> PathBuf {
    std::env::temp_dir().join("shot.png")
}

/// Decode a capture reply's base64 payload.
fn decode_base64(data: &str) -> Result<Vec<u8>, CdpError> {
    base64::engine::general_purpose::STANDARD
        .decode(data)
        .map_err(|error| CdpError::Rejected(error.to_string()))
}

/// Activate the attached tab when the page reports it is hidden
/// (`tools.browser_use_shot._bring_to_front_if_hidden`). A visible tab is left alone, so a
/// capture never takes window focus it does not need. A CDP error or a slow round trip: capture
/// anyway.
pub fn bring_to_front_if_hidden(cdp: &CdpDispatch, current_tab: &CurrentTab) {
    let Ok(state) = cdp.call(
        "Runtime.evaluate",
        &json!({ "expression": "document.visibilityState", "returnByValue": true }),
    ) else {
        return;
    };
    if state
        .get("result")
        .and_then(|result| result.get("value"))
        .and_then(Value::as_str)
        != Some("hidden")
    {
        return;
    }
    let binding = current_tab.call();
    let Some(target_id) = binding.get("targetId").and_then(Value::as_str) else {
        return;
    };
    let _ = cdp.call("Target.activateTarget", &json!({ "targetId": target_id }));
}

/// How a captured shot reaches its path (`tools.browser_use_shot._write_shot`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShotWrite {
    /// The captured bytes are written as they arrived.
    Raw,
    /// The path says png, so the jpeg bytes are re-encoded as png before the write: callers and
    /// the screenshot embed trust the extension. The port records the decision; the re-encode
    /// itself needs an image codec it does not bundle.
    ReencodePng,
}

/// Write the captured bytes to `path`, re-encoding a jpeg as png when the path says png.
///
/// # Errors
/// The file could not be written.
pub fn write_shot(data: &[u8], path: &Path, fmt: &str) -> std::io::Result<ShotWrite> {
    let is_png_path = path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("png"));
    if fmt == "jpeg" && is_png_path {
        // (The upstream writer re-encodes through an image codec here.)
        std::fs::write(path, data)?;
        return Ok(ShotWrite::ReencodePng);
    }
    std::fs::write(path, data)?;
    Ok(ShotWrite::Raw)
}

/// A png capture the page must answer within [`PNG_DEADLINE_S`], falling back to jpeg within
/// [`JPEG_DEADLINE_S`] (`tools.browser_use_shot.make_capture_screenshot`). `activate_hidden()` is
/// true only on a cloud or Bot Desktop browser: on the user's own or connected Chrome, activating
/// the agent's tab would switch the tab they are looking at. Every backend keeps the bounded png
/// attempt and the jpeg fallback.
#[must_use]
pub fn make_capture_screenshot(
    cdp: CdpDispatch,
    current_tab: CurrentTab,
    activate_hidden: ActivationCheck,
) -> CaptureFn {
    Rc::new(RefCell::new(
        move |path: Option<&Path>, full: bool| -> Result<PathBuf, CdpError> {
            let path = path.map_or_else(default_shot_path, Path::to_path_buf);
            if activate_hidden() {
                bring_to_front_if_hidden(&cdp, &current_tab);
            }
            let png = cdp.call(
                "Page.captureScreenshot",
                &json!({
                    "format": "png",
                    "captureBeyondViewport": full,
                    "_response_timeout": PNG_DEADLINE_S,
                }),
            );
            let (reply, fmt) = match png {
                Ok(reply) => (reply, "png"),
                Err(CdpError::Timeout) => {
                    let jpeg = cdp.call(
                        "Page.captureScreenshot",
                        &json!({
                            "format": "jpeg",
                            "quality": 90,
                            "captureBeyondViewport": full,
                            "_response_timeout": JPEG_DEADLINE_S,
                        }),
                    );
                    match jpeg {
                        Ok(reply) => (reply, "jpeg"),
                        Err(CdpError::Timeout) => {
                            return Err(CdpError::Rejected(format!(
                                "Page.captureScreenshot timed out (png after {PNG_DEADLINE_S}s, jpeg after {JPEG_DEADLINE_S}s)",
                            )));
                        }
                        Err(error) => return Err(error),
                    }
                }
                Err(error) => return Err(error),
            };
            let data = reply.get("data").and_then(Value::as_str).ok_or_else(|| {
                CdpError::Rejected("the capture reply carried no data".to_owned())
            })?;
            let bytes = decode_base64(data)?;
            write_shot(&bytes, &path, fmt)
                .map_err(|error| CdpError::Rejected(error.to_string()))?;
            Ok(path)
        },
    ))
}

/// Open (or reuse a blank) tab, navigate to url, and bring it to the front on a cloud or Bot
/// Desktop browser (`tools.browser_use_shot.make_new_tab`). The tab exists either way; a provider
/// that rejects activation leaves it in the background.
#[must_use]
pub fn make_new_tab(new_tab: NewTabFn, cdp: CdpDispatch, activate: ActivationCheck) -> NewTabFn {
    Rc::new(RefCell::new(move |url: Option<&str>| -> CdpResult {
        let target = (new_tab.borrow_mut())(url)?;
        let Some(target_id) = target.as_str().filter(|target| !target.is_empty()) else {
            return Ok(target);
        };
        if !activate() {
            return Ok(target);
        }
        if let Err(error) = cdp.call("Target.activateTarget", &json!({ "targetId": target_id })) {
            tracing::warn!(
                ?error,
                "new_tab: Target.activateTarget failed, tab left in background"
            );
        }
        Ok(target)
    }))
}

/// `(goto_url, new_tab)` where `goto_url` also brings its tab to the front
/// (`tools.browser_use_shot.make_goto_url`). The harness's `new_tab(url)` navigates through
/// `goto_url`: that call leaves the activation to [`make_new_tab`].
#[must_use]
#[allow(clippy::needless_pass_by_value)]
pub fn make_goto_url(
    goto_url: GotoUrlFn,
    new_tab: NewTabFn,
    cdp: CdpDispatch,
    current_tab: CurrentTab,
) -> (GotoUrlFn, NewTabFn) {
    let in_new_tab = Rc::new(Cell::new(false));
    let goto = {
        let cdp = cdp.clone();
        let current_tab = current_tab.clone();
        let in_new_tab = Rc::clone(&in_new_tab);
        let goto: GotoUrlFn = Rc::new(RefCell::new(move |url: &str| -> CdpResult {
            let result = (goto_url.borrow_mut())(url)?;
            if !in_new_tab.get() {
                // Browser-level calls only: the page's own JS thread may be busy or behind a
                // dialog mid-load.
                let target_id = current_tab
                    .call()
                    .get("targetId")
                    .and_then(Value::as_str)
                    .map(str::to_owned);
                match target_id {
                    Some(target_id) => {
                        if let Err(error) =
                            cdp.call("Target.activateTarget", &json!({ "targetId": target_id }))
                        {
                            tracing::warn!(
                                ?error,
                                "goto_url: Target.activateTarget failed, tab left in background"
                            );
                        }
                    }
                    None => {
                        tracing::warn!(
                            "goto_url: the current tab carries no targetId, tab left in background"
                        );
                    }
                }
            }
            Ok(result)
        }));
        goto
    };
    let tab: NewTabFn = {
        let in_new_tab = Rc::clone(&in_new_tab);
        Rc::new(RefCell::new(move |url: Option<&str>| -> CdpResult {
            in_new_tab.set(true);
            let result = (new_tab.borrow_mut())(url);
            in_new_tab.set(false);
            result
        }))
    };
    (goto, tab)
}

/// Wrap `cdp` to append every `Target.createTarget` target ID to `log_path`
/// (`tools.browser_use_shot.make_cdp`).
#[must_use]
pub fn make_cdp(inner: CdpDispatch, log_path: &Path) -> CdpDispatch {
    let log_path = log_path.to_path_buf();
    CdpDispatch::new(move |method, params| {
        let result = inner.call(method, params);
        if method == "Target.createTarget" {
            let target_id = result.as_ref().ok().and_then(|reply| reply.get("targetId"));
            record_target(&log_path, target_id);
        }
        result
    })
}

/// Append one created target id to the created-targets log
/// (`tools.browser_use_shot._record_target`); an unwritable log never breaks the call.
fn record_target(log_path: &Path, target_id: Option<&Value>) {
    let Some(Value::String(target_id)) = target_id else {
        return;
    };
    if target_id.is_empty() {
        return;
    }
    let _ = std::fs::OpenOptions::new()
        .append(true)
        .create(true)
        .open(log_path)
        .and_then(|mut file| writeln!(file, "{target_id}"));
}

/// The live tab ids the daemon reports (`tools.browser_use_shot._existing_pages`). A missing or
/// stale owners file cannot prove a cold start, so the live ids are snapshotted under the
/// allocation lock: a reused blank tab must never become a cleanup target. `None` when the
/// snapshot is unusable.
#[must_use]
pub fn existing_pages(send: &DaemonSend) -> Option<BTreeSet<String>> {
    let reply = send.call(&json!({ "meta": "tabs" })).ok()?;
    let pages = reply.get("tabs")?.as_array()?;
    let usable = pages.iter().all(|page| {
        page.as_object()
            .is_some_and(|page| page.get("targetId").is_some_and(Value::is_string))
    });
    if !usable {
        return None;
    }
    Some(
        pages
            .iter()
            .filter_map(|page| {
                page.get("targetId")
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            })
            .collect(),
    )
}

/// The daemon's owners snapshot for one owner (`tools.browser_use_shot._owner_tabs`):
/// `(current, created)`. The daemon publishes it atomically before replying; a taken user tab can
/// be current but is never in created. A corrupt or unreadable snapshot is not an empty baseline.
#[must_use]
pub fn owner_tabs(state_path: &Path, owner: &str) -> Option<(Option<String>, BTreeSet<String>)> {
    let bytes = std::fs::read(state_path).ok()?;
    let state: Value = serde_json::from_slice(strip_bom(&bytes)).ok()?;
    let state = state.as_object()?;
    let Some(record) = state.get(owner) else {
        return Some((None, BTreeSet::new()));
    };
    let record = record.as_object()?;
    let created = record.get("created")?.as_array()?;
    if !created.iter().all(Value::is_string) {
        return None;
    }
    let current = match record.get("current") {
        None | Some(Value::Null) => None,
        Some(value) => Some(value.as_str()?.to_owned()),
    };
    Some((
        current,
        created
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect(),
    ))
}

/// Wrap the daemon transport to attribute the tab creations made through it
/// (`tools.browser_use_shot._track_new_tabs`): the daemon allocates tabs inside itself,
/// including on the first page command, so only a creation in this request is attributed, never
/// the owner's whole set of tabs. The harness serializes cold allocation against `new_tab` across
/// CLI processes with a per-owner lock file; the port's single interpreter needs no cross-process
/// lock.
#[must_use]
pub fn track_new_tabs(
    inner: DaemonSend,
    log_path: &Path,
    state_path: PathBuf,
    owner: String,
) -> DaemonSend {
    let log_path = log_path.to_path_buf();
    DaemonSend::new(move |request: &Value| -> CdpResult {
        let meta = request.get("meta").and_then(Value::as_str);
        let method = request.get("method").and_then(Value::as_str);
        let implicit = matches!(meta, Some("current_tab" | "session"))
            || method.is_some_and(|method| {
                !method.starts_with("Target.") && request.get("session_id").is_none()
            });
        if meta != Some("new_tab") && !implicit {
            return inner.call(request);
        }
        let before = existing_pages(&inner);
        let result = inner.call(request);
        // Even a failed screenshot or navigation can leave a new tab behind.
        let explicit = if meta == Some("new_tab") {
            result
                .as_ref()
                .ok()
                .and_then(|reply| reply.get("target_id"))
                .and_then(Value::as_str)
                .filter(|target| !target.is_empty())
        } else {
            None
        };
        if let Some(target_id) = explicit.filter(|_| !truthy(request.get("reuse"))) {
            record_target(&log_path, Some(&Value::String(target_id.to_owned())));
        } else if before.is_some()
            && let Some((current, created)) = owner_tabs(&state_path, &owner)
        {
            let target_id = explicit.map(str::to_owned).or(current);
            if let Some(target_id) = target_id {
                let in_before = before
                    .as_ref()
                    .is_some_and(|pages| pages.contains(&target_id));
                if created.contains(&target_id) && !in_before {
                    record_target(&log_path, Some(&Value::String(target_id)));
                }
            }
        }
        result
    })
}

/// `cdp` for the helpers' own calls: activates no tab once the agent has lost the screen
/// (`tools.browser_use_shot._yielding_cdp`). The agent's own raw cdp() calls stay as they are.
#[must_use]
pub fn yielding_cdp(inner: CdpDispatch, lease_path: Option<&Path>) -> CdpDispatch {
    let lease_path = lease_path.map(Path::to_path_buf);
    CdpDispatch::new(move |method, params| {
        if method == "Target.activateTarget" && !agent_has_screen(lease_path.as_deref()) {
            return Ok(json!({}));
        }
        inner.call(method, params)
    })
}

/// Rebind the helpers on the `browser_harness.helpers` module before `browser_harness.run`
/// star-imports them, so the agent's code, the harness's step tracer and recorder all see these
/// (`tools.browser_use_shot.install`). Activation is for browsers no human is watching (cloud),
/// where a background tab only costs throttling and blank screenshots, and for the Bot Desktop,
/// where it hides the agent's work behind a blank tab: new tabs and hidden tabs being captured
/// are brought to the front, on the Bot Desktop navigated tabs too. On a user's own Chrome the
/// harness deliberately leaves the visible tab alone. Only the harness's own helpers are wrapped;
/// `lease_path` is the lease the `bot-desktop` mode obeys, and the agent's own raw cdp() calls
/// stay as they are.
///
/// Upstream reads `CREATED_TARGETS_ENV` from the harness process environment here; the port takes
/// the created-targets log as a parameter.
pub fn install(
    helpers: &mut HarnessHelpers,
    activate: ActivationMode,
    lease_path: Option<&Path>,
    created_targets_log: Option<&Path>,
    daemon_browser_kind: DaemonBrowserKind,
) {
    if let Some(log_path) = created_targets_log {
        let inner = helpers.cdp_fn.clone();
        helpers.cdp_fn = make_cdp(inner, log_path);
        let inner = DaemonSend::clone(&helpers.send_cell.borrow());
        *helpers.send_cell.borrow_mut() = track_new_tabs(
            inner,
            log_path,
            helpers.state_path.clone(),
            helpers.owner.clone(),
        );
    }
    let check = activation_check(activate, daemon_browser_kind);
    let cdp = if activate == ActivationMode::BotDesktop {
        yielding_cdp(helpers.cdp_fn.clone(), lease_path)
    } else {
        helpers.cdp_fn.clone()
    };
    if helpers.capture_screenshot_source == HelperSource::Harness {
        let current_tab = helpers.current_tab.clone();
        helpers.capture_screenshot_fn =
            make_capture_screenshot(cdp.clone(), current_tab, Rc::clone(&check));
    }
    let mut new_tab = helpers.new_tab_fn.clone();
    let wrap_new_tab =
        activate != ActivationMode::Never && helpers.new_tab_source == HelperSource::Harness;
    if activate == ActivationMode::BotDesktop && helpers.goto_url_source == HelperSource::Harness {
        let current_tab = helpers.current_tab.clone();
        let (goto_url, tab) = make_goto_url(
            helpers.goto_url_fn.clone(),
            new_tab,
            cdp.clone(),
            current_tab,
        );
        helpers.goto_url_fn = goto_url;
        new_tab = tab;
    }
    if wrap_new_tab {
        helpers.new_tab_fn = make_new_tab(new_tab, cdp, check);
    }
}

/// The workspace files a person approved, as `{file name: sha256 of the bytes shown, or None when
/// absent}` (`browser.harness_launcher.Pins`); `None` when nobody was shown them.
pub type Pins = BTreeMap<String, Option<String>>;

/// Make `path` absolute against the current directory (`os.path.abspath`).
fn abspath(path: &Path) -> PathBuf {
    if path.is_absolute() {
        return path.to_path_buf();
    }
    std::env::current_dir().unwrap_or_default().join(path)
}

/// A Python string literal for one `-c` source argument: single quotes with the two escapes
/// Python's repr would also apply here.
fn py_str(value: &str) -> String {
    format!("'{}'", value.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// The `pins` argument as a Python dict or `None` literal.
fn pins_literal(pins: Option<&Pins>) -> String {
    let Some(pins) = pins else {
        return "None".to_owned();
    };
    let entries: Vec<String> = pins
        .iter()
        .map(|(name, digest)| match digest {
            Some(digest) => format!("{}: {}", py_str(name), py_str(digest)),
            None => format!("{}: None", py_str(name)),
        })
        .collect();
    format!("{{{}}}", entries.join(", "))
}

/// `python -c` source that loads the harness launcher by absolute path and calls
/// `entry(*args)` (`browser.harness_launcher.bootstrap`). The arguments are literals in that
/// source, so they are fixed before anything the workspace holds is read or run: no sys.path
/// lookup (a module in the cwd cannot stand in for it) and no cached bytecode.
#[must_use]
pub fn bootstrap(entry: &str, launcher_path: &Path, args: &[String]) -> String {
    let path = py_str(&abspath(launcher_path).to_string_lossy());
    let lines = [
        "import importlib.util".to_owned(),
        format!(
            "spec = importlib.util.spec_from_file_location('hermes_browser_harness_launcher', \
             {path})"
        ),
        "launcher = importlib.util.module_from_spec(spec)".to_owned(),
        "with open(spec.origin, 'rb') as source:".to_owned(),
        "    exec(compile(source.read(), spec.origin, 'exec', dont_inherit=True), \
             launcher.__dict__)"
            .to_owned(),
        format!("launcher.{entry}(*({}))", args.join(", ")),
    ];
    let mut source = lines.join("\n");
    source.push('\n');
    source
}

/// `python -m browser_harness.run` as a launcher that installs the screenshot and tab helpers
/// first (`tools.browser_use_shot.harness_command`). The model's code still arrives untouched on
/// stdin. `shot_path` is the screenshot module the launcher loads by path; `hermes_home` resolves
/// the Bot Desktop lease the `bot-desktop` mode obeys, made absolute because the harness may run
/// in another cwd. `pins` are the workspace digests a person approved, or `None` when nobody was
/// shown them: the harness and the daemon it starts then load exactly those bytes or do not run.
#[must_use]
pub fn harness_command(
    cmd: &[String],
    activate: ActivationMode,
    pins: Option<&Pins>,
    shot_path: &Path,
    hermes_home: &Path,
) -> Vec<String> {
    let is_harness_module =
        cmd.len() == 3 && cmd[1] == HARNESS_MODULE_ARGS[0] && cmd[2] == HARNESS_MODULE_ARGS[1];
    if !is_harness_module {
        return cmd.to_vec();
    }
    let lease = (activate == ActivationMode::BotDesktop)
        .then(|| lease_path(hermes_home))
        .map(|path| abspath(&path));
    let args = [
        py_str(&abspath(shot_path).to_string_lossy()),
        py_str(activate.as_str()),
        pins_literal(pins),
        lease.map_or_else(|| "None".to_owned(), |path| py_str(&path.to_string_lossy())),
    ];
    vec![
        cmd[0].clone(),
        "-c".to_owned(),
        bootstrap("run", shot_path, &args),
    ]
}

// Webapp model pick: provider-scoped overrides

/// An HTTP-shaped refusal one of the ported routes raises (`HTTPException`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RouteError {
    /// The HTTP status the route answers with.
    pub status: u16,
    /// The detail the client sees.
    pub detail: String,
}

/// A 400 refusal with `detail`.
#[must_use]
pub fn bad_request(detail: String) -> RouteError {
    RouteError {
        status: 400,
        detail,
    }
}

/// The in-tree FAL / managed image backend names whose catalogs `IMAGEGEN_BACKENDS` resolves
/// (`hermes_cli.tools_config_providers.IMAGEGEN_BACKENDS`); their model lives in the shared
/// `image_gen.model`.
pub const IMAGEGEN_BACKENDS: [&str; 2] = ["fal", "nous"];

/// The `<section>.<plugin>` subsection a backend reads its model from first, or `None` when its
/// model lives in the shared `<section>.model`
/// (`hermes_cli.web_routers.tools._scoped_model_key`): the in-tree FAL / managed image rows and
/// every video backend resolve the shared key.
#[must_use]
pub fn scoped_model_key(ts_key: &str, plugin: &str) -> Option<String> {
    if ts_key != "image_gen" {
        return None;
    }
    (!IMAGEGEN_BACKENDS.contains(&plugin)).then(|| plugin.to_owned())
}

/// Toolsets whose backends carry a selectable model catalog, mapped to the config.yaml section
/// their `model` key lives in (`hermes_cli.web_routers.tools._MODEL_CATALOG_TOOLSETS`); it
/// mirrors the CLI's post-selection model pickers.
#[must_use]
pub fn model_catalog_section(name: &str) -> Option<&'static str> {
    match name {
        "image_gen" => Some("image_gen"),
        "video_gen" => Some("video_gen"),
        _ => None,
    }
}

/// Map a provider picker row to its model-catalog plugin name
/// (`hermes_cli.web_routers.tools._resolve_toolset_model_plugin`). Plugin-backed rows carry
/// `image_gen_plugin_name` / `video_gen_plugin_name`; a managed image row's `imagegen_backend`
/// names its catalog plugin.
#[must_use]
pub fn resolve_toolset_model_plugin(ts_key: &str, row: &Value) -> Option<String> {
    match ts_key {
        "image_gen" => row
            .get("image_gen_plugin_name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .or_else(|| {
                row.get("imagegen_backend")
                    .and_then(Value::as_str)
                    .filter(|name| !name.is_empty())
            })
            .map(str::to_owned),
        "video_gen" => row
            .get("video_gen_plugin_name")
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty())
            .map(str::to_owned),
        _ => None,
    }
}

/// The project's shared truthy string set (`utils.env.TRUTHY_STRINGS`).
pub const TRUTHY_STRINGS: [&str; 4] = ["1", "true", "yes", "on"];

/// Coerce bool-ish values using the shared truthy string set (`utils.env.is_truthy_value`).
#[must_use]
pub fn is_truthy_value(value: Option<&Value>, default: bool) -> bool {
    match value {
        None | Some(Value::Null) => default,
        Some(Value::String(string)) => {
            TRUTHY_STRINGS.contains(&string.trim().to_ascii_lowercase().as_str())
        }
        Some(Value::Bool(value)) => *value,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|number| number != 0.0),
        Some(Value::Array(array)) => !array.is_empty(),
        Some(Value::Object(object)) => !object.is_empty(),
    }
}

/// Python truthiness for one JSON value: absent, null, false, zero, and empty strings and
/// containers are falsy.
fn truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null | Value::Bool(false)) => false,
        Some(Value::Bool(true)) => true,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|number| number != 0.0),
        Some(Value::String(string)) => !string.is_empty(),
        Some(Value::Array(array)) => !array.is_empty(),
        Some(Value::Object(object)) => !object.is_empty(),
    }
}

/// Whether a provider picker row matches the currently active config
/// (`hermes_cli.tools_config_providers._is_provider_active`) for the rows the model catalog
/// serves: a plugin-backed image or video row is active when the section's provider names it and,
/// for image gen, the managed gateway route is off. `force_fresh` only refreshes entitlements
/// upstream; the port reads the config it is given.
#[must_use]
pub fn is_provider_active(row: &Value, config: &Value) -> bool {
    let managed_feature = truthy(row.get("managed_nous_feature"));
    for section in ["image_gen", "video_gen"] {
        let plugin_name = row
            .get(format!("{section}_plugin_name"))
            .and_then(Value::as_str)
            .filter(|name| !name.is_empty());
        if let Some(plugin_name) = plugin_name.filter(|_| !managed_feature) {
            let Some(gen_cfg) = config.get(section).filter(|cfg| cfg.is_object()) else {
                return false;
            };
            if gen_cfg.get("provider").and_then(Value::as_str) != Some(plugin_name) {
                return false;
            }
            // A direct-key image gen entry is only active when the managed route is off.
            return section == "video_gen" || !is_truthy_value(gen_cfg.get("use_gateway"), false);
        }
    }
    false
}

/// FAL model ids retired from the catalog, resolved directly to the live catalog entry, never
/// through another retired id (`tools.image_generation_catalog.RETIRED_FAL_MODELS`).
pub const RETIRED_FAL_MODELS: [(&str, &str); 2] = [
    ("fal-ai/gpt-image-1.5", "openai/gpt-image-2"),
    ("fal-ai/gpt-image-2", "openai/gpt-image-2"),
];

/// Normalize a FAL selection before catalog lookup, including legacy saved ids
/// (`tools.image_generation_catalog.current_model_id`).
#[must_use]
pub fn current_model_id(model_id: &str) -> &str {
    let trimmed = model_id.trim();
    RETIRED_FAL_MODELS
        .iter()
        .find(|(retired, _)| *retired == trimmed)
        .map_or(trimmed, |(_, live)| *live)
}

/// Keep the saved selection on its own provider when the picker reopens
/// (`tools.image_generation_catalog.picker_model_id`): a saved id the vendor renamed resolves to
/// its successor.
#[must_use]
pub fn picker_model_id(model_id: &str, provider: Option<&str>, catalog: &Value) -> String {
    match provider {
        None | Some("" | "fal" | "nous") => current_model_id(model_id).to_owned(),
        Some(_) => {
            if catalog.get(model_id).is_none() {
                let trimmed = model_id.trim();
                catalog
                    .as_object()
                    .and_then(|catalog| {
                        catalog.iter().find(|(_, row)| {
                            row.get("replaces").and_then(Value::as_str) == Some(trimmed)
                        })
                    })
                    .map_or_else(|| model_id.to_owned(), |(model_id, _)| model_id.clone())
            } else {
                model_id.to_owned()
            }
        }
    }
}

/// The payload for a toolset without a model catalog or resolvable backend
/// (`hermes_cli.web_routers.tools._no_models`).
#[must_use]
pub fn no_models(name: &str) -> Value {
    json!({
        "name": name,
        "has_models": false,
        "models": [],
        "current": null,
        "default": null,
    })
}

/// The router's resolve-throughs (`hermes_cli.web_routers.tools`), injected so tests can patch
/// them the way the Python tests patch the router module: the profile's config, the provider
/// picker rows and each backend's model catalog.
pub struct ToolsetRouterEnv<'a> {
    /// `load_config`: the profile's config.yaml.
    pub load_config: &'a dyn Fn() -> Value,
    /// `save_config`.
    pub save_config: &'a dyn Fn(&Value),
    /// `config_write_scope`: binds the writes to the target profile.
    pub config_write_scope: &'a dyn Fn(),
    /// `config_write_allowed_or_409`: refuses a write the caller may not make.
    pub config_write_allowed: &'a dyn Fn(),
    /// `_find_toolset_provider_row(name, config, provider)`: resolve a provider picker row by
    /// name, or the active row when omitted.
    #[allow(clippy::type_complexity)]
    pub find_provider_row: &'a dyn Fn(&str, &Value, Option<&str>) -> Option<Value>,
    /// `_toolset_model_catalog(name, plugin, config)` -> `(catalog, default_model)`.
    #[allow(clippy::type_complexity)]
    pub toolset_model_catalog: &'a dyn Fn(&str, &str, &Value) -> (Value, Option<String>),
}

/// Model catalog for a toolset backend (image/video gen), the GUI counterpart of the CLI model
/// picker (`hermes_cli.web_routers.tools.get_toolset_models`). `provider` names a picker row
/// (default: the active provider); no catalog means `has_models: false`. The current model is the
/// provider-scoped pin a backend reads first, then the shared section model, then the catalog
/// default.
#[must_use]
pub fn get_toolset_models(name: &str, provider: Option<&str>, env: &ToolsetRouterEnv) -> Value {
    let Some(section) = model_catalog_section(name) else {
        return no_models(name);
    };
    let config = (env.load_config)();
    let Some(row) = (env.find_provider_row)(name, &config, provider) else {
        return no_models(name);
    };
    let Some(plugin) = resolve_toolset_model_plugin(name, &row) else {
        return no_models(name);
    };
    let (catalog, default_model) = (env.toolset_model_catalog)(name, &plugin, &config);
    let mut current: Option<String> = None;
    if is_provider_active(&row, &config) {
        let empty = Map::new();
        let section_cfg = config
            .get(section)
            .and_then(Value::as_object)
            .unwrap_or(&empty);
        let scoped_key = scoped_model_key(name, &plugin);
        let scoped = scoped_key.as_deref().and_then(|key| section_cfg.get(key));
        let candidates = [
            scoped
                .and_then(|scoped| scoped.get("model"))
                .and_then(Value::as_str),
            section_cfg.get("model").and_then(Value::as_str),
        ];
        for raw in candidates.into_iter().flatten() {
            if raw.trim().is_empty() {
                continue;
            }
            let mut candidate = raw.trim().to_owned();
            if section == "image_gen" {
                candidate = picker_model_id(&candidate, Some(&plugin), &catalog);
            }
            if catalog.get(&candidate).is_some() {
                current = Some(candidate);
                break;
            }
        }
        if current.is_none() {
            current = default_model
                .clone()
                .filter(|default| catalog.get(default).is_some());
        }
    }
    let models: Vec<Value> = catalog.as_object().map_or_default(|catalog| {
        catalog
            .iter()
            .map(|(model_id, meta)| {
                json!({
                    "id": model_id,
                    "display": meta.get("display").and_then(Value::as_str).unwrap_or(model_id),
                    "speed": meta.get("speed").and_then(Value::as_str).unwrap_or(""),
                    "strengths": meta.get("strengths").and_then(Value::as_str).unwrap_or(""),
                    "price": meta.get("price").and_then(Value::as_str).unwrap_or(""),
                })
            })
            .collect()
    });
    json!({
        "name": name,
        "has_models": !models.is_empty(),
        "provider": row.get("name").cloned().unwrap_or(Value::Null),
        "plugin": plugin,
        "models": models,
        "current": current,
        "default": default_model,
    })
}

/// Write `model_id` into `config[section]` as a dict, replacing a non-dict value in place
/// (`hermes_cli.web_routers.tools._dict_section`), and refresh an existing provider-scoped
/// `<section>.<plugin>.model` pin: a plugin backend reads its provider-scoped pin first, so a
/// stale one there would keep serving the old model after a picker selection. Update it in place;
/// never create one that was not opted into.
fn write_model_selection(config: &mut Value, section: &str, plugin: &str, model_id: &str) {
    if !config.is_object() {
        // `load_config` hands back an object; a non-object one is normalized the way
        // `_dict_section` replaces a non-dict section.
        config.clone_from(&json!({}));
    }
    let Some(object) = config.as_object_mut() else {
        return;
    };
    let section_cfg = object
        .entry(section.to_owned())
        .or_insert(Value::Object(Map::new()));
    if !section_cfg.is_object() {
        *section_cfg = Value::Object(Map::new());
    }
    let Some(section_cfg) = section_cfg.as_object_mut() else {
        return;
    };
    section_cfg.insert("model".to_owned(), Value::String(model_id.to_owned()));
    let Some(scoped) = section_cfg.get_mut(plugin) else {
        return;
    };
    let opted_in = scoped
        .as_object()
        .is_some_and(|scoped| scoped.contains_key("model"));
    if !opted_in {
        return;
    }
    if let Some(scoped) = scoped.as_object_mut() {
        scoped.insert("model".to_owned(), Value::String(model_id.to_owned()));
    }
}

/// Persist a backend model selection (`hermes_cli.web_routers.tools.select_toolset_model`),
/// validated against the resolved backend's catalog.
pub fn select_toolset_model(
    name: &str,
    model: &str,
    provider: Option<&str>,
    env: &ToolsetRouterEnv,
) -> Result<Value, RouteError> {
    let Some(section) = model_catalog_section(name) else {
        return Err(bad_request(format!("Toolset has no model catalog: {name}")));
    };
    let model_id = model.trim();
    if model_id.is_empty() {
        return Err(bad_request("model is required".to_owned()));
    }
    (env.config_write_scope)();
    (env.config_write_allowed)();
    let mut config = (env.load_config)();
    let row = (env.find_provider_row)(name, &config, provider);
    let plugin = row
        .as_ref()
        .and_then(|row| resolve_toolset_model_plugin(name, row));
    let Some(plugin) = plugin else {
        return Err(bad_request(format!(
            "No model-capable backend is active for {name}"
        )));
    };
    let (catalog, _default) = (env.toolset_model_catalog)(name, &plugin, &config);
    if catalog.get(model_id).is_none() {
        return Err(bad_request(format!(
            "Unknown model {model_id:?} for backend {plugin:?}"
        )));
    }
    write_model_selection(&mut config, section, &plugin, model_id);
    (env.save_config)(&config);
    Ok(json!({
        "ok": true,
        "name": name,
        "model": model_id,
        "plugin": plugin,
    }))
}

// SMS Messaging card metadata

/// A value rule one platform card declares for an env key
/// (`gateway.platform_registry.PlatformEntry.env_value_rules`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(unpredictable_function_pointer_comparisons)]
pub struct EnvValueRule {
    /// Whether the value is accepted.
    pub accepts: fn(&str) -> bool,
    /// The 400 detail when the value is rejected.
    pub detail: &'static str,
}

/// One messaging platform's registration as the gateway's plugin registry holds it
/// (`gateway.platform_registry.PlatformEntry`): the card metadata and env value rules a platform
/// plugin declares.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct PlatformEntry {
    /// The platform id the gateway routes by.
    pub name: String,
    /// The label the CLI and gateway show.
    pub label: String,
    /// The env keys the adapter is fatal without.
    pub required_env: Vec<String>,
    /// The dependency install hint, shown when the description is missing.
    pub install_hint: String,
    /// The card's own label, when it differs from the platform label.
    pub dashboard_label: Option<String>,
    /// The card's description.
    pub dashboard_description: String,
    /// The console or docs URL the card links.
    pub docs_url: Option<String>,
    /// The env keys the card offers.
    pub dashboard_env_vars: Vec<String>,
    /// The env keys the card asks for; `None` falls back to `required_env`.
    pub dashboard_required_env: Option<Vec<String>>,
    /// Per-key value rules the save route applies.
    pub env_value_rules: BTreeMap<String, EnvValueRule>,
}

/// One `requires_env` / `optional_env` entry of a platform plugin manifest
/// (`plugins/platforms/sms/plugin.yaml`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ManifestEnvSpec {
    /// The env var name.
    pub name: &'static str,
    /// What the var holds, shown on the card.
    pub description: &'static str,
    /// The field prompt.
    pub prompt: &'static str,
    /// Whether the field is masked as a secret.
    pub password: bool,
}

/// The bundled SMS plugin's manifest label (`plugins/platforms/sms/plugin.yaml`).
pub const SMS_MANIFEST_LABEL: &str = "SMS (Twilio)";

/// The bundled SMS plugin's `requires_env`: the webhook URL is declared like the credentials, and
/// the phone number is listed because the adapter is always fatal without it.
pub const SMS_REQUIRES_ENV: [ManifestEnvSpec; 4] = [
    ManifestEnvSpec {
        name: "TWILIO_ACCOUNT_SID",
        description: "Twilio Account SID",
        prompt: "Twilio Account SID",
        password: false,
    },
    ManifestEnvSpec {
        name: "TWILIO_AUTH_TOKEN",
        description: "Twilio Auth Token",
        prompt: "Twilio Auth Token",
        password: true,
    },
    ManifestEnvSpec {
        name: "TWILIO_PHONE_NUMBER",
        description: "Twilio phone number (SMS-capable, E.164 format)",
        prompt: "Twilio phone number",
        password: false,
    },
    ManifestEnvSpec {
        name: "SMS_WEBHOOK_URL",
        description: "Public URL Twilio posts inbound SMS to; each request is signed against it \
                      (required unless SMS_INSECURE_NO_SIGNATURE=true)",
        prompt: "Twilio webhook URL",
        password: false,
    },
];

/// The bundled SMS plugin's `optional_env`.
pub const SMS_OPTIONAL_ENV: [ManifestEnvSpec; 2] = [
    ManifestEnvSpec {
        name: "SMS_ALLOWED_USERS",
        description: "Comma-separated phone numbers allowed to talk to the bot",
        prompt: "Allowed users (comma-separated)",
        password: false,
    },
    ManifestEnvSpec {
        name: "SMS_HOME_CHANNEL",
        description: "Default phone number for cron / notification delivery",
        prompt: "Home number",
        password: false,
    },
];

/// The env keys the SMS Messaging card offers
/// (`plugins/platforms/sms/adapter.py` `register`'s `dashboard_env_vars`).
pub const SMS_DASHBOARD_ENV_VARS: [&str; 4] = [
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_PHONE_NUMBER",
    "SMS_WEBHOOK_URL",
];

/// The env keys the SMS card asks for. The phone number is always fatal, so the card asks for it;
/// the webhook URL is only fatal without `SMS_INSECURE_NO_SIGNATURE`, so leaving it empty must
/// stay saveable.
pub const SMS_DASHBOARD_REQUIRED_ENV: [&str; 3] = [
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_PHONE_NUMBER",
];

/// The env keys the SMS adapter is fatal without (`plugins/platforms/sms/adapter.py` `register`'s
/// `required_env`): kept distinct from the card's ask list above, so a dashboard-only change
/// never moves the adapter's own requirement.
pub const SMS_ADAPTER_REQUIRED_ENV: [&str; 3] = [
    "TWILIO_ACCOUNT_SID",
    "TWILIO_AUTH_TOKEN",
    "TWILIO_PHONE_NUMBER",
];

/// The bundled SMS plugin's PlatformEntry (`plugins/platforms/sms/adapter.py` `register`): the
/// card offers `SMS_WEBHOOK_URL` and asks for `TWILIO_PHONE_NUMBER`, while the webhook URL stays
/// saveable empty for `SMS_INSECURE_NO_SIGNATURE` setups.
#[must_use]
pub fn sms_platform_entry() -> PlatformEntry {
    PlatformEntry {
        name: "sms".to_owned(),
        label: "SMS (Twilio)".to_owned(),
        required_env: SMS_ADAPTER_REQUIRED_ENV
            .iter()
            .copied()
            .map(str::to_owned)
            .collect(),
        install_hint: "pip install aiohttp".to_owned(),
        dashboard_label: None,
        dashboard_description: "Send and receive text messages via Twilio.".to_owned(),
        docs_url: Some("https://www.twilio.com/console".to_owned()),
        dashboard_env_vars: SMS_DASHBOARD_ENV_VARS
            .iter()
            .copied()
            .map(str::to_owned)
            .collect(),
        dashboard_required_env: Some(
            SMS_DASHBOARD_REQUIRED_ENV
                .iter()
                .copied()
                .map(str::to_owned)
                .collect(),
        ),
        env_value_rules: BTreeMap::new(),
    }
}

/// `hermes_cli.config._manifest_env_info` for one platform's manifest: OPTIONAL_ENV_VARS-shaped
/// entries for the env vars the manifest declares; the first declaration of a name wins.
#[must_use]
pub fn manifest_env_info(label: &str, specs: &[ManifestEnvSpec]) -> BTreeMap<String, Value> {
    let mut table = BTreeMap::new();
    for spec in specs {
        let description = if spec.description.is_empty() {
            format!("{label} configuration")
        } else {
            spec.description.to_owned()
        };
        let prompt = if spec.prompt.is_empty() {
            spec.name.to_owned()
        } else {
            spec.prompt.to_owned()
        };
        table.entry(spec.name.to_owned()).or_insert_with(|| {
            json!({
                "description": description,
                "prompt": prompt,
                "url": null,
                "password": spec.password,
                "category": "messaging",
            })
        });
    }
    table
}

/// Gateway-wide keys the Messaging keys page owns; no platform card lists them
/// (`hermes_cli.web_server_messaging._MESSAGING_KEYS_PAGE_KEYS`).
pub const MESSAGING_KEYS_PAGE_KEYS: [&str; 3] = [
    "GATEWAY_ALLOW_ALL_USERS",
    "GATEWAY_PROXY_KEY",
    "GATEWAY_PROXY_URL",
];

/// Suffix match, so plugin adapters nobody enumerated get the same treatment without a code
/// change (`hermes_cli.setup_hidden_env.SETUP_HIDDEN_ENV_SUFFIXES`). Allowlists deliberately stay
/// visible: that IS the decision a new user has to make.
pub const SETUP_HIDDEN_ENV_SUFFIXES: [&str; 13] = [
    "_HOME_CHANNEL",
    "_HOME_CHANNEL_NAME",
    "_HOME_CHANNEL_THREAD_ID",
    "_HOME_ADDRESS",
    "_ALLOW_ALL_USERS",
    "_REPLY_TO_MODE",
    "_REPLY_MODE",
    "_REQUIRE_MENTION",
    "_AUTO_THREAD",
    "_FREE_RESPONSE_CHANNELS",
    "_FREE_RESPONSE_ROOMS",
    "_ALLOWED_CHANNELS",
    "_PROXY",
];

/// True when a var is self-configuring and shouldn't appear in setup forms
/// (`hermes_cli.setup_hidden_env.is_setup_hidden_env`). Callers must still keep any var a platform
/// lists as required: hiding a required credential would make that platform unconfigurable.
#[must_use]
pub fn is_setup_hidden_env(name: &str) -> bool {
    SETUP_HIDDEN_ENV_SUFFIXES
        .iter()
        .any(|suffix| name.ends_with(suffix))
}

/// All messaging-category env vars for a platform
/// (`hermes_cli.web_server_messaging._discover_platform_env_vars`), sorted: the prefix-owned
/// messaging names the env table declares, minus the keys page's own and the setup-hidden ones.
/// The prefixes themselves come from the platform id upstream (`platform_env_prefixes`).
#[must_use]
pub fn discover_platform_env_vars(
    env_table: &BTreeMap<String, Value>,
    env_prefixes: &[&str],
) -> Vec<String> {
    let mut names: Vec<String> = env_table
        .iter()
        .filter(|(name, info)| {
            info.get("category").and_then(Value::as_str) == Some("messaging")
                && !MESSAGING_KEYS_PAGE_KEYS.contains(&name.as_str())
                && !is_setup_hidden_env(name)
                && env_prefixes.iter().any(|prefix| name.starts_with(prefix))
        })
        .map(|(name, _)| name.clone())
        .collect();
    names.sort();
    names
}

/// The canonical env-var list for a platform card
/// (`hermes_cli.web_server_messaging._merge_platform_env_vars`). Required credentials always
/// survive: hiding a required field would make the platform unconfigurable.
#[must_use]
pub fn merge_platform_env_vars(
    entry: &PlatformEntry,
    env_table: &BTreeMap<String, Value>,
    env_prefixes: &[&str],
) -> Vec<String> {
    let discovered = discover_platform_env_vars(env_table, env_prefixes);
    let mut merged: Vec<String> = Vec::new();
    let mut push = |key: &str| {
        if !merged.iter().any(|listed| listed == key) {
            merged.push(key.to_owned());
        }
    };
    // A plugin's declared card fields carry its env vars in override shape; otherwise the
    // required credentials lead. Only the override's keys hide behind the setup filter.
    if entry.dashboard_env_vars.is_empty() {
        for key in &entry.required_env {
            push(key);
        }
    } else {
        for key in entry
            .dashboard_env_vars
            .iter()
            .filter(|key| !is_setup_hidden_env(key))
        {
            push(key);
        }
    }
    for key in &discovered {
        push(key);
    }
    merged
}

/// One messaging card (`hermes_cli.web_server_messaging._build_catalog_entry`) for a plugin
/// platform: the entry's declared metadata, the env vars the card offers, each field's
/// declaration, and the required ones that must survive any hiding.
#[must_use]
pub fn build_catalog_entry(
    platform_id: &str,
    entry: &PlatformEntry,
    env_table: &BTreeMap<String, Value>,
    env_prefixes: &[&str],
) -> Value {
    let name = entry
        .dashboard_label
        .clone()
        .unwrap_or_else(|| entry.label.clone());
    let description = if entry.dashboard_description.is_empty() {
        entry.install_hint.clone()
    } else {
        entry.dashboard_description.clone()
    };
    let env_vars = merge_platform_env_vars(entry, env_table, env_prefixes);
    let mut env_info = Map::new();
    for key in &env_vars {
        if let Some(declared) = env_table.get(key) {
            env_info.insert(key.clone(), declared.clone());
        }
    }
    json!({
        "id": platform_id,
        "name": name,
        "description": description,
        "docs_url": entry.docs_url.clone().map_or(Value::Null, Value::String),
        "env_vars": env_vars,
        "env_info": Value::Object(env_info),
        "required_env": entry
            .dashboard_required_env
            .clone()
            .unwrap_or_else(|| entry.required_env.clone()),
    })
}

/// True when a key is an allowlist (`*_ALLOWED_USERS`, `*_ALLOWED_GROUPS`, and friends): a
/// comma-separated list of ids, not a secret, so clients render it as editable entries
/// (`hermes_cli.web_routers.messaging._ALLOWLIST_KEY_RE`).
fn is_allowlist_key(key: &str) -> bool {
    let mut search = key;
    while let Some(position) = search.find("_ALLOWED") {
        let mut tail = &search[position + "_ALLOWED".len()..];
        let mut matched = tail.is_empty();
        while !tail.is_empty() {
            let Some(rest) = tail.strip_prefix('_') else {
                break;
            };
            let upper = rest.chars().take_while(char::is_ascii_uppercase).count();
            if upper == 0 {
                break;
            }
            tail = &rest[upper..];
            if tail.is_empty() {
                matched = true;
            }
        }
        if matched {
            return true;
        }
        search = &search[position + 1..];
    }
    false
}

/// Field copy and secrecy for one env key
/// (`hermes_cli.web_routers.messaging._messaging_env_info`). `declared` is the card's own
/// declaration (its plugin manifest, read when the card was built), so a plugin installed mid-run
/// is labelled and masked; the core OPTIONAL_ENV_VARS and fallback tables are upstream lookup
/// steps ahead of the same defaults.
#[must_use]
pub fn messaging_env_info(key: &str, declared: Option<&Value>) -> Value {
    let info = declared.filter(|info| info.is_object());
    let description = info
        .and_then(|info| info.get("description"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let prompt = info
        .and_then(|info| info.get("prompt"))
        .and_then(Value::as_str)
        .unwrap_or(key);
    let help = info
        .and_then(|info| info.get("help"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let url = info
        .and_then(|info| info.get("url"))
        .cloned()
        .unwrap_or(Value::Null);
    let is_password = info
        .and_then(|info| info.get("password"))
        .and_then(Value::as_bool)
        == Some(true);
    let advanced = info
        .and_then(|info| info.get("advanced"))
        .and_then(Value::as_bool)
        == Some(true);
    json!({
        "description": description,
        "prompt": prompt,
        "help": help,
        "url": url,
        "is_password": is_password,
        "is_list": !is_password && is_allowlist_key(key),
        "advanced": advanced,
    })
}

/// A display-only credential sentinel that can never gain write authority
/// (`hermes_cli.web_routers._common.redacted_credential_preview`); null for an empty value. The
/// digest, not the exact upstream fold, is what the shape check below recognizes.
#[must_use]
pub fn redacted_credential_preview(value: &str) -> Value {
    if value.is_empty() {
        return Value::Null;
    }
    let digest = Sha256::digest(value.as_bytes());
    Value::String(format!(
        "\u{ab}redacted:{}\u{bb}",
        hex::encode(&digest[..4])
    ))
}

/// Recognize current, stale and legacy dashboard previews by shape alone
/// (`hermes_cli.web_routers._common.is_redacted_credential_preview`) - never by equality to the
/// secret, which would authorize a stale preview after a rotation.
#[must_use]
pub fn is_redacted_credential_preview(submitted: &str) -> bool {
    if submitted.starts_with("\u{ab}redacted") {
        return true;
    }
    submitted == "***" || is_legacy_mask(submitted)
}

/// Legacy bare masks (pre-sentinel pages, older Desktop builds) are recognized by the producer
/// shape of the secret masker: four characters, three dots, four characters.
fn is_legacy_mask(value: &str) -> bool {
    let chars: Vec<char> = value.chars().collect();
    chars.len() == 9 && chars[4..7].iter().all(|character| *character == '.')
}

/// The `env_vars` field dicts of one platform payload
/// (`hermes_cli.web_routers.messaging._platform_payloads`' per-key loop), profile-scoped: only
/// the profile's own .env and secret sources judge `is_set`.
#[must_use]
pub fn platform_env_fields(
    entry: &Value,
    env_table: &BTreeMap<String, Value>,
    env_on_disk: &BTreeMap<String, String>,
    source_keys: &BTreeSet<String>,
) -> Vec<Value> {
    let Some(keys) = entry.get("env_vars").and_then(Value::as_array) else {
        return Vec::new();
    };
    let required = entry.get("required_env").and_then(Value::as_array);
    keys.iter()
        .filter_map(Value::as_str)
        .map(|key| {
            let value = env_on_disk.get(key).cloned().unwrap_or_default();
            let info = messaging_env_info(key, env_table.get(key));
            let is_list = info.get("is_list").and_then(Value::as_bool) == Some(true);
            json!({
                "key": key,
                "required": required
                    .is_some_and(|required| required.iter().any(|candidate| candidate.as_str() == Some(key))),
                "is_set": !value.is_empty() || source_keys.contains(key),
                "redacted_value": redacted_credential_preview(&value),
                "value": if is_list { json!(value) } else { Value::Null },
                "description": info.get("description").cloned().unwrap_or(Value::Null),
                "prompt": info.get("prompt").cloned().unwrap_or(Value::Null),
                "help": info.get("help").cloned().unwrap_or(Value::Null),
                "url": info.get("url").cloned().unwrap_or(Value::Null),
                "is_password": info.get("is_password").cloned().unwrap_or(Value::Null),
                "is_list": info.get("is_list").cloned().unwrap_or(Value::Null),
                "advanced": info.get("advanced").cloned().unwrap_or(Value::Null),
            })
        })
        .collect()
}

/// The env value rules one platform's card applies
/// (`hermes_cli.web_routers.messaging._env_value_rules`): the PlatformEntry's rules when the
/// registry holds the entry, else the bundled dashboard card's, read from its file. The rules
/// guard the edited profile's values whatever the dashboard's profile loads.
#[must_use]
pub fn env_value_rules(
    registry_entry: Option<&PlatformEntry>,
    bundled_card_rules: impl FnOnce() -> BTreeMap<String, EnvValueRule>,
) -> BTreeMap<String, EnvValueRule> {
    match registry_entry.filter(|entry| !entry.env_value_rules.is_empty()) {
        Some(entry) => entry.env_value_rules.clone(),
        None => bundled_card_rules(),
    }
}

/// A nonempty value must satisfy its key's rule
/// (`hermes_cli.web_routers.messaging._validate_messaging_env_value`).
pub fn validate_messaging_env_value(
    rules: &BTreeMap<String, EnvValueRule>,
    key: &str,
    value: &str,
) -> Result<(), RouteError> {
    if value.is_empty() {
        return Ok(());
    }
    if let Some(rule) = rules.get(key)
        && !(rule.accepts)(value)
    {
        return Err(bad_request(rule.detail.to_owned()));
    }
    Ok(())
}

/// One messaging env update body (`PUT /api/messaging/platforms/{id}`).
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MessagingEnvUpdate {
    /// Keys to set.
    pub env: BTreeMap<String, String>,
    /// Keys to remove.
    pub clear_env: Vec<String>,
}

/// The refusal for a save that would store a display-only preview
/// (`hermes_cli.web_routers._common.REDACTED_CREDENTIAL_WRITE_DETAIL`).
pub const REDACTED_CREDENTIAL_WRITE_DETAIL: &str =
    "Refusing to save a redacted credential preview; re-enter the full secret to replace it.";

/// Apply one messaging platform env update
/// (`hermes_cli.web_routers.messaging.update_messaging_platform`'s `_apply`), validating the whole
/// request against the card's env vars before the first write, so a locked key refuses the whole
/// update instead of a partial save. The gateway restart that would follow lives upstream.
pub fn update_messaging_platform_env(
    entry: &Value,
    rules: &BTreeMap<String, EnvValueRule>,
    update: &MessagingEnvUpdate,
    env_write_allowed: &dyn Fn(&str, &str),
    mut remove_env: impl FnMut(&str),
    mut save_env: impl FnMut(&str, &str),
) -> Result<Value, RouteError> {
    let name = entry
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or_else(|| {
            entry
                .get("id")
                .and_then(Value::as_str)
                .unwrap_or("platform")
        });
    let allowed_env: BTreeSet<&str> = entry
        .get("env_vars")
        .and_then(Value::as_array)
        .map_or_default(|keys| keys.iter().filter_map(Value::as_str).collect());
    let check_allowed = |key: &str| -> Result<(), RouteError> {
        if !allowed_env.contains(key) {
            return Err(bad_request(format!("{key} is not configurable for {name}")));
        }
        Ok(())
    };

    // Validate the whole request before clearing or replacing anything.
    for key in &update.clear_env {
        check_allowed(key)?;
    }
    let mut updates: Vec<(String, String)> = Vec::new();
    for (key, value) in &update.env {
        check_allowed(key)?;
        let trimmed = value.trim();
        if trimmed.is_empty() {
            continue;
        }
        if is_redacted_credential_preview(trimmed) {
            return Err(bad_request(REDACTED_CREDENTIAL_WRITE_DETAIL.to_owned()));
        }
        validate_messaging_env_value(rules, key, trimmed)?;
        updates.push((key.clone(), trimmed.to_owned()));
    }

    // Every target .env key is checked before the first write, so a locked key refuses the whole
    // update instead of a partial save.
    for key in &update.clear_env {
        env_write_allowed(key, "remove");
    }
    for (key, _) in &updates {
        env_write_allowed(key, "set");
    }
    for key in &update.clear_env {
        remove_env(key);
    }
    for (key, value) in &updates {
        save_env(key, value);
    }
    Ok(json!({
        "ok": true,
        "platform": entry.get("id").cloned().unwrap_or(Value::Null),
    }))
}

/// `utf-8-sig`: a leading byte order mark is decoded away, not read as content.
fn strip_bom(bytes: &[u8]) -> &[u8] {
    bytes.strip_prefix(b"\xEF\xBB\xBF").unwrap_or(bytes)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const CDP: &str = "ws://127.0.0.1:47000/devtools/browser/t";
    const TEST_OWNER: &str = "owner-test";
    const VIEWER: &str = "viewer";

    /// One statement of the model's `browser_exec` code, as the harness runs it.
    #[derive(Debug, Clone, Copy)]
    enum TabHelper {
        /// `goto_url('https://example.com/')`
        GotoUrl,
        /// `new_tab('https://example.com/')`: reuses the blank tab
        NewTabUrl,
        /// `new_tab()`
        NewTab,
        /// `capture_screenshot(shot)`
        Screenshot,
    }

    /// The run `browser_exec` performs for one call.
    #[derive(Default)]
    struct ExecRun<'a> {
        activate_works: bool,
        cloud: bool,
        autospawn_daemon_kind: Option<&'a str>,
        session: Option<&'a SessionRecord>,
        screen_up: bool,
        takeover_before_harness: bool,
    }

    /// Per-test scratch: a profile home for the lease, a scratch dir for the logs and the shot,
    /// and the daemon browser kind the harness reads per activation.
    struct ExecFixture {
        home: tempfile::TempDir,
        scratch: tempfile::TempDir,
        created_log: PathBuf,
        state_path: PathBuf,
        daemon_kind: Rc<RefCell<Option<String>>>,
    }

    impl ExecFixture {
        fn new() -> Self {
            let home = tempfile::tempdir().unwrap();
            let scratch = tempfile::tempdir().unwrap();
            let created_log = scratch.path().join("created-targets.jsonl");
            let state_path = scratch.path().join("owners-state.json");
            Self {
                home,
                scratch,
                created_log,
                state_path,
                daemon_kind: Rc::new(RefCell::new(None)),
            }
        }
    }

    /// The daemon state the fake transport keeps (`sitecustomize.py`'s `state` dict).
    struct FakeDaemonState {
        hidden: bool,
        activate_works: bool,
        live: Vec<String>,
        navigated: bool,
    }

    /// The real harness CLI runs in production; only its daemon transport is faked. A png
    /// `Page.captureScreenshot` on a hidden target raises the harness's own IPC timeout, and
    /// `{"meta":"tabs"}` snapshots the live page ids the owners-state diff needs.
    fn fake_transport(
        fixture: &ExecFixture,
        activate_works: bool,
    ) -> (CdpDispatch, DaemonSend, Rc<RefCell<Vec<Value>>>) {
        let state = Rc::new(RefCell::new(FakeDaemonState {
            hidden: true,
            activate_works,
            live: vec!["T1".to_owned()],
            navigated: false,
        }));
        let log = Rc::new(RefCell::new(Vec::new()));
        let cdp_state = Rc::clone(&state);
        let cdp_log = Rc::clone(&log);
        let cdp = CdpDispatch::new(move |method: &str, params: &Value| -> CdpResult {
            let timeout = params
                .get("_response_timeout")
                .and_then(Value::as_f64)
                .unwrap_or(5.0);
            let mut entry = Map::new();
            entry.insert("method".to_owned(), json!(method));
            entry.insert("timeout".to_owned(), json!(timeout));
            if let Some(object) = params.as_object() {
                for (key, value) in object {
                    if key != "_response_timeout" {
                        entry.insert(key.clone(), value.clone());
                    }
                }
            }
            cdp_log.borrow_mut().push(Value::Object(entry));
            match method {
                "Runtime.evaluate" => {
                    let hidden = cdp_state.borrow().hidden;
                    Ok(json!({ "result": { "value": if hidden { "hidden" } else { "visible" } } }))
                }
                "Target.activateTarget" => {
                    let mut state = cdp_state.borrow_mut();
                    if !state.activate_works {
                        return Err(CdpError::Rejected(
                            "Target.activateTarget wasn't found".to_owned(),
                        ));
                    }
                    state.hidden = false;
                    Ok(json!({}))
                }
                "Target.createTarget" => Ok(json!({ "targetId": "T2" })),
                "Target.attachToTarget" => Ok(json!({ "sessionId": "S2" })),
                "Page.navigate" => Ok(json!({})),
                "Page.captureScreenshot" => {
                    let format = params
                        .get("format")
                        .and_then(Value::as_str)
                        .unwrap_or("png");
                    if format == "png" && cdp_state.borrow().hidden {
                        return Err(CdpError::Timeout);
                    }
                    Ok(json!({ "data": image_data(format) }))
                }
                other => Err(CdpError::Rejected(format!("unexpected CDP method {other}"))),
            }
        });
        let send_state = Rc::clone(&state);
        let state_path = fixture.state_path.clone();
        let send = DaemonSend::new(move |request: &Value| -> CdpResult {
            let meta = request.get("meta").and_then(Value::as_str);
            let is_current = meta == Some("current_tab")
                || request.get("method").and_then(Value::as_str) == Some("Page.captureScreenshot");
            if is_current {
                send_state.borrow_mut().live = vec!["T1".to_owned(), "IMPLICIT".to_owned()];
                write_owner_state(
                    &state_path,
                    &json!({ "current": "IMPLICIT", "created": ["IMPLICIT"] }),
                    Some(&json!({ "current": "OTHER", "created": ["OTHER"] })),
                );
                return Ok(json!({ "targetId": "IMPLICIT", "url": "about:blank", "title": "" }));
            }
            if meta == Some("tabs") {
                let live = send_state.borrow().live.clone();
                return Ok(json!({
                    "tabs": live
                        .iter()
                        .map(|target| json!({ "targetId": target }))
                        .collect::<Vec<Value>>(),
                }));
            }
            if meta != Some("new_tab") {
                return Ok(json!({}));
            }
            let target = {
                let mut state = send_state.borrow_mut();
                let reuse = truthy(request.get("reuse"));
                let target = if reuse && !state.navigated {
                    "T1"
                } else {
                    "T2"
                };
                state.navigated = true;
                write_owner_state(
                    &state_path,
                    &json!({
                        "tabs": ["T1", "T2"],
                        "created": [target],
                        "current": target,
                    }),
                    None,
                );
                target
            };
            if truthy(request.get("lose_reply")) {
                return Err(CdpError::Timeout);
            }
            Ok(json!({ "target_id": target }))
        });
        (cdp, send, log)
    }

    fn write_owner_state(path: &Path, owner_record: &Value, sibling: Option<&Value>) {
        let mut root = Map::new();
        root.insert(TEST_OWNER.to_owned(), owner_record.clone());
        if let Some(sibling) = sibling {
            root.insert("sibling".to_owned(), sibling.clone());
        }
        std::fs::write(path, Value::Object(root).to_string()).unwrap();
    }

    fn image_data(format: &str) -> String {
        base64::engine::general_purpose::STANDARD.encode(format!("image:{format}"))
    }

    /// `browser_exec` on the local or cloud-provider route: the session record resolves the
    /// activation mode, `harness_command` builds the interpreter argv, and the port runs the
    /// harness's effect in place behind the lease fence.
    fn run_exec(
        fixture: &ExecFixture,
        run: &ExecRun,
        code: impl FnOnce(&HarnessHelpers) -> Value,
    ) -> (Value, Vec<Value>) {
        *fixture.daemon_kind.borrow_mut() = run.autospawn_daemon_kind.map(str::to_owned);
        let record = run.session.cloned().unwrap_or_else(|| SessionRecord {
            cdp_url: Some("ws://127.0.0.1:47000/devtools/browser/t".to_owned()),
            features: SessionFeatures {
                local: !run.cloud,
                ..SessionFeatures::default()
            },
            ..SessionRecord::default()
        });
        // The route browser_exec resolved decides the activation mode: a cloud provider's own
        // session always activates, the autospawn route asks the live daemon, and a local browser
        // only when the session record says it sits on the Bot Desktop.
        let activate = if run.autospawn_daemon_kind.is_some() {
            ActivationMode::IfCloud
        } else if run.cloud {
            ActivationMode::Always
        } else {
            mark_local_browser(&record)
                .activate
                .unwrap_or(ActivationMode::Never)
        };
        let shot = fixture.scratch.path().join("shot.png");
        let cmd = vec![
            "python".to_owned(),
            HARNESS_MODULE_ARGS[0].to_owned(),
            HARNESS_MODULE_ARGS[1].to_owned(),
        ];
        let argv = harness_command(&cmd, activate, None, &shot, fixture.home.path());
        assert_eq!(
            argv.len(),
            3,
            "the harness command replaces the module invocation"
        );
        let lease_file = lease_path(fixture.home.path());
        let (cdp, send, log) = fake_transport(fixture, run.activate_works);
        let current_tab = CurrentTab::new(
            || json!({ "targetId": "T1", "target_id": "T1", "url": "about:blank", "title": "" }),
        );
        let mut helpers = HarnessHelpers::new(
            TEST_OWNER,
            fixture.state_path.clone(),
            cdp,
            send,
            current_tab,
        );
        let result = run_fenced(&record, run.screen_up, &lease_file, || {
            // The last step before the harness starts, after run_fenced admitted the call.
            if run.takeover_before_harness {
                acquire_lease(&lease_file, VIEWER, "").unwrap();
            }
            let daemon_kind = Rc::clone(&fixture.daemon_kind);
            install(
                &mut helpers,
                activate,
                Some(&lease_file),
                Some(&fixture.created_log),
                Rc::new(move || Option::clone(&daemon_kind.borrow())),
            );
            code(&helpers)
        });
        (result, Vec::clone(&log.borrow()))
    }

    /// The installed helpers, without the session layer: the tracking tests drive the daemon
    /// transport directly, like the Python tests drive `h._send`.
    fn harness_with_install(
        fixture: &ExecFixture,
        activate: ActivationMode,
        activate_works: bool,
    ) -> (HarnessHelpers, Rc<RefCell<Vec<Value>>>) {
        let (cdp, send, log) = fake_transport(fixture, activate_works);
        let current_tab = CurrentTab::new(
            || json!({ "targetId": "T1", "target_id": "T1", "url": "about:blank", "title": "" }),
        );
        let mut helpers = HarnessHelpers::new(
            TEST_OWNER,
            fixture.state_path.clone(),
            cdp,
            send,
            current_tab,
        );
        let lease_file = lease_path(fixture.home.path());
        let daemon_kind = Rc::clone(&fixture.daemon_kind);
        install(
            &mut helpers,
            activate,
            Some(&lease_file),
            Some(&fixture.created_log),
            Rc::new(move || Option::clone(&daemon_kind.borrow())),
        );
        (helpers, log)
    }

    /// The record `browser.session` really creates; only the screen, the settings and the
    /// launches are faked (`tests/tools/test_browser_use_shot.py`'s `local_session`).
    fn local_session(
        display: &str,
        user_data_dir: &str,
        real_profile: bool,
        engine_lightpanda: bool,
        sandbox: bool,
    ) -> SessionRecord {
        let screen_up = !display.is_empty();
        create_local_session(
            &LocalSessionInput {
                cache_key: "t".to_owned(),
                allow_real_profile: true,
                real_profile_cdp: (real_profile.then(|| CDP.to_owned()), None),
                lightpanda_engine: engine_lightpanda,
                sandbox_placement: sandbox,
                user_data_dir: user_data_dir.to_owned(),
                screen_up,
                bot_desktop: bot_desktop_target(screen_up, "/bot/browser-profile", "chromium", &[]),
            },
            || Ok(CDP.to_owned()),
            |_key: &str, _args: &LaunchArgs| Ok(CDP.to_owned()),
            || {
                create_sandbox_session_record(
                    "sb-shared",
                    || Some((47_000, "/devtools/browser/t".to_owned())),
                    |port| port,
                )
            },
        )
        .unwrap()
    }

    fn helper_case(
        helper: TabHelper,
        shot: &Path,
    ) -> Box<dyn FnOnce(&HarnessHelpers) -> Value + '_> {
        match helper {
            TabHelper::GotoUrl => Box::new(|helpers: &HarnessHelpers| {
                helpers.goto_url("https://example.com/").unwrap();
                json!({ "success": true })
            }),
            TabHelper::NewTabUrl => Box::new(|helpers: &HarnessHelpers| {
                helpers.new_tab(Some("https://example.com/")).unwrap();
                json!({ "success": true })
            }),
            TabHelper::NewTab => Box::new(|helpers: &HarnessHelpers| {
                helpers.new_tab(None).unwrap();
                json!({ "success": true })
            }),
            TabHelper::Screenshot => Box::new(move |helpers: &HarnessHelpers| {
                helpers.capture_screenshot(Some(shot), false).unwrap();
                json!({ "success": true })
            }),
        }
    }

    fn called_methods(calls: &[Value]) -> Vec<&str> {
        calls
            .iter()
            .filter_map(|call| call.get("method").and_then(Value::as_str))
            .collect()
    }

    fn activations(calls: &[Value]) -> Vec<&str> {
        calls
            .iter()
            .filter(|call| {
                call.get("method").and_then(Value::as_str) == Some("Target.activateTarget")
            })
            .filter_map(|call| call.get("targetId").and_then(Value::as_str))
            .collect()
    }

    fn created_lines(path: &Path) -> Vec<String> {
        std::fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .map(str::to_owned)
            .collect()
    }

    #[test]
    fn the_launch_target_records_the_bot_desktop_and_a_pinned_profile() {
        let shared = bot_desktop_target(true, "/bot/browser-profile", "chromium", &[]);
        // The Bot Desktop profile is keyed by its dir, and the screen proves the desktop only
        // while no user_data_dir is pinned: the launch may attach to one the user already opened.
        let with_screen = launch_target("t", shared.clone(), "");
        assert!(with_screen.shared && with_screen.bot_desktop);
        assert_eq!(with_screen.launcher_key, "profile:/bot/browser-profile");
        assert_eq!(
            with_screen.launch_args.executable.as_deref(),
            Some("chromium")
        );
        let pinned = launch_target("t", shared.clone(), "/pinned");
        assert!(pinned.shared && !pinned.bot_desktop);
        let profile = launch_target("t", None, "/pinned");
        assert_eq!(profile.launcher_key, "profile:/pinned");
        assert!(profile.shared && !profile.bot_desktop);
        assert_eq!(profile.launch_args.ephemeral, Some(false));
        let throwaway = launch_target("t", None, "");
        assert_eq!(throwaway.launcher_key, "t");
        assert!(!throwaway.shared && !throwaway.bot_desktop);

        // A fresh launch is a throwaway profile even where a persistent one is configured.
        let fresh = create_chromium_session_record("t", true, shared, "/pinned", |_key, _args| {
            Ok(CDP.to_owned())
        })
        .unwrap();
        assert!(!fresh.bot_desktop && !fresh.shared_profile);
        assert!(fresh.features.local);

        // The Bot Desktop launch records itself on the session.
        let record = create_chromium_session_record(
            "t",
            false,
            bot_desktop_target(true, "/bot/browser-profile", "chromium", &[]),
            "",
            |key, args| {
                assert_eq!(key, "profile:/bot/browser-profile");
                assert_eq!(args.user_data_dir.as_deref(), Some("/bot/browser-profile"));
                Ok(CDP.to_owned())
            },
        )
        .unwrap();
        assert!(record.bot_desktop && record.shared_profile);
        assert!(record.session_name.starts_with("h_"));
        assert_eq!(record.cdp_url.as_deref(), Some(CDP));

        // A failed launch is refused with the launcher's error or the default message.
        let failed = create_chromium_session_record("t", false, None, "", |_key, _args| Err(None));
        assert_eq!(
            failed.unwrap_err(),
            "the local browser could not be started"
        );
        let failed_with_reason =
            create_chromium_session_record("t", false, None, "", |_key, _args| {
                Err(Some("no chromium".to_owned()))
            });
        assert_eq!(failed_with_reason.unwrap_err(), "no chromium");
    }

    #[test]
    fn a_local_session_records_which_browser_sits_on_the_bot_desktop() {
        // Host Chromium on the Bot Desktop screen: the shared profile IS the Bot Desktop's.
        let host = local_session(":37", "", false, false, false);
        assert!(host.bot_desktop && host.shared_profile && host.features.local);
        // The sandbox browser runs on the Bot Desktop screen too.
        let sandbox = local_session(":37", "", false, false, true);
        assert!(sandbox.bot_desktop && sandbox.features.sandbox);
        // A pinned user_data_dir proves nothing: the launch may attach to a Chromium the user
        // opened on their own screen.
        let pinned = local_session(":37", "/pinned", false, false, false);
        assert!(!pinned.bot_desktop && pinned.shared_profile);
        // A throwaway browser and the engines that never share the screen stay off it.
        let throwaway = local_session("", "", false, false, false);
        assert!(!throwaway.bot_desktop && !throwaway.shared_profile);
        let real_profile = local_session(":37", "", true, false, false);
        assert!(!real_profile.bot_desktop && real_profile.features.real_profile);
        let lightpanda = local_session(":37", "", false, true, false);
        assert!(!lightpanda.bot_desktop && lightpanda.features.lightpanda);

        // The marks browser_exec exports follow the record: only the Bot Desktop browser
        // activates, and only it is reported as the Bot Desktop's engine.
        assert_eq!(
            mark_local_browser(&host).activate,
            Some(ActivationMode::BotDesktop)
        );
        assert_eq!(mark_local_browser(&pinned).activate, None);
        assert_eq!(mark_local_browser(&throwaway).activate, None);
        assert_eq!(mark_local_browser(&real_profile).activate, None);
        assert_eq!(mark_local_browser(&lightpanda).activate, None);
        assert_eq!(mark_local_browser(&host).engine, "local");
        assert_eq!(mark_local_browser(&lightpanda).engine, "lightpanda");
        assert!(mark_local_browser(&throwaway).private);
        assert!(!mark_local_browser(&host).private);
    }

    #[test]
    fn a_jpeg_fallback_to_a_png_path_is_re_encoded() {
        let directory = tempfile::tempdir().unwrap();
        let png_path = directory.path().join("shot.png");
        let upper_path = directory.path().join("shot.PNG");
        let jpg_path = directory.path().join("shot.jpg");
        assert_eq!(
            write_shot(b"png-bytes", &png_path, "png").unwrap(),
            ShotWrite::Raw
        );
        assert_eq!(
            write_shot(b"jpeg-bytes", &png_path, "jpeg").unwrap(),
            ShotWrite::ReencodePng
        );
        assert_eq!(
            write_shot(b"jpeg-bytes", &upper_path, "jpeg").unwrap(),
            ShotWrite::ReencodePng
        );
        assert_eq!(
            write_shot(b"jpeg-bytes", &jpg_path, "jpeg").unwrap(),
            ShotWrite::Raw
        );
        assert_eq!(std::fs::read(&png_path).unwrap(), b"jpeg-bytes");
        assert_eq!(std::fs::read(&upper_path).unwrap(), b"jpeg-bytes");
        assert_eq!(std::fs::read(&jpg_path).unwrap(), b"jpeg-bytes");
    }

    #[test]
    fn the_harness_command_threads_the_lease_and_keeps_other_commands() {
        let home = tempfile::tempdir().unwrap();
        let cmd = vec![
            "python".to_owned(),
            HARNESS_MODULE_ARGS[0].to_owned(),
            HARNESS_MODULE_ARGS[1].to_owned(),
        ];
        let shot = home.path().join("browser_use_shot.py");
        let other = vec!["python".to_owned(), "-c".to_owned(), "print(1)".to_owned()];

        // A non-harness invocation is passed through untouched.
        assert_eq!(
            harness_command(&other, ActivationMode::Always, None, &shot, home.path()),
            other
        );

        let plain = harness_command(&cmd, ActivationMode::Always, None, &shot, home.path());
        assert_eq!(plain.len(), 3);
        assert_eq!(plain[0], "python");
        assert_eq!(plain[1], "-c");
        let source = &plain[2];
        assert!(source.contains("launcher.run(*"), "{source}");
        assert!(source.contains("'always'"), "{source}");
        assert!(source.contains("None"), "{source}");

        // The bot-desktop mode threads the calling profile's lease path, made absolute and
        // spelled as the Python literal the generated source carries, separators included.
        let fenced = harness_command(&cmd, ActivationMode::BotDesktop, None, &shot, home.path());
        let lease = lease_path(home.path());
        assert!(
            fenced[2].contains(&py_str(&lease.to_string_lossy())),
            "{}",
            fenced[2]
        );

        // The approved workspace digests reach the source as literals too.
        let pins = Pins::from([(".env".to_owned(), Some("digest".to_owned()))]);
        let pinned = harness_command(
            &cmd,
            ActivationMode::Always,
            Some(&pins),
            &shot,
            home.path(),
        );
        assert!(pinned[2].contains("'.env'"), "{}", pinned[2]);
        assert!(pinned[2].contains("'digest'"), "{}", pinned[2]);
    }

    #[test]
    fn the_harness_reads_the_lease_as_hermes_does() {
        let home = tempfile::tempdir().unwrap();
        let path = lease_path(home.path());
        // No file yet: the agent holds, and Hermes agrees.
        assert!(agent_has_screen(Some(&path)));
        assert!(!human_holds(&path));
        acquire_lease(&path, VIEWER, "").unwrap();
        assert_ne!(
            agent_has_screen(Some(&path)),
            human_holds(&path),
            "{}",
            path.display()
        );
        release_lease(&path, Some(VIEWER)).unwrap();
        assert_ne!(
            agent_has_screen(Some(&path)),
            human_holds(&path),
            "{}",
            path.display()
        );
        for corrupt in ["{", "[]", "{}"] {
            std::fs::write(&path, corrupt).unwrap();
            assert_ne!(
                agent_has_screen(Some(&path)),
                human_holds(&path),
                "{corrupt}"
            );
        }
        assert!(
            !agent_has_screen(Some(home.path())),
            "unreadable counts as taken"
        );
        assert!(!agent_has_screen(None));
    }

    #[test]
    fn a_call_that_starts_while_a_human_holds_is_refused() {
        let home = tempfile::tempdir().unwrap();
        let lease_file = lease_path(home.path());
        acquire_lease(&lease_file, VIEWER, "").unwrap();
        let record = SessionRecord {
            features: SessionFeatures {
                local: true,
                ..SessionFeatures::default()
            },
            ..SessionRecord::default()
        };
        let result = run_fenced(&record, false, &lease_file, || json!({ "success": true }));
        assert_eq!(
            result.get("code").and_then(Value::as_str),
            Some("human_has_control"),
            "{result:?}"
        );
        // The screen being gone does not lift the fence while a human holds.
        let fenced_by_lease_only =
            run_fenced(&record, false, &lease_file, || json!({ "ran": true }));
        assert_eq!(
            fenced_by_lease_only.get("code").and_then(Value::as_str),
            Some("human_has_control")
        );
        // Cloud and user-supplied CDP sessions are another browser: no fence.
        let passed_through = run_fenced(
            &SessionRecord::default(),
            true,
            &lease_file,
            || json!({ "ran": true }),
        );
        assert_eq!(passed_through.get("ran"), Some(&json!(true)));
    }

    #[test]
    fn a_hidden_tab_screenshot_on_the_users_chrome_never_switches_their_tab() {
        // A pathlib.Path on the jpeg fallback behaves like the string form; the port only has
        // paths, so the parametrization collapses.
        let fixture = ExecFixture::new();
        let shot = fixture.scratch.path().join("shot.png");
        let (result, calls) =
            run_exec(&fixture, &ExecRun::default(), |helpers: &HarnessHelpers| {
                helpers.capture_screenshot(Some(&shot), false).unwrap();
                json!({ "success": true })
            });

        assert!(
            result.get("success").and_then(Value::as_bool) == Some(true),
            "{result:?}"
        );
        // The user's visible tab stays put: one bounded png, then jpeg, no activation.
        assert!(
            !calls
                .iter()
                .any(|call| call.get("method").and_then(Value::as_str)
                    == Some("Target.activateTarget")),
            "{calls:?}"
        );
        let shots: Vec<&Value> = calls
            .iter()
            .filter(|call| {
                call.get("method").and_then(Value::as_str) == Some("Page.captureScreenshot")
            })
            .collect();
        let formats: Vec<&str> = shots
            .iter()
            .filter_map(|shot| shot.get("format").and_then(Value::as_str))
            .collect();
        assert_eq!(formats, ["png", "jpeg"], "{calls:?}");
        let timeout = shots[0]
            .get("timeout")
            .and_then(Value::as_f64)
            .unwrap_or(f64::NAN);
        assert!(timeout <= 10.0, "{calls:?}");
        // The path says .png, so the jpeg fallback is re-encoded before the write; the port
        // records the decision (see `write_shot`) and stores the captured bytes.
        assert_eq!(std::fs::read(&shot).unwrap(), b"image:jpeg");
    }

    #[test]
    fn a_hidden_tab_screenshot_on_a_cloud_browser_is_brought_to_front() {
        for activate_works in [true, false] {
            let fixture = ExecFixture::new();
            let shot = fixture.scratch.path().join("shot.png");
            let (result, calls) = run_exec(
                &fixture,
                &ExecRun {
                    activate_works,
                    cloud: true,
                    ..ExecRun::default()
                },
                |helpers: &HarnessHelpers| {
                    helpers.capture_screenshot(Some(&shot), false).unwrap();
                    json!({ "success": true })
                },
            );

            assert!(
                result.get("success").and_then(Value::as_bool) == Some(true),
                "{result:?}"
            );
            let shots: Vec<&Value> = calls
                .iter()
                .filter(|call| {
                    call.get("method").and_then(Value::as_str) == Some("Page.captureScreenshot")
                })
                .collect();
            assert_eq!(
                shots[0].get("format").and_then(Value::as_str),
                Some("png"),
                "{calls:?}"
            );
            let activation = calls.iter().position(|call| {
                call.get("method").and_then(Value::as_str) == Some("Target.activateTarget")
            });
            let first_shot = calls.iter().position(|call| {
                call.get("method").and_then(Value::as_str) == Some("Page.captureScreenshot")
            });
            assert!(activation.is_some() && activation < first_shot, "{calls:?}");
            if activate_works {
                // The tab was brought to the front, so png answered first time.
                assert_eq!(shots.len(), 1, "{calls:?}");
                assert_eq!(std::fs::read(&shot).unwrap(), b"image:png");
            } else {
                // png never comes for a hidden tab: one bounded png, then jpeg.
                let formats: Vec<&str> = shots
                    .iter()
                    .filter_map(|shot| shot.get("format").and_then(Value::as_str))
                    .collect();
                assert_eq!(formats, ["png", "jpeg"], "{calls:?}");
            }
        }
    }

    #[test]
    fn a_new_tab_is_brought_to_front_only_on_a_cloud_browser() {
        for cloud in [true, false] {
            let fixture = ExecFixture::new();
            let (result, calls) = run_exec(
                &fixture,
                &ExecRun {
                    cloud,
                    ..ExecRun::default()
                },
                |helpers: &HarnessHelpers| {
                    let target = helpers.new_tab(None).unwrap();
                    json!({
                        "success": true,
                        "output": format!("TAB {}", target.as_str().unwrap_or_default()),
                    })
                },
            );

            assert!(
                result.get("success").and_then(Value::as_bool) == Some(true),
                "{result:?}"
            );
            assert_eq!(
                result.get("output").and_then(Value::as_str),
                Some("TAB T2"),
                "{result:?}"
            );
            // Nobody watches a cloud browser; on the user's own Chrome the visible tab stays put.
            let brought = activations(&calls);
            if cloud {
                assert_eq!(brought, ["T2"], "{calls:?}");
            } else {
                assert!(brought.is_empty(), "{calls:?}");
            }
        }
    }

    #[test]
    fn a_new_tab_tracks_creation_but_not_reuse_of_a_users_blank_tab() {
        let fixture = ExecFixture::new();
        let (helpers, _log) = harness_with_install(&fixture, ActivationMode::Never, true);
        assert_eq!(
            helpers.new_tab(Some("about:blank#first")).unwrap(),
            json!("T1")
        );
        assert_eq!(
            helpers.new_tab(Some("about:blank#second")).unwrap(),
            json!("T2")
        );
        // The user's own blank tab was reused, not created; the second tab was.
        assert_eq!(created_lines(&fixture.created_log), ["T2"]);
    }

    #[test]
    fn implicit_creation_is_attributed_once_to_the_requesting_owner() {
        for (name, request) in [
            ("current_tab", json!({ "meta": "current_tab" })),
            ("capture", json!({ "method": "Page.captureScreenshot" })),
        ] {
            let fixture = ExecFixture::new();
            let (helpers, _log) = harness_with_install(&fixture, ActivationMode::Never, true);
            write_owner_state(
                &fixture.state_path,
                &json!({ "current": "CLOSED", "created": ["CLOSED"] }),
                None,
            );
            helpers.send_request(&request).unwrap();
            helpers.send_request(&request).unwrap();
            assert_eq!(created_lines(&fixture.created_log), ["IMPLICIT"], "{name}");
        }
    }

    #[test]
    fn creation_recovered_after_reply_loss_preserves_timeout() {
        let fixture = ExecFixture::new();
        let (helpers, _log) = harness_with_install(&fixture, ActivationMode::Never, true);
        let reply =
            helpers.send_request(&json!({ "meta": "new_tab", "reuse": false, "lose_reply": true }));
        assert_eq!(reply, Err(CdpError::Timeout));
        // Even a failed navigation can leave a new tab behind: the diff against the owners
        // snapshot attributes it.
        assert_eq!(created_lines(&fixture.created_log), ["T2"]);
    }

    #[test]
    fn a_cloud_new_tab_survives_a_provider_rejecting_activation() {
        let fixture = ExecFixture::new();
        let (result, calls) = run_exec(
            &fixture,
            &ExecRun {
                activate_works: false,
                cloud: true,
                ..ExecRun::default()
            },
            |helpers: &HarnessHelpers| {
                let target = helpers.new_tab(None).unwrap();
                json!({
                    "success": true,
                    "output": format!("TAB {}", target.as_str().unwrap_or_default()),
                })
            },
        );

        assert!(
            result.get("success").and_then(Value::as_bool) == Some(true),
            "{result:?}"
        );
        assert_eq!(
            result.get("output").and_then(Value::as_str),
            Some("TAB T2"),
            "{result:?}"
        );
        assert_eq!(activations(&calls), ["T2"], "{calls:?}");
    }

    #[test]
    fn the_autospawn_route_activates_only_when_the_harness_actually_reached_cloud() {
        // BU_AUTOSPAWN attaches to a local Chrome that is already listening instead of
        // provisioning a cloud browser: the configured cloud intent says nothing about which
        // browser the daemon is driving.
        for (daemon_kind, expected) in [("local", Vec::<&str>::new()), ("cloud", vec!["T1", "T2"])]
        {
            let fixture = ExecFixture::new();
            let shot = fixture.scratch.path().join("shot.png");
            let (result, calls) = run_exec(
                &fixture,
                &ExecRun {
                    activate_works: true,
                    autospawn_daemon_kind: Some(daemon_kind),
                    ..ExecRun::default()
                },
                |helpers: &HarnessHelpers| {
                    helpers.capture_screenshot(Some(&shot), false).unwrap();
                    let target = helpers.new_tab(None).unwrap();
                    json!({
                        "success": true,
                        "output": format!("TAB {}", target.as_str().unwrap_or_default()),
                    })
                },
            );

            assert!(
                result.get("success").and_then(Value::as_bool) == Some(true),
                "{result:?}"
            );
            assert_eq!(activations(&calls), expected, "{daemon_kind}: {calls:?}");
        }
    }

    #[test]
    fn the_bot_desktop_shows_the_agents_tab() {
        // Regression for #146783: the agent worked in a background tab while the screen showed
        // about:blank. Host and sandbox sessions alike.
        for sandbox in [false, true] {
            for (helper, methods, tab) in [
                (
                    TabHelper::GotoUrl,
                    vec!["Page.navigate", "Target.activateTarget"],
                    "T1",
                ),
                (
                    TabHelper::NewTabUrl,
                    vec!["Page.navigate", "Target.activateTarget"],
                    "T1",
                ),
                (TabHelper::NewTab, vec!["Target.activateTarget"], "T2"),
                (
                    TabHelper::Screenshot,
                    vec![
                        "Runtime.evaluate",
                        "Target.activateTarget",
                        "Page.captureScreenshot",
                    ],
                    "T1",
                ),
            ] {
                let fixture = ExecFixture::new();
                let session = local_session(":37", "", false, false, sandbox);
                assert!(session.shared_profile, "{sandbox}");
                let shot = fixture.scratch.path().join("shot.png");
                let (result, calls) = run_exec(
                    &fixture,
                    &ExecRun {
                        activate_works: true,
                        session: Some(&session),
                        screen_up: true,
                        ..ExecRun::default()
                    },
                    helper_case(helper, &shot),
                );

                assert!(
                    result.get("success").and_then(Value::as_bool) == Some(true),
                    "{result:?}"
                );
                assert_eq!(called_methods(&calls), methods, "{sandbox} {helper:?}");
                assert_eq!(activations(&calls), [tab], "{sandbox} {helper:?}");
            }
        }
    }

    #[test]
    fn a_takeover_during_the_call_keeps_the_persons_tab() {
        // The person may be typing a password on another tab: the running call works on, in the
        // background, and the fence voids the result.
        for sandbox in [false, true] {
            for (helper, methods, _tab) in [
                (
                    TabHelper::GotoUrl,
                    vec!["Page.navigate", "Target.activateTarget"],
                    "T1",
                ),
                (
                    TabHelper::NewTabUrl,
                    vec!["Page.navigate", "Target.activateTarget"],
                    "T1",
                ),
                (TabHelper::NewTab, vec!["Target.activateTarget"], "T2"),
                (
                    TabHelper::Screenshot,
                    vec![
                        "Runtime.evaluate",
                        "Target.activateTarget",
                        "Page.captureScreenshot",
                    ],
                    "T1",
                ),
            ] {
                let fixture = ExecFixture::new();
                let session = local_session(":37", "", false, false, sandbox);
                let shot = fixture.scratch.path().join("shot.png");
                let (result, calls) = run_exec(
                    &fixture,
                    &ExecRun {
                        activate_works: true,
                        session: Some(&session),
                        screen_up: true,
                        takeover_before_harness: true,
                        ..ExecRun::default()
                    },
                    helper_case(helper, &shot),
                );

                assert_eq!(
                    result.get("code").and_then(Value::as_str),
                    Some("human_has_control"),
                    "{result:?}"
                );
                let expected: BTreeSet<&str> = methods
                    .into_iter()
                    .filter(|method| *method != "Target.activateTarget")
                    .collect();
                let called: BTreeSet<&str> = called_methods(&calls).into_iter().collect();
                assert_eq!(called, expected, "{sandbox} {helper:?}");
            }
        }
    }

    #[test]
    fn a_browser_not_known_to_be_on_the_bot_desktop_keeps_its_visible_tab() {
        for (name, display, user_data_dir, real_profile, engine_lightpanda) in [
            ("throwaway", "", "", false, false),
            ("pinned", "", "/pinned", false, false),
            ("pinned-with-screen", ":37", "/pinned", false, false),
            ("real-profile", ":37", "", true, false),
            ("lightpanda", ":37", "", false, true),
        ] {
            let fixture = ExecFixture::new();
            let session = local_session(
                display,
                user_data_dir,
                real_profile,
                engine_lightpanda,
                false,
            );
            // A Bot Desktop that starts after the browser did does not move the browser onto it.
            let (result, calls) = run_exec(
                &fixture,
                &ExecRun {
                    activate_works: true,
                    session: Some(&session),
                    screen_up: true,
                    ..ExecRun::default()
                },
                |helpers: &HarnessHelpers| {
                    helpers.goto_url("https://example.com/").unwrap();
                    helpers.new_tab(Some("https://example.com/")).unwrap();
                    helpers.new_tab(None).unwrap();
                    json!({ "success": true })
                },
            );

            assert!(
                result.get("success").and_then(Value::as_bool) == Some(true),
                "{name}: {result:?}"
            );
            assert_eq!(
                called_methods(&calls),
                ["Page.navigate", "Page.navigate"],
                "{name}: {calls:?}"
            );
        }
    }

    #[test]
    fn cloud_goto_url_does_not_activate_and_a_new_tab_does_once() {
        let fixture = ExecFixture::new();
        let (result, calls) = run_exec(
            &fixture,
            &ExecRun {
                activate_works: true,
                cloud: true,
                ..ExecRun::default()
            },
            |helpers: &HarnessHelpers| {
                helpers.goto_url("https://example.com/").unwrap();
                helpers.new_tab(Some("https://example.com/")).unwrap();
                json!({ "success": true })
            },
        );

        assert!(
            result.get("success").and_then(Value::as_bool) == Some(true),
            "{result:?}"
        );
        assert_eq!(
            called_methods(&calls),
            ["Page.navigate", "Page.navigate", "Target.activateTarget"],
            "{calls:?}"
        );
    }

    #[test]
    fn the_scoped_model_key_names_only_plugin_image_backends() {
        // The in-tree FAL / managed image rows and every video backend resolve the shared key.
        assert_eq!(scoped_model_key("image_gen", "fal"), None);
        assert_eq!(scoped_model_key("image_gen", "nous"), None);
        assert_eq!(
            scoped_model_key("image_gen", "openai").as_deref(),
            Some("openai")
        );
        assert_eq!(scoped_model_key("video_gen", "openai"), None);
        assert_eq!(scoped_model_key("web", "openai"), None);
    }

    #[test]
    fn get_toolset_models_returns_current_none_for_inactive_provider() {
        let rows = [
            json!({ "name": "OpenAI Codex", "image_gen_plugin_name": "openai_codex" }),
            json!({ "name": "OpenRouter", "image_gen_plugin_name": "openrouter" }),
        ];
        let codex_catalog = json!({ "chatgpt-image-2": { "display": "ChatGPT Image 2" } });
        let openrouter_catalog = json!({
            "openai/gpt-5.4-image-2": { "display": "OpenAI: GPT-5.4 Image 2" },
            "google/gemini-3-pro-image": { "display": "Google: Gemini 3 Pro Image" },
        });
        let config = json!({
            "image_gen": {
                "provider": "openai_codex",
                "model": "chatgpt-image-2",
                "use_gateway": false,
            },
        });

        let find = |_name: &str, _config: &Value, provider: Option<&str>| -> Option<Value> {
            rows.iter()
                .find(|row| row.get("name").and_then(Value::as_str) == provider)
                .or_else(|| rows.first())
                .cloned()
        };
        let catalog = |_name: &str, plugin: &str, _config: &Value| -> (Value, Option<String>) {
            match plugin {
                "openai_codex" => (codex_catalog.clone(), Some("chatgpt-image-2".to_owned())),
                "openrouter" => (
                    openrouter_catalog.clone(),
                    Some("openai/gpt-5.4-image-2".to_owned()),
                ),
                _ => (json!({}), None),
            }
        };
        let load = || config.clone();
        let save = |_config: &Value| {};
        let scope = || {};
        let allowed = || {};
        let env = ToolsetRouterEnv {
            load_config: &load,
            save_config: &save,
            config_write_scope: &scope,
            config_write_allowed: &allowed,
            find_provider_row: &find,
            toolset_model_catalog: &catalog,
        };

        let inactive = get_toolset_models("image_gen", Some("OpenRouter"), &env);
        let active = get_toolset_models("image_gen", Some("OpenAI Codex"), &env);

        assert_eq!(inactive.get("current"), Some(&Value::Null));
        assert_eq!(
            inactive.get("default").and_then(Value::as_str),
            Some("openai/gpt-5.4-image-2")
        );
        assert_eq!(
            active.get("current").and_then(Value::as_str),
            Some("chatgpt-image-2")
        );
        assert_eq!(
            active.get("default").and_then(Value::as_str),
            Some("chatgpt-image-2")
        );
    }

    #[test]
    fn get_toolset_models_reports_the_provider_scoped_override_as_current() {
        let config = json!({
            "image_gen": {
                "provider": "openai",
                "model": "gpt-image-2-medium",
                "openai": { "model": "gpt-image-2-high" },
            },
        });
        let row = json!({ "name": "Openai", "image_gen_plugin_name": "openai" });
        let catalog = json!({
            "gpt-image-2-low": { "display": "GPT Image 2 (Low)" },
            "gpt-image-2-medium": { "display": "GPT Image 2 (Medium)" },
            "gpt-image-2-high": { "display": "GPT Image 2 (High)" },
        });

        let find = |_name: &str, _config: &Value, _provider: Option<&str>| -> Option<Value> {
            Some(row.clone())
        };
        let catalog_fn = |_name: &str, _plugin: &str, _config: &Value| -> (Value, Option<String>) {
            (catalog.clone(), Some("gpt-image-2-medium".to_owned()))
        };
        let load = || config.clone();
        let save = |_config: &Value| {};
        let scope = || {};
        let allowed = || {};
        let env = ToolsetRouterEnv {
            load_config: &load,
            save_config: &save,
            config_write_scope: &scope,
            config_write_allowed: &allowed,
            find_provider_row: &find,
            toolset_model_catalog: &catalog_fn,
        };

        let payload = get_toolset_models("image_gen", None, &env);

        // plugins/image_gen/_common.resolve_static_model reads image_gen.<provider>.model first.
        assert_eq!(
            payload.get("current").and_then(Value::as_str),
            Some("gpt-image-2-high")
        );
    }

    #[test]
    fn select_toolset_model_updates_a_scoped_override_only_when_one_exists() {
        let catalog = json!({
            "gpt-image-2-low": { "display": "GPT Image 2 (Low)" },
            "gpt-image-2-medium": { "display": "GPT Image 2 (Medium)" },
            "gpt-image-2-high": { "display": "GPT Image 2 (High)" },
        });
        let row = json!({ "name": "Openai", "image_gen_plugin_name": "openai" });
        let saved: Rc<RefCell<Vec<Value>>> = Rc::new(RefCell::new(Vec::new()));
        let writer = Rc::clone(&saved);
        let save = move |config: &Value| {
            writer.borrow_mut().push(config.clone());
        };
        let scope = || {};
        let allowed = || {};
        let find = |_name: &str, _config: &Value, _provider: Option<&str>| -> Option<Value> {
            Some(row.clone())
        };
        let catalog_fn = |_name: &str, _plugin: &str, _config: &Value| -> (Value, Option<String>) {
            (catalog.clone(), Some("gpt-image-2-medium".to_owned()))
        };

        let scoped = json!({
            "image_gen": {
                "provider": "openai",
                "model": "gpt-image-2-medium",
                "openai": { "model": "gpt-image-2-medium", "base_url": "http://gw/v1" },
            },
        });
        let unscoped = json!({
            "image_gen": { "provider": "openai", "model": "gpt-image-2-medium" },
        });
        for config in [scoped, unscoped] {
            let load = || config.clone();
            let env = ToolsetRouterEnv {
                load_config: &load,
                save_config: &save,
                config_write_scope: &scope,
                config_write_allowed: &allowed,
                find_provider_row: &find,
                toolset_model_catalog: &catalog_fn,
            };
            let reply = select_toolset_model("image_gen", "gpt-image-2-high", None, &env).unwrap();
            assert_eq!(reply.get("plugin").and_then(Value::as_str), Some("openai"));
            let written = saved.borrow().last().cloned().unwrap();
            assert_eq!(
                written
                    .get("image_gen")
                    .and_then(|section| section.get("model"))
                    .and_then(Value::as_str),
                Some("gpt-image-2-high")
            );
        }

        // An existing scoped pin is refreshed in place; none is created where there was none.
        let scoped_section = saved.borrow()[0].get("image_gen").cloned().unwrap();
        assert_eq!(
            scoped_section.get("openai"),
            Some(&json!({ "model": "gpt-image-2-high", "base_url": "http://gw/v1" }))
        );
        let unscoped_section = saved.borrow()[1].get("image_gen").cloned().unwrap();
        assert_eq!(unscoped_section.get("openai"), None);
    }

    #[test]
    fn a_platform_entry_declares_card_metadata_and_env_value_rules() {
        let entry = PlatformEntry {
            name: "cardtest".to_owned(),
            label: "Card Test".to_owned(),
            required_env: vec!["CARDTEST_TOKEN".to_owned(), "CARDTEST_HOST".to_owned()],
            install_hint: "pip install cardtest".to_owned(),
            dashboard_label: Some("Card Test (beta)".to_owned()),
            dashboard_description: "Talk to Hermes over Card Test.".to_owned(),
            docs_url: Some("https://example.invalid/cardtest".to_owned()),
            dashboard_env_vars: vec!["CARDTEST_TOKEN".to_owned()],
            dashboard_required_env: Some(vec!["CARDTEST_TOKEN".to_owned()]),
            env_value_rules: BTreeMap::from([(
                "CARDTEST_TOKEN".to_owned(),
                EnvValueRule {
                    accepts: |value: &str| value.starts_with("ct-"),
                    detail: "must start with ct-",
                },
            )]),
        };
        let env_table = BTreeMap::new();
        let card = build_catalog_entry("cardtest", &entry, &env_table, &["CARDTEST_"]);

        assert_eq!(
            card.get("name").and_then(Value::as_str),
            Some("Card Test (beta)")
        );
        assert_eq!(
            card.get("description").and_then(Value::as_str),
            Some("Talk to Hermes over Card Test.")
        );
        assert_eq!(
            card.get("docs_url").and_then(Value::as_str),
            Some("https://example.invalid/cardtest")
        );
        assert_eq!(
            card.get("env_vars")
                .and_then(Value::as_array)
                .map(Vec::as_slice),
            Some(&[json!("CARDTEST_TOKEN")][..])
        );
        assert_eq!(
            card.get("required_env")
                .and_then(Value::as_array)
                .map(Vec::as_slice),
            Some(&[json!("CARDTEST_TOKEN")][..])
        );

        let rules = env_value_rules(Some(&entry), BTreeMap::new);
        validate_messaging_env_value(&rules, "CARDTEST_TOKEN", "ct-123").unwrap();
        let refusal = validate_messaging_env_value(&rules, "CARDTEST_TOKEN", "nope").unwrap_err();
        assert_eq!(refusal.status, 400);
        assert_eq!(refusal.detail, "must start with ct-");

        // Without a registry entry the bundled dashboard card answers, read from its file.
        let fallback = env_value_rules(None, || {
            BTreeMap::from([(
                "CARDTEST_TOKEN".to_owned(),
                EnvValueRule {
                    accepts: |value: &str| value.starts_with("ct-"),
                    detail: "must start with ct-",
                },
            )])
        });
        assert!(fallback.contains_key("CARDTEST_TOKEN"));
    }

    #[test]
    fn the_sms_card_offers_the_twilio_webhook_url_and_requires_the_phone_number() {
        // The bundled SMS plugin's own manifest and PlatformEntry must reach the card: SMS
        // refuses to start without SMS_WEBHOOK_URL (unless signature checking is off) and without
        // the phone number, yet the card offered neither field nor accepted the URL on save
        // (#175898).
        let entry = sms_platform_entry();
        let mut env_table = manifest_env_info(SMS_MANIFEST_LABEL, &SMS_REQUIRES_ENV);
        env_table.extend(manifest_env_info(SMS_MANIFEST_LABEL, &SMS_OPTIONAL_ENV));
        let card = build_catalog_entry("sms", &entry, &env_table, &["SMS_", "TWILIO_"]);
        let env_vars: Vec<&str> = card
            .get("env_vars")
            .and_then(Value::as_array)
            .map_or_default(|keys| keys.iter().filter_map(Value::as_str).collect());
        assert!(env_vars.contains(&"SMS_WEBHOOK_URL"), "{env_vars:?}");
        assert!(env_vars.contains(&"TWILIO_PHONE_NUMBER"), "{env_vars:?}");

        let fields: BTreeMap<String, Value> =
            platform_env_fields(&card, &env_table, &BTreeMap::new(), &BTreeSet::new())
                .into_iter()
                .filter_map(|field| {
                    let key = field.get("key").and_then(Value::as_str)?.to_owned();
                    Some((key, field))
                })
                .collect();
        let webhook = &fields["SMS_WEBHOOK_URL"];
        assert_eq!(webhook.get("is_password"), Some(&json!(false)));
        assert_ne!(
            webhook
                .get("prompt")
                .and_then(Value::as_str)
                .unwrap_or_default(),
            ""
        );
        assert_eq!(
            fields["TWILIO_PHONE_NUMBER"].get("required"),
            Some(&json!(true))
        );
        // SMS_INSECURE_NO_SIGNATURE setups legitimately have no URL, so it must stay saveable
        // empty.
        assert_eq!(webhook.get("required"), Some(&json!(false)));

        let url = "https://example.com/webhooks/twilio";
        let saved: Rc<RefCell<BTreeMap<String, String>>> = Rc::new(RefCell::new(BTreeMap::new()));
        let writer = Rc::clone(&saved);
        let reply = update_messaging_platform_env(
            &card,
            &BTreeMap::new(),
            &MessagingEnvUpdate {
                env: BTreeMap::from([("SMS_WEBHOOK_URL".to_owned(), url.to_owned())]),
                clear_env: Vec::new(),
            },
            &|_key: &str, _action: &str| {},
            |_key: &str| {},
            |key: &str, value: &str| {
                writer.borrow_mut().insert(key.to_owned(), value.to_owned());
            },
        )
        .unwrap();
        assert_eq!(reply.get("ok"), Some(&json!(true)));
        assert_eq!(
            saved.borrow().get("SMS_WEBHOOK_URL").map(String::as_str),
            Some(url)
        );

        // A key the card does not offer is refused before any write.
        let refused = update_messaging_platform_env(
            &card,
            &BTreeMap::new(),
            &MessagingEnvUpdate {
                env: BTreeMap::from([("SMS_HOME_CHANNEL".to_owned(), "1".to_owned())]),
                clear_env: Vec::new(),
            },
            &|_key: &str, _action: &str| {},
            |_key: &str| {},
            |_key: &str, _value: &str| {},
        )
        .unwrap_err();
        assert_eq!(refused.status, 400);
        assert!(
            refused.detail.contains("not configurable"),
            "{}",
            refused.detail
        );
    }
}
