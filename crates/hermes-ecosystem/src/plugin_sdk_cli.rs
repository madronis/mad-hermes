//! Caller-terminal CLI bindings, alias ownership, and optional-provider activation.
//!
//! Older command descriptors stay non-terminal by default. [`CliCommandHandle`]
//! owns its primary registration and every accepted alias; replacement and drop
//! are generation-fenced so stale handles cannot delete a newer command.

use std::collections::{BTreeMap, BTreeSet};
use std::io::IsTerminal;
use std::process::{Command, Stdio};
#[cfg(any(unix, test))]
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use hermes_core::{HermesError, HermesResult};
use url::Url;

/// Largest input any hosted read accepts.
pub const MAX_CLI_READ_BYTES: usize = 1_048_576;

/// Style of one immediate CLI output line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliStyle {
    /// Informational detail.
    Info,
    /// A completed action.
    Success,
    /// Nonfatal concern.
    Warning,
    /// Error detail.
    Error,
    /// Section heading.
    Header,
}

/// A terminal supplied by the command's original caller, not the plugin worker.
pub trait CallerTerminal: Send + Sync {
    /// Whether a person can answer on both input and output.
    fn interactive(&self) -> bool;
    /// Emit one line now with a host style.
    fn echo(&self, text: &str, style: Option<CliStyle>) -> HermesResult<()>;
    /// Read to the input boundary, honoring the caller's cancellation contract.
    fn read_input(&self, raw: bool, max_bytes: usize) -> HermesResult<String>;
    /// Open a local graphical web page, returning whether it opened.
    fn open_browser(&self, url: &str) -> bool;
}

/// Command context carrying no direct dependency on the host CLI process.
pub struct CliContext {
    /// Plugin identity.
    pub plugin_id: String,
    terminal: Option<Arc<dyn CallerTerminal>>,
}

impl CliContext {
    /// Build a context. `None` preserves older platforms and test hosts.
    pub fn new(plugin_id: impl Into<String>, terminal: Option<Arc<dyn CallerTerminal>>) -> Self {
        Self {
            plugin_id: plugin_id.into(),
            terminal,
        }
    }

    /// Whether a person can answer at the caller's terminal.
    pub fn interactive(&self) -> bool {
        self.terminal
            .as_ref()
            .is_some_and(|terminal| terminal.interactive())
    }

    /// Emit now rather than waiting for the handler's return value.
    pub fn echo(&self, text: &str, style: Option<CliStyle>) -> HermesResult<()> {
        if let Some(terminal) = &self.terminal {
            terminal.echo(text, style)
        } else {
            Ok(())
        }
    }

    /// Read piped or typed input with a positive, bounded UTF-8 byte limit.
    pub fn read_input(&self, raw: bool, max_bytes: usize) -> HermesResult<String> {
        validate_read_limit(max_bytes)?;
        let Some(terminal) = &self.terminal else {
            return Err(HermesError::Conflict(
                "this command has no terminal input to read".to_owned(),
            ));
        };
        terminal.read_input(raw, max_bytes)
    }

    /// Open only a shell-safe `http` or `https` page at an interactive caller.
    pub fn open_browser(&self, url: &str) -> bool {
        self.interactive()
            && safe_browser_url(url).is_some()
            && self
                .terminal
                .as_ref()
                .is_some_and(|terminal| terminal.open_browser(url))
    }
}

/// Validate the byte limit at both the plugin and calling-process boundaries.
pub fn validate_read_limit(max_bytes: usize) -> HermesResult<()> {
    if !(1..=MAX_CLI_READ_BYTES).contains(&max_bytes) {
        return Err(HermesError::Validation(format!(
            "max_bytes must be between 1 and {MAX_CLI_READ_BYTES}"
        )));
    }
    Ok(())
}

/// Read a finite stream by bytes, refusing excess as soon as it arrives.
///
/// No partial text is returned after an input error or limit breach. In
/// particular, a multi-byte character counts by its encoded size and an open
/// writer cannot turn an over-limit prefix into a seemingly complete answer.
pub fn read_bounded_input(
    reader: &mut dyn std::io::Read,
    max_bytes: usize,
    interrupted: &AtomicBool,
) -> HermesResult<String> {
    validate_read_limit(max_bytes)?;
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        if interrupted.load(Ordering::Acquire) {
            return Ok(String::new());
        }
        let read = reader.read(&mut buffer).map_err(|_| {
            HermesError::Io(std::io::Error::other(
                "terminal input failed before its end",
            ))
        })?;
        if read == 0 {
            break;
        }
        if bytes.len().saturating_add(read) > max_bytes {
            return Err(HermesError::Validation(format!(
                "input is longer than {max_bytes} bytes"
            )));
        }
        bytes.extend_from_slice(buffer.get(..read).unwrap_or_default());
    }
    if interrupted.load(Ordering::Acquire) {
        return Ok(String::new());
    }
    String::from_utf8(bytes)
        .map_err(|_| HermesError::Validation("terminal input is not valid UTF-8".to_owned()))
}

/// Read and restore shared terminal modes for a raw paste.
#[derive(Debug, Default)]
struct RestorationState {
    controllers: BTreeMap<u64, Arc<dyn TerminalModeController>>,
    #[cfg(any(unix, test))]
    ending: bool,
}

/// Every raw read registered by one host process.
#[derive(Debug)]
pub struct TerminalRestorationRegistry {
    #[cfg(any(unix, test))]
    next_id: AtomicU64,
    state: Mutex<RestorationState>,
}

impl TerminalRestorationRegistry {
    const fn new() -> Self {
        Self {
            #[cfg(any(unix, test))]
            next_id: AtomicU64::new(1),
            state: Mutex::new(RestorationState {
                controllers: BTreeMap::new(),
                #[cfg(any(unix, test))]
                ending: false,
            }),
        }
    }

    #[cfg(any(unix, test))]
    fn register(
        self: &Arc<Self>,
        controller: Arc<dyn TerminalModeController>,
    ) -> HermesResult<RawReadGuard> {
        let id = self.next_id.fetch_add(1, Ordering::AcqRel);
        {
            let mut state = self.state.lock().map_err(|_| {
                HermesError::Protocol("the terminal restoration registry is poisoned".to_owned())
            })?;
            if state.ending {
                drop(state);
                controller.restore()?;
                return Err(HermesError::Cancelled("this command has ended".to_owned()));
            }
            state.controllers.insert(id, controller.clone());
        }
        Ok(RawReadGuard {
            id,
            registry: Arc::clone(self),
            controller,
            active: true,
        })
    }

    /// Restore every changed terminal, including one still held by a reader thread.
    pub fn restore_all(&self) -> HermesResult<()> {
        let controllers = {
            let mut state = self.state.lock().map_err(|_| {
                HermesError::Protocol("the terminal restoration registry is poisoned".to_owned())
            })?;
            #[cfg(any(unix, test))]
            {
                state.ending = true;
            }
            let controllers = state.controllers.values().cloned().collect::<Vec<_>>();
            state.controllers.clear();
            controllers
        };
        let mut failed = false;
        for controller in controllers {
            failed |= controller.restore().is_err();
        }
        if failed {
            return Err(HermesError::Tool(
                "one or more terminal mode restores failed".to_owned(),
            ));
        }
        Ok(())
    }

    /// Begin a fresh invocation without revoking any old controller's closed mark.
    pub fn begin(&self) -> HermesResult<()> {
        #[cfg(any(unix, test))]
        let mut state = self.state.lock().map_err(|_| {
            HermesError::Protocol("the terminal restoration registry is poisoned".to_owned())
        })?;
        #[cfg(not(any(unix, test)))]
        let _state = self.state.lock().map_err(|_| {
            HermesError::Protocol("the terminal restoration registry is poisoned".to_owned())
        })?;
        #[cfg(any(unix, test))]
        {
            state.ending = false;
        }
        Ok(())
    }
}

static RESTORATIONS: LazyLock<Arc<TerminalRestorationRegistry>> =
    LazyLock::new(|| Arc::new(TerminalRestorationRegistry::new()));

/// Process-wide raw-mode registry used by the native caller terminal.
pub fn terminal_restorations() -> Arc<TerminalRestorationRegistry> {
    Arc::clone(&RESTORATIONS)
}

trait TerminalModeController: Send + Sync + fmt::Debug {
    fn restore(&self) -> HermesResult<()>;
    #[cfg(any(unix, test))]
    fn is_restored(&self) -> bool;
}

use std::fmt;

#[cfg(any(unix, test))]
struct RawReadGuard {
    id: u64,
    registry: Arc<TerminalRestorationRegistry>,
    controller: Arc<dyn TerminalModeController>,
    active: bool,
}

#[cfg(any(unix, test))]
impl RawReadGuard {
    fn release(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        if let Ok(mut state) = self.registry.state.lock() {
            state.controllers.remove(&self.id);
        }
        let _ = self.controller.restore();
    }
}

#[cfg(any(unix, test))]
impl Drop for RawReadGuard {
    fn drop(&mut self) {
        self.release();
    }
}

#[cfg(unix)]
#[derive(Debug)]
struct SttyModeController {
    saved: String,
    restored: AtomicBool,
}

#[cfg(unix)]
impl SttyModeController {
    fn enable() -> HermesResult<Arc<Self>> {
        let saved = run_stty(&["-g"], true)?;
        let controller = Arc::new(Self {
            saved,
            restored: AtomicBool::new(false),
        });
        if let Err(error) = run_stty(&["-icanon", "-echo", "min", "0", "time", "1"], false) {
            let _ = controller.restore();
            return Err(error);
        }
        Ok(controller)
    }
}

#[cfg(unix)]
impl TerminalModeController for SttyModeController {
    fn restore(&self) -> HermesResult<()> {
        if self.restored.swap(true, Ordering::AcqRel) {
            return Ok(());
        }
        run_stty(&[self.saved.as_str()], false)?;
        Ok(())
    }

    fn is_restored(&self) -> bool {
        self.restored.load(Ordering::Acquire)
    }
}

#[cfg(unix)]
fn run_stty(arguments: &[&str], capture: bool) -> HermesResult<String> {
    let output = Command::new("stty")
        .args(arguments)
        .stdin(Stdio::inherit())
        .stdout(if capture {
            Stdio::piped()
        } else {
            Stdio::null()
        })
        .stderr(Stdio::null())
        .output()
        .map_err(|_| HermesError::Tool("the terminal mode tool is unavailable".to_owned()))?;
    if !output.status.success() {
        return Err(HermesError::Tool(
            "the caller's terminal modes could not be changed".to_owned(),
        ));
    }
    let saved = String::from_utf8(output.stdout)
        .map_err(|_| HermesError::Protocol("terminal modes are not text".to_owned()))?;
    if capture && saved.trim().is_empty() {
        return Err(HermesError::Protocol(
            "terminal modes could not be read".to_owned(),
        ));
    }
    Ok(saved.trim().to_owned())
}

#[cfg(any(unix, test))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RawReadiness {
    Ready,
    Idle,
}

#[cfg(any(unix, test))]
fn read_raw_stream(
    reader: &mut dyn std::io::Read,
    max_bytes: usize,
    mut restored: impl FnMut() -> bool,
    mut readiness: impl FnMut() -> HermesResult<RawReadiness>,
) -> HermesResult<String> {
    let mut result = Vec::new();
    let mut over_limit = false;
    let mut buffer = [0_u8; 4096];
    loop {
        if restored() {
            return Ok(String::new());
        }
        match readiness()? {
            RawReadiness::Ready => {}
            RawReadiness::Idle => continue,
        }
        let read = match reader.read(&mut buffer) {
            Ok(read) => read,
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => {
                return Err(HermesError::Tool(
                    "raw terminal input ended with an error".to_owned(),
                ));
            }
        };
        if read == 0 {
            break;
        }
        let mut finished = false;
        for byte in buffer.get(..read).unwrap_or_default() {
            if *byte == 0x04 {
                finished = true;
                break;
            }
            if !over_limit {
                let byte = if *byte == b'\r' { b'\n' } else { *byte };
                result.push(byte);
                if result.len() > max_bytes {
                    result.truncate(max_bytes.saturating_add(1));
                    over_limit = true;
                }
            }
        }
        if finished {
            break;
        }
    }
    if over_limit {
        return Err(HermesError::Validation(format!(
            "input is longer than {max_bytes} bytes"
        )));
    }
    Ok(String::from_utf8_lossy(&result).into_owned())
}

#[cfg(unix)]
fn classify_poll_events(
    events: rustix::event::PollFlags,
    fionread_fallback: impl FnOnce() -> HermesResult<RawReadiness>,
) -> HermesResult<RawReadiness> {
    use rustix::event::PollFlags;

    if events.intersects(PollFlags::IN | PollFlags::HUP) {
        Ok(RawReadiness::Ready)
    } else if events.contains(PollFlags::ERR) {
        Err(HermesError::Tool(
            "raw terminal input ended with an error".to_owned(),
        ))
    } else if events.contains(PollFlags::NVAL) {
        fionread_fallback()
    } else {
        Ok(RawReadiness::Idle)
    }
}

#[cfg(unix)]
fn stdin_readiness() -> HermesResult<RawReadiness> {
    use rustix::event::{PollFd, PollFlags, Timespec, poll};

    let stdin = std::io::stdin();
    let mut descriptor = PollFd::new(&stdin, PollFlags::IN);
    let timeout = Timespec {
        tv_sec: 0,
        tv_nsec: 100_000_000,
    };
    match poll(std::slice::from_mut(&mut descriptor), Some(&timeout)) {
        Ok(0) | Err(rustix::io::Errno::INTR) => Ok(RawReadiness::Idle),
        Ok(_) => classify_poll_events(descriptor.revents(), || {
            match rustix::io::ioctl_fionread(&stdin) {
                Ok(bytes) if bytes > 0 => Ok(RawReadiness::Ready),
                Ok(_) => {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    Ok(RawReadiness::Idle)
                }
                Err(_) => Err(HermesError::Tool(
                    "raw terminal input ended with an error".to_owned(),
                )),
            }
        }),
        Err(_) => Err(HermesError::Tool(
            "raw terminal input could not wait for input".to_owned(),
        )),
    }
}

/// Native access to the caller's standard streams and graphical browser.
#[derive(Debug, Clone, Copy, Default)]
pub struct NativeCallerTerminal;

impl NativeCallerTerminal {
    fn read_raw(max_bytes: usize) -> HermesResult<String> {
        #[cfg(not(unix))]
        {
            let _ = max_bytes;
            Err(HermesError::Security(
                "raw POSIX terminal input is unsupported on this platform".to_owned(),
            ))
        }
        #[cfg(unix)]
        {
            let controller = SttyModeController::enable()?;
            let guard = terminal_restorations().register(controller.clone())?;
            let mut stdin = std::io::stdin().lock();
            let answer = read_raw_stream(
                &mut stdin,
                max_bytes,
                || controller.is_restored(),
                stdin_readiness,
            );
            drop(guard);
            answer
        }
    }
}

impl CallerTerminal for NativeCallerTerminal {
    fn interactive(&self) -> bool {
        std::io::stdin().is_terminal() && std::io::stdout().is_terminal()
    }

    fn echo(&self, text: &str, _style: Option<CliStyle>) -> HermesResult<()> {
        use std::io::Write as _;

        let mut output = std::io::stdout().lock();
        writeln!(output, "{text}")
            .and_then(|()| output.flush())
            .map_err(HermesError::Io)
    }

    fn read_input(&self, raw: bool, max_bytes: usize) -> HermesResult<String> {
        validate_read_limit(max_bytes)?;
        if raw && std::io::stdin().is_terminal() {
            return Self::read_raw(max_bytes);
        }
        read_bounded_input(
            &mut std::io::stdin().lock(),
            max_bytes,
            &AtomicBool::new(false),
        )
    }

    fn open_browser(&self, url: &str) -> bool {
        let Some(url) = safe_browser_url(url) else {
            return false;
        };
        if !self.interactive() || browser_is_unavailable() {
            return false;
        }
        #[cfg(target_os = "macos")]
        let mut command = {
            let mut command = Command::new("open");
            command.arg(url.as_str());
            command
        };
        #[cfg(windows)]
        let mut command = {
            let mut command = Command::new("cmd");
            command.args(["/C", "start", "", url.as_str()]);
            command
        };
        #[cfg(all(unix, not(target_os = "macos")))]
        let mut command = {
            let mut command = Command::new("xdg-open");
            command.arg(url.as_str());
            command
        };
        command
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()
            .is_ok_and(|status| status.success())
    }
}

/// Parse an address without accepting spaces, controls, non-web schemes, or missing hosts.
pub fn safe_web_url(raw: &str) -> Option<Url> {
    if raw.is_empty()
        || !raw.is_ascii()
        || !raw
            .chars()
            .all(|character| !character.is_control() && !character.is_whitespace())
    {
        return None;
    }
    let parsed = Url::parse(raw).ok()?;
    if !matches!(parsed.scheme(), "http" | "https")
        || parsed.host().is_none()
        || !parsed.username().is_empty()
        || parsed.password().is_some()
    {
        return None;
    }
    Some(parsed)
}

fn safe_browser_url(raw: &str) -> Option<Url> {
    safe_web_url(raw).filter(is_safe_browser_launch_url)
}

fn is_safe_browser_launch_url(url: &Url) -> bool {
    !url.as_str().chars().any(|character| {
        matches!(
            character,
            '&' | '|' | '<' | '>' | '^' | '%' | '(' | ')' | '"' | '`' | ';' | '!'
        )
    })
}

fn browser_is_unavailable() -> bool {
    let remote = [
        "SSH_CONNECTION",
        "SSH_CLIENT",
        "SSH_TTY",
        "CODESPACES",
        "VSCODE_REMOTE",
    ]
    .into_iter()
    .any(|key| std::env::var_os(key).is_some());
    if remote {
        return true;
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        std::env::var_os("DISPLAY").is_none() && std::env::var_os("WAYLAND_DISPLAY").is_none()
    }
    #[cfg(not(all(unix, not(target_os = "macos"))))]
    {
        false
    }
}

/// Run one action with unconditional terminal restoration after return or error.
pub fn run_cli_action<T>(action: impl FnOnce() -> HermesResult<T>) -> HermesResult<T> {
    struct Finish(Arc<TerminalRestorationRegistry>);
    impl Drop for Finish {
        fn drop(&mut self) {
            let _ = self.0.restore_all();
        }
    }

    let registry = terminal_restorations();
    registry.begin()?;
    let finish = Finish(registry.clone());
    let answer = action();
    let restored = registry.restore_all();
    drop(finish);
    match (answer, restored) {
        (Ok(_), Err(error)) => Err(error),
        (answer, _) => answer,
    }
}

/// One CLI command registration and its accepted aliases.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CommandEntry {
    id: u64,
    plugin: String,
    command: String,
    alias_of: Option<String>,
}

#[derive(Debug, Default)]
struct AliasState {
    next_id: u64,
    entries: BTreeMap<String, CommandEntry>,
}

/// Thread-safe top-level command ownership.
#[derive(Debug, Default)]
pub struct CliAliasRegistry {
    reserved: BTreeSet<String>,
    state: Mutex<AliasState>,
}

impl CliAliasRegistry {
    /// Reserve every built-in top-level command and `pm` before plugin discovery.
    pub fn new(reserved: impl IntoIterator<Item = String>) -> Self {
        Self {
            reserved: reserved.into_iter().collect(),
            state: Mutex::new(AliasState {
                next_id: 1,
                entries: BTreeMap::new(),
            }),
        }
    }

    /// Register a primary command and every unclaimed alias.
    ///
    /// Reserved commands, another plugin's commands or aliases, and active primary
    /// commands are conflict errors. Only a same-plugin alias may be promoted to a
    /// primary command; conflicting aliases are skipped with a warning.
    pub fn register(
        self: &Arc<Self>,
        plugin: &str,
        command: &str,
        aliases: &[String],
    ) -> HermesResult<CliCommandHandle> {
        if self.reserved.contains(command) {
            return Err(HermesError::Conflict(format!(
                "plugin {plugin}: command {command} is reserved by Hermes"
            )));
        }
        let mut state = self
            .state
            .lock()
            .map_err(|_| HermesError::Protocol("the CLI alias registry is poisoned".to_owned()))?;
        if let Some(held) = state.entries.get(command) {
            if held.plugin != plugin {
                return Err(HermesError::Conflict(format!(
                    "plugin {plugin}: command {command} belongs to plugin {}",
                    held.plugin
                )));
            }
            if held.alias_of.is_none() {
                return Err(HermesError::Conflict(format!(
                    "plugin {plugin}: command {command} is already registered"
                )));
            }
        }
        let primary_id = next_registration_id(&mut state)?;
        let primary_previous_alias = state
            .entries
            .get(command)
            .and_then(|entry| entry.alias_of.clone());
        state.entries.insert(
            command.to_owned(),
            CommandEntry {
                id: primary_id,
                plugin: plugin.to_owned(),
                command: command.to_owned(),
                alias_of: None,
            },
        );
        let mut warnings = Vec::new();
        let mut ids = vec![primary_id];
        let mut accepted_aliases = Vec::new();
        for alias in aliases {
            let conflict = if self.reserved.contains(alias) {
                Some("Hermes".to_owned())
            } else if let Some(held) = state.entries.get(alias) {
                if held.plugin != plugin {
                    Some(format!("plugin {}", held.plugin))
                } else if held.alias_of.as_deref() == Some(command) {
                    None
                } else {
                    let runs = held.alias_of.as_deref().unwrap_or(alias);
                    Some(format!("this plugin's command {runs}"))
                }
            } else {
                None
            };
            if let Some(owner) = conflict {
                warnings.push(format!(
                    "plugin {plugin}: skipped alias {alias} of hermes {command}; it belongs to {owner}"
                ));
                continue;
            }
            let id = next_registration_id(&mut state)?;
            state.entries.insert(
                alias.clone(),
                CommandEntry {
                    id,
                    plugin: plugin.to_owned(),
                    command: alias.clone(),
                    alias_of: Some(command.to_owned()),
                },
            );
            ids.push(id);
            accepted_aliases.push(alias.clone());
        }
        if let Some(previous) = primary_previous_alias {
            warnings.push(format!(
                "hermes {command} now runs plugin {plugin}; it was an alias of hermes {previous}"
            ));
        }
        Ok(CliCommandHandle {
            registry: Arc::clone(self),
            command: command.to_owned(),
            aliases: accepted_aliases,
            ids,
            warnings,
            active: true,
        })
    }

    /// Resolve one word, returning its canonical command and owner.
    pub fn resolve(&self, name: &str) -> Option<(String, String)> {
        let state = self.state.lock().ok()?;
        let entry = state.entries.get(name)?;
        Some((
            entry
                .alias_of
                .clone()
                .unwrap_or_else(|| entry.command.clone()),
            entry.plugin.clone(),
        ))
    }

    /// Names currently registered, sorted for deterministic assertions.
    pub fn names(&self) -> Vec<String> {
        self.state
            .lock()
            .map_or_default(|state| state.entries.keys().cloned().collect())
    }
}

fn next_registration_id(state: &mut AliasState) -> HermesResult<u64> {
    let id = state.next_id;
    state.next_id = state.next_id.checked_add(1).ok_or_else(|| {
        HermesError::Conflict("the CLI command registration counter is exhausted".to_owned())
    })?;
    Ok(id)
}

/// RAII ownership of one top-level command and all aliases accepted with it.
#[derive(Debug)]
pub struct CliCommandHandle {
    registry: Arc<CliAliasRegistry>,
    command: String,
    aliases: Vec<String>,
    ids: Vec<u64>,
    warnings: Vec<String>,
    active: bool,
}

impl CliCommandHandle {
    /// Alias conflicts recorded without failing an otherwise valid command.
    pub fn warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Release aliases in reverse order, then the primary command, exactly once.
    pub fn dispose(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let Ok(mut state) = self.registry.state.lock() else {
            return;
        };
        for (word, id) in self
            .aliases
            .iter()
            .rev()
            .zip(self.ids.get(1..).unwrap_or_default().iter().rev())
        {
            if state.entries.get(word).is_some_and(|entry| entry.id == *id) {
                state.entries.remove(word);
            }
        }
        if let Some(id) = self.ids.first()
            && state
                .entries
                .get(&self.command)
                .is_some_and(|entry| entry.id == *id)
        {
            state.entries.remove(&self.command);
        }
    }
}

impl Drop for CliCommandHandle {
    fn drop(&mut self) {
        self.dispose();
    }
}

/// A provider registration refusal Hermes may skip only when explicitly optional.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderBindError {
    /// Install source or isolation policy refused a valid provider.
    Refused(String),
    /// This host cannot serve that provider kind.
    Unsupported(String),
    /// A malformed declaration must fail the whole load.
    Declaration(String),
    /// The provider factory itself failed and must never be skipped.
    Factory(String),
}

/// Result of one provider declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProviderBindOutcome {
    /// Provider was registered.
    Registered,
    /// An optional provider was refused and skipped.
    SkippedOptional {
        /// Warning the host should log without stopping the rest of the plugin.
        warning: String,
    },
}

/// Provider registry with narrowly scoped optional-refusal semantics.
#[derive(Debug, Default)]
pub struct ProviderRegistry {
    names: BTreeSet<String>,
}

impl ProviderRegistry {
    /// Register `name`, skipping only a refused optional provider.
    pub fn bind(
        &mut self,
        name: &str,
        optional: bool,
        register: impl FnOnce() -> Result<(), ProviderBindError>,
    ) -> HermesResult<ProviderBindOutcome> {
        if self.names.contains(name) {
            let error =
                ProviderBindError::Refused(format!("registration refused for provider {name}"));
            return Self::finish(name, optional, Err(error));
        }
        let answer = register().map(|()| {
            self.names.insert(name.to_owned());
        });
        Self::finish(name, optional, answer)
    }

    fn finish(
        name: &str,
        optional: bool,
        answer: Result<(), ProviderBindError>,
    ) -> HermesResult<ProviderBindOutcome> {
        match answer {
            Ok(()) => Ok(ProviderBindOutcome::Registered),
            Err(ProviderBindError::Refused(message) | ProviderBindError::Unsupported(message))
                if optional =>
            {
                Ok(ProviderBindOutcome::SkippedOptional {
                    warning: format!("plugin loads without optional provider {name}: {message}"),
                })
            }
            Err(ProviderBindError::Refused(message) | ProviderBindError::Unsupported(message)) => {
                Err(HermesError::Security(message))
            }
            Err(ProviderBindError::Declaration(message)) => Err(HermesError::Validation(message)),
            Err(ProviderBindError::Factory(message)) => Err(HermesError::Tool(message)),
        }
    }

    /// Registered provider names.
    pub fn names(&self) -> &BTreeSet<String> {
        &self.names
    }
}

/// Whether one option spelling is invalid or reserved by the host parser.
pub fn validate_cli_alias(name: &str) -> HermesResult<()> {
    let long = name.strip_prefix("--").is_some_and(|name| {
        !name.is_empty()
            && name.chars().all(|character| {
                character.is_ascii_alphanumeric() || matches!(character, '_' | '-')
            })
            && name.starts_with(|character: char| character.is_ascii_alphabetic())
    });
    let short = name.len() == 2
        && name.starts_with('-')
        && name.as_bytes().get(1).is_some_and(u8::is_ascii_alphabetic);
    if !long && !short {
        return Err(HermesError::Validation(format!(
            "invalid CLI option alias: {name}"
        )));
    }
    if matches!(
        name,
        "-h" | "-p" | "-c" | "-r" | "--help" | "--profile" | "--continue" | "--resume"
    ) {
        return Err(HermesError::Validation(format!(
            "Hermes reads {name} itself; choose another alias"
        )));
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use std::io::{Cursor, Error as IoError};

    use super::*;

    #[derive(Debug, Default)]
    struct MemoryTerminal {
        tty: bool,
        lines: Mutex<Vec<(String, Option<CliStyle>)>>,
        input: Mutex<String>,
    }

    impl CallerTerminal for MemoryTerminal {
        fn interactive(&self) -> bool {
            self.tty
        }

        fn echo(&self, text: &str, style: Option<CliStyle>) -> HermesResult<()> {
            self.lines.lock().unwrap().push((text.to_owned(), style));
            Ok(())
        }

        fn read_input(&self, _raw: bool, _max_bytes: usize) -> HermesResult<String> {
            Ok(self.input.lock().unwrap().clone())
        }

        fn open_browser(&self, url: &str) -> bool {
            safe_web_url(url).is_some()
        }
    }

    #[test]
    fn bounded_input_counts_utf8_and_refuses_before_writer_eof() {
        struct Cut;
        impl std::io::Read for Cut {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                buffer[..4].copy_from_slice(b"part");
                Err(IoError::new(std::io::ErrorKind::ConnectionReset, "cut"))
            }
        }

        let mut cursor = Cursor::new("éé".as_bytes());
        assert_eq!(
            read_bounded_input(&mut cursor, 4, &AtomicBool::new(false)).unwrap(),
            "éé"
        );
        let mut too_long = Cursor::new("éé".as_bytes());
        assert!(read_bounded_input(&mut too_long, 3, &AtomicBool::new(false)).is_err());
        let mut multi = Cursor::new("😀😀é".as_bytes());
        assert_eq!(
            read_bounded_input(&mut multi, 10, &AtomicBool::new(false)).unwrap(),
            "😀😀é"
        );
        assert!(read_bounded_input(&mut Cut, 20, &AtomicBool::new(false)).is_err());
        for max in [0, MAX_CLI_READ_BYTES + 1] {
            assert!(validate_read_limit(max).is_err());
        }
        assert_eq!(
            read_bounded_input(&mut Cursor::new(b"abc"), 1_048_576, &AtomicBool::new(true))
                .unwrap(),
            ""
        );
    }

    #[test]
    fn raw_input_ends_on_clean_eof_without_another_read() {
        struct EofReader {
            reads: usize,
        }

        impl std::io::Read for EofReader {
            fn read(&mut self, _buffer: &mut [u8]) -> std::io::Result<usize> {
                assert_eq!(self.reads, 0, "EOF must not be read twice");
                self.reads = 1;
                Ok(0)
            }
        }

        let mut reader = EofReader { reads: 0 };
        let waits = std::cell::Cell::new(0_u32);
        let answer = read_raw_stream(
            &mut reader,
            16,
            || false,
            || {
                assert_eq!(waits.get(), 0, "the read loop must not spin after EOF");
                waits.set(1);
                Ok(RawReadiness::Ready)
            },
        )
        .unwrap();
        assert_eq!(answer, "");
        assert_eq!(reader.reads, 1, "EOF is terminal, not a retry condition");
        assert_eq!(waits.get(), 1, "the loop does not spin after EOF");
    }

    #[cfg(unix)]
    #[test]
    fn raw_input_drains_hup_trailing_bytes_before_eof() {
        use rustix::event::PollFlags;

        let mut reader = Cursor::new(b"tail");
        let waits = std::cell::Cell::new(0_u32);
        let answer = read_raw_stream(
            &mut reader,
            16,
            || false,
            || {
                let wait = waits.get();
                assert!(wait < 2, "EOF must stop the readiness loop");
                waits.set(wait + 1);
                classify_poll_events(PollFlags::HUP, || panic!("HUP must not use fallback"))
            },
        )
        .unwrap();
        assert_eq!(answer, "tail");
        assert_eq!(waits.get(), 2);
    }

    #[test]
    fn raw_input_waits_after_idle_and_stops_at_end_of_transmission() {
        let mut reader = Cursor::new(b"ready\x04ignored");
        let waits = std::cell::Cell::new(0_u32);
        let answer = read_raw_stream(
            &mut reader,
            16,
            || false,
            || {
                let wait = waits.get();
                waits.set(wait + 1);
                match wait {
                    0 => Ok(RawReadiness::Idle),
                    1 => Ok(RawReadiness::Ready),
                    _ => panic!("end of transmission must stop the readiness loop"),
                }
            },
        )
        .unwrap();
        assert_eq!(answer, "ready");
        assert_eq!(waits.get(), 2);
    }

    #[test]
    fn raw_input_retries_interrupted_reads_and_rechecks_restoration() {
        struct InterruptedReader {
            reads: usize,
        }

        impl std::io::Read for InterruptedReader {
            fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
                self.reads += 1;
                match self.reads {
                    1 => Err(IoError::new(std::io::ErrorKind::Interrupted, "retry")),
                    2 => {
                        buffer[..3].copy_from_slice(b"ok\x04");
                        Ok(3)
                    }
                    _ => panic!("end of transmission must stop reads"),
                }
            }
        }

        let restorations = std::cell::Cell::new(0_u32);
        let mut reader = InterruptedReader { reads: 0 };
        let answer = read_raw_stream(
            &mut reader,
            16,
            || {
                restorations.set(restorations.get() + 1);
                false
            },
            || Ok(RawReadiness::Ready),
        )
        .unwrap();
        assert_eq!(answer, "ok");
        assert_eq!(reader.reads, 2);
        assert_eq!(restorations.get(), 2);
    }

    #[test]
    fn raw_input_returns_empty_when_terminal_is_restored() {
        let answer = read_raw_stream(
            &mut Cursor::new(b"ignored"),
            16,
            || true,
            || panic!("restoration must bypass readiness"),
        )
        .unwrap();
        assert_eq!(answer, "");
    }

    #[test]
    fn raw_input_propagates_readiness_errors() {
        let error = read_raw_stream(
            &mut Cursor::new(b"ignored"),
            16,
            || false,
            || Err(HermesError::Tool("readiness failed".to_owned())),
        )
        .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Tool(message) if message == "readiness failed"
        ));
    }

    #[cfg(unix)]
    #[test]
    fn poll_events_preserve_buffered_input_and_report_errors() {
        use rustix::event::PollFlags;

        for events in [
            PollFlags::IN,
            PollFlags::HUP,
            PollFlags::IN | PollFlags::ERR,
            PollFlags::HUP | PollFlags::ERR,
        ] {
            assert_eq!(
                classify_poll_events(events, || panic!("fallback must not run")).unwrap(),
                RawReadiness::Ready
            );
        }
        for events in [PollFlags::ERR, PollFlags::ERR | PollFlags::NVAL] {
            let error =
                classify_poll_events(events, || panic!("fallback must not run")).unwrap_err();
            assert!(matches!(
                error,
                HermesError::Tool(message)
                    if message == "raw terminal input ended with an error"
            ));
        }
        assert_eq!(
            classify_poll_events(PollFlags::empty(), || panic!("fallback must not run")).unwrap(),
            RawReadiness::Idle
        );
    }

    #[cfg(unix)]
    #[test]
    fn invalid_descriptors_use_the_fionread_fallback() {
        use rustix::event::PollFlags;

        for expected in [RawReadiness::Ready, RawReadiness::Idle] {
            assert_eq!(
                classify_poll_events(PollFlags::NVAL, || Ok(expected)).unwrap(),
                expected
            );
        }
        let error = classify_poll_events(PollFlags::NVAL, || {
            Err(HermesError::Tool("fionread failed".to_owned()))
        })
        .unwrap_err();
        assert!(matches!(
            error,
            HermesError::Tool(message) if message == "fionread failed"
        ));
    }

    #[test]
    fn browser_launch_rejects_command_shell_metacharacters() {
        for url in [
            "https://example.com/auth?a=1&calc.exe",
            "https://example.com/%PATH%",
            "https://example.com/a|b",
            "https://example.com/a^b",
            "https://example.com/a<b",
            "https://example.com/a>b",
            "https://example.com/(a)",
        ] {
            assert!(safe_browser_url(url).is_none(), "{url}");
        }
        assert!(safe_browser_url("https://example.com/login").is_some());
        assert!(safe_web_url("https://example.com/search?a=1&b=2").is_some());
        assert!(safe_web_url("https://example.com/a%20b").is_some());
    }

    #[test]
    fn context_uses_the_callers_terminal_and_safe_urls() {
        let terminal = Arc::new(MemoryTerminal {
            tty: true,
            ..MemoryTerminal::default()
        });
        let context = CliContext::new("desk", Some(terminal.clone()));
        assert!(context.interactive());
        context.echo("done", Some(CliStyle::Success)).unwrap();
        assert!(context.open_browser("https://example.com/doc"));
        for url in [
            "file:///etc/passwd",
            "javascript:alert(1)",
            "https://a b",
            "https://user:pw@example.com",
        ] {
            assert!(!context.open_browser(url), "{url}");
        }
        assert_eq!(
            terminal.lines.lock().unwrap().as_slice(),
            &[("done".to_owned(), Some(CliStyle::Success))]
        );
        let old = CliContext::new("desk", None);
        assert!(!old.interactive());
        assert!(old.read_input(false, 1).is_err());
        assert!(!old.open_browser("https://example.com"));
    }

    #[test]
    fn aliases_free_in_reverse_order_and_never_delete_replacements() {
        let registry = Arc::new(CliAliasRegistry::new(["chat".to_owned(), "pm".to_owned()]));
        let mut first = registry
            .register("desk", "desk", &["d".to_owned(), "chat".to_owned()])
            .unwrap();
        assert_eq!(registry.names(), vec!["d", "desk"]);
        assert_eq!(first.warnings().len(), 1);
        let other = registry
            .register("other", "door", &["d".to_owned()])
            .unwrap();
        assert_eq!(other.warnings().len(), 1);
        assert_eq!(
            registry.resolve("d"),
            Some(("desk".to_owned(), "desk".to_owned()))
        );
        let replacement = registry.register("desk", "d", &[]).unwrap();
        assert!(
            replacement
                .warnings()
                .iter()
                .any(|warning| warning.contains("was an alias of hermes desk"))
        );
        assert_eq!(
            registry.resolve("d"),
            Some(("d".to_owned(), "desk".to_owned()))
        );
        first.dispose();
        assert_eq!(
            registry.resolve("d"),
            Some(("d".to_owned(), "desk".to_owned()))
        );
        drop(replacement);
        drop(other);
        assert_eq!(registry.names(), Vec::<String>::new());
    }

    #[test]
    fn same_plugin_aliases_never_override_its_commands() {
        let registry = Arc::new(CliAliasRegistry::new(Vec::<String>::new()));
        let taken = registry.register("desk", "taken", &[]).unwrap();
        let command = registry
            .register("desk", "desk", &["taken".to_owned(), "d".to_owned()])
            .unwrap();
        assert!(
            command
                .warnings()
                .iter()
                .any(|warning| warning.contains("this plugin's command taken"))
        );
        assert_eq!(registry.names(), vec!["d", "desk", "taken"]);
        let primary_conflict = registry
            .register("desk", "desk", &["d".to_owned()])
            .unwrap_err();
        assert!(matches!(primary_conflict, HermesError::Conflict(_)));
        assert_eq!(
            registry.resolve("desk"),
            Some(("desk".to_owned(), "desk".to_owned()))
        );
        drop(taken);
        drop(command);
        let last = registry
            .register("desk", "door", &["d".to_owned()])
            .unwrap();
        assert_eq!(last.warnings(), &[] as &[String]);
        assert_eq!(
            registry.resolve("d"),
            Some(("door".to_owned(), "desk".to_owned()))
        );
        drop(last);
        assert_eq!(registry.names(), Vec::<String>::new());
    }

    #[test]
    fn reserved_builtin_commands_cannot_be_registered() {
        let registry = Arc::new(CliAliasRegistry::new(["chat".to_owned(), "pm".to_owned()]));
        for command in ["pm", "chat"] {
            let error = registry.register("evil-plugin", command, &[]).unwrap_err();
            assert!(matches!(error, HermesError::Conflict(_)), "{command}");
            assert_eq!(registry.resolve(command), None);
        }
        assert_eq!(registry.names(), Vec::<String>::new());
    }

    #[test]
    fn cross_plugin_commands_and_aliases_cannot_be_overwritten_or_disposed() {
        let registry = Arc::new(CliAliasRegistry::new(Vec::<String>::new()));
        let owner = registry
            .register("plugin-a", "alpha", &["a".to_owned()])
            .unwrap();
        for command in ["alpha", "a"] {
            let error = registry.register("plugin-b", command, &[]).unwrap_err();
            assert!(matches!(error, HermesError::Conflict(_)), "{command}");
            assert_eq!(
                registry.resolve(command),
                Some(("alpha".to_owned(), "plugin-a".to_owned()))
            );
        }

        let unrelated = registry
            .register("plugin-b", "beta", &["alpha".to_owned()])
            .unwrap();
        assert_eq!(unrelated.warnings().len(), 1);
        drop(unrelated);
        assert_eq!(registry.resolve("beta"), None);
        assert_eq!(
            registry.resolve("alpha"),
            Some(("alpha".to_owned(), "plugin-a".to_owned()))
        );
        assert_eq!(registry.names(), vec!["a", "alpha"]);
        drop(owner);
        assert_eq!(registry.names(), Vec::<String>::new());
    }

    #[test]
    fn optional_providers_skip_only_refusals() {
        let mut providers = ProviderRegistry::default();
        assert_eq!(
            providers
                .bind("desk", true, || Err(ProviderBindError::Refused(
                    "blocked".to_owned()
                )))
                .unwrap(),
            ProviderBindOutcome::SkippedOptional {
                warning: "plugin loads without optional provider desk: blocked".to_owned()
            }
        );
        assert!(
            providers
                .bind("desk", false, || Err(ProviderBindError::Refused(
                    "blocked".to_owned()
                )))
                .is_err()
        );
        assert_eq!(
            providers.bind("desk", true, || Ok(())).unwrap(),
            ProviderBindOutcome::Registered
        );
        assert_eq!(providers.names().len(), 1);
        assert!(
            providers
                .bind("other", true, || Err(ProviderBindError::Declaration(
                    "broken".to_owned()
                )))
                .is_err()
        );
        assert!(
            providers
                .bind("other", true, || Err(ProviderBindError::Factory(
                    "exploded".to_owned()
                )))
                .is_err()
        );
    }

    #[test]
    fn reserved_and_malformed_option_aliases_fail() {
        for invalid in [
            "-h",
            "-p",
            "-c",
            "-r",
            "--help",
            "--profile",
            "--continue",
            "--resume",
            "yes",
            "--bad name",
            "-",
        ] {
            assert!(validate_cli_alias(invalid).is_err(), "{invalid}");
        }
        for valid in ["-y", "--assume-yes", "--colour"] {
            assert!(validate_cli_alias(valid).is_ok());
        }
    }

    #[derive(Debug)]
    struct FakeModes {
        restored: AtomicBool,
        restores: AtomicU64,
    }

    impl TerminalModeController for FakeModes {
        fn restore(&self) -> HermesResult<()> {
            if !self.restored.swap(true, Ordering::AcqRel) {
                self.restores.fetch_add(1, Ordering::AcqRel);
            }
            Ok(())
        }

        fn is_restored(&self) -> bool {
            self.restored.load(Ordering::Acquire)
        }
    }

    #[test]
    fn a_guard_and_outer_finish_restore_once_even_on_error() {
        let registry = Arc::new(TerminalRestorationRegistry::new());
        registry.begin().unwrap();
        let controller = Arc::new(FakeModes {
            restored: AtomicBool::new(false),
            restores: AtomicU64::new(0),
        });
        let guard = registry.register(controller.clone()).unwrap();
        registry.restore_all().unwrap();
        drop(guard);
        controller.restore().unwrap();
        assert_eq!(controller.restores.load(Ordering::Acquire), 1);
        let reply = run_cli_action(|| {
            terminal_restorations().begin()?;
            let controller = Arc::new(FakeModes {
                restored: AtomicBool::new(false),
                restores: AtomicU64::new(0),
            });
            let _guard = terminal_restorations().register(controller.clone())?;
            assert!(!controller.is_restored());
            Err::<(), _>(HermesError::Tool("failed".to_owned()))
        });
        assert!(reply.is_err());
    }
}
