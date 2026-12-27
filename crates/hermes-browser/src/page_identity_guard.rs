//! Window-title and browser-page identity drift guards for computer use.
//!
//! A window title does not identify a page: two tabs can share one title, and
//! a page can rename itself. A browser window's accessibility frame points at
//! the document it shows, and that object belongs to one load of one tab:
//! another tab, a followed link, or a reload gives another object, while a
//! new title or new contents do not. This module records what each capture
//! saw and decides, before any input, whether the captured window still shows
//! the same loaded page.
//!
//! The rules, in order of trust:
//!
//! - A capture records the window row its title check rests on and the page
//!   identity its frame showed, read before and after the frame so a tab left
//!   and reopened during the screenshot is noticed.
//! - Input binds to the loaded page identity, not the title. A changed page
//!   stops input before it is sent.
//! - Where the page identity is unknown, a shot() is required before input:
//!   an equal title does not prove the same page.
//! - A plain capture lets a program retitle its own window: the title is
//!   compared before the batch's first input alone, and not at all where the
//!   page identity is known.
//!
//! The page identity is read over the local accessibility bus with `busctl`.
//! The lookup helper below finds that binary on the caller's `PATH` only: no
//! shell string, no hardcoded host path, and every call argument stays its
//! own bounded argv entry under [`BUSCTL_CALL_TIMEOUT`].

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;

use crate::run_steps::BatchInputGuard;

/// Longest window title kept for comparison, in characters.
pub const MAX_WINDOW_TITLE_CHARS: usize = 160;

/// Message reported when the captured page no longer shows before an input.
pub const PAGE_CHANGED_MESSAGE: &str = "The page changed since the capture, or someone was using it meanwhile. No input was sent. Capture again.";

/// Message reported when a window title drifted before a batch's first input.
pub const TITLE_CHANGED_MESSAGE: &str =
    "Window title changed since the capture. No input was sent. Capture again.";

/// The accessibility bus binary the page identity reader looks up.
pub const BUSCTL_BINARY: &str = "busctl";

/// Longest a single bus call argument may be, in bytes.
pub const MAX_BUSCTL_ARG_BYTES: usize = 4_096;

/// Most document objects one page identity keeps.
pub const MAX_PAGE_DOCUMENTS: usize = 16;

/// Longest a single page identity string may be, in characters.
pub const MAX_PAGE_IDENTITY_CHARS: usize = 512;

/// Longest a single bus call may run before the page read gives up and the
/// window title decides instead.
pub const BUSCTL_CALL_TIMEOUT: Duration = Duration::from_secs(2);

/// Identity of one loaded browser page: the accessibility object that stands
/// for it. A title does not identify a page: two tabs can share one, and a
/// page can rename itself. The object belongs to one load of one tab, so
/// another tab, a followed link, or a reload gives another identity, while a
/// new title or new contents do not.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct PageIdentity {
    bus: String,
    frame: String,
    documents: Vec<String>,
}

impl PageIdentity {
    /// Construct an identity from the bus name, the window frame object, and
    /// the embedded document objects the frame points at. Each string is
    /// clipped to [`MAX_PAGE_IDENTITY_CHARS`] and at most [`MAX_PAGE_DOCUMENTS`]
    /// documents are kept, so a record read from the bus stays bounded.
    #[must_use]
    pub fn new(bus: impl Into<String>, frame: impl Into<String>, documents: Vec<String>) -> Self {
        Self {
            bus: bus.into().chars().take(MAX_PAGE_IDENTITY_CHARS).collect(),
            frame: frame.into().chars().take(MAX_PAGE_IDENTITY_CHARS).collect(),
            documents: documents
                .into_iter()
                .take(MAX_PAGE_DOCUMENTS)
                .map(|document| document.chars().take(MAX_PAGE_IDENTITY_CHARS).collect())
                .collect(),
        }
    }
}

/// What one capture read for the captured window's page.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub enum CapturedPage {
    /// Page identity cannot be told: most apps, or systems without the
    /// accessibility bus.
    #[default]
    Unknown,
    /// The identity of the page the captured frame shows.
    Loaded(PageIdentity),
    /// The page changed while the frame was being taken, such as a tab left
    /// and reopened during the screenshot. Equal to no later read, so input
    /// stays refused until a fresh capture.
    Unsettled,
    /// The page identity could not be read. Unlike an unsupported identity
    /// source, this is an error and never vouches for the captured page.
    ReadError,
}

impl CapturedPage {
    /// Whether a page identity is known. An unsettled page is known but never
    /// matches a later read, so it keeps refusing input until a fresh
    /// capture.
    #[must_use]
    pub fn is_known(&self) -> bool {
        !matches!(self, Self::Unknown)
    }
}

/// The window row a capture's title check rests on.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowAnchor {
    /// Process id of the bound window.
    pub pid: i64,
    /// Window id of the bound window.
    pub window_id: i64,
    /// Application name the window inventory lists the window under.
    pub app: String,
    /// Window title the capture recorded, clipped to [`MAX_WINDOW_TITLE_CHARS`].
    pub title: String,
}

impl WindowAnchor {
    /// Construct an anchor, clipping the title to [`MAX_WINDOW_TITLE_CHARS`].
    #[must_use]
    pub fn new(pid: i64, window_id: i64, app: impl Into<String>, title: impl Into<String>) -> Self {
        Self {
            pid,
            window_id,
            app: app.into(),
            title: title.into().chars().take(MAX_WINDOW_TITLE_CHARS).collect(),
        }
    }

    /// Whether `other` is the same window under a different title. The
    /// inventory clips app names at 80 characters; equality at that limit is
    /// ambiguous, so an app name at or past the clip never claims a
    /// title-only change.
    #[must_use]
    pub fn title_only_change(&self, other: &WindowAnchor) -> bool {
        !self.app.is_empty()
            && self.app.chars().count() < 80
            && *other != *self
            && self.pid == other.pid
            && self.window_id == other.window_id
            && self.app == other.app
    }
}

/// The verdict on a window read now against the row a capture recorded.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TitleVerdict {
    /// Whether input must stop before it is sent.
    pub stop: bool,
    /// Whether only the title drifted while the window kept its identity.
    pub title_only: bool,
}

/// What one capture recorded, and the drift decisions it governs.
#[derive(Clone, Debug, Default)]
pub struct CaptureGuard {
    recorded: bool,
    observed: bool,
    anchor: Option<WindowAnchor>,
    hidden: Option<WindowAnchor>,
    page: CapturedPage,
}

impl CaptureGuard {
    /// Record what one capture saw. `observed` reports a shot() or a live
    /// read: any other capture did not fill the window list the caller was
    /// shown. `anchor` is the bound window's row, `hidden` the row when the
    /// capture's list lacked it, and `page` the identity the frame showed,
    /// read before and after the frame.
    pub fn remember_capture(
        &mut self,
        observed: bool,
        anchor: Option<WindowAnchor>,
        hidden: Option<WindowAnchor>,
        page: CapturedPage,
    ) {
        self.recorded = true;
        self.observed = observed;
        self.anchor = anchor;
        self.hidden = hidden;
        self.page = page;
    }

    /// Drop every recorded fact, so a failed capture never vouches for a
    /// later frame and the next capture starts the checks again.
    pub fn invalidate(&mut self) {
        *self = Self::default();
    }

    /// The bound window's row where code may read it anew before its input.
    /// Such a read takes in whatever page is there, so after a capture
    /// outside a shot() it needs a known page identity: an equal title does
    /// not prove it is the same one. Where the page is unknown this is
    /// `None`, and the caller must ask for a shot() instead of starting on a
    /// same-title page.
    #[must_use]
    pub fn established_anchor(&self) -> Option<&WindowAnchor> {
        if self.observed || self.page.is_known() {
            self.anchor.as_ref()
        } else {
            None
        }
    }

    /// Whether this guard holds a capture rather than an empty or invalidated record.
    #[must_use]
    pub const fn has_capture(&self) -> bool {
        self.recorded
    }

    /// Whether the captured page identity is known.
    #[must_use]
    pub fn page_is_known(&self) -> bool {
        self.page.is_known()
    }

    /// Whether input may proceed on the recorded page. With no capture, the
    /// legacy unguarded path proceeds. An unknown captured identity leaves the
    /// decision to the title verdict. Once captured, an unreadable, unsettled,
    /// or changed page always refuses input.
    #[must_use]
    pub fn page_allows_input(&self, current: &CapturedPage) -> bool {
        if !self.recorded {
            return true;
        }
        if matches!(current, CapturedPage::Unsettled | CapturedPage::ReadError) {
            return false;
        }
        match &self.page {
            CapturedPage::Unknown => true,
            CapturedPage::Unsettled | CapturedPage::ReadError => false,
            CapturedPage::Loaded(captured) => {
                matches!(current, CapturedPage::Loaded(shown) if shown == captured)
            }
        }
    }

    /// The verdict on a window read now against the row the capture recorded.
    /// `current` is the bound window as the inventory lists it now, `None`
    /// when the listing cannot read it; before a batch's first input alone it
    /// may also come from the hidden windows, which can still take background
    /// input. `first_input_only` compares before a batch's first input alone:
    /// a window gone from the list is then left to the driver, while a full
    /// comparison stops. Where the page identity is known, a plain capture's
    /// title is not compared at all: a program may retitle its own window,
    /// and the page check governs the input instead. After a shot() every
    /// input is still compared against the title.
    #[must_use]
    pub fn title_verdict(
        &self,
        current: Option<&WindowAnchor>,
        first_input_only: bool,
    ) -> TitleVerdict {
        if first_input_only && self.page.is_known() {
            return TitleVerdict {
                stop: false,
                title_only: false,
            };
        }
        let Some(expected) = self.anchor.as_ref().or(self.hidden.as_ref()) else {
            return TitleVerdict {
                stop: false,
                title_only: false,
            };
        };
        match current {
            Some(row) if row == expected => TitleVerdict {
                stop: false,
                title_only: false,
            },
            Some(row) => TitleVerdict {
                stop: true,
                title_only: expected.title_only_change(row),
            },
            None if !first_input_only && self.anchor.is_some() => TitleVerdict {
                stop: true,
                title_only: false,
            },
            None => TitleVerdict {
                stop: false,
                title_only: false,
            },
        }
    }
}

/// What one live read reports for the drift guard: the window rows the
/// inventory carried around the frame, the title the frame itself shows, and
/// the page identity the frame's document gave.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DriftObservation {
    /// The bound window's row as the window inventory carried it before the
    /// frame was taken.
    pub listed: Option<WindowAnchor>,
    /// The title the captured frame itself shows, empty when unknown.
    pub frame_title: String,
    /// The bound window's row as the window inventory carried it after the
    /// frame was taken.
    pub relisted: Option<WindowAnchor>,
    /// The page identity the captured frame showed.
    pub page: CapturedPage,
}

impl DriftObservation {
    /// Report that the live page identity could not be read.
    #[must_use]
    pub fn read_error() -> Self {
        Self {
            page: CapturedPage::ReadError,
            ..Self::default()
        }
    }

    /// The window row to compare against now: the latest inventory read that
    /// carried the window, falling back to the earlier one.
    #[must_use]
    pub fn current_anchor(&self) -> Option<&WindowAnchor> {
        self.relisted.as_ref().or(self.listed.as_ref())
    }
}

/// A [`BatchInputGuard`] binding one batch to the window and page its capture
/// recorded, against a fresh read of both taken before the batch runs. A
/// changed page stops every input; the recorded capture's title verdict
/// decides the window check, so a drifted title stops the batch too.
pub struct CapturedDriftGuard<'a> {
    recorded: &'a CaptureGuard,
    current: &'a DriftObservation,
}

impl<'a> CapturedDriftGuard<'a> {
    /// Bind one capture's record against one fresh read.
    #[must_use]
    pub const fn new(recorded: &'a CaptureGuard, current: &'a DriftObservation) -> Self {
        Self { recorded, current }
    }
}

#[async_trait]
impl BatchInputGuard for CapturedDriftGuard<'_> {
    async fn input_verdict(&self, first_input: bool) -> Option<&'static str> {
        if !self.recorded.page_allows_input(&self.current.page) {
            return Some(PAGE_CHANGED_MESSAGE);
        }
        let verdict = self
            .recorded
            .title_verdict(self.current.current_anchor(), first_input);
        if verdict.stop {
            return Some(if verdict.title_only {
                TITLE_CHANGED_MESSAGE
            } else {
                PAGE_CHANGED_MESSAGE
            });
        }
        None
    }
}

/// Find the bus binary on a `PATH`-style value, keeping only absolute
/// entries that carry no `..` component: no shell string, no hardcoded host
/// path, and no relative, empty, or parent-escaping entry can shadow the
/// lookup. Candidates are checked without following symbolic links, so a
/// planted symlink never vouches for a binary it points at. `None` when no
/// candidate is an executable file, where the page read has no answer and
/// callers decide without one.
#[must_use]
pub fn locate_busctl(path_value: &str) -> Option<PathBuf> {
    locate_on_path(path_value, BUSCTL_BINARY, executable_file)
}

/// The first absolute `PATH` entry holding an executable file of `name`.
fn locate_on_path(
    path_value: &str,
    name: &str,
    executable: impl Fn(&Path) -> bool,
) -> Option<PathBuf> {
    std::env::split_paths(path_value)
        .filter(|entry| entry.is_absolute() && !has_parent_dir(entry))
        .map(|entry| entry.join(name))
        .find(|candidate| executable(candidate))
}

/// Whether a `PATH` entry carries a `..` component, which would let the
/// entry point the lookup outside its own directory tree.
fn has_parent_dir(entry: &Path) -> bool {
    entry
        .components()
        .any(|component| component == Component::ParentDir)
}

/// Whether `path` is a regular file some user may execute. The file type is
/// read without following symbolic links, so only a real regular executable
/// file is accepted.
#[cfg(unix)]
fn executable_file(path: &Path) -> bool {
    use std::os::unix::fs::PermissionsExt;
    std::fs::symlink_metadata(path)
        .is_ok_and(|meta| meta.is_file() && meta.permissions().mode() & 0o111 != 0)
}

/// Whether `path` is a regular file, read without following symbolic links.
/// Hosts without POSIX mode bits accept the file as found.
#[cfg(not(unix))]
fn executable_file(path: &Path) -> bool {
    std::fs::symlink_metadata(path).is_ok_and(|meta| meta.is_file())
}

/// Build one bus call's argv: the binary first, then the call timeout from
/// [`BUSCTL_CALL_TIMEOUT`], then the caller's arguments, which carry the bus
/// flags, the fixed JSON flag, `call`, and the object path, interface,
/// method, and typed arguments. Every element stays its own bounded argv
/// entry, so no shell string is ever assembled and no argument can split
/// into several. An empty binary, an empty argument, one carrying a control
/// character, or one past [`MAX_BUSCTL_ARG_BYTES`] refuses the whole call.
#[must_use]
pub fn busctl_call_argv(binary: &Path, arguments: &[&str]) -> Option<Vec<OsString>> {
    if binary.as_os_str().is_empty() {
        return None;
    }
    let mut argv = Vec::with_capacity(arguments.len() + 2);
    argv.push(binary.as_os_str().to_os_string());
    argv.push(OsString::from(format!(
        "--timeout={}",
        BUSCTL_CALL_TIMEOUT.as_secs()
    )));
    for argument in arguments {
        if argument.is_empty()
            || argument.chars().any(char::is_control)
            || argument.len() > MAX_BUSCTL_ARG_BYTES
        {
            return None;
        }
        argv.push(OsString::from(*argument));
    }
    Some(argv)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use tempfile::TempDir;

    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;

    use super::*;

    fn identity(document: &str) -> PageIdentity {
        PageIdentity::new(
            "1:42",
            "/org/a11y/atspi/accessible/frame",
            vec![document.to_owned()],
        )
    }

    fn anchor(title: &str) -> WindowAnchor {
        WindowAnchor::new(7, 8, "Browser", title)
    }

    #[test]
    fn a_loaded_page_is_bound_by_identity_not_title() {
        let mut guard = CaptureGuard::default();
        guard.remember_capture(false, None, None, CapturedPage::Loaded(identity("/doc/1")));
        assert!(guard.page_allows_input(&CapturedPage::Loaded(identity("/doc/1"))));
        assert!(!guard.page_allows_input(&CapturedPage::Loaded(identity("/doc/2"))));
        assert!(!guard.page_allows_input(&CapturedPage::Unknown));
        assert!(guard.page_is_known());
    }

    #[test]
    fn a_tab_left_and_reopened_during_a_capture_never_shows_again() {
        let mut guard = CaptureGuard::default();
        guard.remember_capture(true, None, None, CapturedPage::Unsettled);
        assert!(guard.page_is_known());
        assert!(!guard.page_allows_input(&CapturedPage::Unsettled));
        assert!(!guard.page_allows_input(&CapturedPage::Loaded(identity("/doc/1"))));
    }

    #[test]
    fn identity_read_errors_never_disarm_a_recorded_capture() {
        let mut capture_failed = CaptureGuard::default();
        capture_failed.remember_capture(true, None, None, CapturedPage::ReadError);
        assert!(capture_failed.page_is_known());
        assert!(!capture_failed.page_allows_input(&CapturedPage::Loaded(identity("/doc/1"))));
        assert!(!capture_failed.page_allows_input(&CapturedPage::Unknown));

        let mut live_read_failed = CaptureGuard::default();
        live_read_failed.remember_capture(true, Some(anchor("Draft")), None, CapturedPage::Unknown);
        assert!(!live_read_failed.page_allows_input(&CapturedPage::ReadError));
        assert!(!live_read_failed.page_allows_input(&CapturedPage::Unsettled));

        let unrecorded = CaptureGuard::default();
        assert!(unrecorded.page_allows_input(&CapturedPage::ReadError));
    }

    #[test]
    fn an_unknown_page_keeps_a_shot_required() {
        let mut guard = CaptureGuard::default();
        guard.remember_capture(false, Some(anchor("Draft")), None, CapturedPage::Unknown);
        assert!(guard.established_anchor().is_none());
        guard.remember_capture(
            false,
            Some(anchor("Draft")),
            None,
            CapturedPage::Loaded(identity("/doc/1")),
        );
        assert!(guard.established_anchor().is_some());
        guard.remember_capture(true, Some(anchor("Draft")), None, CapturedPage::Unknown);
        assert!(guard.established_anchor().is_some());
    }

    #[test]
    fn a_plain_capture_lets_a_program_retitle_its_own_window() {
        let renamed = anchor("Draft - unsaved");
        let mut guard = CaptureGuard::default();
        // The page is known: a plain capture's title is not compared at all.
        guard.remember_capture(
            false,
            Some(anchor("Draft")),
            None,
            CapturedPage::Loaded(identity("/doc/1")),
        );
        assert!(!guard.title_verdict(Some(&renamed), true).stop);
        // Without a known page the first input still compares the title.
        guard.remember_capture(false, Some(anchor("Draft")), None, CapturedPage::Unknown);
        let verdict = guard.title_verdict(Some(&renamed), true);
        assert!(verdict.stop);
        assert!(verdict.title_only);
        // After a shot() every input is still compared against the title.
        guard.remember_capture(
            true,
            Some(anchor("Draft")),
            None,
            CapturedPage::Loaded(identity("/doc/1")),
        );
        assert!(guard.title_verdict(Some(&renamed), false).stop);
        assert!(!guard.title_verdict(Some(&anchor("Draft")), false).stop);
    }

    #[test]
    fn a_full_comparison_stops_when_the_window_disappears() {
        let mut guard = CaptureGuard::default();
        guard.remember_capture(true, Some(anchor("Draft")), None, CapturedPage::Unknown);
        // A plain batch leaves a closed window to the driver.
        assert!(!guard.title_verdict(None, true).stop);
        // A full comparison stops: no title is left to compare.
        assert!(guard.title_verdict(None, false).stop);
    }

    #[test]
    fn a_hidden_row_is_compared_like_the_anchor() {
        let hidden = WindowAnchor::new(9, 10, "Browser", "Minimized");
        let mut guard = CaptureGuard::default();
        guard.remember_capture(true, None, Some(hidden.clone()), CapturedPage::Unknown);
        assert!(!guard.title_verdict(Some(&hidden), false).stop);
        assert!(guard.title_verdict(Some(&anchor("Other")), false).stop);
        // With no anchor row, a vanished hidden window is left to the driver.
        assert!(!guard.title_verdict(None, false).stop);
    }

    #[test]
    fn the_bus_binary_is_looked_up_without_a_shell_or_a_host_path() {
        // Platform-native absolute fixtures: the lookup keeps only entries
        // that are absolute on the host, so a hardcoded "/" prefix would
        // silently stop covering the lookup on Windows.
        #[cfg(windows)]
        let (fixture_bin, parent_escape, busctl) = (
            r"C:\srv\fixture\bin",
            r"C:\srv\fixture\..\bin",
            r"C:\srv\fixture\bin\busctl",
        );
        #[cfg(not(windows))]
        let (fixture_bin, parent_escape, busctl) = (
            "/srv/fixture/bin",
            "/srv/fixture/../bin",
            "/srv/fixture/bin/busctl",
        );
        let joined = |entries: &[&str]| {
            std::env::join_paths(entries)
                .unwrap()
                .to_string_lossy()
                .into_owned()
        };
        let found = locate_on_path(&joined(&["bin", fixture_bin]), BUSCTL_BINARY, |candidate| {
            candidate == Path::new(busctl)
        });
        assert_eq!(found, Some(PathBuf::from(busctl)));
        // A relative entry is never searched, however convenient.
        assert_eq!(
            locate_on_path(&joined(&["bin"]), BUSCTL_BINARY, |_| true),
            None
        );
        // A parent-escaping entry is refused even though it stays absolute.
        assert_eq!(
            locate_on_path(&joined(&[parent_escape]), BUSCTL_BINARY, |_| true),
            None
        );
        // A valid sibling entry is still searched after a refused one.
        assert_eq!(
            locate_on_path(
                &joined(&[parent_escape, fixture_bin]),
                BUSCTL_BINARY,
                |candidate| candidate == Path::new(busctl)
            ),
            Some(PathBuf::from(busctl))
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_symlinked_bus_binary_is_never_followed() {
        let directory = TempDir::new().unwrap();
        let real = directory.path().join("real-busctl");
        std::fs::write(&real, b"").unwrap();
        let mut permissions = std::fs::metadata(&real).unwrap().permissions();
        permissions.set_mode(0o755);
        std::fs::set_permissions(&real, permissions).unwrap();
        std::os::unix::fs::symlink(&real, directory.path().join(BUSCTL_BINARY)).unwrap();
        let path_value = directory.path().to_str().unwrap().to_owned();
        // The candidate is a symlink, so the lookup refuses it even though
        // its target is an executable regular file.
        assert_eq!(locate_busctl(&path_value), None);
    }

    #[test]
    fn the_bus_binary_is_found_only_as_an_executable_file() {
        let directory = TempDir::new().unwrap();
        let candidate = directory.path().join(BUSCTL_BINARY);
        std::fs::write(&candidate, b"").unwrap();
        let path_value = directory.path().to_str().unwrap().to_owned();
        #[cfg(unix)]
        {
            assert_eq!(locate_busctl(&path_value), None);
            let mut permissions = std::fs::metadata(&candidate).unwrap().permissions();
            permissions.set_mode(0o755);
            std::fs::set_permissions(&candidate, permissions).unwrap();
        }
        assert_eq!(locate_busctl(&path_value), Some(candidate));
    }

    #[test]
    fn a_bus_call_keeps_every_argument_a_single_argv_entry() {
        let argv = busctl_call_argv(
            Path::new("/srv/fixture/bin/busctl"),
            &["--user", "call", "/org/a11y/bus", "two words"],
        );
        assert_eq!(
            argv,
            Some(vec![
                OsString::from("/srv/fixture/bin/busctl"),
                OsString::from(format!("--timeout={}", BUSCTL_CALL_TIMEOUT.as_secs())),
                OsString::from("--user"),
                OsString::from("call"),
                OsString::from("/org/a11y/bus"),
                OsString::from("two words"),
            ])
        );
    }

    #[test]
    fn a_bus_call_refuses_control_characters_and_oversized_arguments() {
        let binary = Path::new("/srv/fixture/bin/busctl");
        // An empty argument, a NUL, and any other control character refuse
        // the whole call instead of reaching the bus.
        assert_eq!(busctl_call_argv(binary, &[""]), None);
        assert_eq!(busctl_call_argv(binary, &["call\0the bus"]), None);
        assert_eq!(busctl_call_argv(binary, &["call\nthe bus"]), None);
        assert_eq!(busctl_call_argv(binary, &["call\tthe bus"]), None);
        assert_eq!(busctl_call_argv(Path::new(""), &["call"]), None);
        // An oversized argument refuses; the bound itself is accepted.
        let oversized = "x".repeat(MAX_BUSCTL_ARG_BYTES + 1);
        assert_eq!(busctl_call_argv(binary, &[&oversized]), None);
        let bounded = "x".repeat(MAX_BUSCTL_ARG_BYTES);
        assert!(busctl_call_argv(binary, &[&bounded]).is_some());
    }

    #[test]
    fn page_identity_records_stay_within_their_bounds() {
        let documents = (0..(MAX_PAGE_DOCUMENTS + 4))
            .map(|index| format!("/doc/{index}"))
            .collect::<Vec<String>>();
        let identity = PageIdentity::new(
            "b".repeat(MAX_PAGE_IDENTITY_CHARS + 8),
            "f".repeat(MAX_PAGE_IDENTITY_CHARS + 8),
            documents,
        );
        assert_eq!(identity.bus.chars().count(), MAX_PAGE_IDENTITY_CHARS);
        assert_eq!(identity.frame.chars().count(), MAX_PAGE_IDENTITY_CHARS);
        assert_eq!(identity.documents.len(), MAX_PAGE_DOCUMENTS);
        let long_document = PageIdentity::new(
            "bus",
            "frame",
            vec!["d".repeat(MAX_PAGE_IDENTITY_CHARS + 8)],
        );
        assert_eq!(
            long_document.documents[0].chars().count(),
            MAX_PAGE_IDENTITY_CHARS
        );
    }

    #[tokio::test]
    async fn the_drift_guard_names_the_drift_it_stops() {
        let mut recorded = CaptureGuard::default();
        recorded.remember_capture(
            false,
            Some(anchor("Draft")),
            None,
            CapturedPage::Loaded(identity("/doc/1")),
        );
        // A changed page stops the batch with the page message.
        let drifted_page = DriftObservation {
            relisted: Some(anchor("Draft")),
            page: CapturedPage::Loaded(identity("/doc/2")),
            ..DriftObservation::default()
        };
        let guard = CapturedDriftGuard::new(&recorded, &drifted_page);
        assert_eq!(guard.input_verdict(true).await, Some(PAGE_CHANGED_MESSAGE));
        assert_eq!(guard.input_verdict(false).await, Some(PAGE_CHANGED_MESSAGE));
        // A matching read lets every input through.
        let matching = DriftObservation {
            relisted: Some(anchor("Draft")),
            page: CapturedPage::Loaded(identity("/doc/1")),
            ..DriftObservation::default()
        };
        let guard = CapturedDriftGuard::new(&recorded, &matching);
        assert_eq!(guard.input_verdict(true).await, None);
        assert_eq!(guard.input_verdict(false).await, None);
        // With no known page, a renamed window stops the first input alone.
        let mut unknown = CaptureGuard::default();
        unknown.remember_capture(false, Some(anchor("Draft")), None, CapturedPage::Unknown);
        let renamed = DriftObservation {
            relisted: Some(anchor("Draft - renamed")),
            ..DriftObservation::default()
        };
        let guard = CapturedDriftGuard::new(&unknown, &renamed);
        assert_eq!(guard.input_verdict(true).await, Some(TITLE_CHANGED_MESSAGE));
        assert_eq!(
            guard.input_verdict(false).await,
            Some(TITLE_CHANGED_MESSAGE)
        );
    }
}
