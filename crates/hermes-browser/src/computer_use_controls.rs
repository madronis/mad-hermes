//! Controls a computer-use capture shows to a model.
//!
//! A capture lists the controls it saw with the screenshot rectangle each one
//! occupies. The pixel a model is told to click has to be a point the
//! screenshot shows on that control, so a control the window edge cut off
//! publishes no click point: clamping its midpoint would move the click onto
//! whatever control now covers that pixel, such as a sticky footer.
//!
//! A screenshot result lists its controls as preview text under the image,
//! with tighter limits than the rows a result carries as data. A preview that
//! dropped rows or label text would leave the model unaware that anything was
//! left out, so a cut label is marked and every control is saved to a
//! recovery file the result can name.

#![forbid(unsafe_code)]

use std::ffi::OsStr;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use hermes_core::ensure_private_dir;
use hermes_tools::computer_use::{accessibility_walk_is_partial, accessibility_walk_note};
use serde::Serialize;
use serde_json::{Value, json};

use crate::cua_driver::CuaWalkSignal;
use crate::page_identity_guard::{MAX_WINDOW_TITLE_CHARS, WindowAnchor};

/// Most controls a capture keeps for a model to act on.
pub const MAX_REMEMBERED_CONTROLS: usize = 2_000;

/// Longest label a control is listed with, in characters.
pub const MAX_CONTROL_LABEL_CHARS: usize = 120;

/// Longest label the preview of a screenshot shows, in characters.
pub const PREVIEW_LABEL_CHARS: usize = 60;

/// Most controls the preview of a screenshot lists.
pub const PREVIEW_MAX_ROWS: usize = 40;

/// Most controls a result lists as data.
pub const DEFAULT_MAX_CONTROLS: usize = 100;

/// Recovery files kept at once.
///
/// Every capture that lost detail can write one, so an unbounded store would
/// grow with every dense capture for as long as the session lasts.
pub const MAX_RECOVERY_FILES: usize = 20;

const RECOVERY_FILE_PREFIX: &str = "controls_";
const RECOVERY_FILE_SUFFIX: &str = ".json";

/// Pixel size of a capture, zero on an axis whose size is unknown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct CaptureSize {
    /// Width in screenshot pixels.
    pub width: i64,
    /// Height in screenshot pixels.
    pub height: i64,
}

impl CaptureSize {
    /// Size of a capture measuring `width` by `height` pixels.
    #[must_use]
    pub const fn new(width: i64, height: i64) -> Self {
        Self { width, height }
    }

    /// Read the size from an untrusted projection.
    ///
    /// Each axis accepts a positive integer, or a string holding one. Anything
    /// else, booleans included, leaves that axis unknown.
    #[must_use]
    pub fn from_wire(width: &Value, height: &Value) -> Self {
        Self {
            width: positive_integer(width).unwrap_or(0),
            height: positive_integer(height).unwrap_or(0),
        }
    }

    /// Read the screenshot size from a structured driver window read.
    #[must_use]
    pub fn from_window_state(state: &Value) -> Self {
        let object = state.as_object();
        let null = Value::Null;
        let width = object
            .and_then(|fields| fields.get("screenshot_width"))
            .unwrap_or(&null);
        let height = object
            .and_then(|fields| fields.get("screenshot_height"))
            .unwrap_or(&null);
        Self::from_wire(width, height)
    }

    /// Whether the capture shows the pixel at `x` and `y`.
    ///
    /// An unknown axis has no edge a pixel could fall past, so that coordinate
    /// is accepted as reported.
    #[must_use]
    pub fn shows(self, x: i64, y: i64) -> bool {
        (self.width <= 0 || (0..self.width).contains(&x))
            && (self.height <= 0 || (0..self.height).contains(&y))
    }
}

/// A positive integer read from an untrusted projection, when the value is one.
fn positive_integer(value: &Value) -> Option<i64> {
    let parsed = match value {
        Value::Number(number) => number.as_i64()?,
        Value::String(text) => text.trim().parse::<i64>().ok()?,
        _ => return None,
    };
    (parsed > 0).then_some(parsed)
}

/// Screenshot rectangle of one control, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize)]
pub struct Frame {
    /// Left edge.
    pub x: i64,
    /// Top edge.
    pub y: i64,
    /// Width.
    pub width: i64,
    /// Height.
    pub height: i64,
}

impl Frame {
    /// Rectangle whose top-left corner sits at `x` and `y`.
    #[must_use]
    pub const fn new(x: i64, y: i64, width: i64, height: i64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Midpoint of the rectangle, a half pixel rounded to the even neighbor.
    #[must_use]
    pub fn center(self) -> (i64, i64) {
        (
            Self::half_even(self.x, self.width),
            Self::half_even(self.y, self.height),
        )
    }

    fn half_even(origin: i64, extent: i64) -> i64 {
        let lower = origin.saturating_add(extent.div_euclid(2));
        if extent % 2 == 0 {
            return lower;
        }
        if lower % 2 == 0 {
            lower
        } else {
            lower.saturating_add(1)
        }
    }
}

/// One control a capture saw.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Control {
    /// Index the model acts on.
    pub index: u32,
    /// Accessibility role of the control.
    pub role: String,
    /// Text the control shows.
    pub label: String,
    /// Rectangle the control occupies in the screenshot, when the driver
    /// reported one.
    pub frame: Option<Frame>,
    /// Whether the driver reported the control as enabled.
    pub enabled: bool,
}

impl Control {
    /// Row describing this control for a model.
    ///
    /// The row carries a `center` only where the screenshot shows the control's
    /// midpoint. Without one the model has to scroll the control into view and
    /// capture again instead of clicking a point worked out from the edges.
    #[must_use]
    pub fn row(&self, size: CaptureSize) -> Value {
        let mut row = json!({
            "index": self.index,
            "role": self.role,
            "enabled": self.enabled,
            "label": self.listed_label(),
            "frame": self.frame,
        });
        if self.label_is_cut(MAX_CONTROL_LABEL_CHARS) {
            row["label_truncated"] = Value::Bool(true);
        }
        if let Some((x, y)) = self.frame.and_then(|frame| click_center(frame, size)) {
            row["center"] = json!([x, y]);
        }
        row
    }

    /// Label as a result lists it, cut to [`MAX_CONTROL_LABEL_CHARS`].
    fn listed_label(&self) -> String {
        self.label.chars().take(MAX_CONTROL_LABEL_CHARS).collect()
    }

    fn label_is_cut(&self, limit: usize) -> bool {
        self.label.chars().count() > limit
    }
}

/// Controls and screenshot pixel size a backend reported for one capture.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct CapturedControls {
    /// Controls the capture saw.
    pub controls: Vec<Control>,
    /// Pixel size of the screenshot the controls were seen on.
    pub size: CaptureSize,
}

/// One desktop element-tree capture, including the driver's walk signal.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DesktopElementCapture {
    /// Controls and screenshot size the backend returned.
    pub captured: CapturedControls,
    /// Signal describing whether the driver's accessibility walk finished.
    pub walk: CuaWalkSignal,
}

impl DesktopElementCapture {
    /// Capture of `captured` controls carrying `walk`.
    #[must_use]
    pub const fn new(captured: CapturedControls, walk: CuaWalkSignal) -> Self {
        Self { captured, walk }
    }

    /// Whether the driver may have left controls out of this capture.
    #[must_use]
    pub const fn is_partial(&self) -> bool {
        accessibility_walk_is_partial(
            self.captured.controls.len(),
            self.walk.max_elements,
            self.walk.truncated,
        )
    }

    /// Label for a saved element tree: `"partial"` or `"full"`.
    #[must_use]
    pub const fn element_tree_label(&self) -> &'static str {
        if self.is_partial() { "partial" } else { "full" }
    }

    /// Why the control list may not be every control, or `None` when it finished.
    #[must_use]
    pub fn walk_note(&self) -> Option<String> {
        accessibility_walk_note(
            self.captured.controls.len(),
            self.walk.max_elements,
            self.walk.truncated,
        )
    }

    /// Whether the driver stopped early or the requested limit was reached.
    #[must_use]
    pub const fn walk_truncated(&self) -> bool {
        self.is_partial()
    }

    /// Payload field marking a saved tree partial, or `None` for a finished walk.
    #[must_use]
    pub fn walk_truncated_field(&self) -> Option<(&'static str, bool)> {
        self.walk_truncated().then_some(("walk_truncated", true))
    }

    /// Summary lines for a capture whose element tree was saved, if any.
    ///
    /// A partial walk labels the saved tree partial and states that controls may
    /// be missing. A finished walk reads exactly as before.
    #[must_use]
    pub fn summary_lines(&self, elements_file: Option<&Path>) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(path) = elements_file {
            lines.push(format!(
                "{} element tree with untruncated labels saved to {}",
                self.element_tree_label(),
                path.display()
            ));
        }
        if let Some(note) = self.walk_note() {
            lines.push(note);
        }
        lines
    }

    /// Recovery file for this capture, marked partial when the walk stopped.
    #[must_use]
    pub fn recovery_file(&self, route: CaptureRoute, store: &RecoveryStore) -> Option<PathBuf> {
        CaptureView::new(&self.captured.controls, DEFAULT_MAX_CONTROLS).recovery_file_for_scan(
            route,
            store,
            self.is_partial(),
        )
    }
}

/// Parse one fresh driver window read for the live element-drag checks.
///
/// Element drags are verified against this read before any input leaves: the
/// rows carry the driver's screenshot frames, parent links, and identity
/// tokens, and the overlays name any open menu, popup, or dialog covering an
/// endpoint.
#[must_use]
pub fn verified_window_state(
    state: &Value,
) -> Option<crate::computer_use_input::VerifiedWindowRead> {
    crate::computer_use_input::VerifiedWindowRead::from_window_state(state)
}

/// The pixel a model may click for a control.
///
/// The midpoint is taken as reported and never moved onto the capture, so a
/// control that reaches past the window edge has no click pixel at all.
#[must_use]
pub fn click_center(frame: Frame, size: CaptureSize) -> Option<(i64, i64)> {
    let (x, y) = frame.center();
    size.shows(x, y).then_some((x, y))
}

/// Rows for the controls a capture keeps, in capture order.
#[must_use]
pub fn control_rows(controls: &[Control], size: CaptureSize) -> Vec<Value> {
    controls
        .iter()
        .take(MAX_REMEMBERED_CONTROLS)
        .map(|control| control.row(size))
        .collect()
}

/// Give the bound window's row the title its frame shows, since a page can
/// load between the window list and the frame. Drivers may format the two
/// titles differently, so the frame's title counts only once a list carries
/// it too. Returns the row of a window the list lacked, which can still take
/// background input.
pub fn match_frame_title(
    anchor: &mut Option<WindowAnchor>,
    frame_title: &str,
    relisted: Option<&WindowAnchor>,
) -> Option<WindowAnchor> {
    let frame_title = frame_title
        .chars()
        .take(MAX_WINDOW_TITLE_CHARS)
        .collect::<String>();
    if let Some(row) = anchor.as_mut() {
        if frame_title.is_empty() || frame_title == row.title {
            return None;
        }
        if relisted.is_some_and(|now| now.title == frame_title) {
            row.title = frame_title;
        }
        return None;
    }
    relisted.cloned()
}

/// What a capture lets a result show, derived once for every kind of result.
#[derive(Debug, Clone, Copy)]
pub struct CaptureView<'a> {
    controls: &'a [Control],
    max_controls: usize,
}

impl<'a> CaptureView<'a> {
    /// View of a capture that lists at most `max_controls` controls as data.
    #[must_use]
    pub const fn new(controls: &'a [Control], max_controls: usize) -> Self {
        Self {
            controls,
            max_controls,
        }
    }

    /// Every control the capture saw.
    #[must_use]
    pub const fn total(&self) -> usize {
        self.controls.len()
    }

    /// Controls a result lists as data.
    #[must_use]
    pub fn visible(&self) -> &'a [Control] {
        let listed = self.total().min(self.max_controls);
        self.controls.get(..listed).unwrap_or(self.controls)
    }

    /// Lines listing the controls below a screenshot.
    ///
    /// The preview shows at most [`PREVIEW_MAX_ROWS`] controls, each with a
    /// label of at most [`PREVIEW_LABEL_CHARS`] characters. A label it cut is
    /// marked, so the model can tell a whole label from the start of one.
    #[must_use]
    pub fn preview(&self) -> Vec<String> {
        let mut lines: Vec<String> = self
            .visible()
            .iter()
            .take(PREVIEW_MAX_ROWS)
            .map(preview_line)
            .collect();
        let omitted = self.visible().len().saturating_sub(PREVIEW_MAX_ROWS);
        if omitted > 0 {
            lines.push(format!("  ... +{omitted} more"));
        }
        lines
    }

    /// Whether the preview dropped rows or label text.
    #[must_use]
    pub fn preview_is_clipped(&self) -> bool {
        let visible = self.visible();
        visible.len() > PREVIEW_MAX_ROWS
            || visible
                .iter()
                .any(|control| control.label_is_cut(PREVIEW_LABEL_CHARS))
    }

    /// Whether a cap left detail out of what the result lists as data.
    #[must_use]
    pub fn lost_detail(&self) -> bool {
        let visible = self.visible();
        self.total() > visible.len()
            || visible
                .iter()
                .any(|control| control.label_is_cut(MAX_CONTROL_LABEL_CHARS))
    }

    /// Recovery file a result built from this view names, or `None`.
    ///
    /// A file is written when the result left detail out. Controls or label
    /// text missing from the data list are lost whichever route the result
    /// takes. A clipped preview is lost only where the preview is the model's
    /// one list of controls, the route that carries the screenshot as an
    /// image: a text result lists every control it shows, so a file for it
    /// would only repeat the result. An unwritable store leaves the result
    /// without a file instead of failing it.
    #[must_use]
    pub fn recovery_file(&self, route: CaptureRoute, store: &RecoveryStore) -> Option<PathBuf> {
        self.recovery_file_for_scan(route, store, false)
    }

    /// Recovery file for a scan whose driver walk may have stopped early.
    ///
    /// Detail lost from the result is written exactly as before; the saved file
    /// additionally records that its element tree is partial.
    #[must_use]
    pub fn recovery_file_for_scan(
        &self,
        route: CaptureRoute,
        store: &RecoveryStore,
        walk_truncated: bool,
    ) -> Option<PathBuf> {
        let clipped_preview = route.preview_is_the_only_control_list() && self.preview_is_clipped();
        (self.lost_detail() || clipped_preview)
            .then(|| store.spill_capture(self.controls, walk_truncated))
            .flatten()
    }
}

/// Where a capture's result sends what it saw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CaptureRoute {
    /// The pixels go to the model as an image, with the controls listed as
    /// preview text below it.
    NativeImage,
    /// The pixels were left out because the frame repeats one this session
    /// was already shown. The result is text.
    UnchangedScreen,
    /// No image is delivered. The result is text that lists its controls.
    TextOnly,
}

impl CaptureRoute {
    /// Whether the preview text is the model's only list of controls.
    #[must_use]
    pub const fn preview_is_the_only_control_list(self) -> bool {
        matches!(self, Self::NativeImage)
    }
}

fn preview_line(control: &Control) -> String {
    let label: String = control
        .label
        .chars()
        .map(|character| if character == '\n' { ' ' } else { character })
        .take(PREVIEW_LABEL_CHARS)
        .collect();
    let state = if control.enabled { "" } else { "(disabled) " };
    let cut = if control.label_is_cut(PREVIEW_LABEL_CHARS) {
        " [label cut]"
    } else {
        ""
    };
    let bounds = match control.frame {
        Some(frame) => format!(
            "@ ({}, {}, {}, {})",
            frame.x, frame.y, frame.width, frame.height
        ),
        None => "@ bounds-unknown (click by element index)".to_owned(),
    };
    format!(
        "  #{} {} {state}{label:?}{cut} {bounds}",
        control.index, control.role
    )
}

/// Directory holding a bounded number of control recovery files.
#[derive(Debug, Clone)]
pub struct RecoveryStore {
    dir: PathBuf,
}

impl RecoveryStore {
    /// Store under `dir`, which is created owner-only when a file is written.
    #[must_use]
    pub fn new(dir: impl Into<PathBuf>) -> Self {
        Self { dir: dir.into() }
    }

    /// Write every control, with untruncated labels, to a new recovery file.
    ///
    /// Returns the file's path, or `None` when the file cannot be written: a
    /// result must still go out when its recovery file cannot be kept.
    pub fn spill(&self, controls: &[Control]) -> Option<PathBuf> {
        self.spill_capture(controls, false)
    }

    /// Write every control, marking the file when the driver walk stopped early.
    ///
    /// A complete walk writes exactly the payload [`Self::spill`] always wrote.
    pub fn spill_capture(&self, controls: &[Control], walk_truncated: bool) -> Option<PathBuf> {
        let mut payload = json!({"total_controls": controls.len(), "controls": controls});
        if walk_truncated {
            payload["walk_truncated"] = Value::Bool(true);
        }
        let body = serde_json::to_vec_pretty(&payload).ok()?;
        ensure_private_dir(&self.dir).ok()?;
        self.prune().ok()?;
        let name = format!(
            "{RECOVERY_FILE_PREFIX}{}{RECOVERY_FILE_SUFFIX}",
            uuid::Uuid::new_v4().simple()
        );
        let path = self.dir.join(name);
        write_new_private(&path, &body).ok()?;
        if !self.within_cap(MAX_RECOVERY_FILES) {
            let _ = std::fs::remove_file(&path);
            return None;
        }
        Some(path)
    }

    /// Number of recovery files kept.
    #[must_use]
    pub fn len(&self) -> usize {
        self.matching_entries().map_or(0, |entries| entries.len())
    }

    /// Whether the store keeps no recovery file.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn within_cap(&self, cap: usize) -> bool {
        self.matching_entries()
            .is_ok_and(|entries| entries.len() <= cap)
    }

    /// Remove entries past the media-cache age, then entries until one short of
    /// the cap remains.
    ///
    /// A new capture removes matching files older than
    /// [`hermes_security::MEDIA_CACHE_MAX_AGE_HOURS`] first: a session that only
    /// runs the CLI has no other sweep for this directory. Matching symlinks and
    /// directories count against the cap like regular files. A non-regular entry
    /// is removed explicitly first; one that cannot be removed keeps its slot, so
    /// the caller fails closed when the cap cannot be met. A removal error is
    /// never allowed to leave the store above the cap. Returns an error when the
    /// remaining count cannot be brought below the cap.
    fn prune(&self) -> io::Result<()> {
        let entries = self.matching_entries()?;
        let cutoff = SystemTime::now()
            .checked_sub(Duration::from_secs(
                hermes_security::MEDIA_CACHE_MAX_AGE_HOURS * 3_600,
            ))
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let mut regular: Vec<(SystemTime, PathBuf)> = Vec::new();
        let mut occupied_non_regular = 0_usize;
        for entry in entries {
            let path = entry.path();
            let metadata = match std::fs::symlink_metadata(&path) {
                Ok(metadata) => metadata,
                Err(error) if error.kind() == io::ErrorKind::NotFound => continue,
                Err(error) => return Err(error),
            };
            let file_type = metadata.file_type();
            if file_type.is_file() {
                let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
                if modified < cutoff {
                    // Best effort, like every removal here: a file that will not
                    // go keeps counting toward the cap below.
                    match std::fs::remove_file(&path) {
                        Ok(()) => {}
                        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                        Err(_) => {
                            occupied_non_regular = occupied_non_regular.saturating_add(1);
                        }
                    }
                    continue;
                }
                regular.push((modified, path));
            } else {
                // Never follow a symlink: remove the link itself explicitly.
                let removal = if file_type.is_dir() {
                    std::fs::remove_dir(&path)
                } else {
                    std::fs::remove_file(&path)
                };
                match removal {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::NotFound => {}
                    Err(_) => occupied_non_regular = occupied_non_regular.saturating_add(1),
                }
            }
        }
        let room = MAX_RECOVERY_FILES.saturating_sub(1);
        if occupied_non_regular > room {
            return Err(io::Error::other(
                "recovery store entries could not be removed to make room",
            ));
        }
        regular.sort();
        let allowed_regular = room.saturating_sub(occupied_non_regular);
        let excess = regular.len().saturating_sub(allowed_regular);
        for (_, path) in regular.into_iter().take(excess) {
            // A file that will not go stays put; the count below rejects it.
            let _ = std::fs::remove_file(&path);
        }
        let remaining = self.matching_entries()?.into_iter().filter(|entry| {
            match std::fs::symlink_metadata(entry.path()) {
                Ok(_) => true,
                Err(error) => error.kind() != io::ErrorKind::NotFound,
            }
        });
        if remaining.count() > room {
            return Err(io::Error::other(
                "recovery store could not be pruned below its cap",
            ));
        }
        Ok(())
    }

    fn matching_entries(&self) -> io::Result<Vec<std::fs::DirEntry>> {
        let entries = match std::fs::read_dir(&self.dir) {
            Ok(entries) => entries,
            Err(error) if error.kind() == io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(error) => return Err(error),
        };
        let mut matching = Vec::new();
        for entry in entries {
            let entry = entry?;
            if is_recovery_file(&entry.file_name()) {
                matching.push(entry);
            }
        }
        Ok(matching)
    }
}

fn is_recovery_file(name: &OsStr) -> bool {
    let name = name.to_string_lossy();
    name.starts_with(RECOVERY_FILE_PREFIX) && name.ends_with(RECOVERY_FILE_SUFFIX)
}

/// Create `path` holding `body`, readable by its owner alone.
///
/// The file is created new, so a file already at `path` is never replaced. One
/// that could not be written in full is removed again: read as it lies, it
/// would look like a complete recovery file.
fn write_new_private(path: &Path, body: &[u8]) -> std::io::Result<()> {
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.mode(0o600);
    }
    let mut file = options.open(path)?;
    let written = file.write_all(body);
    drop(file);
    if written.is_err() {
        let _ = std::fs::remove_file(path);
    }
    written
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;
    use tempfile::TempDir;

    use super::*;

    fn control(index: u32, x: i64, y: i64, width: i64, height: i64) -> Control {
        labelled(
            index,
            format!("c{index}"),
            Some(Frame::new(x, y, width, height)),
        )
    }

    fn labelled(index: u32, label: String, frame: Option<Frame>) -> Control {
        Control {
            index,
            role: "button".to_owned(),
            label,
            frame,
            enabled: true,
        }
    }

    fn center_of(row: &Value) -> Option<(i64, i64)> {
        let center = row.get("center")?.as_array()?;
        let [x, y] = center.as_slice() else {
            return None;
        };
        Some((x.as_i64()?, y.as_i64()?))
    }

    fn centers(controls: &[Control], size: CaptureSize) -> BTreeMap<u32, Option<(i64, i64)>> {
        control_rows(controls, size)
            .iter()
            .map(|row| {
                let index = u32::try_from(row["index"].as_u64().unwrap_or_default()).unwrap();
                (index, center_of(row))
            })
            .collect()
    }

    #[test]
    fn offscreen_centers_are_omitted() {
        // Control 6 is also cut off by its pane, control 5.
        let controls = [
            control(1, 0, 0, 200, 100),
            control(2, 180, 10, 100, 20),
            control(3, -90, 40, 100, 20),
            control(4, 20, 160, 50, 20),
            control(5, 150, 0, 100, 50),
            control(6, 190, 40, 80, 40),
        ];
        let expected = BTreeMap::from([
            (1, Some((100, 50))),
            (2, None),
            (3, None),
            (4, None),
            (5, None),
            (6, None),
        ]);

        assert_eq!(centers(&controls, CaptureSize::new(200, 100)), expected);

        // A labelled read carries the screenshot size, so it is held to the same rule.
        let read = CaptureSize::from_wire(&json!(200), &json!(100));
        assert_eq!(read, CaptureSize::new(200, 100));
        assert_eq!(centers(&controls, read), expected);
    }

    #[test]
    fn offscreen_center_is_not_moved_onto_a_sticky_footer() {
        // The address field sits behind the order button. Clamping its midpoint
        // to the viewport would hit the order button.
        let controls = [control(1, 320, 588, 160, 40), control(2, 290, 550, 220, 50)];

        assert_eq!(
            centers(&controls, CaptureSize::new(800, 600)),
            BTreeMap::from([(1, None), (2, Some((400, 575)))])
        );
    }

    #[test]
    fn center_stays_put_when_it_was_already_inside_the_window() {
        // A control drawn outside its parent keeps its own midpoint.
        let controls = [control(1, 10, 10, 40, 10), control(2, 10, 30, 41, 11)];
        assert_eq!(
            centers(&controls, CaptureSize::new(200, 100))[&2],
            Some((30, 36))
        );

        // A read with no screenshot size bounds nothing.
        let unknown = CaptureSize::from_wire(&Value::Null, &Value::Null);
        assert_eq!(unknown, CaptureSize::default());
        assert_eq!(centers(&controls, unknown)[&2], Some((30, 36)));
    }

    #[test]
    fn only_the_edges_of_the_capture_bound_a_center() {
        let control = control(1, 0, 0, 200, 100);
        let controls = std::slice::from_ref(&control);
        let center = Some((100, 50));
        assert_eq!(centers(controls, CaptureSize::new(101, 51))[&1], center);
        assert_eq!(centers(controls, CaptureSize::new(100, 51))[&1], None);
        assert_eq!(centers(controls, CaptureSize::new(101, 50))[&1], None);
        assert_eq!(
            centers(controls, CaptureSize::new(0, 0))[&1],
            center,
            "an unknown axis accepts any coordinate"
        );
        assert_eq!(
            centers(controls, CaptureSize::new(-1, 100))[&1],
            center,
            "a size the driver got wrong is treated as unknown"
        );
    }

    #[test]
    fn a_center_rounds_a_half_pixel_to_the_even_neighbor() {
        assert_eq!(Frame::new(10, 30, 41, 11).center(), (30, 36));
        assert_eq!(Frame::new(0, 0, 3, 5).center(), (2, 2));
        assert_eq!(Frame::new(1, 1, 3, 5).center(), (2, 4));
        assert_eq!(Frame::new(-3, 0, 5, 4).center(), (0, 2));
    }

    #[test]
    fn a_control_without_a_frame_has_no_center() {
        let frameless = labelled(7, "c7".to_owned(), None);
        let rows = control_rows(&[frameless], CaptureSize::new(200, 100));

        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["index"], 7);
        assert_eq!(rows[0]["frame"], Value::Null);
        assert_eq!(rows[0].get("center"), None);
    }

    #[test]
    fn a_capture_keeps_a_bounded_number_of_controls() {
        let controls: Vec<Control> = (0..MAX_REMEMBERED_CONTROLS + 3)
            .map(|index| control(u32::try_from(index).unwrap(), 0, 0, 10, 10))
            .collect();

        let rows = control_rows(&controls, CaptureSize::default());

        assert_eq!(rows.len(), MAX_REMEMBERED_CONTROLS);
        assert_eq!(
            rows.last().and_then(|row| row["index"].as_u64()),
            Some(u64::try_from(MAX_REMEMBERED_CONTROLS - 1).unwrap())
        );
    }

    #[test]
    fn a_size_is_read_from_an_integer_or_a_string_holding_one() {
        for width in [json!(200), json!("200"), json!(" 200 ")] {
            assert_eq!(
                CaptureSize::from_wire(&width, &json!(100)),
                CaptureSize::new(200, 100),
                "{width}"
            );
        }
        for width in [
            json!(true),
            json!(false),
            json!(0),
            json!(-5),
            json!(1.5),
            json!("1.5"),
            json!("wide"),
            json!(""),
            Value::Null,
            json!([200]),
        ] {
            assert_eq!(
                CaptureSize::from_wire(&width, &json!(100)),
                CaptureSize::new(0, 100),
                "{width}"
            );
        }
        assert_eq!(CaptureSize::default(), CaptureSize::new(0, 0));
    }

    fn dense_controls(rows: usize, extra: &str) -> Vec<Control> {
        let mut labels = vec![format!("{}{extra}", "A".repeat(60)), "A".repeat(60)];
        labels.extend((3..=rows).map(|row| format!("choice {row}")));
        labels
            .into_iter()
            .enumerate()
            .map(|(offset, label)| {
                let row = i64::try_from(offset).unwrap() + 1;
                labelled(
                    u32::try_from(offset + 1).unwrap(),
                    label,
                    Some(Frame::new(1, row, 9, 9)),
                )
            })
            .collect()
    }

    #[test]
    fn a_preview_marks_a_label_it_cut() {
        let whole = labelled(1, "B".repeat(60), Some(Frame::new(1, 2, 9, 9)));
        let cut = labelled(2, format!("{}x", "C".repeat(60)), None);
        let controls = [whole, cut];
        let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);

        let lines = view.preview();

        assert_eq!(lines.len(), 2);
        assert_eq!(
            lines[0],
            format!("  #1 button {:?} @ (1, 2, 9, 9)", "B".repeat(60))
        );
        assert_eq!(
            lines[1],
            format!(
                "  #2 button {:?} [label cut] @ bounds-unknown (click by element index)",
                "C".repeat(60)
            )
        );
        assert_eq!(
            lines
                .iter()
                .filter(|line| line.contains("[label cut]"))
                .count(),
            1
        );
        assert!(view.preview_is_clipped());
        assert!(!view.lost_detail(), "the rows still carry every label");
    }

    #[test]
    fn a_preview_flattens_a_label_onto_one_line_and_marks_a_disabled_control() {
        let controls = [
            Control {
                enabled: false,
                ..labelled(3, "one\ntwo".to_owned(), Some(Frame::new(4, 5, 6, 7)))
            },
            labelled(4, "plain".to_owned(), Some(Frame::new(1, 1, 1, 1))),
        ];
        let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);

        assert_eq!(
            view.preview(),
            [
                "  #3 button (disabled) \"one two\" @ (4, 5, 6, 7)".to_owned(),
                "  #4 button \"plain\" @ (1, 1, 1, 1)".to_owned(),
            ]
        );
        assert!(!view.preview_is_clipped());
    }

    #[test]
    fn a_preview_lists_at_most_forty_controls() {
        let controls = dense_controls(45, "");
        let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);

        let lines = view.preview();

        assert_eq!(lines.len(), PREVIEW_MAX_ROWS + 1);
        assert_eq!(lines[PREVIEW_MAX_ROWS], "  ... +5 more");
        assert!(view.preview_is_clipped());
        assert!(!view.lost_detail(), "every control is still listed as data");

        let fitting = dense_controls(40, "");
        let fits = CaptureView::new(&fitting, DEFAULT_MAX_CONTROLS);
        assert_eq!(fits.preview().len(), PREVIEW_MAX_ROWS);
        assert!(!fits.preview_is_clipped());
    }

    #[test]
    fn a_row_lists_a_label_cut_to_its_limit() {
        let row = labelled(5, "L".repeat(121), None).row(CaptureSize::default());

        assert_eq!(row["label"], "L".repeat(120));
        assert_eq!(row["label_truncated"], true);
        assert_eq!(row["enabled"], true);

        let whole = labelled(6, "W".repeat(120), None).row(CaptureSize::default());
        assert_eq!(whole["label"], "W".repeat(120));
        assert_eq!(whole.get("label_truncated"), None);

        let disabled = Control {
            enabled: false,
            ..labelled(7, "off".to_owned(), None)
        }
        .row(CaptureSize::default());
        assert_eq!(disabled["enabled"], false);
    }

    #[test]
    fn a_screenshot_preview_recovers_only_what_it_clipped() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        for (rows, extra, cut) in [(40, "", 0), (40, "x", 1), (41, "", 0)] {
            let controls = dense_controls(rows, extra);
            let labels: Vec<&str> = controls
                .iter()
                .map(|control| control.label.as_str())
                .collect();
            let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);
            let preview = view.preview();

            assert_eq!(
                preview
                    .iter()
                    .filter(|line| line.contains("[label cut]"))
                    .count(),
                cut,
                "{rows} rows, extra '{extra}'"
            );
            if extra == "x" || rows > 40 {
                let path = view
                    .recovery_file(CaptureRoute::NativeImage, &store)
                    .unwrap();
                let saved: Value =
                    serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
                let saved_labels: Vec<&str> = saved["controls"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|control| control["label"].as_str().unwrap())
                    .collect();
                assert_eq!(saved_labels, labels, "the file holds every whole label");
                assert_eq!(saved["total_controls"], controls.len());
            } else {
                assert_eq!(
                    view.recovery_file(CaptureRoute::NativeImage, &store),
                    None,
                    "{rows} rows, extra '{extra}': nothing was left out"
                );
            }

            // A result that lists its controls as data loses nothing here.
            assert_eq!(view.recovery_file(CaptureRoute::TextOnly, &store), None);
        }
    }

    #[test]
    fn a_capped_list_of_controls_is_recovered_on_every_result() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let controls = dense_controls(101, "");
        let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);

        assert_eq!(view.visible().len(), DEFAULT_MAX_CONTROLS);
        assert_eq!(view.total(), 101);
        assert!(view.lost_detail());

        // The preview fits, yet rows are missing from the data list, whichever
        // route the result takes.
        for route in [
            CaptureRoute::NativeImage,
            CaptureRoute::UnchangedScreen,
            CaptureRoute::TextOnly,
        ] {
            let path = view.recovery_file(route, &store).unwrap();
            let saved: Value =
                serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
            assert_eq!(saved["total_controls"], 101);
            let last = saved["controls"].as_array().unwrap().last().unwrap();
            assert_eq!(last["index"], 101);
            assert_eq!(last["label"], "choice 101");
        }
        assert_eq!(store.len(), 3);

        let long = [labelled(1, "L".repeat(121), None)];
        assert!(CaptureView::new(&long, DEFAULT_MAX_CONTROLS).lost_detail());
    }

    #[test]
    fn a_recovery_file_keeps_the_state_of_every_control() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let mut controls = dense_controls(41, "");
        controls[40].enabled = false;
        let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);

        let path = view
            .recovery_file(CaptureRoute::NativeImage, &store)
            .unwrap();

        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let last = saved["controls"].as_array().unwrap().last().unwrap();
        assert_eq!(last["index"], 41);
        assert_eq!(last["label"], "choice 41");
        assert_eq!(last["enabled"], false);
        assert_eq!(store.len(), 1);
        assert!(!store.is_empty());
    }

    #[test]
    fn repeated_dense_captures_keep_an_older_recovery_file() {
        use crate::screenshot_dedup::{FrameKey, ScreenshotDelivery, ScreenshotLedger};

        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let capped = dense_controls(101, "");
        let older = CaptureView::new(&capped, DEFAULT_MAX_CONTROLS)
            .recovery_file(CaptureRoute::TextOnly, &store)
            .unwrap();
        let mut dense = dense_controls(41, "");
        dense[40].enabled = false;

        // Twenty captures of a screen whose preview is clipped. The frame is
        // delivered as an image, then noted as unchanged twice, then delivered
        // again for as long as the session asks for it.
        let ledger = ScreenshotLedger::new();
        let frame = FrameKey::new("pixels", "viewport");
        let (mut images, mut texts) = (0, 0);
        for _ in 0..20 {
            let view = CaptureView::new(&dense, DEFAULT_MAX_CONTROLS);
            let route = match ledger.observe("dense", frame.clone()) {
                ScreenshotDelivery::Deliver(ticket) => {
                    assert!(ledger.commit(&ticket));
                    images += 1;
                    CaptureRoute::NativeImage
                }
                ScreenshotDelivery::Omit { .. } => CaptureRoute::UnchangedScreen,
            };
            let recovery_file = view.recovery_file(route, &store);
            match route {
                CaptureRoute::NativeImage => {
                    // The row past the preview, with its state, is in the file
                    // the result names.
                    let path = recovery_file.unwrap();
                    let saved: Value =
                        serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
                    let last = saved["controls"].as_array().unwrap().last().unwrap();
                    assert_eq!(last["label"], "choice 41");
                    assert_eq!(last["enabled"], false);
                }
                CaptureRoute::UnchangedScreen | CaptureRoute::TextOnly => {
                    assert_eq!(recovery_file, None, "a text result lists every control");
                    texts += 1;
                }
            }
        }
        assert_eq!(images, 7, "a frame is delivered every third capture");
        assert_eq!(texts, 13);
        assert!(older.exists(), "repeats never push an older file out");
        assert_eq!(store.len(), 1 + images);

        // A result without an image writes nothing either, however often the
        // same dense screen comes back.
        for _ in 0..20 {
            assert_eq!(
                CaptureView::new(&dense, DEFAULT_MAX_CONTROLS)
                    .recovery_file(CaptureRoute::TextOnly, &store),
                None
            );
        }
        assert_eq!(store.len(), 1 + images);
    }

    #[test]
    fn a_recovery_store_keeps_a_bounded_number_of_files() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let controls = dense_controls(41, "");
        assert!(store.is_empty());

        let mut newest = None;
        for _ in 0..MAX_RECOVERY_FILES + 5 {
            newest = store.spill(&controls);
        }

        assert_eq!(store.len(), MAX_RECOVERY_FILES);
        assert!(newest.unwrap().exists(), "the file just written is kept");
    }

    #[test]
    fn a_new_spill_removes_recovery_files_past_the_media_cache_age() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let hours_ago = |hours: u64| {
            SystemTime::now()
                .checked_sub(Duration::from_secs(hours * 3_600))
                .unwrap()
        };
        let backdate = |path: &Path, hours: u64| {
            let file = std::fs::File::options().write(true).open(path).unwrap();
            file.set_modified(hours_ago(hours)).unwrap();
        };
        let mut matching = Vec::new();
        for (name, age) in [("controls_aged.json", 25_u64), ("controls_recent.json", 23)] {
            let path = directory.path().join(name);
            std::fs::write(&path, b"{}").unwrap();
            backdate(&path, age);
            matching.push(path);
        }
        // A file another feature owns keeps its slot whatever its age.
        let foreign = directory.path().join("other_aged.json");
        std::fs::write(&foreign, b"{}").unwrap();
        backdate(&foreign, 25);

        let controls = dense_controls(41, "");
        let spilled = store.spill(&controls).unwrap();

        assert!(spilled.exists(), "the file just written is kept");
        assert!(!matching[0].exists(), "the aged capture file is gone");
        assert!(matching[1].exists(), "a recent capture file stays");
        assert!(foreign.exists(), "a differently named file stays");
        assert_eq!(store.len(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn a_dangling_recovery_symlink_never_bypasses_the_cap() {
        use std::os::unix::fs::symlink;

        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let controls = dense_controls(41, "");
        for _ in 0..MAX_RECOVERY_FILES {
            assert!(store.spill(&controls).is_some());
        }
        let link = directory.path().join("controls_bad.json");
        symlink(directory.path().join("missing-target"), &link).unwrap();
        assert_eq!(store.len(), MAX_RECOVERY_FILES + 1);

        assert!(store.spill(&controls).is_some());
        assert!(
            store.len() <= MAX_RECOVERY_FILES,
            "a dangling symlink cannot push the store above its cap"
        );
        assert!(std::fs::symlink_metadata(&link).is_err());
    }

    #[test]
    fn an_unremovable_recovery_directory_still_counts_against_the_cap() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let controls = dense_controls(41, "");
        for _ in 0..MAX_RECOVERY_FILES {
            assert!(store.spill(&controls).is_some());
        }
        let blocked = directory.path().join("controls_blocked.json");
        std::fs::create_dir(&blocked).unwrap();
        std::fs::write(blocked.join("keep"), "x").unwrap();
        assert_eq!(store.len(), MAX_RECOVERY_FILES + 1);

        assert!(store.spill(&controls).is_some());
        assert!(
            store.len() <= MAX_RECOVERY_FILES,
            "a directory that cannot be removed still consumes a slot"
        );
        assert!(blocked.is_dir());

        let only_directories = TempDir::new().unwrap();
        let blocked_store = RecoveryStore::new(only_directories.path());
        for index in 0..MAX_RECOVERY_FILES {
            let path = only_directories
                .path()
                .join(format!("controls_dir_{index}.json"));
            std::fs::create_dir(&path).unwrap();
            std::fs::write(path.join("keep"), "x").unwrap();
        }
        assert_eq!(blocked_store.spill(&controls), None);
        assert!(blocked_store.len() <= MAX_RECOVERY_FILES);
    }

    #[test]
    fn a_store_that_cannot_be_written_leaves_the_result_without_a_file() {
        let directory = TempDir::new().unwrap();
        // A file where the store's directory should be blocks its creation.
        let blocking = directory.path().join("blocking");
        std::fs::write(&blocking, "not a directory").unwrap();
        let blocked = RecoveryStore::new(blocking.join("controls"));
        let controls = dense_controls(41, "");
        let view = CaptureView::new(&controls, DEFAULT_MAX_CONTROLS);

        assert_eq!(blocked.spill(&controls), None);
        assert_eq!(
            view.recovery_file(CaptureRoute::NativeImage, &blocked),
            None
        );
        assert!(blocking.is_file());
    }

    #[test]
    fn the_frame_title_takes_over_only_once_a_list_carries_it() {
        let mut recorded = Some(WindowAnchor::new(7, 8, "Browser", "Draft"));
        // A page loading between the list and the frame retitles the window;
        // the new title counts only once a list carries it too.
        let relisted = WindowAnchor::new(7, 8, "Browser", "Draft - site");
        assert_eq!(
            match_frame_title(&mut recorded, "Draft - site", Some(&relisted)),
            None
        );
        assert_eq!(recorded.unwrap().title, "Draft - site");
        // A title no list carries, and an empty frame title, never take over.
        let mut untouched = Some(WindowAnchor::new(7, 8, "Browser", "Draft"));
        assert_eq!(match_frame_title(&mut untouched, "Other", None), None);
        assert_eq!(match_frame_title(&mut untouched, "", None), None);
        assert_eq!(untouched.unwrap().title, "Draft");
    }

    #[test]
    fn a_window_the_list_lacked_comes_back_as_the_hidden_row() {
        let hidden = WindowAnchor::new(9, 10, "Browser", "Minimized");
        let mut recorded = None;
        assert_eq!(
            match_frame_title(&mut recorded, "Minimized", Some(&hidden)),
            Some(hidden)
        );
    }

    fn desktop(
        controls: Vec<Control>,
        truncated: bool,
        max_elements: usize,
    ) -> DesktopElementCapture {
        DesktopElementCapture::new(
            CapturedControls {
                controls,
                size: CaptureSize::default(),
            },
            CuaWalkSignal::new(truncated, max_elements),
        )
    }

    #[test]
    fn a_partial_walk_labels_the_saved_tree_and_says_controls_may_be_missing() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let capture = desktop(dense_controls(41, ""), true, 0);

        let path = capture
            .recovery_file(CaptureRoute::NativeImage, &store)
            .unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let lines = capture.summary_lines(Some(&path));

        assert_eq!(saved["walk_truncated"], true);
        assert_eq!(saved["total_controls"], 41);
        assert_eq!(
            lines[0],
            format!(
                "partial element tree with untruncated labels saved to {}",
                path.display()
            )
        );
        assert_eq!(lines[1], capture.walk_note().unwrap());
        assert!(lines[1].contains("some controls may be missing"));
        assert!(capture.walk_truncated());
        assert_eq!(
            capture.walk_truncated_field(),
            Some(("walk_truncated", true))
        );
    }

    #[test]
    fn a_finished_walk_reads_exactly_as_the_full_tree() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let capture = desktop(dense_controls(41, ""), false, 0);

        let path = capture
            .recovery_file(CaptureRoute::NativeImage, &store)
            .unwrap();
        let saved: Value = serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let lines = capture.summary_lines(Some(&path));

        assert_eq!(saved.get("walk_truncated"), None);
        assert_eq!(lines.len(), 1);
        assert_eq!(
            lines[0],
            format!(
                "full element tree with untruncated labels saved to {}",
                path.display()
            )
        );
        assert_eq!(capture.walk_note(), None);
        assert!(!capture.is_partial());
        assert!(!capture.walk_truncated());
        assert_eq!(capture.walk_truncated_field(), None);
    }

    #[test]
    fn a_walk_at_the_requested_limit_is_partial_without_a_driver_flag() {
        let capture = desktop(dense_controls(3, ""), false, 3);

        assert!(capture.is_partial());
        assert_eq!(capture.element_tree_label(), "partial");
        assert!(
            capture
                .walk_note()
                .unwrap()
                .contains("capped at 3 elements")
        );
    }

    #[test]
    fn a_short_partial_walk_warns_without_spilling_a_file() {
        let directory = TempDir::new().unwrap();
        let store = RecoveryStore::new(directory.path());
        let capture = desktop(vec![control(1, 0, 0, 10, 10)], true, 0);

        assert_eq!(capture.recovery_file(CaptureRoute::TextOnly, &store), None);
        let lines = capture.summary_lines(None);
        assert_eq!(lines.len(), 1);
        assert!(lines[0].contains("stopped early"));
    }

    #[test]
    fn a_finished_walk_without_lost_detail_keeps_the_summary_empty() {
        let capture = desktop(vec![control(1, 0, 0, 10, 10)], false, 0);

        assert_eq!(capture.summary_lines(None), Vec::<String>::new());
    }
}
