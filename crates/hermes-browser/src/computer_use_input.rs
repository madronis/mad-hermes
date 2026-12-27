//! Pure input planning for computer-use gestures, key chords, and element drags.
//!
//! Every decision here is side-effect free: callers receive normalized
//! arguments or a refusal that explains why no input was sent. Keeping the
//! rules separate from the transport lets each platform and schema case be
//! covered by deterministic tests without a live window.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use serde_json::{Map, Value};

use crate::computer_use_controls::CaptureSize;

/// Role names that only display or group content and are safe under a point.
///
/// The names are spelled as each platform's driver spells them. An unlisted
/// role counts as an active control, because pressing it by mistake is worse
/// than refusing the gesture.
pub const PASSIVE_ROLES: &[&str] = &[
    "label",
    "static",
    "static text",
    "image",
    "icon",
    "separator",
    "paragraph",
    "heading",
    "panel",
    "section",
    "filler",
    "grouping",
    "list",
    "list item",
    "table",
    "table row",
    "table cell",
    "scroll pane",
    "viewport",
    "frame",
    "document web",
    "Text",
    "Image",
    "Separator",
    "Group",
    "Pane",
    "List",
    "ListItem",
    "Table",
    "DataItem",
    "Document",
    "Window",
    "AXStaticText",
    "AXImage",
    "AXHeading",
    "AXGroup",
    "AXList",
    "AXTable",
    "AXRow",
    "AXCell",
    "AXScrollArea",
    "AXWebArea",
    "AXWindow",
];

const MODIFIER_NAMES: &[&str] = &[
    "cmd", "command", "meta", "shift", "option", "alt", "ctrl", "control", "fn",
];

/// Normalize one modifier to the name accepted on every platform.
///
/// Alt is always sent as `"alt"` because the Linux and Windows drivers drop
/// `"option"` and press the bare key instead.
#[must_use]
pub fn normalize_modifier(raw: &str) -> String {
    let lowered = raw.trim().to_ascii_lowercase();
    match lowered.as_str() {
        "command" => "cmd".to_owned(),
        "option" => "alt".to_owned(),
        "control" => "ctrl".to_owned(),
        _ => lowered,
    }
}

/// Whether `raw` names a modifier the desktop backends can deliver.
#[must_use]
pub fn is_known_modifier(raw: &str) -> bool {
    matches!(
        normalize_modifier(raw).as_str(),
        "alt" | "ctrl" | "shift" | "cmd" | "meta" | "fn"
    )
}

/// Normalize a modifier list while preserving its order.
#[must_use]
pub fn normalize_modifiers<S: AsRef<str>>(modifiers: &[S]) -> Vec<String> {
    modifiers
        .iter()
        .map(|modifier| normalize_modifier(modifier.as_ref()))
        .collect()
}

/// Key and modifiers parsed from one chord string.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedKeyCombo {
    /// Primary non-modifier key, lowercased, when one was present.
    pub key: Option<String>,
    /// Canonical modifiers in the order they appeared.
    pub modifiers: Vec<String>,
}

/// Parse a chord such as `alt+Tab` or `Ctrl-Option-n`.
///
/// Every modifier is normalized through [`normalize_modifier`], so Alt is sent
/// as `"alt"` everywhere. A chord may name at most one non-modifier key token;
/// a second key or unknown modifier token is refused instead of silently
/// overwriting or dropping an earlier token.
pub fn parse_key_combo(keys: &str) -> Result<ParsedKeyCombo, String> {
    let mut modifiers = Vec::new();
    let mut key = None;
    for part in keys
        .split(['+', '-'])
        .map(str::trim)
        .filter(|part| !part.is_empty())
    {
        let lowered = part.to_ascii_lowercase();
        let normalized = normalize_modifier(&lowered);
        if MODIFIER_NAMES.contains(&normalized.as_str()) {
            modifiers.push(normalized);
        } else if key.is_some() {
            return Err(format!(
                "key chord contains more than one non-modifier key token, including '{part}'"
            ));
        } else {
            key = Some(lowered);
        }
    }
    Ok(ParsedKeyCombo { key, modifiers })
}

/// A refusal returned before any input can leave the process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputRefusal {
    /// Action the refusal applies to.
    pub action: String,
    /// Stable machine-readable code when the refusal has one.
    pub code: Option<&'static str>,
    /// Human-readable reason no input was sent.
    pub message: String,
}

impl InputRefusal {
    /// Build a refusal for `action` carrying `message`.
    #[must_use]
    pub fn new(action: impl Into<String>, message: impl Into<String>) -> Self {
        Self {
            action: action.into(),
            code: None,
            message: message.into(),
        }
    }

    /// Attach a stable machine-readable code to this refusal.
    #[must_use]
    pub fn with_code(mut self, code: &'static str) -> Self {
        self.code = Some(code);
        self
    }
}

/// Mouse button addressed by a gesture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GestureButton {
    /// Primary button.
    Left,
    /// Secondary button.
    Right,
    /// Auxiliary middle button.
    Middle,
}

impl GestureButton {
    /// Parse a button name, returning `None` for an unknown name.
    #[must_use]
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "left" => Some(Self::Left),
            "right" => Some(Self::Right),
            "middle" => Some(Self::Middle),
            _ => None,
        }
    }

    /// Wire name carried in normalized gesture arguments.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Left => "left",
            Self::Right => "right",
            Self::Middle => "middle",
        }
    }
}

fn display_refusal_value(value: &Value) -> String {
    match value {
        Value::String(text) => format!("'{text}'"),
        Value::Array(items) => {
            let rendered: Vec<String> = items
                .iter()
                .map(|item| match item {
                    Value::String(text) => format!("'{text}'"),
                    other => other.to_string(),
                })
                .collect();
            format!("[{}]", rendered.join(", "))
        }
        other => other.to_string(),
    }
}

/// Add button and held-key arguments that the live schema accepts, or refuse.
///
/// A strict driver rejects the whole action over a property its schema lacks.
/// An implied left button is therefore left out. Any other button or held key
/// that the schema cannot carry is refused before input, never downgraded to
/// a plain left gesture.
pub fn apply_gesture_args<S>(
    tool: &str,
    args: &mut Map<String, Value>,
    button: Option<&str>,
    modifiers: &[String],
    supports: &S,
) -> Result<(), InputRefusal>
where
    S: Fn(&str, &str) -> bool + ?Sized,
{
    let raw_button = button.unwrap_or("left");
    let button_norm = raw_button.trim().to_ascii_lowercase();
    if !matches!(button_norm.as_str(), "left" | "right" | "middle") {
        return Err(InputRefusal::new(
            tool,
            format!("unknown button '{raw_button}'; expected left, right, middle."),
        ));
    }
    let mut wanted: Vec<(&str, Value)> = Vec::new();
    if tool == "click" || button_norm != "left" {
        wanted.push(("button", Value::String(button_norm)));
    }
    if !modifiers.is_empty() {
        let normalized = normalize_modifiers(modifiers);
        wanted.push((
            "modifier",
            Value::Array(normalized.into_iter().map(Value::String).collect()),
        ));
    }
    // Some Windows schemas list `modifier` for double_click but ignore it.
    // A schema that also lists `button` is trusted with both properties.
    let ignore_modifier = tool == "double_click" && !supports(tool, "button");
    for &(name, ref value) in &wanted {
        let ignored = name == "modifier" && ignore_modifier;
        if tool != "click" && (ignored || !supports(tool, name)) {
            return Err(InputRefusal::new(
                tool,
                format!(
                    "This driver's {tool} cannot use {name} {}. No input was sent.",
                    display_refusal_value(value)
                ),
            ));
        }
    }
    for (name, value) in wanted {
        args.insert(name.to_owned(), value);
    }
    Ok(())
}

/// Refuse an element index that an earlier re-read already marked changed.
///
/// The capture's other rows stay usable. A write-only row is blocked for
/// pointer actions but still permitted for a value-only write.
#[must_use]
pub fn changed_refusal(
    name: &str,
    args: &Value,
    invalidated: &BTreeSet<i64>,
    write_only: &BTreeSet<i64>,
) -> Option<InputRefusal> {
    let blocked = |index: i64| {
        invalidated.contains(&index) || (name != "set_value" && write_only.contains(&index))
    };
    for field in ["element_index", "from_element", "to_element"] {
        if let Some(index) = args.get(field).and_then(Value::as_i64)
            && blocked(index)
        {
            return Some(
                InputRefusal::new(
                    name,
                    "Control changed since capture. No input was sent. Capture again.",
                )
                .with_code("stale_element"),
            );
        }
    }
    None
}

/// Axis-aligned rectangle in screen or screenshot pixels.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Rect {
    /// Left edge.
    pub x: f64,
    /// Top edge.
    pub y: f64,
    /// Width.
    pub width: f64,
    /// Height.
    pub height: f64,
}

impl Rect {
    /// Construct a rectangle from its origin and extent.
    #[must_use]
    pub const fn new(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    /// Right edge.
    #[must_use]
    pub fn right(self) -> f64 {
        self.x + self.width
    }

    /// Bottom edge.
    #[must_use]
    pub fn bottom(self) -> f64 {
        self.y + self.height
    }

    fn is_finite(self) -> bool {
        self.x.is_finite()
            && self.y.is_finite()
            && self.width.is_finite()
            && self.height.is_finite()
    }

    fn is_valid_frame(self) -> bool {
        self.is_finite() && self.width > 0.0 && self.height > 0.0
    }

    fn contains(self, x: f64, y: f64) -> bool {
        x >= self.x && y >= self.y && x < self.right() && y < self.bottom()
    }

    /// Read a rectangle with `x`, `y`, `width`, and `height` fields.
    #[must_use]
    pub fn from_bounds(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        Some(Self {
            x: object.get("x")?.as_f64()?,
            y: object.get("y")?.as_f64()?,
            width: object.get("width")?.as_f64()?,
            height: object.get("height")?.as_f64()?,
        })
    }

    /// Read a rectangle with `x`, `y`, `w`, and `h` fields.
    #[must_use]
    pub fn from_xywh(value: &Value) -> Option<Self> {
        let object = value.as_object()?;
        Some(Self {
            x: object.get("x")?.as_f64()?,
            y: object.get("y")?.as_f64()?,
            width: object.get("w")?.as_f64()?,
            height: object.get("h")?.as_f64()?,
        })
    }
}

fn inside(inner: Rect, outer: Rect) -> bool {
    outer.x <= inner.x
        && outer.y <= inner.y
        && inner.right() <= outer.right()
        && inner.bottom() <= outer.bottom()
}

/// One window element reported by a fresh driver read.
#[derive(Debug, Clone, PartialEq)]
pub struct UiElement {
    /// Driver element index.
    pub index: i64,
    /// Accessibility role exactly as the driver spells it.
    pub role: String,
    /// Visible label used to check that a row kept its identity.
    pub label: String,
    /// Screen-space bounds in the same space as overlays.
    pub bounds: Rect,
    /// Frame in screenshot pixels, as the drag tool expects.
    pub screenshot_frame: Option<Rect>,
    /// Driver identity token, when the schema provides one.
    pub element_token: Option<String>,
    /// Parent row index, when tree links are present.
    pub parent_index: Option<i64>,
    /// Depth in the driver tree, when tree links are present.
    pub depth: Option<i64>,
    /// Whether the label may mirror current contents and must not be retained.
    pub label_is_value: bool,
}

impl UiElement {
    /// Construct an element with a role and its two rectangles.
    #[must_use]
    pub fn new(
        index: i64,
        role: impl Into<String>,
        bounds: Rect,
        screenshot_frame: Option<Rect>,
    ) -> Self {
        Self {
            index,
            role: role.into(),
            label: String::new(),
            bounds,
            screenshot_frame,
            element_token: None,
            parent_index: None,
            depth: None,
            label_is_value: false,
        }
    }

    /// Set the element label.
    #[must_use]
    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = label.into();
        self
    }

    /// Set the element role.
    #[must_use]
    pub fn with_role(mut self, role: impl Into<String>) -> Self {
        self.role = role.into();
        self
    }

    /// Set the driver identity token.
    #[must_use]
    pub fn with_token(mut self, token: impl Into<String>) -> Self {
        self.element_token = Some(token.into());
        self
    }

    /// Set the tree parent index.
    #[must_use]
    pub fn with_parent(mut self, parent: i64) -> Self {
        self.parent_index = Some(parent);
        self
    }

    /// Set the tree depth.
    #[must_use]
    pub fn with_depth(mut self, depth: i64) -> Self {
        self.depth = Some(depth);
        self
    }

    /// Mark the label as mirroring current contents.
    #[must_use]
    pub fn with_label_is_value(mut self) -> Self {
        self.label_is_value = true;
        self
    }
}

/// An application menu, popup, or dialog open over the window.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct WindowOverlay {
    /// Screen-space bounds, or `None` when the driver did not report them.
    pub bounds: Option<Rect>,
}

impl WindowOverlay {
    /// Construct an overlay with known screen bounds.
    #[must_use]
    pub const fn new(bounds: Rect) -> Self {
        Self {
            bounds: Some(bounds),
        }
    }

    /// Construct an overlay whose bounds are unknown.
    #[must_use]
    pub const fn unknown() -> Self {
        Self { bounds: None }
    }
}

/// Fresh window read taken immediately before an element drag.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VerifiedWindowRead {
    /// Rows from the fresh read.
    pub elements: Vec<UiElement>,
    /// Screenshot pixel size.
    pub size: CaptureSize,
    /// Menus, popups, and dialogs open over the window.
    pub overlays: Vec<WindowOverlay>,
    /// Whether the driver left rows out of the read.
    pub truncated: bool,
}

impl VerifiedWindowRead {
    /// Parse one structured window read from driver JSON.
    #[must_use]
    pub fn from_window_state(state: &Value) -> Option<Self> {
        let object = state.as_object()?;
        let size = CaptureSize::from_window_state(state);
        let mut elements = Vec::new();
        for row in object
            .get("elements")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let Some(index) = row.get("element_index").and_then(Value::as_i64) else {
                continue;
            };
            let role = row
                .get("role")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let label = row
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            let bounds = row
                .get("frame")
                .and_then(Rect::from_xywh)
                .unwrap_or_default();
            let screenshot_frame = row.get("screenshot_frame").and_then(Rect::from_xywh);
            let element_token = row
                .get("element_token")
                .and_then(Value::as_str)
                .filter(|token| !token.is_empty())
                .map(str::to_owned);
            elements.push(UiElement {
                index,
                role,
                label,
                bounds,
                screenshot_frame,
                element_token,
                parent_index: row.get("parent_index").and_then(Value::as_i64),
                depth: row.get("depth").and_then(Value::as_i64),
                label_is_value: row
                    .get("label_is_value")
                    .and_then(Value::as_bool)
                    .unwrap_or(false),
            });
        }
        let mut overlays = Vec::new();
        for key in ["popups", "dialogs"] {
            for entry in object
                .get(key)
                .and_then(Value::as_array)
                .into_iter()
                .flatten()
            {
                let bounds = entry
                    .get("bounds")
                    .and_then(Rect::from_bounds)
                    .filter(|bounds| bounds.is_finite());
                overlays.push(WindowOverlay { bounds });
            }
        }
        Some(Self {
            elements,
            size,
            overlays,
            truncated: object.get("truncated").and_then(Value::as_bool) == Some(true),
        })
    }
}

/// Whether two rows still describe the same control.
///
/// Geometry and role must match. A label that may carry current contents is
/// not retained, so such rows match without comparing it.
#[must_use]
pub fn same_control(old: &UiElement, new: &UiElement) -> bool {
    if old.role != new.role || old.bounds != new.bounds {
        return false;
    }
    old.label == new.label || (old.label_is_value && new.label_is_value)
}

/// Keep only rows whose identity still matches the captured row.
#[must_use]
pub fn matching_rows(
    original: &BTreeMap<i64, UiElement>,
    fresh: &BTreeMap<i64, UiElement>,
    snapshot_id: Option<&str>,
) -> BTreeMap<i64, UiElement> {
    let mut verified = BTreeMap::new();
    for (index, old) in original {
        let Some(new) = fresh.get(index) else {
            continue;
        };
        if !same_control(old, new) {
            continue;
        }
        let old_token = old
            .element_token
            .as_deref()
            .filter(|token| !token.is_empty());
        let new_token = new
            .element_token
            .as_deref()
            .filter(|token| !token.is_empty());
        if let Some(old_token) = old_token {
            // A persistent driver token is the element's identity. The same
            // token matches cleanly; a missing or different token means the
            // row was replaced and must fail verification.
            if new_token != Some(old_token) {
                continue;
            }
        } else if let (Some(snapshot_id), Some(new_token)) = (snapshot_id, new_token) {
            // The original capture had no token. A fresh snapshot-scoped
            // token is accepted only for the requested snapshot and row.
            if new_token != format!("{snapshot_id}:{index}") {
                continue;
            }
        }
        verified.insert(*index, new.clone());
    }
    verified
}

fn ancestors(index: i64, rows: &[UiElement]) -> Vec<i64> {
    let mut chain = Vec::new();
    let mut current = index;
    loop {
        let parent = rows
            .iter()
            .find(|row| row.index == current)
            .and_then(|row| row.parent_index);
        let Some(parent) = parent else {
            break;
        };
        if !rows.iter().any(|row| row.index == parent) || chain.contains(&parent) {
            break;
        }
        chain.push(parent);
        current = parent;
    }
    chain
}

fn rounded_coordinate(value: f64) -> Option<i64> {
    if !value.is_finite() {
        return None;
    }
    let rounded = value.round_ties_even();
    if !rounded.is_finite() || rounded.abs() > 9.0e15 {
        return None;
    }
    rounded.to_string().parse::<i64>().ok()
}

/// Resolve one element's safe centre in screenshot pixels.
///
/// Returns the centre, or a reason no safe point exists. A point is refused
/// when its frame is missing or outside the window, when an open menu, popup,
/// or dialog covers it, and when another control overlaps or sits over it.
pub fn drag_point(
    index: i64,
    rows: &[UiElement],
    size: CaptureSize,
    overlays: &[WindowOverlay],
) -> Result<(i64, i64), String> {
    let Some(row) = rows.iter().find(|row| row.index == index) else {
        return Err(format!("Element {index} is not in the captured window."));
    };
    let Some(frame) = row.screenshot_frame.filter(|frame| frame.is_valid_frame()) else {
        return Err(format!(
            "The driver gave no screenshot position for element {index}."
        ));
    };
    if size.width <= 0 || size.height <= 0 {
        return Err(format!(
            "The driver gave no screenshot position for element {index}."
        ));
    }
    let Some(x) = rounded_coordinate(frame.x.midpoint(frame.right())) else {
        return Err(format!(
            "The middle of element {index} is outside the window."
        ));
    };
    let Some(y) = rounded_coordinate(frame.y.midpoint(frame.bottom())) else {
        return Err(format!(
            "The middle of element {index} is outside the window."
        ));
    };
    if x < 0 || x >= size.width || y < 0 || y >= size.height {
        return Err(format!(
            "The middle of element {index} is outside the window."
        ));
    }
    let center_x = row.bounds.x + row.bounds.width / 2.0;
    let center_y = row.bounds.y + row.bounds.height / 2.0;
    for overlay in overlays {
        let Some(area) = overlay.bounds.filter(|area| area.is_finite()) else {
            return Err(format!(
                "An open menu, popup or dialog covers the middle of element {index}."
            ));
        };
        // Four pixels of slack cover a scaled screenshot whose sent point is
        // slightly away from the exact screen-space middle.
        if area.x - 4.0 <= center_x
            && center_x <= area.x + area.width + 4.0
            && area.y - 4.0 <= center_y
            && center_y <= area.y + area.height + 4.0
        {
            return Err(format!(
                "An open menu, popup or dialog covers the middle of element {index}."
            ));
        }
    }
    let (Ok(point_x), Ok(point_y)) = (x.to_string().parse::<f64>(), y.to_string().parse::<f64>())
    else {
        return Err(format!(
            "The middle of element {index} is outside the window."
        ));
    };
    let above = ancestors(index, rows);
    let linked = row.depth.is_some();
    for other in rows {
        if other.index == index {
            continue;
        }
        let Some(other_frame) = other
            .screenshot_frame
            .filter(|frame| frame.is_valid_frame())
        else {
            continue;
        };
        if !other_frame.contains(point_x, point_y) {
            continue;
        }
        // A partly scrolled row can still report its full frame, so a middle
        // shared by an overlapping row leaves the owner of the point unknown.
        if !inside(frame, other_frame) && !inside(other_frame, frame) {
            return Err(format!(
                "The middle of element {index} is also on element {}.",
                other.index
            ));
        }
        // `encloses` names a row whose frame contains the target's frame. An
        // own container behind the target is fine. Content is safe only when
        // passive; a stranger drawn over the target is checked by frame.
        let encloses = inside(frame, other_frame);
        let stranger = linked && !ancestors(other.index, rows).contains(&index);
        if above.contains(&other.index) || (encloses && other_frame != frame && !linked) {
            continue;
        }
        if !PASSIVE_ROLES.contains(&other.role.as_str()) || (stranger && !encloses) {
            return Err(format!(
                "The middle of element {index} is on another control, element {} ({}).",
                other.index, other.role
            ));
        }
    }
    Ok((x, y))
}

/// Resolved drag endpoints in screenshot pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DragPoints {
    /// Source centre.
    pub from: (i64, i64),
    /// Target centre.
    pub to: (i64, i64),
}

/// Resolve both endpoints of an element drag from one verified read.
///
/// Nothing is returned unless both points are certain, distinct, and free of
/// overlapping controls or open menus. Every refusal names the fresh capture
/// needed before dragging by visible coordinates.
pub fn resolve_drag_points(
    read: &VerifiedWindowRead,
    from_element: i64,
    to_element: i64,
) -> Result<DragPoints, InputRefusal> {
    if read.truncated {
        return Err(InputRefusal::new(
            "drag",
            "This window has more elements than one read returns, so another control or menu \
             could cover either end unseen. No input was sent. Capture again, then drag by \
             visible coordinates.",
        )
        .with_code("element_not_visible"));
    }
    let from =
        drag_point(from_element, &read.elements, read.size, &read.overlays).map_err(|reason| {
            InputRefusal::new(
            "drag",
            format!(
                "{reason} No input was sent. Capture again before dragging by visible coordinates."
            ),
        )
        .with_code("element_not_visible")
        })?;
    let to = drag_point(to_element, &read.elements, read.size, &read.overlays).map_err(
        |reason| {
            InputRefusal::new(
                "drag",
                format!(
                    "{reason} No input was sent. Capture again before dragging by visible coordinates."
                ),
            )
            .with_code("element_not_visible")
        },
    )?;
    if from == to {
        return Err(InputRefusal::new(
            "drag",
            "Both elements have the same middle, so this would be a click. No input was sent.",
        )
        .with_code("element_not_visible"));
    }
    Ok(DragPoints { from, to })
}

/// Swap an element-based drag's endpoints for verified screenshot points.
///
/// The caller's coordinates are never used as a fallback: the approval named
/// the elements. On success both element endpoints are removed and the four
/// point fields are inserted.
pub fn place_element_drag(
    args: &mut Map<String, Value>,
    read: &VerifiedWindowRead,
) -> Result<DragPoints, InputRefusal> {
    let from = args.remove("from_element");
    let to = args.remove("to_element");
    let (Some(from), Some(to)) = (from, to) else {
        return Err(
            InputRefusal::new("drag", "drag requires both from_element and to_element.")
                .with_code("element_not_visible"),
        );
    };
    let (Some(from), Some(to)) = (from.as_i64(), to.as_i64()) else {
        return Err(
            InputRefusal::new("drag", "drag requires both from_element and to_element.")
                .with_code("element_not_visible"),
        );
    };
    let points = resolve_drag_points(read, from, to)?;
    args.remove("from_coordinate");
    args.remove("to_coordinate");
    args.insert("from_x".to_owned(), Value::from(points.from.0));
    args.insert("from_y".to_owned(), Value::from(points.from.1));
    args.insert("to_x".to_owned(), Value::from(points.to.0));
    args.insert("to_y".to_owned(), Value::from(points.to.1));
    Ok(points)
}

fn held_value(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    }
}

/// The button and held keys that the action's name does not already say.
///
/// Returns an empty string for a plain left gesture. Right- and middle-click
/// action names already carry their button, so only held keys are added.
#[must_use]
pub fn summarize_gesture(action: &str, args: &Value) -> String {
    let button = if matches!(action, "left_click" | "right_click" | "middle_click") {
        "left".to_owned()
    } else {
        match args.get("button") {
            Some(Value::String(text)) if !text.is_empty() => text.to_ascii_lowercase(),
            Some(Value::String(_) | Value::Null) | None => "left".to_owned(),
            Some(other) => other.to_string().to_ascii_lowercase(),
        }
    };
    let mut summary = String::new();
    if button != "left" {
        let _ = write!(summary, " with the {button} button");
    }
    if let Some(held) = args.get("modifiers").and_then(Value::as_array)
        && !held.is_empty()
    {
        let joined: Vec<String> = held
            .iter()
            .map(|value| normalize_modifier(&held_value(value)))
            .collect();
        let _ = write!(summary, " holding '{}'", joined.join("+"));
    }
    summary
}

fn format_pair(value: &Value) -> Option<String> {
    let array = value.as_array()?;
    let [first, second] = array.as_slice() else {
        return None;
    };
    Some(format!("({}, {})", held_value(first), held_value(second)))
}

fn format_endpoint(value: Option<&Value>) -> String {
    match value {
        None | Some(Value::Null) => "None".to_owned(),
        Some(Value::Number(number)) => number.to_string(),
        Some(other) => format_pair(other).unwrap_or_else(|| other.to_string()),
    }
}

/// One-line approval summary for a click-like action.
#[must_use]
pub fn summarize_click(action: &str, args: &Value, foreground_suffix: &str) -> String {
    let mut location = String::new();
    if let Some(element) = args.get("element").filter(|value| !value.is_null()) {
        location = format!(" element #{element}");
    } else if let Some(coordinate) = args.get("coordinate").filter(|value| !value.is_null()) {
        let rendered = format_pair(coordinate).unwrap_or_else(|| coordinate.to_string());
        location = format!(" at {rendered}");
    } else if let (Some(x), Some(y)) = (
        args.get("x").filter(|value| !value.is_null()),
        args.get("y").filter(|value| !value.is_null()),
    ) {
        location = format!(" at ({}, {})", held_value(x), held_value(y));
    }
    if location.is_empty()
        && let Some(label) = args
            .get("bound_label")
            .and_then(Value::as_str)
            .filter(|label| !label.is_empty())
    {
        let window = args
            .get("window_id")
            .map_or_else(|| "None".to_owned(), Value::to_string);
        location = format!(" named control '{label}' in window {window}");
    }
    let gesture = summarize_gesture(action, args);
    format!("{action}{location}{gesture}{foreground_suffix}")
}

/// One-line approval summary for a drag action.
#[must_use]
pub fn summarize_drag(args: &Value, foreground_suffix: &str) -> String {
    let has_elements = args
        .get("from_element")
        .is_some_and(|value| !value.is_null())
        && args.get("to_element").is_some_and(|value| !value.is_null());
    let coordinate_pair = |x_key: &str, y_key: &str| match (
        args.get(x_key).filter(|value| !value.is_null()),
        args.get(y_key).filter(|value| !value.is_null()),
    ) {
        (Some(x), Some(y)) => Some(format!("({}, {})", held_value(x), held_value(y))),
        _ => None,
    };
    let (from, to) = if has_elements {
        (
            format_endpoint(args.get("from_element")),
            format_endpoint(args.get("to_element")),
        )
    } else if args
        .get("from_coordinate")
        .is_some_and(|value| !value.is_null())
        || args
            .get("to_coordinate")
            .is_some_and(|value| !value.is_null())
    {
        (
            format_endpoint(args.get("from_coordinate")),
            format_endpoint(args.get("to_coordinate")),
        )
    } else {
        (
            coordinate_pair("from_x", "from_y").unwrap_or_else(|| "None".to_owned()),
            coordinate_pair("to_x", "to_y").unwrap_or_else(|| "None".to_owned()),
        )
    };
    let gesture = summarize_gesture("drag", args);
    format!("drag {from} \u{2192} {to}{gesture}{foreground_suffix}")
}

/// Approval summary for any supported pointer action.
#[must_use]
pub fn approval_summary(action: &str, args: &Value, foreground_suffix: &str) -> String {
    match action {
        "click" | "left_click" | "double_click" | "right_click" | "middle_click" => {
            summarize_click(action, args, foreground_suffix)
        }
        "drag" => summarize_drag(args, foreground_suffix),
        _ => format!("{action}{foreground_suffix}"),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use serde_json::json;

    fn strings(items: &[&str]) -> Vec<String> {
        items.iter().copied().map(str::to_owned).collect()
    }

    fn map(entries: impl IntoIterator<Item = (&'static str, Value)>) -> Map<String, Value> {
        entries
            .into_iter()
            .map(|(key, value)| (key.to_owned(), value))
            .collect()
    }

    fn schema(entries: &[(&str, &[&str])]) -> BTreeMap<String, BTreeSet<String>> {
        entries
            .iter()
            .map(|(tool, properties)| {
                (
                    (*tool).to_owned(),
                    properties.iter().copied().map(str::to_owned).collect(),
                )
            })
            .collect()
    }

    fn supports(schemas: &BTreeMap<String, BTreeSet<String>>, tool: &str, property: &str) -> bool {
        schemas
            .get(tool)
            .is_some_and(|properties| properties.contains(property))
    }

    fn full_schemas() -> BTreeMap<String, BTreeSet<String>> {
        schema(&[
            ("click", &["x", "y", "button", "modifier"]),
            ("double_click", &["x", "y", "button", "modifier"]),
            (
                "drag",
                &["from_x", "from_y", "to_x", "to_y", "button", "modifier"],
            ),
        ])
    }

    #[test]
    fn alt_is_sent_as_alt_for_key_combos_and_modified_clicks() {
        let combos = [
            ("alt+Tab", Some("tab"), strings(&["alt"])),
            ("Ctrl-Option-n", Some("n"), strings(&["ctrl", "alt"])),
            ("command+s", Some("s"), strings(&["cmd"])),
            ("Tab", Some("tab"), strings(&[])),
        ];
        for (input, key, modifiers) in combos {
            let parsed = parse_key_combo(input).unwrap();
            assert_eq!(parsed.key.as_deref(), key, "{input}");
            assert_eq!(parsed.modifiers, modifiers, "{input}");
        }
        assert_eq!(
            normalize_modifiers(&["option", "shift"]),
            strings(&["alt", "shift"])
        );

        let schemas = full_schemas();
        let inspector = |tool: &str, property: &str| supports(&schemas, tool, property);
        let mut args = map([("x", json!(5)), ("y", json!(5))]);
        assert_eq!(
            apply_gesture_args(
                "click",
                &mut args,
                None,
                &strings(&["option", "shift"]),
                &inspector,
            ),
            Ok(())
        );
        assert_eq!(args["button"], json!("left"));
        assert_eq!(args["modifier"], json!(["alt", "shift"]));
    }

    #[test]
    fn key_combo_rejects_multiple_non_modifier_tokens() {
        for input in ["ctrl+hyper+a", "super+hyper+x", "a+b"] {
            assert!(parse_key_combo(input).is_err(), "{input}");
        }
    }

    #[test]
    fn plain_double_click_carries_nothing_a_strict_schema_refuses() {
        let schemas = schema(&[("double_click", &["x", "y"])]);
        let inspector = |tool: &str, property: &str| supports(&schemas, tool, property);
        let no_modifiers = Vec::<String>::new();
        for mode in [None, Some("foreground")] {
            let mut args = map([("x", json!(5)), ("y", json!(5))]);
            if let Some(mode) = mode {
                args.insert("delivery_mode".to_owned(), json!(mode));
            }
            let expected = args.clone();
            assert_eq!(
                apply_gesture_args("double_click", &mut args, None, &no_modifiers, &inspector,),
                Ok(())
            );
            assert_eq!(args, expected);
            assert_eq!(args.get("button"), None);
            assert_eq!(args.get("modifier"), None);
        }
    }

    #[test]
    fn modified_or_non_left_double_click_is_refused_or_sent_whole() {
        let no_modifiers = Vec::<String>::new();
        let gestures = [
            ("right", strings(&[]), json!({"button": "right"})),
            ("middle", strings(&[]), json!({"button": "middle"})),
            ("left", strings(&["option"]), json!({"modifier": ["alt"]})),
        ];
        for (name, modifiers, wire) in &gestures {
            let button = if *name == "left" { None } else { Some(*name) };
            let strict = schema(&[("double_click", &["x", "y"])]);
            let strict_support = |tool: &str, property: &str| supports(&strict, tool, property);
            let mut args = map([("x", json!(5)), ("y", json!(5))]);
            let before = args.clone();
            let refusal = apply_gesture_args(
                "double_click",
                &mut args,
                button,
                modifiers,
                &strict_support,
            )
            .unwrap_err();
            assert_eq!(refusal.action, "double_click", "{name}");
            assert_eq!(args, before, "{name}");

            let windows = schema(&[("double_click", &["x", "y", "modifier"])]);
            let windows_support = |tool: &str, property: &str| supports(&windows, tool, property);
            let mut args = map([("x", json!(5)), ("y", json!(5))]);
            let before = args.clone();
            let refusal = apply_gesture_args(
                "double_click",
                &mut args,
                button,
                modifiers,
                &windows_support,
            )
            .unwrap_err();
            assert_eq!(refusal.action, "double_click", "windows {name}");
            assert_eq!(args, before, "windows {name}");
            let mut plain = map([("x", json!(5)), ("y", json!(5))]);
            assert_eq!(
                apply_gesture_args(
                    "double_click",
                    &mut plain,
                    None,
                    &no_modifiers,
                    &windows_support,
                ),
                Ok(())
            );
            assert_eq!(plain, map([("x", json!(5)), ("y", json!(5))]));

            let full = full_schemas();
            let full_support = |tool: &str, property: &str| supports(&full, tool, property);
            let mut args = map([("x", json!(5)), ("y", json!(5))]);
            assert_eq!(
                apply_gesture_args("double_click", &mut args, button, modifiers, &full_support,),
                Ok(()),
                "{name}"
            );
            let mut wire_fields = Map::new();
            for key in ["button", "modifier"] {
                if let Some(value) = args.get(key) {
                    wire_fields.insert(key.to_owned(), value.clone());
                }
            }
            assert_eq!(Value::Object(wire_fields), wire.clone(), "{name}");
        }
    }

    #[test]
    fn modified_or_non_left_drag_is_refused_or_sent_whole() {
        let no_modifiers = Vec::<String>::new();
        let gestures = [
            ("right", strings(&[]), json!({"button": "right"})),
            ("middle", strings(&[]), json!({"button": "middle"})),
            ("left", strings(&["option"]), json!({"modifier": ["alt"]})),
            ("left", strings(&[]), json!({})),
        ];
        for (name, modifiers, wire) in &gestures {
            let button = if *name == "left" { None } else { Some(*name) };
            let strict = schema(&[("drag", &["from_x", "from_y", "to_x", "to_y"])]);
            let strict_support = |tool: &str, property: &str| supports(&strict, tool, property);
            let base = map([("from_x", json!(1)), ("from_y", json!(2))]);
            let mut args = base.clone();
            let result = apply_gesture_args("drag", &mut args, button, modifiers, &strict_support);
            if wire.as_object().is_some_and(Map::is_empty) {
                assert_eq!(result, Ok(()), "{name}");
                assert_eq!(args, base, "{name}");
            } else {
                assert!(result.is_err(), "{name}");
                assert_eq!(args, base, "{name}");
            }

            let full = full_schemas();
            let full_support = |tool: &str, property: &str| supports(&full, tool, property);
            let mut args = base.clone();
            assert_eq!(
                apply_gesture_args("drag", &mut args, button, modifiers, &full_support),
                Ok(()),
                "{name}"
            );
            let mut wire_fields = Map::new();
            for key in ["button", "modifier"] {
                if let Some(value) = args.get(key) {
                    wire_fields.insert(key.to_owned(), value.clone());
                }
            }
            assert_eq!(Value::Object(wire_fields), wire.clone(), "{name}");
            let mut plain = base.clone();
            assert_eq!(
                apply_gesture_args("drag", &mut plain, None, &no_modifiers, &full_support,),
                Ok(())
            );
        }
        let unknown = schema(&[("drag", &["from_x"])]);
        let unknown_support = |tool: &str, property: &str| supports(&unknown, tool, property);
        let refusal = apply_gesture_args(
            "drag",
            &mut map([("from_x", json!(1))]),
            Some("side"),
            &no_modifiers,
            &unknown_support,
        )
        .unwrap_err();
        assert!(refusal.message.contains("unknown button"));
    }

    #[test]
    fn windows_double_click_with_a_held_key_is_refused_not_sent_plain() {
        let windows = schema(&[("double_click", &["x", "y", "modifier"])]);
        let supports_windows = |tool: &str, property: &str| supports(&windows, tool, property);
        let mut args = map([("x", json!(5)), ("y", json!(5))]);
        let before = args.clone();
        let refusal = apply_gesture_args(
            "double_click",
            &mut args,
            None,
            &strings(&["alt"]),
            &supports_windows,
        )
        .unwrap_err();
        assert_eq!(refusal.action, "double_click");
        assert!(refusal.message.contains("cannot use modifier"));
        assert!(refusal.message.contains("No input was sent"));
        assert_eq!(args, before);

        let full = schema(&[("double_click", &["x", "y", "button", "modifier"])]);
        let supports_full = |tool: &str, property: &str| supports(&full, tool, property);
        let mut args = map([("x", json!(5)), ("y", json!(5))]);
        assert_eq!(
            apply_gesture_args(
                "double_click",
                &mut args,
                None,
                &strings(&["option"]),
                &supports_full,
            ),
            Ok(())
        );
        assert_eq!(args["modifier"], json!(["alt"]));
        assert_eq!(args.get("button"), None);
    }

    #[test]
    fn approval_prompts_name_a_non_left_button_and_held_keys() {
        let drag = json!({
            "from_element": 3,
            "to_element": 5,
            "button": "right",
            "modifiers": ["ctrl", "alt"],
        });
        assert_eq!(
            approval_summary("drag", &drag, ""),
            "drag 3 \u{2192} 5 with the right button holding 'ctrl+alt'"
        );
        let plain_drag = json!({
            "from_element": 3,
            "to_element": 5,
            "button": "left",
            "modifiers": [],
        });
        assert_eq!(
            approval_summary("drag", &plain_drag, ""),
            "drag 3 \u{2192} 5"
        );
        let middle = json!({"coordinate": [5, 6], "button": "middle"});
        assert_eq!(
            approval_summary("click", &middle, ""),
            "click at (5, 6) with the middle button"
        );
        let held = json!({"coordinate": [5, 6], "modifiers": ["shift"]});
        assert_eq!(
            approval_summary("double_click", &held, ""),
            "double_click at (5, 6) holding 'shift'"
        );
        let right_with_left = json!({"coordinate": [5, 6], "button": "left"});
        assert_eq!(
            approval_summary("right_click", &right_with_left, ""),
            "right_click at (5, 6)"
        );
        assert_eq!(
            approval_summary("drag", &drag, " [FOREGROUND]"),
            "drag 3 \u{2192} 5 with the right button holding 'ctrl+alt' [FOREGROUND]"
        );
    }

    const SCREEN_OFFSET_X: f64 = 75.0;
    const SCREEN_OFFSET_Y: f64 = 89.0;

    fn row(index: i64, label: &str, x: f64, y: f64, width: f64, height: f64) -> UiElement {
        UiElement::new(
            index,
            "button",
            Rect::new(x + SCREEN_OFFSET_X, y + SCREEN_OFFSET_Y, width, height),
            Some(Rect::new(x, y, width, height)),
        )
        .with_label(label)
        .with_token(format!("s0:{index}"))
    }

    fn card() -> UiElement {
        row(0, "Card", 20.0, 40.0, 120.0, 40.0)
    }

    fn bin() -> UiElement {
        row(1, "Bin", 360.0, 60.0, 180.0, 80.0)
    }

    fn page() -> UiElement {
        row(2, "page", 0.0, 0.0, 760.0, 420.0)
            .with_role("canvas")
            .with_depth(0)
    }

    fn linked_rows() -> Vec<UiElement> {
        vec![
            card().with_parent(2).with_depth(1),
            bin().with_parent(2).with_depth(1),
            page(),
        ]
    }

    fn overlay(x: f64, y: f64) -> WindowOverlay {
        WindowOverlay::new(Rect::new(
            x + SCREEN_OFFSET_X,
            y + SCREEN_OFFSET_Y,
            160.0,
            80.0,
        ))
    }

    fn window_read(
        rows: &[UiElement],
        scale: f64,
        size: CaptureSize,
        overlays: Vec<WindowOverlay>,
        truncated: bool,
    ) -> VerifiedWindowRead {
        let elements = rows
            .iter()
            .map(|element| {
                let screenshot_frame = element.screenshot_frame.map(|frame| {
                    Rect::new(
                        frame.x * scale,
                        frame.y * scale,
                        frame.width * scale,
                        frame.height * scale,
                    )
                });
                UiElement {
                    screenshot_frame,
                    ..element.clone()
                }
            })
            .collect();
        VerifiedWindowRead {
            elements,
            size,
            overlays,
            truncated,
        }
    }

    #[test]
    fn element_drag_uses_screenshot_pixel_centres_at_every_scale() {
        let on_card = row(3, "Buy milk", 70.0, 50.0, 20.0, 20.0)
            .with_role("label")
            .with_parent(0)
            .with_depth(1);
        let backdrop = row(4, "backdrop", 0.0, 0.0, 760.0, 420.0)
            .with_role("panel")
            .with_parent(2)
            .with_depth(1);
        let mut linked = linked_rows();
        linked.push(on_card);
        linked.push(backdrop);
        let cases = [
            (
                vec![
                    card(),
                    bin(),
                    row(2, "icon", 70.0, 50.0, 20.0, 20.0).with_role("icon"),
                    row(3, "panel", 0.0, 0.0, 760.0, 420.0).with_role("panel"),
                ],
                vec![overlay(200.0, 300.0)],
                "no tree links",
            ),
            (linked, vec![overlay(200.0, 300.0)], "tree links"),
        ];
        for (rows, overlays, label) in cases {
            for (scale, size, from, to) in [
                (1.0, CaptureSize::new(760, 420), (80, 60), (450, 100)),
                (2.0, CaptureSize::new(1520, 840), (160, 120), (900, 200)),
            ] {
                let read = window_read(&rows, scale, size, overlays.clone(), false);
                let points = resolve_drag_points(&read, 0, 1).unwrap();
                assert_eq!(points.from, from, "{label} scale {scale}");
                assert_eq!(points.to, to, "{label} scale {scale}");
            }
        }
    }

    #[test]
    fn element_drag_never_lands_on_another_control_or_open_menu() {
        let on_card = |role: &str| row(3, "Overlay", 70.0, 50.0, 20.0, 20.0).with_role(role);
        let mut nested_linked = linked_rows();
        nested_linked.push(on_card("slider").with_parent(0).with_depth(1));
        let mut stranger_label = linked_rows();
        stranger_label.push(
            row(3, "Saved", 70.0, 50.0, 20.0, 20.0)
                .with_role("label")
                .with_parent(2)
                .with_depth(1),
        );
        let mut unknown_role = linked_rows();
        unknown_role.push(
            row(4, "Clear", 400.0, 80.0, 100.0, 40.0)
                .with_role("some new role")
                .with_parent(1)
                .with_depth(1),
        );
        let mut modal = linked_rows();
        modal.push(
            row(3, "Sheet", 0.0, 0.0, 760.0, 420.0)
                .with_role("dialog")
                .with_parent(2)
                .with_depth(1),
        );
        let cases = [
            (
                "nested",
                vec![card(), bin(), on_card("slider")],
                Vec::new(),
                false,
            ),
            ("nested linked", nested_linked, Vec::new(), false),
            ("unknown role", unknown_role, Vec::new(), false),
            ("stranger label", stranger_label, Vec::new(), false),
            ("modal", modal, Vec::new(), false),
            (
                "menu on target",
                vec![card(), bin()],
                vec![overlay(400.0, 60.0)],
                false,
            ),
            (
                "menu on source",
                vec![card(), bin()],
                vec![overlay(40.0, 40.0)],
                false,
            ),
            (
                "dialog",
                vec![card(), bin()],
                vec![overlay(400.0, 60.0)],
                false,
            ),
            (
                "unknown overlay bounds",
                vec![card(), bin()],
                vec![WindowOverlay::unknown()],
                false,
            ),
        ];
        for (name, rows, overlays, truncated) in cases {
            let read = window_read(&rows, 1.0, CaptureSize::new(760, 420), overlays, truncated);
            let refusal = resolve_drag_points(&read, 0, 1).unwrap_err();
            assert_eq!(refusal.action, "drag", "{name}");
            assert_eq!(refusal.code, Some("element_not_visible"), "{name}");
            assert!(refusal.message.contains("No input was sent"), "{name}");
            assert!(
                refusal
                    .message
                    .contains("Capture again before dragging by visible coordinates."),
                "{name}: {}",
                refusal.message
            );
        }
        let read = window_read(
            &[card(), bin()],
            1.0,
            CaptureSize::new(760, 420),
            Vec::new(),
            true,
        );
        let refusal = resolve_drag_points(&read, 0, 1).unwrap_err();
        assert!(
            refusal
                .message
                .contains("Capture again, then drag by visible coordinates."),
            "{}",
            refusal.message
        );
    }

    #[test]
    fn element_drag_refuses_overlapping_outside_or_identical_points() {
        let overlapped = vec![card(), bin(), row(2, "Below", 20.0, 58.0, 250.0, 60.0)];
        let outside = vec![row(0, "Card", -90.0, 40.0, 120.0, 40.0), bin()];
        for (name, rows, from, to) in [
            ("overlapped", overlapped, 0, 1),
            ("outside", outside, 0, 1),
            ("same", vec![card(), bin()], 0, 0),
        ] {
            let read = window_read(&rows, 1.0, CaptureSize::new(760, 420), Vec::new(), false);
            let refusal = resolve_drag_points(&read, from, to).unwrap_err();
            assert_eq!(refusal.action, "drag", "{name}");
            assert_eq!(refusal.code, Some("element_not_visible"), "{name}");
            assert!(refusal.message.contains("No input was sent"), "{name}");
        }
        let read = window_read(
            &[card(), bin()],
            1.0,
            CaptureSize::new(760, 420),
            Vec::new(),
            false,
        );
        assert_eq!(
            resolve_drag_points(&read, 0, 0).unwrap_err().message,
            "Both elements have the same middle, so this would be a click. No input was sent."
        );
    }

    #[test]
    fn matching_rows_accepts_same_persistent_token_and_rejects_changed_rows() {
        let original: BTreeMap<i64, UiElement> = [card(), bin()]
            .into_iter()
            .map(|element| (element.index, element))
            .collect();
        let as_map = |rows: Vec<UiElement>| -> BTreeMap<i64, UiElement> {
            rows.into_iter()
                .map(|element| (element.index, element))
                .collect()
        };

        let verified = matching_rows(&original, &as_map(vec![card(), bin()]), Some("s1"));
        assert_eq!(verified.len(), 2);
        assert!(verified.contains_key(&0));
        assert!(verified.contains_key(&1));

        let moved = as_map(vec![row(0, "Card", 20.0, 100.0, 120.0, 40.0), bin()]);
        let verified = matching_rows(&original, &moved, Some("s1"));
        assert!(!verified.contains_key(&0));
        assert_eq!(verified.len(), 1);
        assert!(verified.contains_key(&1));

        let resized = as_map(vec![card(), row(1, "Bin", 360.0, 60.0, 90.0, 80.0)]);
        let verified = matching_rows(&original, &resized, Some("s1"));
        assert!(!verified.contains_key(&1));
        assert_eq!(verified.len(), 1);
        assert!(verified.contains_key(&0));

        let renamed = as_map(vec![card(), bin().with_label("Delete")]);
        let verified = matching_rows(&original, &renamed, Some("s1"));
        assert!(!verified.contains_key(&1));
        assert_eq!(verified.len(), 1);
        assert!(verified.contains_key(&0));

        let replaced = vec![card(), bin().with_token("s1:1".to_string())];
        let replaced_map = as_map(replaced);
        let verified = matching_rows(&original, &replaced_map, Some("s1"));
        assert!(!verified.contains_key(&1));
        assert_eq!(verified.len(), 1);
        assert!(verified.contains_key(&0));

        let vanished = as_map(vec![card()]);
        let verified = matching_rows(&original, &vanished, Some("s1"));
        assert!(!verified.contains_key(&1));
        assert_eq!(verified.len(), 1);
        assert!(verified.contains_key(&0));
    }

    #[test]
    fn an_element_drag_replaces_elements_with_centres_and_ignores_coordinates() {
        let read = window_read(
            &[card(), bin()],
            1.0,
            CaptureSize::new(760, 420),
            Vec::new(),
            false,
        );
        let mut args = map([
            ("from_element", json!(0)),
            ("to_element", json!(1)),
            ("from_coordinate", json!([1, 2])),
            ("to_coordinate", json!([3, 4])),
        ]);
        let points = place_element_drag(&mut args, &read).unwrap();
        assert_eq!(
            points,
            DragPoints {
                from: (80, 60),
                to: (450, 100)
            }
        );
        assert_eq!(args.get("from_element"), None);
        assert_eq!(args.get("to_element"), None);
        assert_eq!(args.get("from_coordinate"), None);
        assert_eq!(args.get("to_coordinate"), None);
        assert_eq!(args["from_x"], json!(80));
        assert_eq!(args["from_y"], json!(60));
        assert_eq!(args["to_x"], json!(450));
        assert_eq!(args["to_y"], json!(100));

        let mut bad = map([
            ("from_element", json!(0)),
            ("to_element", json!(99)),
            ("from_coordinate", json!([1, 2])),
            ("to_coordinate", json!([3, 4])),
        ]);
        let refusal = place_element_drag(&mut bad, &read).unwrap_err();
        assert_eq!(refusal.code, Some("element_not_visible"));
        assert_eq!(bad.get("from_x"), None);
        assert_eq!(bad.get("to_x"), None);
    }

    #[test]
    fn changed_indices_are_refused_before_input() {
        let invalidated = BTreeSet::from([3]);
        let write_only = BTreeSet::from([5]);
        let drag_args = json!({"from_element": 3, "to_element": 5});
        let refusal = changed_refusal("drag", &drag_args, &invalidated, &write_only).unwrap();
        assert_eq!(refusal.action, "drag");
        assert_eq!(refusal.code, Some("stale_element"));
        assert_eq!(
            refusal.message,
            "Control changed since capture. No input was sent. Capture again."
        );
        assert_eq!(
            changed_refusal(
                "drag",
                &json!({"from_element": 0, "to_element": 1}),
                &invalidated,
                &write_only,
            ),
            None
        );
        assert_eq!(
            changed_refusal(
                "set_value",
                &json!({"element_index": 5}),
                &invalidated,
                &write_only,
            ),
            None
        );
        assert!(
            changed_refusal(
                "set_value",
                &json!({"element_index": 3}),
                &invalidated,
                &write_only,
            )
            .is_some()
        );
    }

    #[test]
    fn window_state_json_parses_rows_overlays_and_truncation() {
        let state = json!({
            "screenshot_width": 1520,
            "screenshot_height": 840,
            "truncated": true,
            "elements": [{
                "element_index": 0,
                "role": "button",
                "label": "Card",
                "element_token": "s0:0",
                "frame": {"x": 95, "y": 129, "w": 120, "h": 40},
                "screenshot_frame": {"x": 40, "y": 80, "w": 240, "h": 80},
                "parent_index": 2,
                "depth": 1,
            }],
            "popups": [{"window_id": 77, "bounds": {"x": 275, "y": 389, "width": 160, "height": 80}}],
            "dialogs": [{"window_id": 78}],
        });
        let read = VerifiedWindowRead::from_window_state(&state).unwrap();
        assert_eq!(read.size, CaptureSize::new(1520, 840));
        assert!(read.truncated);
        assert_eq!(read.elements.len(), 1);
        assert_eq!(read.elements[0].index, 0);
        assert_eq!(read.elements[0].parent_index, Some(2));
        assert_eq!(read.elements[0].depth, Some(1));
        assert_eq!(
            read.elements[0].screenshot_frame,
            Some(Rect::new(40.0, 80.0, 240.0, 80.0))
        );
        assert_eq!(read.overlays.len(), 2);
        assert_eq!(
            read.overlays[0].bounds,
            Some(Rect::new(275.0, 389.0, 160.0, 80.0))
        );
        assert_eq!(read.overlays[1].bounds, None);
    }
}
