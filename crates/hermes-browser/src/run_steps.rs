//! Strictly validated, ordered batches of existing computer-use input actions.

#![forbid(unsafe_code)]

use std::fmt;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::cdp::MAX_DOM_SNAPSHOT_CHARS;
use crate::computer_use_input::{is_known_modifier, normalize_modifiers};
use crate::session::Viewport;
use crate::tools::{required_key, required_text_value};

/// Maximum number of input actions accepted in one batch.
pub const MAX_BATCH_STEPS: usize = 16;
/// Maximum time allowed for one dispatched step.
pub const MAX_STEP_DURATION: Duration = Duration::from_secs(30);
/// Maximum time allowed for an entire step batch.
pub const MAX_BATCH_DURATION: Duration = Duration::from_secs(120);
/// Maximum pause one batch step may ask for, in milliseconds.
pub const MAX_STEP_WAIT_MS: u64 = 10_000;
const MAX_SCROLL_DELTA: f64 = 10_000.0;

/// Input actions which may appear in a batch step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepAction {
    /// Move the pointer without clicking.
    MouseMove,
    /// Click a mouse button once, defaulting to the primary button.
    Click,
    /// Click the primary button once.
    LeftClick,
    /// Click the secondary button once.
    RightClick,
    /// Click the auxiliary middle button once.
    MiddleClick,
    /// Click a mouse button twice, defaulting to the primary button.
    DoubleClick,
    /// Drag a mouse button between two viewport points.
    Drag,
    /// Insert text into the focused element.
    Type,
    /// Press and release one key or chord.
    Key,
    /// Scroll at a viewport coordinate.
    Scroll,
    /// Pause the batch for a bounded time without touching the page.
    Wait,
}

impl StepAction {
    /// Return the existing single-action name for this step.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::MouseMove => "mouse_move",
            Self::Click => "click",
            Self::LeftClick => "left_click",
            Self::RightClick => "right_click",
            Self::MiddleClick => "middle_click",
            Self::DoubleClick => "double_click",
            Self::Drag => "drag",
            Self::Type => "type",
            Self::Key => "key",
            Self::Scroll => "scroll",
            Self::Wait => "wait",
        }
    }

    fn parse(raw: &str) -> Option<Self> {
        match raw {
            "mouse_move" => Some(Self::MouseMove),
            "click" => Some(Self::Click),
            "left_click" => Some(Self::LeftClick),
            "right_click" => Some(Self::RightClick),
            "middle_click" => Some(Self::MiddleClick),
            "double_click" => Some(Self::DoubleClick),
            "drag" => Some(Self::Drag),
            "type" => Some(Self::Type),
            "key" => Some(Self::Key),
            "scroll" => Some(Self::Scroll),
            "wait" => Some(Self::Wait),
            _ => None,
        }
    }

    const fn requires_coordinates(self) -> bool {
        matches!(
            self,
            Self::MouseMove
                | Self::Click
                | Self::LeftClick
                | Self::RightClick
                | Self::MiddleClick
                | Self::DoubleClick
                | Self::Scroll
        )
    }
}

/// Typed arguments for one batch step.
///
/// Constructing a value directly does not validate it. Use [`StepBatch::from_steps`]
/// to validate all steps before execution.
#[derive(Debug, Clone, PartialEq)]
pub struct BatchStep {
    /// Input action to dispatch.
    pub action: StepAction,
    /// Horizontal viewport coordinate.
    pub x: Option<f64>,
    /// Vertical viewport coordinate.
    pub y: Option<f64>,
    /// Mouse button for a click or drag gesture.
    pub button: Option<String>,
    /// Held modifier names for a click, double-click, or drag gesture.
    pub modifiers: Option<Vec<String>>,
    /// Drag source horizontal coordinate.
    pub from_x: Option<f64>,
    /// Drag source vertical coordinate.
    pub from_y: Option<f64>,
    /// Drag target horizontal coordinate.
    pub to_x: Option<f64>,
    /// Drag target vertical coordinate.
    pub to_y: Option<f64>,
    /// Drag source coordinate pair.
    pub from_coordinate: Option<(f64, f64)>,
    /// Drag target coordinate pair.
    pub to_coordinate: Option<(f64, f64)>,
    /// Drag source element index.
    pub from_element: Option<i64>,
    /// Drag target element index.
    pub to_element: Option<i64>,
    /// Fresh driver window state used to verify an element drag.
    pub window_state: Option<Value>,
    /// Text for [`StepAction::Type`].
    pub text: Option<String>,
    /// Key for [`StepAction::Key`].
    pub key: Option<String>,
    /// Horizontal wheel delta for [`StepAction::Scroll`].
    pub delta_x: Option<f64>,
    /// Vertical wheel delta for [`StepAction::Scroll`].
    pub delta_y: Option<f64>,
    /// Pause length in milliseconds for [`StepAction::Wait`].
    pub wait_ms: Option<u64>,
}

impl BatchStep {
    /// Construct a step with no arguments, ready for typed population and validation.
    #[must_use]
    pub const fn new(action: StepAction) -> Self {
        Self {
            action,
            x: None,
            y: None,
            button: None,
            modifiers: None,
            from_x: None,
            from_y: None,
            to_x: None,
            to_y: None,
            from_coordinate: None,
            to_coordinate: None,
            from_element: None,
            to_element: None,
            window_state: None,
            text: None,
            key: None,
            delta_x: None,
            delta_y: None,
            wait_ms: None,
        }
    }

    fn from_json(value: &Value, index: usize) -> Result<Self, BatchValidationError> {
        let object = value.as_object().ok_or_else(|| {
            BatchValidationError::step(index, BatchValidationErrorKind::StepNotObject)
        })?;
        let action = match object.get("action") {
            Some(Value::String(raw)) => StepAction::parse(raw).ok_or_else(|| {
                BatchValidationError::step(index, BatchValidationErrorKind::UnsupportedAction)
            })?,
            Some(_) => {
                return Err(BatchValidationError::step(
                    index,
                    BatchValidationErrorKind::ActionNotString,
                ));
            }
            None => {
                return Err(BatchValidationError::step(
                    index,
                    BatchValidationErrorKind::MissingAction,
                ));
            }
        };
        if object.keys().any(|key| {
            !matches!(
                key.as_str(),
                "action"
                    | "x"
                    | "y"
                    | "button"
                    | "modifiers"
                    | "from_x"
                    | "from_y"
                    | "to_x"
                    | "to_y"
                    | "from_coordinate"
                    | "to_coordinate"
                    | "from_element"
                    | "to_element"
                    | "window_state"
                    | "text"
                    | "key"
                    | "delta_x"
                    | "delta_y"
                    | "wait_ms"
            )
        }) {
            return Err(BatchValidationError::step(
                index,
                BatchValidationErrorKind::UnsupportedField,
            ));
        }
        Ok(Self {
            action,
            x: optional_number(object, "x", index)?,
            y: optional_number(object, "y", index)?,
            button: optional_string(object, "button", index)?,
            modifiers: optional_string_array(object, "modifiers", index)?,
            from_x: optional_number(object, "from_x", index)?,
            from_y: optional_number(object, "from_y", index)?,
            to_x: optional_number(object, "to_x", index)?,
            to_y: optional_number(object, "to_y", index)?,
            from_coordinate: optional_coordinate_pair(object, "from_coordinate", index)?,
            to_coordinate: optional_coordinate_pair(object, "to_coordinate", index)?,
            from_element: optional_i64(object, "from_element", index)?,
            to_element: optional_i64(object, "to_element", index)?,
            window_state: optional_object(object, "window_state", index)?,
            text: optional_string(object, "text", index)?,
            key: optional_string(object, "key", index)?,
            delta_x: optional_number(object, "delta_x", index)?,
            delta_y: optional_number(object, "delta_y", index)?,
            wait_ms: optional_wait_ms(object, "wait_ms", index)?,
        })
    }

    fn validate(&self, viewport: Viewport, index: usize) -> Result<(), BatchValidationError> {
        let invalid = |kind| BatchValidationError::step(index, kind);
        self.validate_unexpected_arguments(index)?;

        let has_coordinates = self.x.is_some() || self.y.is_some();
        if self.action.requires_coordinates() {
            let (Some(x), Some(y)) = (self.x, self.y) else {
                return Err(invalid(BatchValidationErrorKind::MissingTarget));
            };
            validate_coordinate(x, viewport.width, index)?;
            validate_coordinate(y, viewport.height, index)?;
        } else if has_coordinates {
            return Err(invalid(BatchValidationErrorKind::UnexpectedArgument));
        }

        self.validate_gesture(index)?;

        match self.action {
            StepAction::Drag => self.validate_drag(viewport, index)?,
            StepAction::Type => {
                let text = self
                    .text
                    .as_deref()
                    .ok_or_else(|| invalid(BatchValidationErrorKind::MissingArgument))?;
                required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS)
                    .map_err(|_| invalid(BatchValidationErrorKind::InvalidArgument))?;
            }
            StepAction::Key => {
                let key = self
                    .key
                    .as_deref()
                    .ok_or_else(|| invalid(BatchValidationErrorKind::MissingArgument))?;
                required_key(key)
                    .map_err(|_| invalid(BatchValidationErrorKind::InvalidArgument))?;
            }
            StepAction::Scroll => {
                let delta_x = self.delta_x.unwrap_or(0.0);
                let delta_y = self.delta_y.unwrap_or(0.0);
                if !delta_x.is_finite() || !delta_y.is_finite() {
                    return Err(invalid(BatchValidationErrorKind::NonFiniteNumber));
                }
                if delta_x.abs() > MAX_SCROLL_DELTA
                    || delta_y.abs() > MAX_SCROLL_DELTA
                    || (delta_x == 0.0 && delta_y == 0.0)
                {
                    return Err(invalid(BatchValidationErrorKind::InvalidArgument));
                }
            }
            StepAction::Wait => {
                let wait_ms = self
                    .wait_ms
                    .ok_or_else(|| invalid(BatchValidationErrorKind::MissingArgument))?;
                if wait_ms == 0 || wait_ms > MAX_STEP_WAIT_MS {
                    return Err(invalid(BatchValidationErrorKind::InvalidArgument));
                }
            }
            _ => {}
        }
        Ok(())
    }

    fn validate_unexpected_arguments(&self, index: usize) -> Result<(), BatchValidationError> {
        let invalid = |kind| BatchValidationError::step(index, kind);
        let has_coordinates = self.x.is_some() || self.y.is_some();
        let has_deltas = self.delta_x.is_some() || self.delta_y.is_some();
        let has_gesture = self.button.is_some() || self.modifiers.is_some();
        let has_drag_fields = self.from_x.is_some()
            || self.from_y.is_some()
            || self.to_x.is_some()
            || self.to_y.is_some()
            || self.from_coordinate.is_some()
            || self.to_coordinate.is_some()
            || self.from_element.is_some()
            || self.to_element.is_some()
            || self.window_state.is_some();
        let unexpected = match self.action {
            StepAction::Type => {
                has_coordinates
                    || has_deltas
                    || has_gesture
                    || has_drag_fields
                    || self.key.is_some()
                    || self.wait_ms.is_some()
            }
            StepAction::Key => {
                has_coordinates
                    || has_deltas
                    || has_gesture
                    || has_drag_fields
                    || self.text.is_some()
                    || self.wait_ms.is_some()
            }
            StepAction::Scroll => {
                has_gesture
                    || has_drag_fields
                    || self.text.is_some()
                    || self.key.is_some()
                    || self.wait_ms.is_some()
            }
            StepAction::Wait => {
                has_coordinates
                    || has_deltas
                    || has_gesture
                    || has_drag_fields
                    || self.text.is_some()
                    || self.key.is_some()
            }
            StepAction::Drag => {
                has_coordinates
                    || has_deltas
                    || self.text.is_some()
                    || self.key.is_some()
                    || self.wait_ms.is_some()
            }
            StepAction::MouseMove => {
                has_deltas
                    || has_gesture
                    || has_drag_fields
                    || self.text.is_some()
                    || self.key.is_some()
                    || self.wait_ms.is_some()
            }
            _ => {
                has_deltas
                    || has_drag_fields
                    || self.text.is_some()
                    || self.key.is_some()
                    || self.wait_ms.is_some()
            }
        };
        if unexpected {
            return Err(invalid(BatchValidationErrorKind::UnexpectedArgument));
        }
        Ok(())
    }

    fn validate_gesture(&self, index: usize) -> Result<(), BatchValidationError> {
        let invalid = |kind| BatchValidationError::step(index, kind);
        let has_gesture = self.button.is_some() || self.modifiers.is_some();
        if !has_gesture {
            return Ok(());
        }
        if let Some(button) = self.button.as_deref()
            && !matches!(
                button.trim().to_ascii_lowercase().as_str(),
                "left" | "right" | "middle"
            )
        {
            return Err(invalid(BatchValidationErrorKind::InvalidArgument));
        }
        if let Some(modifiers) = self.modifiers.as_ref()
            && modifiers.iter().any(|modifier| {
                let modifier = modifier.trim();
                modifier.is_empty() || !is_known_modifier(modifier)
            })
        {
            return Err(invalid(BatchValidationErrorKind::InvalidArgument));
        }
        Ok(())
    }

    fn validate_drag(&self, viewport: Viewport, index: usize) -> Result<(), BatchValidationError> {
        let invalid = |kind| BatchValidationError::step(index, kind);
        let has_elements = self.from_element.is_some() || self.to_element.is_some();
        if self.from_element.is_some() != self.to_element.is_some() {
            return Err(invalid(BatchValidationErrorKind::MissingTarget));
        }
        if self.from_element.is_some_and(|element| element < 0)
            || self.to_element.is_some_and(|element| element < 0)
        {
            return Err(invalid(BatchValidationErrorKind::InvalidArgument));
        }
        let from_xy = self.from_x.is_some() != self.from_y.is_some();
        let to_xy = self.to_x.is_some() != self.to_y.is_some();
        let from_has_both = self.from_x.is_some() || self.from_coordinate.is_some();
        let to_has_both = self.to_x.is_some() || self.to_coordinate.is_some();
        if from_xy
            || to_xy
            || (self.from_x.is_some() && self.from_coordinate.is_some())
            || (self.to_x.is_some() && self.to_coordinate.is_some())
        {
            return Err(invalid(BatchValidationErrorKind::InvalidArgument));
        }
        if !(has_elements || (from_has_both && to_has_both)) {
            return Err(invalid(BatchValidationErrorKind::MissingTarget));
        }
        for (x, y) in [
            self.from_x.zip(self.from_y),
            self.to_x.zip(self.to_y),
            self.from_coordinate,
            self.to_coordinate,
        ]
        .into_iter()
        .flatten()
        {
            validate_coordinate(x, viewport.width, index)?;
            validate_coordinate(y, viewport.height, index)?;
        }
        Ok(())
    }

    pub(crate) fn arguments(&self) -> Value {
        let mut arguments = Map::new();
        arguments.insert(
            "action".to_owned(),
            Value::String(self.action.as_str().to_owned()),
        );
        insert_optional_number(&mut arguments, "x", self.x);
        insert_optional_number(&mut arguments, "y", self.y);
        insert_optional_string(&mut arguments, "button", self.button.as_deref());
        let normalized_modifiers = self.modifiers.as_deref().map(normalize_modifiers::<String>);
        insert_optional_string_array(&mut arguments, "modifiers", normalized_modifiers.as_deref());
        insert_optional_number(&mut arguments, "from_x", self.from_x);
        insert_optional_number(&mut arguments, "from_y", self.from_y);
        insert_optional_number(&mut arguments, "to_x", self.to_x);
        insert_optional_number(&mut arguments, "to_y", self.to_y);
        insert_optional_coordinate(&mut arguments, "from_coordinate", self.from_coordinate);
        insert_optional_coordinate(&mut arguments, "to_coordinate", self.to_coordinate);
        insert_optional_i64(&mut arguments, "from_element", self.from_element);
        insert_optional_i64(&mut arguments, "to_element", self.to_element);
        if let Some(window_state) = &self.window_state {
            arguments.insert("window_state".to_owned(), window_state.clone());
        }
        insert_optional_string(&mut arguments, "text", self.text.as_deref());
        insert_optional_string(&mut arguments, "key", self.key.as_deref());
        insert_optional_number(&mut arguments, "delta_x", self.delta_x);
        insert_optional_number(&mut arguments, "delta_y", self.delta_y);
        insert_optional_wait_ms(&mut arguments, self.wait_ms);
        Value::Object(arguments)
    }
}

fn optional_number(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<f64>, BatchValidationError> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number.as_f64().map(Some).ok_or_else(|| {
            BatchValidationError::step(index, BatchValidationErrorKind::NonFiniteNumber)
        }),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn optional_string(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<String>, BatchValidationError> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn optional_string_array(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<Vec<String>>, BatchValidationError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| match item {
                Value::String(text) => Ok(text.clone()),
                _ => Err(BatchValidationError::step(
                    index,
                    BatchValidationErrorKind::InvalidArgument,
                )),
            })
            .collect::<Result<Vec<_>, _>>()
            .map(Some),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn optional_i64(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<i64>, BatchValidationError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number.as_i64().map(Some).ok_or_else(|| {
            BatchValidationError::step(index, BatchValidationErrorKind::InvalidArgument)
        }),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn optional_coordinate_pair(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<(f64, f64)>, BatchValidationError> {
    let Some(value) = object.get(key).filter(|value| !value.is_null()) else {
        return Ok(None);
    };
    let Some([x, y]) = value.as_array().map(Vec::as_slice) else {
        return Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        ));
    };
    let (Some(x), Some(y)) = (x.as_f64(), y.as_f64()) else {
        return Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        ));
    };
    Ok(Some((x, y)))
}

fn optional_object(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<Value>, BatchValidationError> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Object(fields)) => Ok(Some(Value::Object(fields.clone()))),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn optional_wait_ms(
    object: &Map<String, Value>,
    key: &str,
    index: usize,
) -> Result<Option<u64>, BatchValidationError> {
    match object.get(key) {
        None => Ok(None),
        Some(Value::Number(number)) => number.as_u64().map(Some).ok_or_else(|| {
            BatchValidationError::step(index, BatchValidationErrorKind::InvalidArgument)
        }),
        Some(_) => Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::InvalidArgument,
        )),
    }
}

fn insert_optional_number(arguments: &mut Map<String, Value>, key: &str, value: Option<f64>) {
    if let Some(value) = value {
        arguments.insert(key.to_owned(), Value::from(value));
    }
}

fn insert_optional_string(arguments: &mut Map<String, Value>, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        arguments.insert(key.to_owned(), Value::String(value.to_owned()));
    }
}

fn insert_optional_wait_ms(arguments: &mut Map<String, Value>, value: Option<u64>) {
    if let Some(value) = value {
        arguments.insert("wait_ms".to_owned(), Value::from(value));
    }
}

fn insert_optional_string_array(
    arguments: &mut Map<String, Value>,
    key: &str,
    values: Option<&[String]>,
) {
    if let Some(values) = values {
        arguments.insert(
            key.to_owned(),
            Value::Array(values.iter().cloned().map(Value::String).collect()),
        );
    }
}

fn insert_optional_i64(arguments: &mut Map<String, Value>, key: &str, value: Option<i64>) {
    if let Some(value) = value {
        arguments.insert(key.to_owned(), Value::from(value));
    }
}

fn insert_optional_coordinate(
    arguments: &mut Map<String, Value>,
    key: &str,
    value: Option<(f64, f64)>,
) {
    if let Some((x, y)) = value {
        arguments.insert(key.to_owned(), serde_json::json!([x, y]));
    }
}

fn validate_coordinate(value: f64, bound: u32, index: usize) -> Result<(), BatchValidationError> {
    if !value.is_finite() {
        return Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::NonFiniteNumber,
        ));
    }
    if value < 0.0 || value >= f64::from(bound) {
        return Err(BatchValidationError::step(
            index,
            BatchValidationErrorKind::CoordinateOutOfBounds,
        ));
    }
    Ok(())
}

/// A batch whose complete shape and every step argument have passed preflight.
#[derive(Debug, Clone, PartialEq)]
pub struct StepBatch {
    steps: Vec<BatchStep>,
}

impl StepBatch {
    const ACTION: &str = "run_steps";

    /// Validate a complete `run_steps` argument object before approval or dispatch.
    pub fn preflight(args: &Value, viewport: Viewport) -> Result<Self, BatchValidationError> {
        let object = args
            .as_object()
            .ok_or_else(|| BatchValidationError::batch(BatchValidationErrorKind::BatchNotObject))?;
        match object.get("action") {
            None => {
                return Err(BatchValidationError::batch(
                    BatchValidationErrorKind::MissingAction,
                ));
            }
            Some(Value::String(action))
                if action.trim().eq_ignore_ascii_case(StepBatch::ACTION) => {}
            Some(Value::String(_)) => {
                return Err(BatchValidationError::batch(
                    BatchValidationErrorKind::UnsupportedAction,
                ));
            }
            Some(_) => {
                return Err(BatchValidationError::batch(
                    BatchValidationErrorKind::ActionNotString,
                ));
            }
        }
        if object
            .keys()
            .any(|key| !matches!(key.as_str(), "action" | "steps" | "capture_after"))
        {
            return Err(BatchValidationError::batch(
                BatchValidationErrorKind::UnsupportedField,
            ));
        }
        let steps = object
            .get("steps")
            .ok_or_else(|| BatchValidationError::batch(BatchValidationErrorKind::MissingSteps))?;
        let steps = steps
            .as_array()
            .ok_or_else(|| BatchValidationError::batch(BatchValidationErrorKind::StepsNotArray))?;
        validate_step_count(steps.len())?;
        let mut parsed = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            parsed.push(BatchStep::from_json(step, index + 1)?);
        }
        Self::from_steps(parsed, viewport)
    }

    /// Validate already typed steps, including non-finite floating-point values.
    pub fn from_steps(
        steps: Vec<BatchStep>,
        viewport: Viewport,
    ) -> Result<Self, BatchValidationError> {
        validate_step_count(steps.len())?;
        if Viewport::new(viewport.width, viewport.height).is_err() {
            return Err(BatchValidationError::batch(
                BatchValidationErrorKind::InvalidViewport,
            ));
        }
        for (index, step) in steps.iter().enumerate() {
            step.validate(viewport, index + 1)?;
        }
        Ok(Self { steps })
    }

    /// Return validated steps in dispatch order.
    #[must_use]
    pub fn steps(&self) -> &[BatchStep] {
        &self.steps
    }
}

fn validate_step_count(count: usize) -> Result<(), BatchValidationError> {
    if count == 0 {
        return Err(BatchValidationError::batch(
            BatchValidationErrorKind::EmptyBatch,
        ));
    }
    if count > MAX_BATCH_STEPS {
        return Err(BatchValidationError::batch(
            BatchValidationErrorKind::TooManySteps { count },
        ));
    }
    Ok(())
}

/// Stable categories for batch preflight failures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchValidationErrorKind {
    /// Top-level arguments were not an object.
    BatchNotObject,
    /// The `steps` property was absent.
    MissingSteps,
    /// The `steps` property was not an array.
    StepsNotArray,
    /// No steps were supplied.
    EmptyBatch,
    /// More than [`MAX_BATCH_STEPS`] steps were supplied.
    TooManySteps {
        /// Rejected step count.
        count: usize,
    },
    /// The configured viewport is invalid.
    InvalidViewport,
    /// A step was not a JSON object.
    StepNotObject,
    /// A batch or step had no `action` property.
    MissingAction,
    /// A batch or step `action` property was not a string.
    ActionNotString,
    /// An action was outside the explicit input-action set.
    UnsupportedAction,
    /// An unknown top-level or per-step property was supplied.
    UnsupportedField,
    /// A property does not belong to its action.
    UnexpectedArgument,
    /// A required action argument was absent.
    MissingArgument,
    /// A coordinate action lacked its complete coordinate target.
    MissingTarget,
    /// An argument had the wrong type, key form, text length, or scroll bounds.
    InvalidArgument,
    /// A numeric argument was not finite.
    NonFiniteNumber,
    /// A coordinate was negative or outside the viewport.
    CoordinateOutOfBounds,
}

impl fmt::Display for BatchValidationErrorKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BatchNotObject => formatter.write_str("arguments must be an object"),
            Self::MissingSteps => formatter.write_str("missing steps"),
            Self::StepsNotArray => formatter.write_str("steps must be an array"),
            Self::EmptyBatch => formatter.write_str("batch must contain at least one step"),
            Self::TooManySteps { count } => {
                write!(
                    formatter,
                    "batch has {count} steps; maximum is {MAX_BATCH_STEPS}"
                )
            }
            Self::InvalidViewport => formatter.write_str("viewport is invalid"),
            Self::StepNotObject => formatter.write_str("step must be an object"),
            Self::MissingAction => formatter.write_str("missing action"),
            Self::ActionNotString => formatter.write_str("action must be a string"),
            Self::UnsupportedAction => formatter.write_str("unsupported input action"),
            Self::UnsupportedField => formatter.write_str("unsupported field"),
            Self::UnexpectedArgument => {
                formatter.write_str("argument is not valid for this action")
            }
            Self::MissingArgument => formatter.write_str("missing required argument"),
            Self::MissingTarget => formatter.write_str("missing coordinate target"),
            Self::InvalidArgument => formatter.write_str("malformed or out-of-range argument"),
            Self::NonFiniteNumber => formatter.write_str("numeric arguments must be finite"),
            Self::CoordinateOutOfBounds => {
                formatter.write_str("coordinate is outside the viewport")
            }
        }
    }
}

/// A bounded preflight error which never includes caller-supplied values.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchValidationError {
    index: Option<usize>,
    kind: BatchValidationErrorKind,
}

impl BatchValidationError {
    const fn batch(kind: BatchValidationErrorKind) -> Self {
        Self { index: None, kind }
    }

    const fn step(index: usize, kind: BatchValidationErrorKind) -> Self {
        Self {
            index: Some(index),
            kind,
        }
    }

    /// Return the one-based failing step index, or `None` for batch-level errors.
    #[must_use]
    pub const fn step_index(self) -> Option<usize> {
        self.index
    }

    /// Return the stable validation category.
    #[must_use]
    pub const fn kind(self) -> BatchValidationErrorKind {
        self.kind
    }
}

impl fmt::Display for BatchValidationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(index) = self.index {
            write!(formatter, "run_steps step {index}: {}", self.kind)
        } else {
            write!(formatter, "run_steps: {}", self.kind)
        }
    }
}

impl std::error::Error for BatchValidationError {}

/// Reason a lease fence stopped a batch before the next input dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepAbort {
    /// A person took control after the preceding steps.
    HumanHasControl {
        /// Steps completed before the takeover was observed.
        completed: usize,
    },
}

impl StepAbort {
    const fn with_completed(self, completed: usize) -> Self {
        match self {
            Self::HumanHasControl { .. } => Self::HumanHasControl { completed },
        }
    }
}

impl fmt::Display for StepAbort {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::HumanHasControl { completed } => write!(
                formatter,
                "human took control after {completed} completed step(s); stopped before the next input. Some inputs may already have landed. Re-capture after handback; do not replay the sequence."
            ),
        }
    }
}

impl std::error::Error for StepAbort {}

/// Synchronous control check run immediately before every input action.
pub trait LeaseFence: Send + Sync {
    /// Permit the next step or abort without dispatching it.
    fn check(&self) -> Result<(), StepAbort>;
}

impl<F> LeaseFence for F
where
    F: Fn() -> Result<(), StepAbort> + Send + Sync,
{
    fn check(&self) -> Result<(), StepAbort> {
        self()
    }
}

/// Shared takeover gate for one computer-use session.
///
/// The bot starts in control. A person signals [`Self::takeover`] to stop all
/// subsequent input checks until [`Self::handback`] returns control to the bot.
#[derive(Debug, Default)]
pub struct SessionLeaseFence {
    human_has_control: AtomicBool,
}

impl SessionLeaseFence {
    /// Create a fence with the bot in control.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            human_has_control: AtomicBool::new(false),
        }
    }

    /// Signal that a person has taken control.
    ///
    /// Returns `true` when this changes the fence from bot to human control.
    pub fn takeover(&self) -> bool {
        !self.human_has_control.swap(true, Ordering::SeqCst)
    }

    /// Return control to the bot.
    ///
    /// Returns `true` when this changes the fence from human to bot control.
    pub fn handback(&self) -> bool {
        self.human_has_control.swap(false, Ordering::SeqCst)
    }

    /// Whether a person currently has control.
    #[must_use]
    pub fn human_has_control(&self) -> bool {
        self.human_has_control.load(Ordering::SeqCst)
    }

    /// Acquire bot control, equivalent to [`Self::handback`].
    pub fn acquire(&self) -> bool {
        self.handback()
    }

    /// Release control to a person, equivalent to [`Self::takeover`].
    pub fn release(&self) -> bool {
        self.takeover()
    }
}

impl LeaseFence for SessionLeaseFence {
    fn check(&self) -> Result<(), StepAbort> {
        if self.human_has_control() {
            return Err(StepAbort::HumanHasControl { completed: 0 });
        }
        Ok(())
    }
}

/// Explicit opt-in fence which permits every action.
///
/// Production tools use [`SessionLeaseFence`] by default. Install this only for
/// isolated tests or deliberately unrestricted callers.
#[derive(Debug, Default)]
pub struct AllowAllLease;

impl LeaseFence for AllowAllLease {
    fn check(&self) -> Result<(), StepAbort> {
        Ok(())
    }
}

/// Explanation carried by a [`StepVerdict::Uncertain`] verdict.
pub const UNCERTAIN_OUTCOME_NOTE: &str = "The input's reply was lost, so it may have taken effect. \
     Take fresh state before deciding whether to act again, and do not repeat the input while the \
     outcome is unclear.";

/// Instruction attached to a batch stopped because the screen changed since
/// the capture its steps were planned on.
pub const STALE_CAPTURE_HINT: &str = "Do not retry on the old capture.";

/// Generic reason for a batch stopped by [`StepErrorKind::StaleCapture`]. A
/// result that knows more names the exact reason in its place.
pub const STALE_CAPTURE_ERROR: &str = "The screen changed since the capture the input was planned on. No input was sent. Capture again.";

/// Why an input's reply never arrived, which leaves its effect unknown.
///
/// Both codes name a reply the caller never received. A lost reply is not a
/// transport failure the caller may retry: the input it describes may already
/// have landed, so the only safe next step is fresh state.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LostReply {
    /// The call exceeded its deadline; the input may still take effect.
    Timeout,
    /// The transport dropped the reply; the input may have been replayed or
    /// delivered without an answer.
    Transport,
}

impl LostReply {
    /// Every code a lost input reply is reported under.
    pub const CODES: [&str; 2] = ["timeout_outcome_unknown", "transport_outcome_unknown"];

    /// Wire code naming this lost reply.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::Timeout => "timeout_outcome_unknown",
            Self::Transport => "transport_outcome_unknown",
        }
    }

    /// Classify a bounded outcome code, or `None` when the reply was answered.
    #[must_use]
    pub fn from_code(code: &str) -> Option<Self> {
        match code {
            "timeout_outcome_unknown" => Some(Self::Timeout),
            "transport_outcome_unknown" => Some(Self::Transport),
            _ => None,
        }
    }
}

/// Outcome classification for one dispatched step.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepVerdict {
    /// The input was accepted without independent effect verification.
    Ok,
    /// The expected effect was independently verified.
    Verified,
    /// The input appears not to have changed the target and needs review.
    SuspectedNoop,
    /// The input's reply was lost, so it may have taken effect even though the
    /// transport reported success. Check fresh state before acting again.
    Uncertain,
}

impl StepVerdict {
    /// Whether this verdict stops the batch before the next input.
    ///
    /// An uncertain reply stops it because repeating input whose effect is
    /// unknown is exactly the mistake the verdict exists to prevent.
    #[must_use]
    pub const fn stops_batch(self) -> bool {
        matches!(self, Self::SuspectedNoop | Self::Uncertain)
    }

    /// The single next step this verdict asks the caller to take, if any.
    #[must_use]
    pub const fn next_step(self) -> Option<&'static str> {
        match self {
            Self::Uncertain => Some("fresh_state"),
            Self::Ok | Self::Verified | Self::SuspectedNoop => None,
        }
    }

    /// Bounded explanation carried alongside this verdict, if any.
    #[must_use]
    pub const fn note(self) -> Option<&'static str> {
        match self {
            Self::Uncertain => Some(UNCERTAIN_OUTCOME_NOTE),
            Self::Ok | Self::Verified | Self::SuspectedNoop => None,
        }
    }
}

/// Bounded step failure categories safe to include in tool receipts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StepErrorKind {
    /// Input or state validation failed.
    Validation,
    /// A security or approval boundary refused the step.
    Security,
    /// The desktop backend failed.
    Backend,
    /// The step exceeded its deadline.
    Timeout,
    /// The step was cancelled.
    Cancelled,
    /// The backend returned an invalid protocol result.
    Protocol,
    /// A required resource was unavailable or changed concurrently.
    Unavailable,
    /// The window or the page changed since the capture the step was planned
    /// on, so nothing was sent. The capture has to be taken again.
    StaleCapture,
}

/// Asynchronous dispatch through the existing implementation of each action.
#[async_trait]
pub trait StepDispatcher: Send + Sync {
    /// Dispatch one preflighted step and return its narrow verdict.
    async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind>;

    /// Dispatch one preflighted step and keep the delivery facts it reported.
    ///
    /// The default wraps [`Self::dispatch`] with no metadata, so dispatchers
    /// that only classify a step keep working. A dispatcher whose action
    /// reports counts or a `set_value` recommendation overrides this to carry
    /// those facts into the batch receipt and its follow-up decision.
    async fn dispatch_outcome(&self, step: &BatchStep) -> Result<StepOutcome, StepErrorKind> {
        self.dispatch(step).await.map(StepOutcome::from_verdict)
    }
}

/// One step's verdict together with the bounded delivery facts it reported.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepOutcome {
    /// Narrow outcome classification.
    pub verdict: StepVerdict,
    /// Delivery facts such as `requested_chars` and a nested `verdict`.
    ///
    /// Dispatchers only place bounded, redacted fields here.
    pub metadata: Map<String, Value>,
}

impl StepOutcome {
    /// Outcome with no delivery facts beyond its verdict.
    #[must_use]
    pub fn from_verdict(verdict: StepVerdict) -> Self {
        Self {
            verdict,
            metadata: Map::new(),
        }
    }

    /// Outcome carrying the action's bounded delivery facts.
    #[must_use]
    pub fn with_metadata(verdict: StepVerdict, metadata: Map<String, Value>) -> Self {
        Self { verdict, metadata }
    }
}

/// A pre-input check binding a batch to the window and page its capture
/// recorded. The batch runs the check before every input step - a `wait`
/// step sends nothing and skips it - and passes whether the step is the
/// batch's first input: a plain capture compares its window title before that
/// step alone, while a full comparison runs before every input. Where the
/// page identity is known a program may retitle its own window, and the page
/// check governs the input instead.
///
/// The check is asynchronous because a live guard re-samples the window and
/// page before each input, and that read may cross an I/O boundary.
#[async_trait]
pub trait BatchInputGuard: Send + Sync {
    /// Whether the batch may send input now. `None` proceeds; `Some(message)`
    /// stops the batch with that bounded message before the step is
    /// dispatched.
    async fn input_verdict(&self, first_input: bool) -> Option<&'static str>;
}

/// Compact, payload-free result for one attempted step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StepReceipt {
    /// One-based position in the original batch.
    pub step: usize,
    /// Typed input action.
    pub action: StepAction,
    /// Narrow outcome classification.
    pub verdict: StepVerdict,
}

/// Compact aggregate receipt for a completed or early-stopped batch.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BatchReceipt {
    /// Number of preceding steps with a non-stopping verdict.
    pub completed: usize,
    /// Total number of preflighted steps.
    pub total: usize,
    /// Attempted step verdicts, including a stopping final verdict.
    pub steps: Vec<StepReceipt>,
    /// One-based position of the failed or stopping step.
    pub failed_step: Option<usize>,
    /// Verdict which stopped the batch.
    pub verdict: Option<StepVerdict>,
    /// Bounded error category for a dispatcher failure.
    pub error_kind: Option<StepErrorKind>,
    /// Bounded message from a pre-input guard that stopped the batch, if any.
    pub stop_message: Option<String>,
    /// Whether at least one non-wait input step was dispatched.
    ///
    /// A wait-only batch dispatched no input, so a capture taken after it
    /// describes no input effect; a batch whose trailing step is a wait
    /// still reports `true` when an earlier step sent input.
    pub any_input_executed: bool,
    /// Delivery facts reported by the last attempted step.
    ///
    /// A one-step batch therefore keeps the action's `delivered_chars`,
    /// `requested_chars`, `code`, and nested recommendation so a missing
    /// follow-up can tell whether nothing landed. Only bounded, redacted
    /// fields are kept, and the batch's own `verdict` always wins a collision.
    pub last_step_metadata: Map<String, Value>,
}

impl BatchReceipt {
    /// Whether every step completed without an error or stopping verdict.
    #[must_use]
    pub const fn succeeded(&self) -> bool {
        self.failed_step.is_none()
    }

    /// Whether the last step sent its input and got an answer for it.
    ///
    /// A capture taken now shows the effect of that input. A step that failed
    /// sent nothing to observe, and one whose reply was lost cannot be
    /// described by a screen captured after it.
    #[must_use]
    pub fn last_input_delivered(&self) -> bool {
        self.error_kind.is_none()
            && self.steps.last().is_some_and(|last| {
                last.step == self.total && last.verdict != StepVerdict::Uncertain
            })
    }

    /// Convert the receipt to a compact tool-facing JSON object.
    #[must_use]
    pub fn to_json(&self) -> Value {
        let mut output = Map::new();
        output.insert("action".to_owned(), Value::String("run_steps".to_owned()));
        output.insert("ok".to_owned(), Value::Bool(self.succeeded()));
        output.insert("completed".to_owned(), Value::from(self.completed));
        output.insert("of".to_owned(), Value::from(self.total));
        output.insert("steps".to_owned(), serde_json::json!(self.steps));
        if let Some(failed_step) = self.failed_step {
            output.insert("failed_step".to_owned(), Value::from(failed_step));
        }
        if let Some(verdict) = self.verdict {
            output.insert("verdict".to_owned(), serde_json::json!(verdict));
            if let Some(next_step) = verdict.next_step() {
                output.insert("next_step".to_owned(), Value::String(next_step.to_owned()));
            }
            if let Some(note) = verdict.note() {
                output.insert("note".to_owned(), Value::String(note.to_owned()));
            }
        }
        if let Some(error_kind) = self.error_kind {
            output.insert("error_kind".to_owned(), serde_json::json!(error_kind));
            if error_kind == StepErrorKind::StaleCapture {
                output.insert("code".to_owned(), Value::String("stale_capture".to_owned()));
                output.insert(
                    "error".to_owned(),
                    Value::String(STALE_CAPTURE_ERROR.to_owned()),
                );
                output.insert(
                    "hint".to_owned(),
                    Value::String(STALE_CAPTURE_HINT.to_owned()),
                );
            }
        }
        if let Some(stop_message) = &self.stop_message {
            output.insert("error".to_owned(), Value::String(stop_message.clone()));
        }
        for key in ["delivered_chars", "requested_chars", "code", "verdict"] {
            if let Some(value) = self.last_step_metadata.get(key)
                && !output.contains_key(key)
            {
                output.insert(key.to_owned(), value.clone());
            }
        }
        Value::Object(output)
    }
}

/// Execute a preflighted batch in order, fencing every step and stopping at the
/// first error or stopping verdict.
///
/// [`StepAbort`] is returned directly so a control takeover cannot be collapsed
/// into an ordinary step failure.
pub async fn run_steps<D>(
    batch: &StepBatch,
    dispatcher: &D,
    fence: &dyn LeaseFence,
) -> Result<BatchReceipt, StepAbort>
where
    D: StepDispatcher + ?Sized,
{
    run_steps_with_deadlines(
        batch,
        dispatcher,
        fence,
        None,
        MAX_STEP_DURATION,
        MAX_BATCH_DURATION,
    )
    .await
}

/// Run a preflighted batch with a pre-input guard binding every input step to
/// the window and page its capture recorded. The guard runs before every
/// input step - a `wait` step sends nothing and skips the check - and its
/// refusal stops the batch before the step is dispatched. The refusal is
/// carried in the receipt's `stop_message` and the stable
/// [`StepErrorKind::StaleCapture`] category, so the receipt's JSON carries the
/// `stale_capture` code and hint.
pub async fn run_steps_guarded<D>(
    batch: &StepBatch,
    dispatcher: &D,
    fence: &dyn LeaseFence,
    guard: &dyn BatchInputGuard,
) -> Result<BatchReceipt, StepAbort>
where
    D: StepDispatcher + ?Sized,
{
    run_steps_with_deadlines(
        batch,
        dispatcher,
        fence,
        Some(guard),
        MAX_STEP_DURATION,
        MAX_BATCH_DURATION,
    )
    .await
}

async fn run_steps_with_deadlines<D>(
    batch: &StepBatch,
    dispatcher: &D,
    fence: &dyn LeaseFence,
    guard: Option<&dyn BatchInputGuard>,
    max_step_duration: Duration,
    max_batch_duration: Duration,
) -> Result<BatchReceipt, StepAbort>
where
    D: StepDispatcher + ?Sized,
{
    let batch_deadline = tokio::time::Instant::now() + max_batch_duration;
    let mut completed = 0;
    let mut receipts = Vec::with_capacity(batch.steps.len());
    let mut last_step_metadata = Map::new();
    // The guard's title check runs before the batch's first input alone. A
    // wait step sends nothing, so only a non-wait step consumes the check.
    let mut seen_input = false;
    // Whether at least one non-wait input step was dispatched: a wait-only
    // batch sent nothing, so a capture after it describes no input effect.
    let mut any_input_executed = false;
    for (index, step) in batch.steps.iter().enumerate() {
        let failed_step = index + 1;
        fence
            .check()
            .map_err(|abort| abort.with_completed(completed))?;
        if step.action != StepAction::Wait {
            let first_input = !seen_input;
            let refusal = match guard {
                Some(guard) => guard.input_verdict(first_input).await,
                None => None,
            };
            if let Some(message) = refusal {
                return Ok(BatchReceipt {
                    completed,
                    total: batch.steps.len(),
                    steps: receipts,
                    failed_step: Some(failed_step),
                    verdict: None,
                    error_kind: Some(StepErrorKind::StaleCapture),
                    stop_message: Some(message.to_owned()),
                    any_input_executed,
                    last_step_metadata: Map::new(),
                });
            }
            seen_input = true;
            any_input_executed = true;
        }
        if tokio::time::Instant::now() >= batch_deadline {
            return Ok(BatchReceipt {
                completed,
                total: batch.steps.len(),
                steps: receipts,
                failed_step: Some(failed_step),
                verdict: None,
                error_kind: Some(StepErrorKind::Timeout),
                stop_message: None,
                any_input_executed,
                last_step_metadata,
            });
        }
        let step_deadline = std::cmp::min(
            tokio::time::Instant::now() + max_step_duration,
            batch_deadline,
        );
        match tokio::time::timeout_at(step_deadline, dispatcher.dispatch_outcome(step)).await {
            Ok(Ok(outcome)) => {
                let verdict = outcome.verdict;
                last_step_metadata = outcome.metadata;
                let stopping = verdict.stops_batch();
                receipts.push(StepReceipt {
                    step: failed_step,
                    action: step.action,
                    verdict,
                });
                if stopping {
                    return Ok(BatchReceipt {
                        completed,
                        total: batch.steps.len(),
                        steps: receipts,
                        failed_step: Some(failed_step),
                        verdict: Some(verdict),
                        error_kind: None,
                        stop_message: None,
                        any_input_executed,
                        last_step_metadata,
                    });
                }
                completed += 1;
            }
            Ok(Err(error_kind)) => {
                return Ok(BatchReceipt {
                    completed,
                    total: batch.steps.len(),
                    steps: receipts,
                    failed_step: Some(failed_step),
                    verdict: None,
                    error_kind: Some(error_kind),
                    stop_message: None,
                    any_input_executed,
                    last_step_metadata: Map::new(),
                });
            }
            Err(_) => {
                // The dispatch was already polled when its deadline fired. An
                // input may have been sent before the reply was lost, so the
                // only safe verdict is uncertain: report it as a step outcome
                // and stop the batch instead of inviting a retry.
                let verdict = StepVerdict::Uncertain;
                receipts.push(StepReceipt {
                    step: failed_step,
                    action: step.action,
                    verdict,
                });
                return Ok(BatchReceipt {
                    completed,
                    total: batch.steps.len(),
                    steps: receipts,
                    failed_step: Some(failed_step),
                    verdict: Some(verdict),
                    error_kind: None,
                    stop_message: None,
                    any_input_executed,
                    last_step_metadata: Map::new(),
                });
            }
        }
    }
    Ok(BatchReceipt {
        completed,
        total: batch.steps.len(),
        steps: receipts,
        failed_step: None,
        verdict: None,
        error_kind: None,
        stop_message: None,
        any_input_executed,
        last_step_metadata,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::VecDeque;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex as StdMutex};

    use hermes_core::{
        ApprovalConfig, ApprovalMode, HermesError, HermesHome, HermesResult, SecretScope, SessionId,
    };
    use hermes_skills::SkillManager;
    use hermes_storage::StateStore;
    use hermes_terminal::{LocalTerminal, TerminalBackend};
    use hermes_tools::{Tool, ToolContext};
    use serde_json::{Value, json};
    use tempfile::TempDir;

    use super::*;
    use crate::page_identity_guard::PAGE_CHANGED_MESSAGE;
    use crate::tools::{required_key, required_text_value};
    use crate::{ComputerUseTool, DesktopBackend, MouseButton};

    #[derive(Default)]
    struct RecordingDispatcher {
        steps: StdMutex<Vec<BatchStep>>,
        outcomes: StdMutex<VecDeque<Result<StepVerdict, StepErrorKind>>>,
    }

    impl RecordingDispatcher {
        fn with_outcomes(
            outcomes: impl IntoIterator<Item = Result<StepVerdict, StepErrorKind>>,
        ) -> Self {
            Self {
                steps: StdMutex::new(Vec::new()),
                outcomes: StdMutex::new(outcomes.into_iter().collect()),
            }
        }

        fn actions(&self) -> Vec<StepAction> {
            self.steps
                .lock()
                .unwrap()
                .iter()
                .map(|step| step.action)
                .collect()
        }
    }

    #[async_trait]
    impl StepDispatcher for RecordingDispatcher {
        async fn dispatch(&self, step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
            self.steps.lock().unwrap().push(step.clone());
            self.outcomes
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(Ok(StepVerdict::Ok))
        }
    }

    #[derive(Default)]
    struct PendingDispatcher {
        attempts: AtomicUsize,
    }

    #[async_trait]
    impl StepDispatcher for PendingDispatcher {
        async fn dispatch(&self, _step: &BatchStep) -> Result<StepVerdict, StepErrorKind> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<Result<StepVerdict, StepErrorKind>>().await
        }
    }

    #[derive(Default)]
    struct RecordingBackend {
        inputs: StdMutex<Vec<String>>,
        verdicts: StdMutex<VecDeque<StepVerdict>>,
        fail_at: Option<usize>,
        failure_text: Option<String>,
    }

    impl RecordingBackend {
        fn failing(fail_at: usize, failure_text: &str) -> Self {
            Self {
                fail_at: Some(fail_at),
                failure_text: Some(failure_text.to_owned()),
                ..Self::default()
            }
        }

        fn with_verdicts(verdicts: impl IntoIterator<Item = StepVerdict>) -> Self {
            Self {
                verdicts: StdMutex::new(verdicts.into_iter().collect()),
                ..Self::default()
            }
        }

        fn record(&self, input: String) -> HermesResult<()> {
            let mut inputs = self.inputs.lock().unwrap();
            inputs.push(input);
            let failed = self.fail_at == Some(inputs.len());
            drop(inputs);
            if failed {
                return Err(HermesError::Tool(
                    self.failure_text
                        .clone()
                        .unwrap_or_else(|| "backend failed".to_owned()),
                ));
            }
            Ok(())
        }

        fn inputs(&self) -> Vec<String> {
            self.inputs.lock().unwrap().clone()
        }
    }

    #[async_trait]
    impl DesktopBackend for RecordingBackend {
        async fn mouse_move(&self, x: f64, y: f64) -> HermesResult<()> {
            self.record(format!("move:{x}:{y}"))
        }

        async fn click(
            &self,
            _x: f64,
            _y: f64,
            _button: MouseButton,
            click_count: u8,
        ) -> HermesResult<()> {
            self.record(format!("click:{click_count}"))
        }

        async fn type_text(&self, text: &str) -> HermesResult<()> {
            self.record(format!("type:{text}"))
        }

        async fn key(&self, key: &str) -> HermesResult<()> {
            self.record(format!("key:{key}"))
        }

        async fn scroll(&self, _x: f64, _y: f64, delta_x: f64, delta_y: f64) -> HermesResult<()> {
            self.record(format!("scroll:{delta_x}:{delta_y}"))
        }

        async fn screenshot(&self, _full_page: bool) -> HermesResult<String> {
            Ok(String::new())
        }

        async fn annotate_preview(
            &self,
            _annotation: &str,
            _full_page: bool,
        ) -> HermesResult<String> {
            Ok(String::new())
        }

        fn take_last_verdict(&self) -> StepVerdict {
            self.verdicts
                .lock()
                .unwrap()
                .pop_front()
                .unwrap_or(StepVerdict::Ok)
        }
    }

    /// Lease fence which counts checks and denies takeover after `allow` passes.
    struct CountingFence {
        checks: AtomicUsize,
        allow: usize,
    }

    impl LeaseFence for CountingFence {
        fn check(&self) -> Result<(), StepAbort> {
            if self.checks.fetch_add(1, Ordering::SeqCst) < self.allow {
                Ok(())
            } else {
                Err(StepAbort::HumanHasControl { completed: 0 })
            }
        }
    }

    fn context(root: &Path) -> ToolContext {
        let home = HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: Some("test-call".to_owned()),
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(ApprovalConfig {
                mode: ApprovalMode::Yolo,
                ..ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(StateStore::open_in_memory().unwrap()),
            skills: Arc::new(SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: SessionId::generate(),
            secrets: Arc::new(SecretScope::default()),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    fn viewport() -> Viewport {
        Viewport::new(100, 80).unwrap()
    }

    fn valid_batch(steps: &Value) -> StepBatch {
        StepBatch::preflight(&json!({"action": "run_steps", "steps": steps}), viewport()).unwrap()
    }

    fn tool(backend: &Arc<RecordingBackend>) -> ComputerUseTool {
        ComputerUseTool::new(Arc::clone(backend) as Arc<dyn DesktopBackend>, viewport())
    }

    async fn assert_tool_rejects_before_input(args: Value) {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        let error = tool.prepare_approval(&args, &ctx).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        let error = tool.execute(args, &ctx).await.unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(backend.inputs(), Vec::<String>::new());
    }

    #[tokio::test]
    async fn valid_multi_step_batch_executes_in_order_with_compact_receipt() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "typed payload"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 10, "y": 20}
        ]));
        let dispatcher = RecordingDispatcher::with_outcomes([
            Ok(StepVerdict::Ok),
            Ok(StepVerdict::Verified),
            Ok(StepVerdict::Ok),
        ]);

        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();

        assert_eq!(
            dispatcher.actions(),
            vec![StepAction::Type, StepAction::Key, StepAction::LeftClick]
        );
        assert_eq!(receipt.completed, 3);
        assert_eq!(receipt.total, 3);
        assert_eq!(receipt.steps.len(), 3);
        assert_eq!(receipt.steps[1].verdict, StepVerdict::Verified);
        assert!(receipt.succeeded());
        let output = receipt.to_json();
        assert_eq!(output["ok"], true);
        assert_eq!(output["of"], 3);
        assert_eq!(output["steps"][1]["verdict"], "verified");
        assert!(output.get("failed_step").is_none());
        assert!(!output.to_string().contains("typed payload"));
    }

    #[tokio::test]
    async fn non_string_action_is_rejected_in_preflight_before_any_step() {
        let args = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": ["left_click"], "x": 1, "y": 2}
            ]
        });
        let error = StepBatch::preflight(&args, viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::ActionNotString);
        assert_tool_rejects_before_input(args).await;
    }

    #[tokio::test]
    async fn malformed_shapes_and_non_finite_coordinates_are_rejected_before_input() {
        let args = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": "left_click", "x": "ten", "y": 20}
            ]
        });
        let error = StepBatch::preflight(&args, viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::InvalidArgument);
        assert_tool_rejects_before_input(args).await;

        let error =
            StepBatch::preflight(&json!({"action": "run_steps", "steps": [42]}), viewport())
                .unwrap_err();
        assert_eq!(error.kind(), BatchValidationErrorKind::StepNotObject);

        let first = BatchStep {
            text: Some("first".to_owned()),
            ..BatchStep::new(StepAction::Type)
        };
        let non_finite = BatchStep {
            x: Some(f64::NAN),
            y: Some(20.0),
            ..BatchStep::new(StepAction::LeftClick)
        };
        let error = StepBatch::from_steps(vec![first, non_finite], viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::NonFiniteNumber);
    }

    #[tokio::test]
    async fn targetless_step_is_rejected_before_first_input() {
        let args = json!({
            "action": "run_steps",
            "steps": [
                {"action": "type", "text": "first"},
                {"action": "double_click"}
            ]
        });
        let error = StepBatch::preflight(&args, viewport()).unwrap_err();
        assert_eq!(error.step_index(), Some(2));
        assert_eq!(error.kind(), BatchValidationErrorKind::MissingTarget);
        assert_tool_rejects_before_input(args).await;
    }

    #[test]
    fn empty_and_over_limit_batches_are_rejected_in_preflight() {
        let missing_action = StepBatch::preflight(
            &json!({"steps": [{"action": "key", "key": "Enter"}]}),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            missing_action.kind(),
            BatchValidationErrorKind::MissingAction
        );

        let mismatched_action = StepBatch::preflight(
            &json!({"action": "mouse_move", "steps": [{"action": "key", "key": "Enter"}]}),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            mismatched_action.kind(),
            BatchValidationErrorKind::UnsupportedAction
        );

        let empty = StepBatch::preflight(&json!({"action": "run_steps", "steps": []}), viewport())
            .unwrap_err();
        assert_eq!(empty.kind(), BatchValidationErrorKind::EmptyBatch);

        let steps = (0..=MAX_BATCH_STEPS)
            .map(|_| json!({"action": "key", "key": "Enter"}))
            .collect::<Vec<_>>();
        let over_limit =
            StepBatch::preflight(&json!({"action": "run_steps", "steps": steps}), viewport())
                .unwrap_err();
        assert_eq!(
            over_limit.kind(),
            BatchValidationErrorKind::TooManySteps {
                count: MAX_BATCH_STEPS + 1
            }
        );
    }

    #[tokio::test]
    async fn mid_batch_takeover_aborts_before_next_input_and_propagates_unchanged() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "first"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 1, "y": 2}
        ]));
        let dispatcher = RecordingDispatcher::default();
        let checks = AtomicUsize::new(0);
        let fence = || {
            if checks.fetch_add(1, Ordering::SeqCst) == 1 {
                Err(StepAbort::HumanHasControl { completed: 0 })
            } else {
                Ok(())
            }
        };

        let error = run_steps(&batch, &dispatcher, &fence).await.unwrap_err();

        assert_eq!(error, StepAbort::HumanHasControl { completed: 1 });
        assert_eq!(
            error.to_string(),
            "human took control after 1 completed step(s); stopped before the next input. Some inputs may already have landed. Re-capture after handback; do not replay the sequence."
        );
        assert_eq!(checks.load(Ordering::SeqCst), 2);
        assert_eq!(dispatcher.actions(), vec![StepAction::Type]);
    }

    #[tokio::test]
    async fn suspected_noop_stops_early_and_reports_verdict_and_completed_steps() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "first"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 1, "y": 2}
        ]));
        let dispatcher = RecordingDispatcher::with_outcomes([
            Ok(StepVerdict::Verified),
            Ok(StepVerdict::SuspectedNoop),
            Ok(StepVerdict::Ok),
        ]);

        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();

        assert_eq!(receipt.completed, 1);
        assert_eq!(receipt.failed_step, Some(2));
        assert_eq!(receipt.verdict, Some(StepVerdict::SuspectedNoop));
        assert_eq!(receipt.steps.len(), 2);
        assert_eq!(
            dispatcher.actions(),
            vec![StepAction::Type, StepAction::Key]
        );
        let output = receipt.to_json();
        assert_eq!(output["ok"], false);
        assert_eq!(output["completed"], 1);
        assert_eq!(output["verdict"], "suspected_noop");
        assert_eq!(output.get("next_step"), None);
    }

    #[tokio::test]
    async fn an_uncertain_reply_stops_the_batch_although_the_step_succeeded() {
        let batch = valid_batch(&json!([
            {"action": "type", "text": "first"},
            {"action": "key", "key": "Enter"},
            {"action": "left_click", "x": 1, "y": 2}
        ]));
        let dispatcher = RecordingDispatcher::with_outcomes([
            Ok(StepVerdict::Verified),
            Ok(StepVerdict::Uncertain),
            Ok(StepVerdict::Ok),
        ]);

        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();

        assert_eq!(receipt.completed, 1);
        assert_eq!(receipt.failed_step, Some(2));
        assert_eq!(receipt.verdict, Some(StepVerdict::Uncertain));
        assert_eq!(receipt.error_kind, None, "a lost reply is not a failure");
        assert_eq!(receipt.steps.len(), 2);
        assert_eq!(
            dispatcher.actions(),
            vec![StepAction::Type, StepAction::Key],
            "the input whose effect is unknown is never followed by another"
        );
        let output = receipt.to_json();
        assert_eq!(output["ok"], false);
        assert_eq!(output["verdict"], "uncertain");
        assert_eq!(output["next_step"], "fresh_state");
        assert_eq!(output["note"], UNCERTAIN_OUTCOME_NOTE);
    }

    #[tokio::test]
    async fn only_the_last_step_of_a_delivered_batch_can_be_observed() {
        let batch = valid_batch(&json!([
            {"action": "key", "key": "Enter"},
            {"action": "key", "key": "Space"}
        ]));

        // Every step answered, so the screen now shows the last input's effect.
        let receipt = run_steps(&batch, &RecordingDispatcher::default(), &AllowAllLease)
            .await
            .unwrap();
        assert!(receipt.last_input_delivered());

        // A last step that did not land still sent its input.
        let dispatcher = RecordingDispatcher::with_outcomes([
            Ok(StepVerdict::Ok),
            Ok(StepVerdict::SuspectedNoop),
        ]);
        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();
        assert!(!receipt.succeeded());
        assert!(receipt.last_input_delivered());

        // A failed last step sent nothing there is to observe.
        let dispatcher =
            RecordingDispatcher::with_outcomes([Ok(StepVerdict::Ok), Err(StepErrorKind::Backend)]);
        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();
        assert!(!receipt.last_input_delivered());

        // A batch that stopped before its last step never sent that input.
        let dispatcher = RecordingDispatcher::with_outcomes([Ok(StepVerdict::SuspectedNoop)]);
        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();
        assert_eq!(receipt.completed, 0);
        assert!(!receipt.last_input_delivered());

        // A lost reply is not described by a screen captured afterwards.
        let dispatcher =
            RecordingDispatcher::with_outcomes([Ok(StepVerdict::Ok), Ok(StepVerdict::Uncertain)]);
        let receipt = run_steps(&batch, &dispatcher, &AllowAllLease)
            .await
            .unwrap();
        assert_eq!(receipt.verdict, Some(StepVerdict::Uncertain));
        assert!(!receipt.last_input_delivered());

        // A batch that ran out of time before its last step.
        let receipt = run_steps_with_deadlines(
            &batch,
            &RecordingDispatcher::default(),
            &AllowAllLease,
            None,
            Duration::from_secs(30),
            Duration::ZERO,
        )
        .await
        .unwrap();
        assert_eq!(receipt.error_kind, Some(StepErrorKind::Timeout));
        assert!(!receipt.last_input_delivered());
    }

    #[test]
    fn a_batch_may_ask_for_a_capture_after_its_last_step() {
        let args = json!({
            "action": "run_steps",
            "steps": [{"action": "key", "key": "Enter"}],
            "capture_after": true
        });
        let batch = StepBatch::preflight(&args, viewport()).unwrap();
        assert_eq!(batch.steps().len(), 1);

        let error = StepBatch::preflight(
            &json!({"action": "run_steps", "steps": [{"action": "key", "key": "Enter"}], "capture": true}),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(error.kind(), BatchValidationErrorKind::UnsupportedField);
    }

    #[test]
    fn lost_reply_codes_stop_a_batch_and_ask_for_fresh_state() {
        for lost in [LostReply::Timeout, LostReply::Transport] {
            assert_eq!(LostReply::from_code(lost.code()), Some(lost));
            assert!(LostReply::CODES.contains(&lost.code()));
        }
        assert_eq!(LostReply::from_code(""), None);
        assert_eq!(LostReply::from_code("ok"), None);
        assert_eq!(LostReply::from_code("transport_outcome_unknown "), None);

        assert!(StepVerdict::Uncertain.stops_batch());
        assert!(StepVerdict::SuspectedNoop.stops_batch());
        assert!(!StepVerdict::Ok.stops_batch());
        assert!(!StepVerdict::Verified.stops_batch());
        assert_eq!(StepVerdict::Uncertain.next_step(), Some("fresh_state"));
        assert_eq!(StepVerdict::Uncertain.note(), Some(UNCERTAIN_OUTCOME_NOTE));
        assert_eq!(StepVerdict::Ok.next_step(), None);
        assert_eq!(StepVerdict::Verified.note(), None);
        assert_eq!(
            serde_json::to_value(StepVerdict::Uncertain).unwrap(),
            json!("uncertain")
        );
    }

    #[tokio::test]
    async fn backend_suspected_noop_stops_production_batch_after_second_step() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::with_verdicts([
            // Stale verdict from an earlier action, drained before step 1.
            StepVerdict::SuspectedNoop,
            StepVerdict::Verified,
            StepVerdict::SuspectedNoop,
            StepVerdict::Ok,
        ]));
        let tool = tool(&backend);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(result.metadata["of"], 3);
        assert_eq!(result.metadata["failed_step"], 2);
        assert_eq!(result.metadata["verdict"], "suspected_noop");
        assert_eq!(result.metadata["steps"].as_array().unwrap().len(), 2);
        assert_eq!(backend.inputs(), vec!["type:first", "key:Enter"]);
    }

    #[tokio::test]
    async fn backend_uncertain_reply_stops_a_production_batch_and_names_fresh_state() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::with_verdicts([
            // Stale verdict from an earlier action, drained before step 1.
            StepVerdict::Uncertain,
            StepVerdict::Verified,
            StepVerdict::Uncertain,
            StepVerdict::Ok,
        ]));
        let tool = tool(&backend);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(result.metadata["of"], 3);
        assert_eq!(result.metadata["failed_step"], 2);
        assert_eq!(result.metadata["verdict"], "uncertain");
        assert_eq!(result.metadata["next_step"], "fresh_state");
        assert_eq!(result.metadata["note"], UNCERTAIN_OUTCOME_NOTE);
        assert_eq!(result.metadata["steps"].as_array().unwrap().len(), 2);
        assert_eq!(
            backend.inputs(),
            vec!["type:first", "key:Enter"],
            "no input follows one whose effect is unknown"
        );
    }

    #[tokio::test]
    async fn session_lease_takeover_blocks_single_actions_until_handback() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);
        let lease = tool.session_lease_fence().unwrap().clone();
        assert!(!lease.human_has_control());

        assert!(lease.takeover());
        assert!(lease.human_has_control());
        let error = tool
            .execute(json!({"action": "mouse_move", "x": 7, "y": 8}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        assert_eq!(backend.inputs(), Vec::<String>::new());

        assert!(lease.handback());
        assert!(!lease.human_has_control());
        let result = tool
            .execute(json!({"action": "mouse_move", "x": 7, "y": 8}), &ctx)
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(backend.inputs(), vec!["move:7:8"]);
    }

    #[tokio::test]
    async fn normalized_run_steps_preflights_and_non_string_action_is_rejected() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        let valid = json!({
            "action": " RUN_STEPS\n",
            "steps": [{"action": "type", "text": "first"}]
        });
        let prepared = tool.prepare_approval(&valid, &ctx).unwrap().unwrap();
        assert_eq!(prepared.summary_fields["action"], "run_steps");
        assert_eq!(prepared.summary_fields["description"], "type");
        let result = tool.execute(valid, &ctx).await.unwrap();
        assert!(!result.is_error);
        assert_eq!(backend.inputs(), vec!["type:first"]);

        let malformed = json!({
            "action": " run_steps ",
            "steps": [{"action": "double_click"}]
        });
        let error = tool.prepare_approval(&malformed, &ctx).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert_eq!(backend.inputs(), vec!["type:first"]);

        let non_string = json!({"action": 42, "steps": []});
        assert_tool_rejects_before_input(non_string).await;
    }

    #[tokio::test]
    async fn step_failure_reports_progress_and_error_kind_without_payload_text() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::failing(2, "private failure payload"));
        let tool = tool(&backend);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(result.metadata["of"], 3);
        assert_eq!(result.metadata["failed_step"], 2);
        assert_eq!(result.metadata["error_kind"], "backend");
        assert_eq!(result.metadata["steps"].as_array().unwrap().len(), 1);
        assert_eq!(backend.inputs(), vec!["type:first", "key:Enter"]);
        assert!(!result.output.contains("private failure payload"));
        assert!(
            !result
                .metadata
                .to_string()
                .contains("private failure payload")
        );
    }

    #[tokio::test]
    async fn existing_single_action_path_is_compatible_and_run_steps_is_exposed() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        let schema = tool.parameters_schema();
        let actions = schema["properties"]["action"]["enum"].as_array().unwrap();
        assert_eq!(actions.len(), 15);
        assert!(actions.contains(&json!("run_steps")));
        assert_eq!(schema["properties"]["steps"]["maxItems"], MAX_BATCH_STEPS);
        assert_eq!(schema["properties"]["steps"]["minItems"], 1);

        let single = tool
            .execute(json!({"action": "mouse_move", "x": 7, "y": 8}), &ctx)
            .await
            .unwrap();
        assert!(!single.is_error);
        assert_eq!(
            single.metadata,
            json!({"action": "mouse_move", "x": 7.0, "y": 8.0})
        );

        let batch = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "hello"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 10, "y": 20}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!batch.is_error);
        assert_eq!(batch.metadata["action"], "run_steps");
        assert_eq!(batch.metadata["ok"], true);
        assert_eq!(batch.metadata["completed"], 3);
        assert_eq!(batch.metadata["steps"].as_array().unwrap().len(), 3);
        let inputs = backend.inputs();
        assert_eq!(inputs.len(), 4);
        assert!(inputs[0].starts_with("move:"));
        assert_eq!(&inputs[1..], ["type:hello", "key:Enter", "click:1"]);
    }

    #[tokio::test]
    async fn single_action_verdict_does_not_leak_into_first_batch_step() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        // The first queued verdict is drained by the single action itself; the
        // second must be drained at the start of run_steps so neither reaches
        // step 1.
        let backend = Arc::new(RecordingBackend::with_verdicts([
            StepVerdict::SuspectedNoop,
            StepVerdict::SuspectedNoop,
        ]));
        let tool = tool(&backend);

        let single = tool
            .execute(json!({"action": "left_click", "x": 1, "y": 2}), &ctx)
            .await
            .unwrap();
        assert!(!single.is_error);
        assert_eq!(backend.inputs(), vec!["click:1"]);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["ok"], true);
        assert_eq!(result.metadata["completed"], 2);
        assert_eq!(backend.inputs(), vec!["click:1", "type:first", "key:Enter"]);
    }

    #[tokio::test]
    async fn run_steps_checks_the_lease_fence_exactly_once_per_step() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let fence = Arc::new(CountingFence {
            checks: AtomicUsize::new(0),
            allow: usize::MAX,
        });
        let tool =
            ComputerUseTool::new(Arc::clone(&backend) as Arc<dyn DesktopBackend>, viewport())
                .with_lease_fence(Arc::clone(&fence) as Arc<dyn LeaseFence>);

        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap();

        assert!(!result.is_error);
        assert_eq!(result.metadata["completed"], 3);
        assert_eq!(fence.checks.load(Ordering::SeqCst), 3);
        assert_eq!(backend.inputs(), vec!["type:first", "key:Enter", "click:1"]);
    }

    #[tokio::test]
    async fn mid_batch_takeover_through_the_tool_propagates_the_abort_intact() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let fence = Arc::new(CountingFence {
            checks: AtomicUsize::new(0),
            allow: 1,
        });
        let tool =
            ComputerUseTool::new(Arc::clone(&backend) as Arc<dyn DesktopBackend>, viewport())
                .with_lease_fence(Arc::clone(&fence) as Arc<dyn LeaseFence>);

        let error = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [
                        {"action": "type", "text": "first"},
                        {"action": "key", "key": "Enter"},
                        {"action": "left_click", "x": 1, "y": 2}
                    ]
                }),
                &ctx,
            )
            .await
            .unwrap_err();

        assert!(matches!(error, HermesError::Cancelled(_)), "{error}");
        let message = error.to_string();
        assert!(message.contains("human took control after 1 completed step(s)"));
        assert!(message.contains("do not replay the sequence."));
        assert_eq!(backend.inputs(), vec!["type:first"]);
        assert_eq!(fence.checks.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn type_and_key_step_validation_matches_single_action_validation() {
        for key in [
            "Enter",
            "Space",
            "ArrowLeft",
            "a",
            "5",
            "é",
            " a ",
            "Enter\n",
            "Ctrl+L",
            "alt+Tab",
            "Ctrl-Option-n",
        ] {
            let step = BatchStep {
                key: Some(key.to_owned()),
                ..BatchStep::new(StepAction::Key)
            };
            assert_eq!(
                StepBatch::from_steps(vec![step], viewport()).is_ok(),
                required_key(key).is_ok(),
                "key {key:?} must preflight exactly like a single action"
            );
        }
        for key in ["", " ", "ab", "Ctrl+", "\u{7}", "EnterEnter"] {
            let step = BatchStep {
                key: Some(key.to_owned()),
                ..BatchStep::new(StepAction::Key)
            };
            assert_eq!(
                StepBatch::from_steps(vec![step], viewport()).is_err(),
                required_key(key).is_err(),
                "key {key:?} must be rejected by preflight exactly like a single action"
            );
        }

        for text in ["payload", " ", "  padded  ", "multi word text", "hé"] {
            let step = BatchStep {
                text: Some(text.to_owned()),
                ..BatchStep::new(StepAction::Type)
            };
            assert_eq!(
                StepBatch::from_steps(vec![step], viewport()).is_ok(),
                required_text_value(text, "text", MAX_DOM_SNAPSHOT_CHARS).is_ok(),
                "text {text:?} must preflight exactly like a single action"
            );
        }

        let oversized = "x".repeat(MAX_DOM_SNAPSHOT_CHARS + 1);
        let rejected_by_single_action =
            required_text_value(&oversized, "text", MAX_DOM_SNAPSHOT_CHARS).is_err();
        let step = BatchStep {
            text: Some(oversized),
            ..BatchStep::new(StepAction::Type)
        };
        assert_eq!(
            StepBatch::from_steps(vec![step], viewport()).is_err(),
            rejected_by_single_action,
            "oversized text must be rejected by preflight exactly like a single action"
        );

        let empty = BatchStep {
            text: Some(String::new()),
            ..BatchStep::new(StepAction::Type)
        };
        assert_eq!(
            StepBatch::from_steps(vec![empty], viewport()).is_err(),
            required_text_value("", "text", MAX_DOM_SNAPSHOT_CHARS).is_err(),
            "empty text must be rejected by preflight exactly like a single action"
        );
    }

    #[tokio::test]
    async fn padded_key_step_and_single_action_accept_the_same_keys() {
        let directory = TempDir::new().unwrap();
        let ctx = context(directory.path());
        let backend = Arc::new(RecordingBackend::default());
        let tool = tool(&backend);

        // The single-action path trims this key to "Enter" before dispatch...
        let single = tool
            .execute(json!({"action": "key", "key": "Enter\n"}), &ctx)
            .await
            .unwrap();
        assert!(!single.is_error);
        assert_eq!(backend.inputs(), vec!["key:Enter"]);

        // ...so the identical batch step must pass preflight and dispatch too.
        let result = tool
            .execute(
                json!({
                    "action": "run_steps",
                    "steps": [{"action": "key", "key": "Enter\n"}]
                }),
                &ctx,
            )
            .await
            .unwrap();
        assert!(!result.is_error);
        assert_eq!(result.metadata["completed"], 1);
        assert_eq!(backend.inputs(), vec!["key:Enter", "key:Enter"]);
    }

    #[tokio::test]
    async fn step_deadline_stops_a_pending_dispatch_without_retrying() {
        let batch = valid_batch(&json!([
            {"action": "key", "key": "Enter"},
            {"action": "key", "key": "Space"}
        ]));
        let dispatcher = PendingDispatcher::default();

        let receipt = run_steps_with_deadlines(
            &batch,
            &dispatcher,
            &AllowAllLease,
            None,
            Duration::from_millis(25),
            Duration::from_millis(40),
        )
        .await
        .unwrap();

        assert_eq!(receipt.completed, 0);
        assert_eq!(receipt.total, 2);
        assert_eq!(
            receipt.steps,
            vec![StepReceipt {
                step: 1,
                action: StepAction::Key,
                verdict: StepVerdict::Uncertain,
            }]
        );
        assert_eq!(receipt.failed_step, Some(1));
        assert_eq!(receipt.verdict, Some(StepVerdict::Uncertain));
        assert_eq!(receipt.error_kind, None);
        let output = receipt.to_json();
        assert_eq!(output["verdict"], "uncertain");
        assert_eq!(output["next_step"], "fresh_state");
        assert_eq!(output["note"], UNCERTAIN_OUTCOME_NOTE);
        assert_eq!(output.get("error_kind"), None);
        assert_eq!(dispatcher.attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn batch_deadline_stops_a_pending_dispatch_without_retrying() {
        let batch = valid_batch(&json!([
            {"action": "key", "key": "Enter"},
            {"action": "key", "key": "Space"}
        ]));
        let dispatcher = PendingDispatcher::default();

        let receipt = run_steps_with_deadlines(
            &batch,
            &dispatcher,
            &AllowAllLease,
            None,
            Duration::from_millis(40),
            Duration::from_millis(25),
        )
        .await
        .unwrap();

        assert_eq!(receipt.completed, 0);
        assert_eq!(receipt.total, 2);
        assert_eq!(
            receipt.steps,
            vec![StepReceipt {
                step: 1,
                action: StepAction::Key,
                verdict: StepVerdict::Uncertain,
            }]
        );
        assert_eq!(receipt.failed_step, Some(1));
        assert_eq!(receipt.verdict, Some(StepVerdict::Uncertain));
        assert_eq!(receipt.error_kind, None);
        assert_eq!(receipt.to_json()["next_step"], "fresh_state");
        assert_eq!(dispatcher.attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn takeover_precedes_an_expired_batch_deadline() {
        let batch = valid_batch(&json!([{"action": "key", "key": "Enter"}]));
        let dispatcher = RecordingDispatcher::default();
        let fence = SessionLeaseFence::new();
        assert!(fence.takeover());

        let error = run_steps_with_deadlines(
            &batch,
            &dispatcher,
            &fence,
            None,
            Duration::ZERO,
            Duration::ZERO,
        )
        .await
        .unwrap_err();

        assert_eq!(error, StepAbort::HumanHasControl { completed: 0 });
        assert_eq!(dispatcher.actions(), [] as [StepAction; 0]);
    }

    struct RefusingGuard {
        message: &'static str,
    }

    #[async_trait]
    impl BatchInputGuard for RefusingGuard {
        async fn input_verdict(&self, _first_input: bool) -> Option<&'static str> {
            Some(self.message)
        }
    }

    #[derive(Default)]
    struct FirstInputGuard {
        seen: StdMutex<Vec<bool>>,
    }

    #[async_trait]
    impl BatchInputGuard for FirstInputGuard {
        async fn input_verdict(&self, first_input: bool) -> Option<&'static str> {
            self.seen.lock().unwrap().push(first_input);
            None
        }
    }

    #[tokio::test]
    async fn a_guard_stops_the_batch_before_its_first_step() {
        let batch = valid_batch(&json!([
            {"action": "key", "key": "Enter"},
            {"action": "key", "key": "Tab"}
        ]));
        let dispatcher = RecordingDispatcher::default();
        let receipt = run_steps_guarded(
            &batch,
            &dispatcher,
            &AllowAllLease,
            &RefusingGuard {
                message: PAGE_CHANGED_MESSAGE,
            },
        )
        .await
        .unwrap();
        assert_eq!(receipt.completed, 0);
        assert_eq!(receipt.failed_step, Some(1));
        assert_eq!(receipt.stop_message.as_deref(), Some(PAGE_CHANGED_MESSAGE));
        // The refusal carries the stable stale-capture category so callers
        // receive its code and hint, not just the message.
        assert_eq!(receipt.error_kind, Some(StepErrorKind::StaleCapture));
        let output = receipt.to_json();
        assert_eq!(output["error"], json!(PAGE_CHANGED_MESSAGE));
        assert_eq!(output["error_kind"], json!("stale_capture"));
        assert_eq!(output["code"], json!("stale_capture"));
        assert_eq!(output["hint"], json!(STALE_CAPTURE_HINT));
        assert_eq!(dispatcher.actions(), [] as [StepAction; 0]);
    }

    #[tokio::test]
    async fn a_guard_runs_before_every_step_and_knows_the_first() {
        let batch = valid_batch(&json!([
            {"action": "key", "key": "Enter"},
            {"action": "key", "key": "Tab"}
        ]));
        let guard = FirstInputGuard::default();
        let receipt = run_steps_guarded(
            &batch,
            &RecordingDispatcher::default(),
            &AllowAllLease,
            &guard,
        )
        .await
        .unwrap();
        assert_eq!(receipt.completed, 2);
        assert_eq!(receipt.stop_message, None);
        let seen = guard.seen.lock().unwrap();
        assert_eq!(seen.len(), 2);
        assert!(seen[0] && !seen[1]);
    }

    #[test]
    fn wait_steps_are_validated_like_other_batch_arguments() {
        let missing = StepBatch::preflight(
            &json!({"action": "run_steps", "steps": [{"action": "wait"}]}),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            missing.kind(),
            BatchValidationErrorKind::MissingArgument,
            "wait must report the missing pause"
        );

        for wait_ms in [0, MAX_STEP_WAIT_MS + 1] {
            let rejected = StepBatch::preflight(
                &json!({"action": "run_steps", "steps": [{"action": "wait", "wait_ms": wait_ms}]}),
                viewport(),
            )
            .unwrap_err();
            assert_eq!(
                rejected.kind(),
                BatchValidationErrorKind::InvalidArgument,
                "wait_ms {wait_ms} must be refused"
            );
        }

        let misplaced = StepBatch::preflight(
            &json!({
                "action": "run_steps",
                "steps": [{"action": "key", "key": "Enter", "wait_ms": 5}]
            }),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            misplaced.kind(),
            BatchValidationErrorKind::UnexpectedArgument,
            "a pause belongs to no input action"
        );

        let targeted = StepBatch::preflight(
            &json!({
                "action": "run_steps",
                "steps": [{"action": "wait", "wait_ms": 5, "x": 1, "y": 2}]
            }),
            viewport(),
        )
        .unwrap_err();
        assert_eq!(
            targeted.kind(),
            BatchValidationErrorKind::UnexpectedArgument,
            "a pause takes no coordinate"
        );
    }

    #[tokio::test]
    async fn a_leading_wait_does_not_consume_the_first_input_check() {
        let batch = valid_batch(&json!([
            {"action": "wait", "wait_ms": 1},
            {"action": "key", "key": "Enter"}
        ]));
        let guard = FirstInputGuard::default();
        let dispatcher = RecordingDispatcher::default();
        let receipt = run_steps_guarded(&batch, &dispatcher, &AllowAllLease, &guard)
            .await
            .unwrap();
        assert_eq!(receipt.completed, 2);
        assert_eq!(receipt.stop_message, None);
        // The wait sent nothing, so the key step is still the batch's first
        // input: the guard sees exactly one check, and it is the first one.
        {
            let seen = guard.seen.lock().unwrap();
            assert_eq!(*seen, [true]);
        }
        assert_eq!(dispatcher.actions(), [StepAction::Wait, StepAction::Key]);

        // A wait between inputs changes nothing: later inputs stay non-first.
        let mixed = valid_batch(&json!([
            {"action": "key", "key": "Enter"},
            {"action": "wait", "wait_ms": 1},
            {"action": "key", "key": "Tab"}
        ]));
        let guard = FirstInputGuard::default();
        let receipt = run_steps_guarded(
            &mixed,
            &RecordingDispatcher::default(),
            &AllowAllLease,
            &guard,
        )
        .await
        .unwrap();
        assert_eq!(receipt.completed, 3);
        let seen = guard.seen.lock().unwrap();
        assert_eq!(*seen, [true, false]);
    }
}
