//! Controls a computer-use capture shows to a model.
//!
//! A capture lists the controls it saw with the screenshot rectangle each one
//! occupies. The pixel a model is told to click has to be a point the
//! screenshot shows on that control, so a control the window edge cut off
//! publishes no click point: clamping its midpoint would move the click onto
//! whatever control now covers that pixel, such as a sticky footer.

#![forbid(unsafe_code)]

use serde::Serialize;
use serde_json::{Value, json};

/// Most controls a capture keeps for a model to act on.
pub const MAX_REMEMBERED_CONTROLS: usize = 2_000;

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
#[derive(Debug, Clone, PartialEq, Eq)]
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
            "label": self.label,
            "frame": self.frame,
        });
        if let Some((x, y)) = self.frame.and_then(|frame| click_center(frame, size)) {
            row["center"] = json!([x, y]);
        }
        row
    }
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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::collections::BTreeMap;

    use serde_json::json;

    use super::*;

    fn control(index: u32, x: i64, y: i64, width: i64, height: i64) -> Control {
        Control {
            index,
            role: "button".to_owned(),
            label: format!("c{index}"),
            frame: Some(Frame::new(x, y, width, height)),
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
        let center = Some((100, 50));
        assert_eq!(centers(&[control], CaptureSize::new(101, 51))[&1], center);
        assert_eq!(centers(&[control], CaptureSize::new(100, 51))[&1], None);
        assert_eq!(centers(&[control], CaptureSize::new(101, 50))[&1], None);
        assert_eq!(
            centers(&[control], CaptureSize::new(0, 0))[&1],
            center,
            "an unknown axis accepts any coordinate"
        );
        assert_eq!(
            centers(&[control], CaptureSize::new(-1, 100))[&1],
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
        let frameless = Control {
            index: 7,
            role: "button".to_owned(),
            label: "c7".to_owned(),
            frame: None,
        };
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
}
