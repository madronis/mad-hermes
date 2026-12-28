//! Reading-place preservation for wrapped virtual transcript history.
//!
//! The stored scroll offset is relative to the bottom. Resizing changes both
//! that bottom and every wrapped row height, so this module captures the
//! logical line at the viewport top and its fractional offset, then restores
//! that line before converting back to a bottom-relative offset.

#![forbid(unsafe_code)]

/// Logical transcript line under the viewport top and the fractional row offset
/// within that line.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReadingPlace {
    /// Zero-based logical line index, stable across reflow at any width.
    pub line_index: usize,
    /// Offset into the old line, expressed in old wrapped rows.
    pub line_offset: usize,
    /// Old line's full wrapped height, used to scale `line_offset` after reflow.
    pub old_line_height: usize,
}

/// Capture the logical reading place from wrapped `heights` and a
/// bottom-relative scroll offset. Returns `None` for an empty transcript.
#[must_use]
pub fn capture_reading_place(
    heights: &[usize],
    viewport_height: usize,
    scroll_offset: usize,
) -> Option<ReadingPlace> {
    if heights.is_empty() {
        return None;
    }
    let total = heights.iter().copied().sum::<usize>();
    let bottom = total.saturating_sub(viewport_height);
    let top = bottom.saturating_sub(scroll_offset.min(bottom));
    let mut line_top = 0_usize;
    for (line_index, height) in heights.iter().copied().enumerate() {
        let next_top = line_top.saturating_add(height.max(1));
        if top < next_top || line_index + 1 == heights.len() {
            return Some(ReadingPlace {
                line_index,
                line_offset: top.saturating_sub(line_top),
                old_line_height: height.max(1),
            });
        }
        line_top = next_top;
    }
    None
}

/// Recompute a bottom-relative offset after wrapping changes.
///
/// The same logical line remains at the viewport top and its fractional
/// position is scaled to the new line height. The restored offset is clamped to
/// the new bottom so short viewports and degenerate zero heights cannot
/// overflow. Returns `None` for an empty old or new transcript.
#[must_use]
#[allow(clippy::cast_lossless)]
pub fn scroll_offset_after_resize(
    old_heights: &[usize],
    new_heights: &[usize],
    old_viewport_height: usize,
    new_viewport_height: usize,
    scroll_offset: usize,
) -> Option<usize> {
    if new_heights.is_empty() {
        return None;
    }
    let place = capture_reading_place(old_heights, old_viewport_height, scroll_offset)?;
    let new_line_height = new_heights
        .get(place.line_index)
        .copied()
        .unwrap_or(1)
        .max(1);
    let scaled_offset = (place.line_offset as u128)
        .saturating_mul(new_line_height as u128)
        .saturating_add((place.old_line_height / 2) as u128)
        .checked_div(place.old_line_height as u128)
        .and_then(|value| usize::try_from(value).ok())
        .unwrap_or(0)
        .min(new_line_height.saturating_sub(1));
    let line_top = new_heights
        .iter()
        .take(place.line_index)
        .map(|height| (*height).max(1))
        .sum::<usize>();
    let restored_top = line_top.saturating_add(scaled_offset);
    let new_total = new_heights
        .iter()
        .map(|height| (*height).max(1))
        .sum::<usize>();
    let new_bottom = new_total.saturating_sub(new_viewport_height);
    Some(new_bottom.saturating_sub(restored_top).min(new_bottom))
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn narrowing_and_widening_restore_the_same_earlier_logical_message() {
        let old = [3, 4, 8, 4, 2];
        let old_viewport = 4;
        let old_offset = 8;
        let place = capture_reading_place(&old, old_viewport, old_offset).unwrap();
        assert_eq!(place.line_index, 2);
        assert_eq!(place.line_offset, 2);

        let narrow = [6, 8, 16, 8, 4];
        let narrow_offset =
            scroll_offset_after_resize(&old, &narrow, old_viewport, 6, old_offset).unwrap();
        let restored = capture_reading_place(&narrow, 6, narrow_offset).unwrap();
        assert_eq!(restored.line_index, place.line_index);
        assert_eq!(restored.line_offset, 4);

        let restored_old_width =
            scroll_offset_after_resize(&narrow, &old, 6, old_viewport, narrow_offset).unwrap();
        let round_trip = capture_reading_place(&old, old_viewport, restored_old_width).unwrap();
        assert_eq!(round_trip.line_index, place.line_index);
        assert_eq!(round_trip.line_offset, place.line_offset);
    }

    #[test]
    fn height_only_resize_keeps_the_same_line_and_row() {
        let heights = [2, 6, 3, 4];
        let place = capture_reading_place(&heights, 4, 5).unwrap();
        let resized = scroll_offset_after_resize(&heights, &heights, 4, 8, 5).unwrap();
        assert_eq!(capture_reading_place(&heights, 8, resized), Some(place));
    }

    #[test]
    fn empty_and_mismatched_geometry_fail_closed() {
        assert_eq!(capture_reading_place(&[], 10, 0), None);
        assert_eq!(scroll_offset_after_resize(&[2], &[], 1, 1, 0), None);
        let resized = scroll_offset_after_resize(&[0, 0], &[0], 1, 1, 1).unwrap();
        assert!(resized <= 1);
    }
}
