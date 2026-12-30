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

/// The status the view shows for its session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionStatus {
    /// The session is ready for input.
    Ready,
    /// A turn is running.
    Running,
}

/// The status once a switch or `/new` failed and the view stays on its session, which may be
/// mid-turn: an active turn is never marked `ready`.
#[must_use]
pub const fn kept_view_status(busy: bool) -> SessionStatus {
    if busy {
        SessionStatus::Running
    } else {
        SessionStatus::Ready
    }
}

/// What `/resume` does with its argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResumeCommand {
    /// Resume the named session, keeping a busy current session running in the background.
    ResumeById,
    /// Open the session picker.
    OpenPicker,
}

/// The `/resume` slash command: a trimmed argument resumes by id with no busy guard, and a
/// bare command opens the picker.
#[must_use]
pub fn resume_command(argument: Option<&str>) -> ResumeCommand {
    match argument {
        Some(argument) if !argument.trim().is_empty() => ResumeCommand::ResumeById,
        _ => ResumeCommand::OpenPicker,
    }
}

/// The plan for adopting a resumed session over the view's current one.
#[derive(Debug, Clone, PartialEq, Eq)]
#[allow(clippy::struct_excessive_bools)]
pub struct ResumeAdoption {
    /// Whether the view leaves a different session than the one it shows.
    pub switching: bool,
    /// Whether the session being left is closed.
    pub closes_previous: bool,
    /// Whether the session being left keeps running in the background.
    pub keep_busy_running: bool,
    /// Whether the previous session's subscription is released.
    pub release_previous_subscription: bool,
    /// The status to show when the switch fails and the view stays put.
    pub failure_status: SessionStatus,
}

/// Plan the adoption of a resumed session.
///
/// `previous_sid` is the view's session before the resume answers, `resumed_sid` the session
/// the resume returned, and `busy` whether a turn is running at that moment. Whether the view
/// is busy is read at adoption, not when the row was picked: a turn can start while
/// `session.resume` is in flight. A busy session keeps running in the background with this
/// view's subscription (the owner asks its questions only while a viewer is attached); an idle
/// one is closed as before. Resuming the session already shown keeps it and sends no detach.
#[must_use]
pub fn plan_resume(previous_sid: Option<&str>, resumed_sid: &str, busy: bool) -> ResumeAdoption {
    let switching = previous_sid.is_none_or(|previous| previous != resumed_sid);
    let closes_previous = switching && !busy;
    let keep_subscription = switching && busy;
    ResumeAdoption {
        switching,
        closes_previous,
        keep_busy_running: keep_subscription,
        release_previous_subscription: previous_sid.is_some() && closes_previous,
        failure_status: kept_view_status(busy),
    }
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

    #[test]
    fn resuming_while_busy_keeps_the_previous_session_running() {
        let adoption = plan_resume(Some("old"), "new", true);
        assert!(adoption.switching);
        assert!(!adoption.closes_previous);
        assert!(adoption.keep_busy_running);
        assert!(!adoption.release_previous_subscription);
        assert_eq!(adoption.failure_status, SessionStatus::Running);
    }

    #[test]
    fn resuming_while_idle_closes_the_previous_session() {
        let adoption = plan_resume(Some("old"), "new", false);
        assert!(adoption.switching);
        assert!(adoption.closes_previous);
        assert!(!adoption.keep_busy_running);
        assert!(adoption.release_previous_subscription);
        assert_eq!(adoption.failure_status, SessionStatus::Ready);
    }

    #[test]
    fn resuming_the_shown_session_keeps_it_and_sends_no_detach() {
        for busy in [true, false] {
            let adoption = plan_resume(Some("same"), "same", busy);
            assert!(!adoption.switching);
            assert!(!adoption.closes_previous);
            assert!(!adoption.keep_busy_running);
            assert!(!adoption.release_previous_subscription);
        }
        let fresh = plan_resume(None, "new", false);
        assert!(fresh.switching);
        assert!(!fresh.release_previous_subscription);
    }

    #[test]
    fn a_failed_switch_never_marks_an_active_turn_ready() {
        assert_eq!(kept_view_status(true), SessionStatus::Running);
        assert_eq!(kept_view_status(false), SessionStatus::Ready);
    }

    #[test]
    fn resume_by_id_has_no_busy_guard_and_bare_resume_opens_the_picker() {
        assert_eq!(resume_command(Some("old")), ResumeCommand::ResumeById);
        assert_eq!(resume_command(Some("  ")), ResumeCommand::OpenPicker);
        assert_eq!(resume_command(None), ResumeCommand::OpenPicker);
    }
}
