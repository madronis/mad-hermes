//! Driver target-refusal policy for computer use.
//!
//! A driver can refuse an element action before sending input because the
//! captured control disappeared or its opaque token was replaced. The old
//! index and the old point must then stay unusable until a fresh capture; the
//! driver's own refusal code remains readable in the result metadata.
//!
//! A capture also has to choose its delivery lane: a route whose model already
//! refused images inside tool results, or one that cannot carry them at all,
//! must go through the auxiliary vision client instead of attaching pixels the
//! model never receives.

#![forbid(unsafe_code)]

use serde_json::Value;

/// Stable code a refused element action reports to the model.
pub const STALE_ELEMENT_CODE: &str = "stale_element";

/// Driver refusal code meaning the captured control is gone or was replaced.
pub const STALE_ELEMENT_TOKEN_CODE: &str = "stale_element_token";

/// Hint shown after a driver target refusal.
pub const RECAPTURE_HINT: &str = "No input was sent: the element changed or is covered since the \
capture. Capture again and act on the new index; do not retry at the old coordinates or with \
another delivery mode.";

/// Summary note for a control list whose driver walk stopped early.
pub const WALK_STOPPED_EARLY_NOTE: &str = "accessibility walk stopped early; some controls may be \
missing from this list, so check a screenshot before assuming one does not exist";

/// Explain why a capture's control list may not hold every control.
///
/// Returns `None` when the walk finished, so a complete capture reads exactly as
/// before. A requested element limit reached before the walk finished reports
/// the cap; a driver that stopped on its own budget reports that controls may be
/// missing and that a screenshot should be checked before assuming one is absent.
#[must_use]
pub fn accessibility_walk_note(
    carried: usize,
    max_elements: usize,
    driver_truncated: bool,
) -> Option<String> {
    if max_elements > 0 && carried >= max_elements {
        Some(format!(
            "accessibility walk capped at {max_elements} elements; pass app= to narrow"
        ))
    } else if driver_truncated {
        Some(WALK_STOPPED_EARLY_NOTE.to_owned())
    } else {
        None
    }
}

/// Whether a capture may hold fewer controls than the window.
#[must_use]
pub const fn accessibility_walk_is_partial(
    carried: usize,
    max_elements: usize,
    driver_truncated: bool,
) -> bool {
    driver_truncated || (max_elements > 0 && carried >= max_elements)
}

/// Whether a capture must take the auxiliary-vision lane.
///
/// The shared native-tool-result gate decides whether the route can accept
/// image parts; a refusal recorded by the running agent overrides it, because
/// message preparation would strip the pixels and leave an "image loaded" text
/// the model cannot answer from.
#[must_use]
pub const fn aux_vision_required(
    tool_images_refused: bool,
    native_tool_result_images: bool,
) -> bool {
    tool_images_refused || !native_tool_result_images
}

/// Return whether a failed action result is a driver target refusal.
///
/// The code may sit at the top level (older drivers) or inside a structured
/// `refusal` object (newer drivers that wrap a status and message). A driver
/// that found another control owning the point also refused before input.
/// Other element errors keep the driver's own next step.
#[must_use]
pub fn driver_target_refused(code: Option<&str>, refusal: Option<&Value>) -> bool {
    let refusal_code = refusal
        .and_then(|refusal| refusal.get("code"))
        .and_then(Value::as_str);
    code == Some(STALE_ELEMENT_TOKEN_CODE) || refusal_code == Some(STALE_ELEMENT_TOKEN_CODE)
}

/// Return whether one error result's metadata is a driver target refusal.
#[must_use]
pub fn result_is_target_refusal(metadata: &Value) -> bool {
    let code = metadata.get("code").and_then(Value::as_str);
    let refusal = metadata.get("refusal");
    driver_target_refused(code, refusal)
        || (metadata.get("effect").and_then(Value::as_str) == Some("none")
            && metadata.get("reason").and_then(Value::as_str)
                == Some("point_owned_by_another_element"))
}

/// Alias for [`result_is_target_refusal`] with the upstream helper's name.
#[must_use]
pub fn target_refused(metadata: &Value) -> bool {
    result_is_target_refusal(metadata)
}

/// Whether this refusal requires a fresh capture before any further input.
#[must_use]
pub fn requires_recapture(metadata: &Value) -> bool {
    result_is_target_refusal(metadata)
}

/// Make one driver refusal explicit for the model and require a recapture.
///
/// The driver's own refusal code remains available under
/// `driver_refusal_code`; the result carries the stable stale-element code and
/// the recapture hint instead. Returns false for errors that keep their own
/// next step.
pub fn annotate_recapture_required(metadata: &mut Value) -> bool {
    if !result_is_target_refusal(metadata) {
        return false;
    }
    let Some(object) = metadata.as_object_mut() else {
        return false;
    };
    if let Some(driver_code) = object.get("code").cloned() {
        object.insert("driver_refusal_code".to_owned(), driver_code);
    }
    object.insert(
        "code".to_owned(),
        Value::String(STALE_ELEMENT_CODE.to_owned()),
    );
    object.insert("recapture_required".to_owned(), Value::Bool(true));
    object.insert("hint".to_owned(), Value::String(RECAPTURE_HINT.to_owned()));
    true
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_refused_route_or_a_text_only_route_uses_aux_vision() {
        assert!(!aux_vision_required(false, true));
        assert!(aux_vision_required(true, true));
        assert!(aux_vision_required(false, false));
        assert!(aux_vision_required(true, false));
    }

    #[test]
    fn both_driver_refusal_envelopes_require_recapture() {
        assert!(result_is_target_refusal(&json!({
            "code": STALE_ELEMENT_TOKEN_CODE,
            "effect": "none"
        })));
        assert!(result_is_target_refusal(&json!({
            "status": "refused",
            "refusal": {"code": STALE_ELEMENT_TOKEN_CODE, "message": "element_token is stale"}
        })));
        assert!(result_is_target_refusal(&json!({
            "code": "element_bounds_unavailable",
            "effect": "none",
            "reason": "point_owned_by_another_element",
            "owner": "push button \"Open\""
        })));
    }

    #[test]
    fn a_target_refusal_requires_a_recapture_and_keeps_driver_detail() {
        let mut metadata = json!({
            "code": STALE_ELEMENT_TOKEN_CODE,
            "effect": "none",
            "element_index": 4
        });
        assert!(annotate_recapture_required(&mut metadata));
        assert_eq!(metadata["code"], STALE_ELEMENT_CODE);
        assert_eq!(metadata["driver_refusal_code"], STALE_ELEMENT_TOKEN_CODE);
        assert_eq!(metadata["recapture_required"], true);
        assert!(metadata["hint"].as_str().unwrap().contains("Capture again"));
        assert_eq!(metadata["element_index"], 4);

        let mut point_owned = json!({
            "code": "element_bounds_unavailable",
            "effect": "none",
            "reason": "point_owned_by_another_element"
        });
        assert!(annotate_recapture_required(&mut point_owned));
        assert_eq!(point_owned["code"], STALE_ELEMENT_CODE);
        assert_eq!(
            point_owned["driver_refusal_code"],
            "element_bounds_unavailable"
        );

        let mut other = json!({"code": "element_bounds_unavailable"});
        assert!(!annotate_recapture_required(&mut other));
        assert_eq!(other["code"], "element_bounds_unavailable");
    }

    #[test]
    fn other_driver_errors_keep_their_own_next_step() {
        for metadata in [
            json!({"code": "element_bounds_unavailable", "effect": "none", "reason": "menu_closed"}),
            json!({"code": "element_bounds_unavailable", "effect": "refused", "reason": "point_owned_by_another_element"}),
            json!({"status": "refused", "refusal": {"code": "invalid_arguments"}}),
            json!({"code": "background_unavailable", "refusal": {"code": "other"}}),
        ] {
            assert!(!result_is_target_refusal(&metadata), "{metadata}");
        }
    }

    #[test]
    fn an_early_walk_says_controls_may_be_missing() {
        let note = accessibility_walk_note(1, 0, true).unwrap();

        assert!(note.contains("stopped early"));
        assert!(note.contains("some controls may be missing"));
        assert!(accessibility_walk_is_partial(1, 0, true));
    }

    #[test]
    fn a_walk_at_the_requested_cap_names_the_cap() {
        let note = accessibility_walk_note(125, 125, false).unwrap();

        assert!(note.contains("capped at 125 elements"));
        assert!(accessibility_walk_is_partial(125, 125, false));
        let also_stopped = accessibility_walk_note(125, 125, true).unwrap();
        assert_eq!(
            also_stopped, note,
            "the requested cap explains the short list"
        );
    }

    #[test]
    fn a_finished_walk_reports_no_note() {
        assert_eq!(accessibility_walk_note(125, 0, false), None);
        assert_eq!(accessibility_walk_note(124, 125, false), None);
        assert!(!accessibility_walk_is_partial(124, 125, false));
    }
}
