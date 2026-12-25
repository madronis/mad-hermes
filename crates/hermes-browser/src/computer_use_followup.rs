//! Follow-up observation taken after an input was delivered.
//!
//! An input action can ask for a capture of the screen once its input is on
//! its way, so the model reads the effect next to what the action delivered.
//! That capture can fail, or come back with nothing to look at. The action
//! must then still report what it delivered, and it must not invite the model
//! to repeat input that may already have landed.

#![forbid(unsafe_code)]

use hermes_core::HermesError;
use serde_json::{Map, Value};

/// Field naming why a follow-up observation is missing.
pub const OBSERVATION_ERROR_FIELD: &str = "observation_error";

/// Field carrying the instruction that goes with a result.
pub const HINT_FIELD: &str = "hint";

/// Instruction attached when the follow-up observation is missing.
pub const MISSING_OBSERVATION_HINT: &str = "Capture the screen again and check the effect before any retry; do not repeat delivered input.";

/// Why the follow-up observation is missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingObservation {
    /// The capture failed. Names the category of the failure and none of its
    /// detail.
    CaptureFailed(&'static str),
    /// The capture returned no image to look at.
    Empty,
}

impl MissingObservation {
    /// Missing observation for a capture that failed with `error`.
    ///
    /// Only the category of the failure is kept. Its detail can name a
    /// driver, a window or a secret, and none of that belongs in a result.
    #[must_use]
    pub fn capture_failed(error: &HermesError) -> Self {
        Self::CaptureFailed(failure_category(error))
    }

    /// Bounded reason naming what is missing, safe to show a model.
    #[must_use]
    pub fn reason(&self) -> String {
        match self {
            Self::CaptureFailed(category) => format!("Follow-up capture failed ({category})"),
            Self::Empty => "Follow-up capture showed no image or controls".to_owned(),
        }
    }
}

/// Category of a failure, with none of its detail.
fn failure_category(error: &HermesError) -> &'static str {
    match error {
        HermesError::Config(_) => "Config",
        HermesError::Validation(_) => "Validation",
        HermesError::Security(_) => "Security",
        HermesError::Timeout(_) => "Timeout",
        HermesError::Cancelled(_) => "Cancelled",
        HermesError::Serialization(_) => "Serialization",
        HermesError::Protocol(_) => "Protocol",
        HermesError::NotFound(_) => "NotFound",
        HermesError::Conflict(_) => "Conflict",
        HermesError::Io(_) => "Io",
        HermesError::Provider(_) => "Provider",
        HermesError::Tool(_) => "Tool",
        HermesError::Storage(_) => "Storage",
    }
}

/// Describe a delivered action whose follow-up observation is missing.
///
/// Every delivery fact in `payload` is kept, because the input is on its way
/// whatever the capture did. The result then names the reason the observation
/// is missing and the instruction to follow, so a missing capture is never
/// mistaken for an effect and never read as a reason to repeat the input.
#[must_use]
pub fn missing_observation(payload: Value, missing: &MissingObservation) -> Value {
    let mut fields = match payload {
        Value::Object(fields) => fields,
        _ => Map::new(),
    };
    fields.insert(
        OBSERVATION_ERROR_FIELD.to_owned(),
        Value::String(missing.reason()),
    );
    fields.insert(
        HINT_FIELD.to_owned(),
        Value::String(MISSING_OBSERVATION_HINT.to_owned()),
    );
    Value::Object(fields)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_missing_observation_keeps_every_delivery_fact() {
        let payload = json!({
            "action": "left_click",
            "x": 4.0,
            "y": 5.0,
            "button": "left",
            "click_count": 1,
        });

        let marked = missing_observation(payload.clone(), &MissingObservation::Empty);

        assert_eq!(
            marked,
            json!({
                "action": "left_click",
                "x": 4.0,
                "y": 5.0,
                "button": "left",
                "click_count": 1,
                "observation_error": "Follow-up capture showed no image or controls",
                "hint": MISSING_OBSERVATION_HINT,
            })
        );
        assert_ne!(marked, payload);
        assert_eq!(marked[OBSERVATION_ERROR_FIELD], marked["observation_error"]);
        assert_eq!(marked[HINT_FIELD], marked["hint"]);
    }

    #[test]
    fn a_failed_capture_names_only_the_category_of_the_failure() {
        let error = HermesError::Provider(
            "capture failed for a driver token at a private window".to_owned(),
        );
        let missing = MissingObservation::capture_failed(&error);

        assert_eq!(missing, MissingObservation::CaptureFailed("Provider"));
        assert_eq!(missing.reason(), "Follow-up capture failed (Provider)");
        let marked = missing_observation(json!({"action": "type", "characters": 3}), &missing);
        assert_eq!(
            marked["observation_error"],
            "Follow-up capture failed (Provider)"
        );
        assert!(!marked.to_string().contains("driver token"));
        assert!(!marked.to_string().contains("private window"));
    }

    #[test]
    fn every_failure_has_a_category_of_its_own() {
        let categories = [
            failure_category(&HermesError::Config(String::new())),
            failure_category(&HermesError::Validation(String::new())),
            failure_category(&HermesError::Security(String::new())),
            failure_category(&HermesError::Timeout(String::new())),
            failure_category(&HermesError::Cancelled(String::new())),
            failure_category(&HermesError::Serialization(String::new())),
            failure_category(&HermesError::Protocol(String::new())),
            failure_category(&HermesError::NotFound(String::new())),
            failure_category(&HermesError::Conflict(String::new())),
            failure_category(&HermesError::Tool(String::new())),
            failure_category(&HermesError::Storage(String::new())),
        ];
        let expected = [
            "Config",
            "Validation",
            "Security",
            "Timeout",
            "Cancelled",
            "Serialization",
            "Protocol",
            "NotFound",
            "Conflict",
            "Tool",
            "Storage",
        ];
        assert_eq!(categories, expected);
        assert_eq!(
            failure_category(&HermesError::Io(std::io::Error::new(
                std::io::ErrorKind::Other,
                "detail",
            ))),
            "Io"
        );
    }

    #[test]
    fn a_payload_that_is_not_an_object_still_carries_the_reason() {
        let marked = missing_observation(Value::Null, &MissingObservation::Empty);

        assert_eq!(
            marked,
            json!({
                "observation_error": "Follow-up capture showed no image or controls",
                "hint": MISSING_OBSERVATION_HINT,
            })
        );
    }

    #[test]
    fn the_instruction_never_invites_a_repeat() {
        let hint = missing_observation(json!({}), &MissingObservation::Empty)["hint"]
            .as_str()
            .unwrap()
            .to_owned();

        assert!(hint.contains("do not repeat delivered input"), "{hint}");
        assert!(!hint.contains("re-issue"), "{hint}");
        assert!(hint.is_ascii(), "{hint}");
    }
}
