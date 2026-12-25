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

/// Instruction attached when the follow-up observation is missing and
/// nothing from the input landed.
///
/// A zero-landed type keeps the action's advice pointing at `set_value`, so
/// the hint asks for a fresh capture and that replacement rather than
/// forbidding a retry of input that never arrived.
pub const NOTHING_DELIVERED_HINT: &str =
    "Capture the screen again for a fresh element index, then use set_value; do not type again.";

/// What an action established about its own input before the observation went
/// missing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputDelivery {
    /// The input was delivered, so repeating it would land it a second time.
    Delivered,
    /// Nothing from the input landed. The action's own advice for that input
    /// is still the next step, and withholding a retry would drop it.
    NothingDelivered,
}

impl InputDelivery {
    /// Classify what a result payload established about its input.
    ///
    /// A payload that reports zero delivered characters is the one positive
    /// signal that nothing landed. Most backends report no count at all, so
    /// every other payload is treated as delivered: input that may have landed
    /// must never be sent twice.
    #[must_use]
    pub fn from_payload(payload: &Value) -> Self {
        match payload.get("delivered_chars").and_then(Value::as_u64) {
            Some(0) => Self::NothingDelivered,
            _ => Self::Delivered,
        }
    }
}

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

/// Describe an action whose follow-up observation is missing.
///
/// Every delivery fact in `payload` is kept, because the action's own report
/// stands whatever the capture did. The result then names the reason the
/// observation is missing and the instruction to follow, so a missing capture
/// is never mistaken for an effect. Delivered input is never held up for a
/// repeat. When nothing from the input landed there is nothing to withhold,
/// so the instruction leaves the action's own advice in place instead of
/// forbidding a retry of input that never arrived.
#[must_use]
pub fn missing_observation(
    payload: Value,
    missing: &MissingObservation,
    delivery: InputDelivery,
) -> Value {
    let mut fields = match payload {
        Value::Object(fields) => fields,
        _ => Map::new(),
    };
    let hint = missing_hint(&fields, delivery);
    if delivery == InputDelivery::Delivered
        && let Some(verdict) = fields.get_mut("verdict").and_then(Value::as_object_mut)
        && verdict.get("decision").and_then(Value::as_str) == Some("escalate")
    {
        verdict.insert(HINT_FIELD.to_owned(), Value::String(hint.clone()));
    }
    fields.insert(
        OBSERVATION_ERROR_FIELD.to_owned(),
        Value::String(missing.reason()),
    );
    fields.insert(HINT_FIELD.to_owned(), Value::String(hint));
    Value::Object(fields)
}

/// Instruction for a missing observation, chosen by what the input delivered.
///
/// Delivered input is never held up for a repeat. When nothing landed, the
/// action's own direct-entry recommendation, or the advice it already gave, is
/// kept instead of being replaced by that prohibition.
fn missing_hint(fields: &Map<String, Value>, delivery: InputDelivery) -> String {
    match delivery {
        InputDelivery::Delivered => MISSING_OBSERVATION_HINT.to_owned(),
        InputDelivery::NothingDelivered => {
            if let Some(action) = recommended_action(fields) {
                return format!(
                    "Capture the screen again for a fresh element index, then use {action}; do not type again."
                );
            }
            if let Some(advice) = retained_advice(fields) {
                return format!("Capture the screen again for a fresh element index. {advice}");
            }
            NOTHING_DELIVERED_HINT.to_owned()
        }
    }
}

/// Direct-entry action a result recommends, when it names one safely.
fn recommended_action(fields: &Map<String, Value>) -> Option<&str> {
    let action = fields
        .get("verdict")?
        .as_object()?
        .get("recommended")?
        .as_str()?;
    let safe = !action.is_empty()
        && action.len() <= 32
        && action
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || character == '_');
    safe.then_some(action)
}

/// Advice a result already carries, at the top level or in its verdict.
fn retained_advice(fields: &Map<String, Value>) -> Option<&str> {
    let top = fields
        .get(HINT_FIELD)
        .and_then(Value::as_str)
        .filter(|advice| !advice.trim().is_empty());
    let nested = fields
        .get("verdict")
        .and_then(Value::as_object)
        .and_then(|verdict| verdict.get(HINT_FIELD))
        .and_then(Value::as_str)
        .filter(|advice| !advice.trim().is_empty());
    top.or(nested).map(str::trim)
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

        let marked = missing_observation(
            payload.clone(),
            &MissingObservation::Empty,
            InputDelivery::Delivered,
        );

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
        let marked = missing_observation(
            json!({"action": "type", "characters": 3}),
            &missing,
            InputDelivery::Delivered,
        );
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
        let marked = missing_observation(
            Value::Null,
            &MissingObservation::Empty,
            InputDelivery::Delivered,
        );

        assert_eq!(
            marked,
            json!({
                "observation_error": "Follow-up capture showed no image or controls",
                "hint": MISSING_OBSERVATION_HINT,
            })
        );
    }

    fn hint_for(payload: Value, delivery: InputDelivery) -> String {
        missing_observation(payload, &MissingObservation::Empty, delivery)["hint"]
            .as_str()
            .unwrap()
            .to_owned()
    }

    #[test]
    fn delivered_input_is_never_held_up_for_a_repeat() {
        let hint = hint_for(json!({}), InputDelivery::Delivered);

        assert_eq!(hint, MISSING_OBSERVATION_HINT);
        assert!(hint.contains("do not repeat delivered input"), "{hint}");
        assert!(!hint.contains("re-issue"), "{hint}");
        assert!(hint.is_ascii(), "{hint}");
    }

    #[test]
    fn input_that_landed_nothing_keeps_the_actions_advice() {
        let payload = json!({"action": "type", "characters": 3, "advice": "use the direct route"});
        let marked = missing_observation(
            payload.clone(),
            &MissingObservation::CaptureFailed("Timeout"),
            InputDelivery::NothingDelivered,
        );

        // Nothing landed, so the hint withholds no retry and the advice the
        // action already gave stays where the model reads it.
        assert_eq!(marked["hint"], NOTHING_DELIVERED_HINT);
        assert_eq!(marked["advice"], "use the direct route");
        assert_eq!(marked["characters"], 3);
        assert_eq!(
            marked["observation_error"],
            "Follow-up capture failed (Timeout)"
        );
        let hint = marked["hint"].as_str().unwrap();
        assert!(!hint.contains("do not repeat delivered input"), "{hint}");
        assert!(hint.contains("set_value"), "{hint}");
        assert!(hint.contains("do not type again"), "{hint}");
        assert!(hint.is_ascii(), "{hint}");

        let delivered = missing_observation(
            payload,
            &MissingObservation::Empty,
            InputDelivery::Delivered,
        );
        assert_eq!(delivered["hint"], MISSING_OBSERVATION_HINT);
        assert_ne!(marked["hint"], delivered["hint"]);
    }

    #[test]
    fn only_zero_delivered_characters_reports_nothing_landed() {
        assert_eq!(
            InputDelivery::from_payload(&json!({"delivered_chars": 0})),
            InputDelivery::NothingDelivered
        );
        for payload in [
            json!({"delivered_chars": 2}),
            json!({"characters": 3}),
            json!({"delivered_chars": "0"}),
            Value::Null,
        ] {
            assert_eq!(
                InputDelivery::from_payload(&payload),
                InputDelivery::Delivered,
                "{payload}"
            );
        }
    }

    #[test]
    fn typing_that_landed_nothing_keeps_its_direct_entry_advice() {
        let payload = json!({
            "action": "type",
            "delivered_chars": 0,
            "requested_chars": 3,
            "verdict": {
                "decision": "escalate",
                "recommended": "set_value",
                "hint": "0 characters landed; use the direct entry path."
            }
        });
        let marked = missing_observation(
            payload.clone(),
            &MissingObservation::CaptureFailed("Timeout"),
            InputDelivery::from_payload(&payload),
        );

        // The recommendation and its advice survive, while the top-level hint
        // asks for a fresh index and forbids retyping what never arrived.
        assert_eq!(marked["verdict"]["recommended"], "set_value");
        assert_eq!(
            marked["verdict"]["hint"],
            "0 characters landed; use the direct entry path."
        );
        let hint = marked["hint"].as_str().unwrap();
        assert!(hint.contains("set_value"), "{hint}");
        assert!(hint.contains("do not type again"), "{hint}");
        assert!(hint.starts_with("Capture the screen again"), "{hint}");
        assert!(!hint.contains("do not repeat delivered input"), "{hint}");
        assert!(hint.is_ascii(), "{hint}");
    }

    #[test]
    fn nothing_landed_still_keeps_an_existing_hint() {
        let marked = missing_observation(
            json!({"action": "type", "delivered_chars": 0, "hint": "use the direct route"}),
            &MissingObservation::Empty,
            InputDelivery::NothingDelivered,
        );

        let hint = marked["hint"].as_str().unwrap();
        assert!(hint.contains("use the direct route"), "{hint}");
        assert!(!hint.contains("do not repeat delivered input"), "{hint}");
    }

    #[test]
    fn delivered_input_replaces_an_escalation_hint() {
        let marked = missing_observation(
            json!({"verdict": {"decision": "escalate", "hint": "retry the click"}}),
            &MissingObservation::Empty,
            InputDelivery::Delivered,
        );

        assert_eq!(marked["verdict"]["hint"], MISSING_OBSERVATION_HINT);
        assert_eq!(marked["hint"], MISSING_OBSERVATION_HINT);
    }

    #[test]
    fn every_instruction_asks_for_the_screen_again() {
        for delivery in [InputDelivery::Delivered, InputDelivery::NothingDelivered] {
            let hint = hint_for(json!({}), delivery);
            assert!(hint.starts_with("Capture the screen again"), "{hint}");
        }
    }
}
