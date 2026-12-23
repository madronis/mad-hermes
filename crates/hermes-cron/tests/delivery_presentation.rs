//! A scheduled report declares itself a notice through a typed argument.
//!
//! Older queue snapshots have no presentation field and remain readable: they
//! carry no declaration because they predate it.

#![forbid(unsafe_code)]

use std::error::Error;

use hermes_cron::{DeliveryItem, DeliveryPresentation};

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

fn item() -> DeliveryItem {
    DeliveryItem::new_run_delivery("job", "run", "test", "target", "payload", "marker", 1)
}

#[test]
fn notice_presentation_round_trips_and_legacy_records_stay_readable() -> TestResult {
    let item = item().with_presentation(DeliveryPresentation::Notice);
    let mut value = serde_json::to_value(&item)?;
    assert_eq!(
        value
            .get("presentation")
            .and_then(serde_json::Value::as_str),
        Some("notice")
    );

    let object = value.as_object_mut().ok_or("delivery is not an object")?;
    object.remove("presentation");
    let legacy: DeliveryItem = serde_json::from_value(value)?;
    assert_eq!(legacy.presentation, None);
    Ok(())
}
