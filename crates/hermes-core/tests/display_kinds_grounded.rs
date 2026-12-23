#![forbid(unsafe_code)]
//! Grounded integration tests for hermes_core display-kind constants and predicates.

use hermes_core::display_kinds::{
    INTERNAL_NOTIFICATION_DISPLAY_KIND, INTERRUPTED_STREAM_DISPLAY_KIND, MACHINERY_DISPLAY_KINDS,
    PRODUCER_NOTICE_DISPLAY_KINDS, is_machinery_display_kind,
};

#[test]
fn internal_notification_display_kind_is_exact() {
    assert_eq!(INTERNAL_NOTIFICATION_DISPLAY_KIND, "internal_notification");
}

#[test]
fn interrupted_stream_display_kind_is_exact() {
    assert_eq!(INTERRUPTED_STREAM_DISPLAY_KIND, "interrupted_stream");
}

#[test]
fn producer_notice_display_kinds_are_exact() {
    assert_eq!(
        PRODUCER_NOTICE_DISPLAY_KINDS,
        ["process_complete", "async_delegation_complete"]
    );
}

#[test]
fn machinery_display_kinds_are_exact() {
    assert_eq!(
        MACHINERY_DISPLAY_KINDS,
        [
            "internal_notification",
            "process_complete",
            "async_delegation_complete"
        ]
    );
}

#[test]
fn machinery_display_kinds_include_internal_and_producer() {
    assert!(MACHINERY_DISPLAY_KINDS.contains(&INTERNAL_NOTIFICATION_DISPLAY_KIND));
    for producer_kind in PRODUCER_NOTICE_DISPLAY_KINDS {
        assert!(MACHINERY_DISPLAY_KINDS.contains(&producer_kind));
    }
}

#[test]
fn is_machinery_accepts_none_and_empty() {
    assert!(!is_machinery_display_kind(None));
    assert!(!is_machinery_display_kind(Some("")));
}

#[test]
fn is_machinery_accepts_known_kinds() {
    for kind in MACHINERY_DISPLAY_KINDS {
        assert!(is_machinery_display_kind(Some(kind)));
    }
    assert!(is_machinery_display_kind(Some(
        INTERNAL_NOTIFICATION_DISPLAY_KIND
    )));
    assert!(is_machinery_display_kind(Some("process_complete")));
    assert!(is_machinery_display_kind(Some("async_delegation_complete")));
}

#[test]
fn is_machinery_rejects_case_mismatched() {
    assert!(!is_machinery_display_kind(Some("Internal_Notification")));
    assert!(!is_machinery_display_kind(Some("PROCESS_COMPLETE")));
    assert!(!is_machinery_display_kind(Some(
        "Async_Delegation_Complete"
    )));
    assert!(!is_machinery_display_kind(Some("INTERNAL_NOTIFICATION")));
}

#[test]
fn is_machinery_rejects_unknown_and_whitespace() {
    assert!(!is_machinery_display_kind(Some("unknown_kind")));
    assert!(!is_machinery_display_kind(Some("  process_complete  ")));
    assert!(!is_machinery_display_kind(Some("process_complete_extra")));
    assert!(!is_machinery_display_kind(Some(
        "async_delegation_complete_extra"
    )));
    assert!(!is_machinery_display_kind(Some(
        "internal_notification_extra"
    )));
}
