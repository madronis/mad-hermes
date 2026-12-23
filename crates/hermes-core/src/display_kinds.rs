//! Persisted transcript-row display kinds for producer bookkeeping and ledger markers.

#![forbid(unsafe_code)]

/// Display kind for a self-injected internal notification turn.
pub const INTERNAL_NOTIFICATION_DISPLAY_KIND: &str = "internal_notification";

/// Display kind for the zero-token ledger row left by output interrupted mid-stream.
pub const INTERRUPTED_STREAM_DISPLAY_KIND: &str = "interrupted_stream";

/// Display kind marking a detached result that is retained durably without a
/// visible transcript marker.
pub const HIDDEN_MARKER_DISPLAY_KIND: &str = "hidden";

/// Display kinds for asynchronous producer completion notices.
pub const PRODUCER_NOTICE_DISPLAY_KINDS: [&str; 2] =
    ["process_complete", "async_delegation_complete"];

/// Every persisted display kind treated as producer bookkeeping.
pub const MACHINERY_DISPLAY_KINDS: [&str; 3] = [
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    "process_complete",
    "async_delegation_complete",
];

/// Persisted display kinds that are genuinely non-user-facing internal
/// bookkeeping and therefore never take a display slot in history reads.
///
/// Visible detached completion notices (`process_complete` and
/// `async_delegation_complete`) are producer bookkeeping for the model
/// context, but a person still expects to see them in display history, so they
/// are excluded here.
pub const HIDDEN_DISPLAY_KINDS: [&str; 2] = [
    INTERNAL_NOTIFICATION_DISPLAY_KIND,
    HIDDEN_MARKER_DISPLAY_KIND,
];

/// Return whether a row's display kind identifies producer bookkeeping.
pub fn is_machinery_display_kind(kind: Option<&str>) -> bool {
    kind.is_some_and(|kind| MACHINERY_DISPLAY_KINDS.contains(&kind))
}

/// Return whether a row's display kind is internal bookkeeping that must
/// never take a display slot in history reads.
pub fn is_hidden_display_kind(kind: Option<&str>) -> bool {
    kind.is_some_and(|kind| HIDDEN_DISPLAY_KINDS.contains(&kind))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn machinery_kinds_match_the_wire_contract() {
        assert_eq!(INTERNAL_NOTIFICATION_DISPLAY_KIND, "internal_notification");
        assert_ne!(INTERNAL_NOTIFICATION_DISPLAY_KIND, "");
        assert_eq!(
            PRODUCER_NOTICE_DISPLAY_KINDS,
            ["process_complete", "async_delegation_complete"]
        );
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
    fn only_known_machinery_kinds_are_recognized() {
        for kind in MACHINERY_DISPLAY_KINDS {
            assert!(is_machinery_display_kind(Some(kind)));
        }
        for kind in [None, Some(""), Some("hidden"), Some("PROCESS_COMPLETE")] {
            assert!(!is_machinery_display_kind(kind));
        }
    }

    #[test]
    fn hidden_kinds_are_internal_bookkeeping_only() {
        for kind in HIDDEN_DISPLAY_KINDS {
            assert!(is_hidden_display_kind(Some(kind)));
        }
        for kind in [
            None,
            Some(""),
            Some("process_complete"),
            Some("async_delegation_complete"),
            Some("steer"),
            Some("content_refused"),
            Some("HIDDEN"),
        ] {
            assert!(!is_hidden_display_kind(kind));
        }
    }

    #[test]
    fn visible_detached_completions_are_machinery_but_not_hidden() {
        for kind in PRODUCER_NOTICE_DISPLAY_KINDS {
            assert!(is_machinery_display_kind(Some(kind)));
            assert!(
                !is_hidden_display_kind(Some(kind)),
                "{kind} stays visible in display history"
            );
        }
    }
}
