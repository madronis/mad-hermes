//! Persisted transcript-row display kinds for producer bookkeeping and ledger markers.

#![forbid(unsafe_code)]

use serde_json::{Map, Value};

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

/// Metadata key declaring how a client paints a user-role row.
pub const PRESENTATION_KEY: &str = "presentation";

/// Presentation value for a producer-delivered background notice.
pub const NOTICE_PRESENTATION: &str = "notice";

/// Presentation value for words a person wrote.
pub const USER_PRESENTATION: &str = "user";

/// Producers of delivered background results, by admission-identity head.
pub const NOTICE_PRODUCERS: [&str; 8] = [
    "completion",
    "watch_match",
    "watch_disabled",
    "heartbeat",
    "async_delegation",
    "hook_wake",
    "kanban-wake",
    "cron",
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

/// Return the producer named by an admission identity.
///
/// An identity is a JSON list whose first element names the producer, for
/// example `["completion", ...]`. Non-list input, malformed JSON, an empty
/// list, or a non-string first element yields `None`.
#[must_use]
pub fn identity_producer(identity: &str) -> Option<String> {
    if !identity.starts_with('[') {
        return None;
    }
    let parsed: Value = serde_json::from_str(identity).ok()?;
    parsed.as_array()?.first()?.as_str().map(str::to_owned)
}

/// Return whether `producer` delivers background notices rather than prompts.
#[must_use]
pub fn is_notice_producer(producer: &str) -> bool {
    NOTICE_PRODUCERS.contains(&producer)
}

/// Return `metadata` declaring a producer-delivered notice.
#[must_use]
pub fn notice_presentation_value(metadata: Option<&Map<String, Value>>) -> Map<String, Value> {
    let mut declared = metadata.cloned().unwrap_or_default();
    declared.insert(
        PRESENTATION_KEY.to_owned(),
        Value::String(NOTICE_PRESENTATION.to_owned()),
    );
    declared
}

/// Return a prompt row's metadata with its presentation declared.
///
/// A non-empty `display_kind` or an existing `notice`/`user` declaration is
/// preserved unchanged. Otherwise `presentation = "user"` is set, marking the
/// row as words a person wrote even when a producer typed the row internally.
#[must_use]
pub fn declare_user_presentation(
    display_kind: Option<&str>,
    metadata: Option<&Map<String, Value>>,
) -> Option<Map<String, Value>> {
    if display_kind.is_some_and(|kind| !kind.is_empty()) {
        return metadata.cloned();
    }
    let existing = metadata
        .and_then(|declared| declared.get(PRESENTATION_KEY))
        .and_then(Value::as_str);
    if existing.is_some_and(|value| value == NOTICE_PRESENTATION || value == USER_PRESENTATION) {
        return metadata.cloned();
    }
    let mut declared = metadata.cloned().unwrap_or_default();
    declared.insert(
        PRESENTATION_KEY.to_owned(),
        Value::String(USER_PRESENTATION.to_owned()),
    );
    Some(declared)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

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

    #[test]
    fn identity_producer_reads_the_first_list_element() {
        assert_eq!(
            identity_producer(r#"["completion","request-1"]"#),
            Some("completion".to_owned())
        );
        assert_eq!(
            identity_producer(r#"["async_delegation"]"#),
            Some("async_delegation".to_owned())
        );
    }

    #[test]
    fn identity_producer_rejects_non_list_or_non_string_heads() {
        for identity in [
            "",
            "completion",
            r#""completion""#,
            "[]",
            "[1,2]",
            "[null]",
            r#"[["completion"]]"#,
            r#"["completion""#,
        ] {
            assert_eq!(identity_producer(identity), None, "{identity:?}");
        }
    }

    #[test]
    fn notice_producers_match_the_wire_contract() {
        assert_eq!(
            NOTICE_PRODUCERS,
            [
                "completion",
                "watch_match",
                "watch_disabled",
                "heartbeat",
                "async_delegation",
                "hook_wake",
                "kanban-wake",
                "cron"
            ]
        );
        for producer in NOTICE_PRODUCERS {
            assert!(is_notice_producer(producer), "{producer}");
        }
        for producer in ["", "COMPLETION", "user", "process_complete"] {
            assert!(!is_notice_producer(producer), "{producer}");
        }
    }

    #[test]
    fn notice_presentation_preserves_metadata_and_sets_notice() {
        let empty = notice_presentation_value(None);
        assert_eq!(
            empty.get(PRESENTATION_KEY).and_then(Value::as_str),
            Some(NOTICE_PRESENTATION)
        );

        let mut metadata = Map::new();
        metadata.insert("source".to_owned(), json!("hook"));
        metadata.insert(PRESENTATION_KEY.to_owned(), json!("user"));
        let declared = notice_presentation_value(Some(&metadata));
        assert_eq!(declared.get("source").and_then(Value::as_str), Some("hook"));
        assert_eq!(
            declared.get(PRESENTATION_KEY).and_then(Value::as_str),
            Some(NOTICE_PRESENTATION)
        );
        assert_eq!(
            metadata.get(PRESENTATION_KEY).and_then(Value::as_str),
            Some(USER_PRESENTATION)
        );
    }

    #[test]
    fn declare_user_presentation_respects_existing_declarations() {
        let declared = declare_user_presentation(None, None);
        let Some(declared) = declared else {
            panic!("a blank row must gain a user declaration");
        };
        assert_eq!(
            declared.get(PRESENTATION_KEY).and_then(Value::as_str),
            Some(USER_PRESENTATION)
        );

        assert_eq!(
            declare_user_presentation(Some("internal_notification"), None),
            None
        );
        assert_eq!(
            declare_user_presentation(Some(""), None)
                .and_then(|value| value.get(PRESENTATION_KEY).cloned()),
            Some(json!(USER_PRESENTATION))
        );

        let mut notice = Map::new();
        notice.insert(PRESENTATION_KEY.to_owned(), json!(NOTICE_PRESENTATION));
        assert_eq!(
            declare_user_presentation(None, Some(&notice)),
            Some(notice.clone())
        );

        let mut user = Map::new();
        user.insert(PRESENTATION_KEY.to_owned(), json!(USER_PRESENTATION));
        user.insert("source".to_owned(), json!("peer"));
        assert_eq!(
            declare_user_presentation(None, Some(&user)),
            Some(user.clone())
        );

        let mut other = Map::new();
        other.insert(PRESENTATION_KEY.to_owned(), json!("steer"));
        other.insert("source".to_owned(), json!("desktop"));
        let declared = declare_user_presentation(None, Some(&other));
        let Some(declared) = declared else {
            panic!("an unknown declaration must be replaced by user");
        };
        assert_eq!(
            declared.get(PRESENTATION_KEY).and_then(Value::as_str),
            Some(USER_PRESENTATION)
        );
        assert_eq!(
            declared.get("source").and_then(Value::as_str),
            Some("desktop")
        );
    }
}
