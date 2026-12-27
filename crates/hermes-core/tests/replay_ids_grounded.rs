#![forbid(unsafe_code)]
//! Grounded integration tests for replay identifier reconciliation.

use hermes_core::{
    MAX_REPLAY_ID_BYTES, MAX_REPLAY_ID_SEGMENTS, ReplayMessage, ReplayToolCall,
    coalesce_tool_call_id, is_provisional_finish_reason, reconcile_chat_tool_ids,
    tool_call_id_variants, tool_result_id_variants, unique_variant_map,
};
use std::collections::BTreeSet;

#[test]
fn test_provisional_finish_reason_matches_exact_values() {
    assert!(is_provisional_finish_reason(Some("verification_required")));
    assert!(is_provisional_finish_reason(Some("verify_hook_continue")));
    assert!(!is_provisional_finish_reason(Some("stop")));
    assert!(!is_provisional_finish_reason(Some("Verification_Required")));
    assert!(!is_provisional_finish_reason(None));
}

#[test]
fn test_tool_call_id_variants_expands_and_deduplicates() {
    let empty = tool_call_id_variants(None, Some("   "), None);
    assert!(empty.is_ok());
    if let Ok(set) = empty {
        assert!(set.is_empty());
    }
    let variants = tool_call_id_variants(Some("a|b"), Some("a"), Some("b"));
    assert!(variants.is_ok());
    if let Ok(set) = variants {
        assert_eq!(
            set,
            BTreeSet::from(["a".to_owned(), "b".to_owned(), "a|b".to_owned(),])
        );
    }
}

#[test]
fn test_tool_result_id_variants_handles_composite_and_limits() {
    let composite = tool_result_id_variants(Some(" left | right "));
    assert!(composite.is_ok());
    if let Ok(set) = composite {
        assert_eq!(
            set,
            BTreeSet::from([
                "left".to_owned(),
                "right".to_owned(),
                "left | right".to_owned(),
            ])
        );
    }
    let segments = vec!["s"; MAX_REPLAY_ID_SEGMENTS + 1].join("|");
    assert!(tool_result_id_variants(Some(segments.as_str())).is_err());
    let overlong = "x".repeat(MAX_REPLAY_ID_BYTES + 1);
    assert!(tool_result_id_variants(Some(overlong.as_str())).is_err());
}

#[test]
fn test_coalesce_tool_call_id_handles_composite_empty_and_invalid() {
    let composite = coalesce_tool_call_id(Some(" left | right "), Some("fallback"));
    assert!(composite.is_ok());
    if let Ok(value) = composite {
        assert_eq!(value, "left");
    }
    let fallback = coalesce_tool_call_id(None, Some(" fallback "));
    assert!(fallback.is_ok());
    if let Ok(value) = fallback {
        assert_eq!(value, "fallback");
    }
    let empty = coalesce_tool_call_id(None, Some("   "));
    assert!(empty.is_ok());
    if let Ok(value) = empty {
        assert_eq!(value, "");
    }
    let overlong = "x".repeat(MAX_REPLAY_ID_BYTES + 1);
    assert!(coalesce_tool_call_id(Some(overlong.as_str()), None).is_err());
}

#[test]
fn test_unique_variant_map_discards_duplicate_variants() {
    let pairs = vec![
        (
            BTreeSet::from(["a".to_owned(), "shared".to_owned()]),
            "one".to_owned(),
        ),
        (
            BTreeSet::from(["b".to_owned(), "shared".to_owned()]),
            "two".to_owned(),
        ),
    ];
    let map = unique_variant_map(&pairs);
    assert_eq!(map.get("a").map(String::as_str), Some("one"));
    assert_eq!(map.get("b").map(String::as_str), Some("two"));
    assert!(!map.contains_key("shared"));
    assert_eq!(map.len(), 2);
}

#[test]
fn test_reconcile_chat_tool_ids_maps_resets_and_rejects_invalid() {
    let original = ReplayToolCall {
        call_id: Some("orig|part".to_owned()),
        id: Some("orig".to_owned()),
        response_item_id: None,
    };
    let current = ReplayToolCall {
        call_id: None,
        id: Some("new-id".to_owned()),
        response_item_id: None,
    };
    let messages = vec![
        ReplayMessage::Assistant {
            orig_tool_calls: vec![original],
            cur_tool_calls: vec![current],
        },
        ReplayMessage::Tool {
            orig_tool_call_id: Some("orig".to_owned()),
            cur_tool_call_id: Some("old".to_owned()),
        },
        ReplayMessage::Tool {
            orig_tool_call_id: Some("orig|part".to_owned()),
            cur_tool_call_id: Some("new-id".to_owned()),
        },
        ReplayMessage::Other,
        ReplayMessage::Tool {
            orig_tool_call_id: Some("orig".to_owned()),
            cur_tool_call_id: None,
        },
    ];
    let result = reconcile_chat_tool_ids(&messages, false);
    assert!(result.is_ok());
    if let Ok(ids) = result {
        assert_eq!(ids.len(), 5);
        assert_eq!(ids.first().and_then(|v| v.as_deref()), None);
        assert_eq!(ids.get(1).and_then(|v| v.as_deref()), Some("new-id"));
        assert_eq!(ids.get(2).and_then(|v| v.as_deref()), None);
        assert_eq!(ids.get(4).and_then(|v| v.as_deref()), None);
    }
    let invalid = vec![ReplayMessage::Tool {
        orig_tool_call_id: Some("x".repeat(MAX_REPLAY_ID_BYTES + 1)),
        cur_tool_call_id: None,
    }];
    assert!(reconcile_chat_tool_ids(&invalid, false).is_err());
}
