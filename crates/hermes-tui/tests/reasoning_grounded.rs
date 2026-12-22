#![forbid(unsafe_code)]
//! Grounded integration tests for hermes-tui reasoning tag splitting and streaming tracking.

use hermes_tui::{
    LeadingReasoningTracker, REASONING_TAGS, has_reasoning_tag, open_reasoning_block,
    split_reasoning, split_reasoning_streaming, starts_with_partial_opening_tag,
};

#[test]
fn reasoning_tags_constant_contains_expected_names() {
    assert!(REASONING_TAGS.contains(&"think"));
    assert!(REASONING_TAGS.contains(&"reasoning"));
    assert!(REASONING_TAGS.contains(&"thinking"));
    assert!(REASONING_TAGS.contains(&"thought"));
    assert!(REASONING_TAGS.contains(&"REASONING_SCRATCHPAD"));
    assert_eq!(REASONING_TAGS.len(), 5);
}

#[test]
fn has_reasoning_tag_detects_known_tags() {
    assert!(has_reasoning_tag("<think>hello</think>"));
    assert!(has_reasoning_tag("<reasoning>data</reasoning>"));
    assert!(has_reasoning_tag("prefix <thinking>x</thinking> suffix"));
    assert!(has_reasoning_tag("<thought>inner</thought>"));
    assert!(has_reasoning_tag(
        "<REASONING_SCRATCHPAD>pad</REASONING_SCRATCHPAD>"
    ));
    assert!(!has_reasoning_tag("plain text without tags"));
    assert!(!has_reasoning_tag("<unknown>content</unknown>"));
}

#[test]
fn open_reasoning_block_detects_opening_tags() {
    assert!(open_reasoning_block("<think>"));
    assert!(open_reasoning_block("<reasoning>"));
    assert!(open_reasoning_block("<thinking>"));
    assert!(open_reasoning_block("<thought>"));
    assert!(open_reasoning_block("<REASONING_SCRATCHPAD>"));
    assert!(!open_reasoning_block("</think>"));
    assert!(!open_reasoning_block("no tag here"));
    assert!(!open_reasoning_block("<unknown>"));
}

#[test]
fn starts_with_partial_opening_tag_detects_prefixes() {
    assert!(starts_with_partial_opening_tag("<th"));
    assert!(starts_with_partial_opening_tag("<re"));
    assert!(starts_with_partial_opening_tag("<t"));
    assert!(starts_with_partial_opening_tag("<r"));
    assert!(!starts_with_partial_opening_tag("<think>"));
    assert!(!starts_with_partial_opening_tag("plain"));
    assert!(!starts_with_partial_opening_tag(""));
}

#[test]
fn split_reasoning_extracts_paired_block() {
    let input = "before <think>inner thought</think> after";
    let result = split_reasoning(input);
    assert_eq!(result.reasoning, "inner thought");
    assert_eq!(result.text, "before  after");
}

#[test]
fn split_reasoning_handles_nested_blocks() {
    let input = "<think>outer <think>inner</think> end</think>";
    let result = split_reasoning(input);
    assert_eq!(result.reasoning, "outer <think>inner</think> end");
    assert_eq!(result.text, "");
}

#[test]
fn split_reasoning_unclosed_block_keeps_all_as_reasoning() {
    let input = "<think>unclosed content";
    let result = split_reasoning(input);
    assert_eq!(result.reasoning, "unclosed content");
    assert_eq!(result.text, "");
}

#[test]
fn split_reasoning_no_tag_returns_empty_reasoning() {
    let input = "just plain text";
    let result = split_reasoning(input);
    assert_eq!(result.reasoning, "");
    assert_eq!(result.text, "just plain text");
}

#[test]
fn split_reasoning_streaming_split_delta() {
    let input = "<th";
    let result = split_reasoning_streaming(input);
    assert_eq!(result.reasoning, "");
    assert_eq!(result.text, "<th");
}

#[test]
fn split_reasoning_streaming_complete_block() {
    let input = "<think>full</think>";
    let result = split_reasoning_streaming(input);
    assert_eq!(result.reasoning, "full");
    assert_eq!(result.text, "");
}

#[test]
fn split_reasoning_streaming_partial_close() {
    let input = "<think>content</th";
    let result = split_reasoning_streaming(input);
    assert_eq!(result.reasoning, "content</th");
    assert_eq!(result.text, "");
}

#[test]
fn leading_tracker_reset_clears_state() {
    let mut tracker = LeadingReasoningTracker::default();
    tracker.observe("<think>hello", "");
    assert!(tracker.is_in_reasoning());
    tracker.reset();
    assert!(!tracker.is_in_reasoning());
    assert!(!tracker.is_partial_opening());
}

#[test]
fn leading_tracker_observe_partial_opening() {
    let mut tracker = LeadingReasoningTracker::default();
    tracker.observe_partial("<th");
    assert!(tracker.is_partial_opening());
    assert!(!tracker.is_in_reasoning());
}

#[test]
fn leading_tracker_should_rescan_on_new_content() {
    let mut tracker = LeadingReasoningTracker::default();
    tracker.observe_partial("<th");
    assert!(tracker.should_rescan("<think>full</think>"));
}

#[test]
fn leading_tracker_observe_full_block() {
    let mut tracker = LeadingReasoningTracker::default();
    tracker.observe("<think>reasoning here</think> visible", "visible");
    assert!(!tracker.is_in_reasoning());
    assert!(!tracker.is_partial_opening());
}

#[test]
fn split_reasoning_multiple_blocks() {
    let input = "<think>first</think> middle <reasoning>second</reasoning> end";
    let result = split_reasoning(input);
    assert!(result.reasoning.contains("first"));
    assert!(result.reasoning.contains("second"));
    assert!(result.text.contains("middle"));
    assert!(result.text.contains("end"));
}
