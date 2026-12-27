#![forbid(unsafe_code)]
//! Grounded tests for tool outcome detection helpers.

use hermes_core::{is_interrupted_tool_result, is_unfinished_tool_result};

#[test]
fn bare_text_interrupt_marker_on_final_line_is_interrupted() {
    let content = "running command\n[Command interrupted]";
    assert!(is_interrupted_tool_result(content));
}

#[test]
fn quoted_marker_earlier_in_output_is_not_interrupted() {
    let content = "[Command interrupted]\nfinal output line";
    assert!(!is_interrupted_tool_result(content));
}

#[test]
fn json_envelope_requires_nonzero_exit_code_for_interrupt() {
    let nonzero = r#"{"exit_code": 1, "output": "step\n[Execution interrupted]"}"#;
    assert!(is_interrupted_tool_result(nonzero));
    let zero = r#"{"exit_code": 0, "output": "step\n[Execution interrupted]"}"#;
    assert!(!is_interrupted_tool_result(zero));
}

#[test]
fn timeout_and_cancellation_markers_are_unfinished() {
    assert!(is_unfinished_tool_result(
        "[Command timed out after 30s]",
        None
    ));
    assert!(is_unfinished_tool_result(
        "[Tool execution cancelled by user]",
        None
    ));
    assert!(is_unfinished_tool_result(
        "[Orphan recovery: read-only tool]",
        None
    ));
}

#[test]
fn unknown_effect_disposition_marks_clean_output_unfinished() {
    assert!(is_unfinished_tool_result("all good", Some("unknown")));
    assert!(!is_unfinished_tool_result("all good", Some("none")));
}

#[test]
fn clean_output_is_finished() {
    let content = "command completed successfully\nno markers here";
    assert!(!is_interrupted_tool_result(content));
    assert!(!is_unfinished_tool_result(content, None));
}
