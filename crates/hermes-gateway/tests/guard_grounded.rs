#![forbid(unsafe_code)]
//! Deterministic integration tests for control command and approval callback parsing.

use hermes_core::ApprovalChoice;
use hermes_gateway::guard::{
    ControlCommand, MAX_APPROVAL_CALLBACK_DATA_BYTES, MAX_APPROVAL_CALLBACK_REQUEST_BYTES,
    parse_approval_callback_data, parse_control_command,
};

#[test]
fn control_commands_ignore_case_and_surrounding_whitespace() {
    let cases = [
        ("  /stop  ", ControlCommand::Stop),
        ("/NEW", ControlCommand::New),
        ("\t/Status\n", ControlCommand::Status),
        (" /QUEUE ", ControlCommand::Queue),
    ];

    for (text, expected) in cases {
        assert_eq!(parse_control_command(text), Some(expected));
    }
}

#[test]
fn control_commands_accept_bot_suffixes() {
    assert_eq!(
        parse_control_command("/status@example_bot"),
        Some(ControlCommand::Status)
    );
    assert_eq!(
        parse_control_command("  /STOP@Example_Bot  "),
        Some(ControlCommand::Stop)
    );
    assert_eq!(
        parse_control_command("/approve@example_bot"),
        Some(ControlCommand::ApproveOnce)
    );
}

#[test]
fn approval_variants_and_deny_aliases_are_distinct() {
    for text in ["/approve", "/approve once", "/approve_once"] {
        assert_eq!(
            parse_control_command(text),
            Some(ControlCommand::ApproveOnce)
        );
    }
    for text in ["/approve session", "/approve_session"] {
        assert_eq!(
            parse_control_command(text),
            Some(ControlCommand::ApproveSession)
        );
    }
    for text in ["/deny", "/reject"] {
        assert_eq!(parse_control_command(text), Some(ControlCommand::Deny));
    }
}

#[test]
fn malformed_control_commands_are_rejected() {
    for text in [
        "",
        "   ",
        "status",
        "/unknown",
        "/approvee",
        "/approve later",
    ] {
        assert_eq!(parse_control_command(text), None, "input: {text}");
    }
}

#[test]
fn callback_data_accepts_each_valid_action() {
    assert_eq!(
        parse_approval_callback_data("approve_once:request-1"),
        Some((ApprovalChoice::ApproveOnce, "request-1"))
    );
    assert_eq!(
        parse_approval_callback_data("approve_session:request-2"),
        Some((ApprovalChoice::ApproveSession, "request-2"))
    );
    assert_eq!(
        parse_approval_callback_data("approve_always:request-3"),
        Some((ApprovalChoice::ApproveAlways, "request-3"))
    );
    assert_eq!(
        parse_approval_callback_data("deny:request-4"),
        Some((ApprovalChoice::Deny, "request-4"))
    );
}

#[test]
fn callback_data_enforces_request_bounds_and_separators() {
    let request = "r".repeat(MAX_APPROVAL_CALLBACK_REQUEST_BYTES);
    let data = format!("approve_session:{request}");
    assert_eq!(data.len(), MAX_APPROVAL_CALLBACK_DATA_BYTES);
    assert_eq!(
        parse_approval_callback_data(&data),
        Some((ApprovalChoice::ApproveSession, request.as_str()))
    );

    let oversized = "r".repeat(MAX_APPROVAL_CALLBACK_REQUEST_BYTES + 1);
    assert_eq!(
        parse_approval_callback_data(&format!("deny:{oversized}")),
        None
    );
    for data in [
        "approve_once",
        "approve_once:",
        ":request-1",
        "approve_once|request-1",
        "approve_once:request:extra",
    ] {
        assert_eq!(parse_approval_callback_data(data), None, "input: {data}");
    }
}
