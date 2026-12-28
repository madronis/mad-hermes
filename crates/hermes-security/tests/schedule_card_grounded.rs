#![forbid(unsafe_code)]
//! Grounded integration tests for schedule-card sanitization and approval queues.

use hermes_security::schedule_card::{
    ApprovalKind, PendingApprovalEntry, PendingApprovalQueue, SCHEDULE_PATTERN_KEY,
    approval_kind_of, is_file_write_pattern_key, is_optional_card, sanitize_one_line_ui,
    strip_terminal_escapes,
};

#[test]
fn approval_kind_wire_spellings_are_stable_and_normalized() {
    let cases = [
        (ApprovalKind::Command, "command"),
        (ApprovalKind::Schedule, "schedule"),
        (ApprovalKind::ScheduleEdit, "schedule_edit"),
        (ApprovalKind::FileWrite, "file_write"),
        (ApprovalKind::Other, "other"),
    ];
    for (kind, wire) in cases {
        assert_eq!(kind.as_str(), wire);
        assert_eq!(ApprovalKind::from_wire(wire), kind);
    }
    assert_eq!(
        ApprovalKind::from_wire(" \tScHeDuLe_EdIt\n"),
        ApprovalKind::ScheduleEdit
    );
    assert_eq!(ApprovalKind::from_wire("unrecognized"), ApprovalKind::Other);
    assert_eq!(ApprovalKind::from_wire(""), ApprovalKind::Other);
}

#[test]
fn pattern_keys_and_missing_kinds_select_file_write_cards() {
    for key in [
        "protected_instruction_file",
        "ssh_config_write",
        "shell_rc_write",
    ] {
        assert!(is_file_write_pattern_key(key));
        assert_eq!(approval_kind_of(None, key), ApprovalKind::FileWrite);
    }
    assert!(is_file_write_pattern_key("  shell_rc_write\t"));
    assert!(!is_file_write_pattern_key(SCHEDULE_PATTERN_KEY));
    assert_eq!(
        approval_kind_of(Some("  "), " ssh_config_write "),
        ApprovalKind::FileWrite
    );
    assert_eq!(
        approval_kind_of(None, SCHEDULE_PATTERN_KEY),
        ApprovalKind::Command
    );
    assert_eq!(
        approval_kind_of(Some("SCHEDULE"), SCHEDULE_PATTERN_KEY),
        ApprovalKind::Schedule
    );
    assert_eq!(
        approval_kind_of(Some("unknown"), "shell_rc_write"),
        ApprovalKind::Other
    );
}

#[test]
fn one_line_sanitizer_collapses_whitespace_and_removes_controls() {
    assert_eq!(
        sanitize_one_line_ui("  alpha\t\n beta\u{85}\u{2028}gamma  ", 64),
        "alpha beta gamma"
    );
    assert_eq!(sanitize_one_line_ui("a\x00\u{200d}\u{202e}b", 20), "ab");
    assert_eq!(
        sanitize_one_line_ui("a\x1b[31mb\x1b]0;title\x07c", 20),
        "abc"
    );
    assert_eq!(
        sanitize_one_line_ui("x\x1b]8;;https://example.invalid\x1b\\y", 20),
        "xy"
    );
}

#[test]
fn one_line_sanitizer_bounds_content_without_charging_padding() {
    assert_eq!(sanitize_one_line_ui("abcdef", 3), "abc");
    assert_eq!(sanitize_one_line_ui("ab   cd", 5), "ab cd");
    assert_eq!(sanitize_one_line_ui("ab   cd", 4), "ab c");
    assert_eq!(sanitize_one_line_ui("abc   ", 3), "abc");
    assert_eq!(sanitize_one_line_ui("aé🦀b", 3), "aé🦀");
    assert_eq!(sanitize_one_line_ui("content", 0), "");
}

#[test]
fn terminal_escape_stripper_handles_csi_osc_and_c1_forms() {
    assert_eq!(
        strip_terminal_escapes("\x1b[2Jvisible\x1b[31m!"),
        "visible!"
    );
    assert_eq!(
        strip_terminal_escapes(
            "a\x1b]0;example.invalid\x07b\x1b]8;;https://example.invalid\x1b\\c"
        ),
        "abc"
    );
    assert_eq!(
        strip_terminal_escapes("a\u{009b}31mb\u{009d}0;label\u{009c}c\u{0085}d"),
        "abcd"
    );
    assert_eq!(strip_terminal_escapes("a\x1bPpayload\x1b\\b"), "ab");
    assert_eq!(strip_terminal_escapes("plain text"), "plain text");
}

#[test]
fn pending_queue_resolves_entries_and_marks_optional_schedule_cards() {
    let first = PendingApprovalEntry::new(
        "req-001",
        "session-alpha",
        ApprovalKind::Schedule,
        SCHEDULE_PATTERN_KEY,
    );
    let second = PendingApprovalEntry::new(
        "req-002",
        "session-alpha",
        ApprovalKind::Command,
        "command_pattern",
    );
    assert!(first.is_optional_card());
    assert!(is_optional_card(&first));
    assert!(!second.is_optional_card());
    assert_eq!(first.jobs, []);
    assert!(first.file_diff.is_none());

    let mut queue = PendingApprovalQueue::with_entries([first.clone()]);
    queue.enqueue(second.clone());
    assert_eq!(queue.len(), 2);
    assert!(!queue.is_empty());
    assert_eq!(queue.dismissed(), []);
    assert!(queue.resolve("session-beta", "req-001").is_none());

    let ids = vec![second.request_id.clone(), "req-missing".to_owned()];
    assert_eq!(queue.resolve_all("session-alpha", &ids), vec![second]);
    assert_eq!(queue.resolve("session-alpha", "req-001"), Some(first));
    assert_eq!(queue.entries(), []);
    assert!(queue.is_empty());
}
