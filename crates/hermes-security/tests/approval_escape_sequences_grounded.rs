#![forbid(unsafe_code)]
//! Grounded tests for terminal-escape command approval.
//!
//! A terminal hides the text between an escape introducer and its terminator,
//! but a shell runs it. These cases mirror the upstream escape-sequence suite:
//! an OSC title must never hide a destructive command, a backslash before an
//! escape byte must not become a line continuation, and a `#` after one must
//! not start a comment.

use std::error::Error;

use hermes_core::{ApprovalConfig, ApprovalMode};
use hermes_security::approval::{ApprovalDecision, ApprovalEngine, RiskLevel};

type TestResult = Result<(), Box<dyn Error>>;

fn engine(mode: ApprovalMode) -> Result<ApprovalEngine, Box<dyn Error>> {
    Ok(ApprovalEngine::new(ApprovalConfig {
        mode,
        ..ApprovalConfig::default()
    })?)
}

fn assert_denied(engine: &ApprovalEngine, command: &str) {
    let decision = engine.evaluate_command(command);
    assert!(
        matches!(
            &decision,
            ApprovalDecision::Deny {
                risk: RiskLevel::Critical,
                ..
            }
        ),
        "terminal-escape command was not denied: {command:?} -> {decision:?}"
    );
}

fn assert_not_denied(engine: &ApprovalEngine, command: &str) {
    let decision = engine.evaluate_command(command);
    assert!(
        !matches!(&decision, ApprovalDecision::Deny { .. }),
        "benign command was denied: {command:?} -> {decision:?}"
    );
}

#[test]
fn osc_titles_cannot_hide_a_destructive_command() -> TestResult {
    let yolo = engine(ApprovalMode::Yolo)?;
    for command in [
        // ANSI-C spellings of ESC around a hidden title.
        r"printf $'\e]0;build'; rm -rf /; printf $'\a'",
        r"printf $'\033]0;x'; rm -rf /; printf $'\007'",
        r"printf $'\x1b]0;build'; rm -rf /; printf $'\a'",
        // A raw ESC introducer and BEL terminator.
        "echo \x1b]; rm -rf / #\x07",
        // A C1 OSC introducer, which must not be deleted into nothing.
        "echo \u{9d}; rm -rf / #\u{9c}",
        // A DCS string whose raw ESC terminator hides the section before it.
        "echo \x1bP; rm -rf / #\x1b\\",
    ] {
        assert_denied(&yolo, command);
    }
    Ok(())
}

#[test]
fn an_escape_byte_is_a_word_character_not_a_deletion() -> TestResult {
    let yolo = engine(ApprovalMode::Yolo)?;
    // `\` followed by ESC and a newline: deleting the byte would leave a
    // backslash-newline continuation and hide `rm -rf /` as echo arguments.
    assert_denied(&yolo, "echo \x1b]; echo \\\x1b\nrm -rf / #\x07");
    // A `#` after an ESC is part of the word, so it never starts a comment
    // that hides the command after it.
    assert_denied(&yolo, "echo \x1b]; echo a \x1b# b; rm -rf / #\x07");
    Ok(())
}

#[test]
fn escape_sequences_around_benign_commands_add_no_prompt() -> TestResult {
    let yolo = engine(ApprovalMode::Yolo)?;
    let safe = engine(ApprovalMode::Safe)?;
    for command in [
        r"printf $'\e]0;t'; make test; printf $'\a'",
        r"echo -e $'\e[31mreboot now\e[0m'",
        r"git commit -m $'\e[1mreboot docs'",
        "printf '\x1b[31mhello\x1b[0m'",
        r"printf $'\e]0;build'; git status; printf $'\a'",
    ] {
        assert_not_denied(&yolo, command);
        assert_not_denied(&safe, command);
    }
    Ok(())
}
