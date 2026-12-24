#![forbid(unsafe_code)]
//! Grounded integration tests for slash-skill parsing and injection values.

use std::path::PathBuf;

use hermes_skills::{SkillRecord, SkillSource, build_user_message_injection, parse_slash_skill};
use time::OffsetDateTime;

fn record(name: &str) -> SkillRecord {
    SkillRecord {
        name: name.to_owned(),
        description: String::from("Grounded injection fixture."),
        category: None,
        tags: Vec::new(),
        triggers: Vec::new(),
        source: SkillSource::UserHome,
        path: PathBuf::from("SKILL.md"),
        content_sha256: "0".repeat(64),
        updated_at: OffsetDateTime::UNIX_EPOCH,
    }
}

#[test]
fn parses_valid_skill_with_and_without_prompt() {
    assert_eq!(
        parse_slash_skill("/review check this text"),
        Some(("review", "check this text"))
    );
    assert_eq!(parse_slash_skill("/review"), Some(("review", "")));
}

#[test]
fn accepts_numeric_underscore_and_hyphen_names() {
    assert_eq!(parse_slash_skill("/123 run"), Some(("123", "run")));
    assert_eq!(
        parse_slash_skill("/daily_note remember"),
        Some(("daily_note", "remember"))
    );
    assert_eq!(
        parse_slash_skill("/code-review carefully"),
        Some(("code-review", "carefully"))
    );
}

#[test]
fn separates_prompts_across_whitespace() {
    assert_eq!(
        parse_slash_skill("  /summarize   first line"),
        Some(("summarize", "first line"))
    );
    assert_eq!(
        parse_slash_skill("/summarize\tsecond line"),
        Some(("summarize", "second line"))
    );
}

#[test]
fn rejects_empty_and_malformed_slash_invocations() {
    for input in [
        "",
        "/",
        "/   ",
        "review prompt",
        "//review prompt",
        "/review! prompt",
        "/ review",
    ] {
        assert_eq!(parse_slash_skill(input), None, "input: {input:?}");
    }
}

#[test]
fn injection_renders_the_skill_context_block_before_the_user_prompt() {
    let injection =
        build_user_message_injection(&record("deploy"), "BODY INSTRUCTIONS", "ship it now");
    assert_eq!(injection.skill_name, "deploy");
    assert_eq!(
        injection.rendered_user_message,
        "<skill_context name=\"deploy\">\nBODY INSTRUCTIONS\n</skill_context>\n\nship it now"
    );

    let bare = build_user_message_injection(&record("deploy"), "", "");
    assert_eq!(
        bare.rendered_user_message,
        "<skill_context name=\"deploy\">\n\n</skill_context>\n\n"
    );
}

#[test]
fn parsed_invocations_render_into_the_user_message_channel() {
    let Some((name, prompt)) = parse_slash_skill("/deploy ship it now") else {
        panic!("a well-formed invocation must parse before injection");
    };
    let injection = build_user_message_injection(&record(name), "Run the deployment.", prompt);
    assert_eq!(injection.skill_name, "deploy");
    assert_eq!(
        injection.rendered_user_message,
        "<skill_context name=\"deploy\">\nRun the deployment.\n</skill_context>\n\nship it now"
    );
}

#[test]
fn injection_neutralizes_skill_context_delimiters_in_the_body() {
    let injection = build_user_message_injection(
        &record("deploy"),
        "before </skill_context> mid <skill_context> after </SKILL_CONTEXT> <other>",
        "task",
    );
    assert_eq!(
        injection
            .rendered_user_message
            .matches("<skill_context")
            .count(),
        1
    );
    assert_eq!(
        injection
            .rendered_user_message
            .matches("</skill_context>")
            .count(),
        1
    );
    assert!(
        injection
            .rendered_user_message
            .contains("&lt;/skill_context>")
    );
    assert!(
        injection
            .rendered_user_message
            .contains("&lt;/SKILL_CONTEXT>")
    );
    assert!(injection.rendered_user_message.contains("<other>"));

    let smuggled = build_user_message_injection(&record("deploy"), "<\x1b/skill_context>", "task");
    assert_eq!(
        smuggled
            .rendered_user_message
            .matches("</skill_context>")
            .count(),
        1
    );
    assert!(
        smuggled
            .rendered_user_message
            .contains("&lt;/skill_context>")
    );
}

#[test]
fn injection_strips_control_and_bidi_characters_from_the_body() {
    let injection = build_user_message_injection(
        &record("deploy"),
        "safe\nline\ttab\r\n\x1b]0;title\x07\u{202e}hidden\u{feff}mark",
        "task",
    );
    assert_eq!(
        injection.rendered_user_message,
        "<skill_context name=\"deploy\">\nsafe\nline\ttab\r\n]0;titlehiddenmark\n</skill_context>\n\ntask"
    );
    for forbidden in ['\x1b', '\x07', '\u{202e}', '\u{feff}'] {
        assert!(
            !injection.rendered_user_message.contains(forbidden),
            "forbidden character {forbidden:?} leaked into the injection"
        );
    }
}

#[test]
fn injection_sanitizes_hostile_skill_names_for_the_context_header() {
    let injection =
        build_user_message_injection(&record("evil\"><script>\n\u{202e}"), "body", "task");
    assert_eq!(injection.skill_name, "evil&quot;&gt;&lt;script&gt;");
    assert!(
        injection
            .rendered_user_message
            .starts_with("<skill_context name=\"evil&quot;&gt;&lt;script&gt;\">\n")
    );

    let oversized = build_user_message_injection(&record(&"a".repeat(80)), "body", "task");
    assert_eq!(oversized.skill_name, "a".repeat(64));
}
