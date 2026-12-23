#![forbid(unsafe_code)]
//! Grounded integration tests for slash-skill parsing and injection values.

use hermes_skills::{SkillInjection, parse_slash_skill};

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
fn injection_clone_preserves_fields_and_equality() {
    let injection = SkillInjection {
        skill_name: String::from("daily_note"),
        rendered_user_message: String::from("Use the skill for this request"),
    };
    let cloned = injection.clone();

    assert_eq!(cloned, injection);
    assert_eq!(cloned.skill_name, "daily_note");
    assert_eq!(
        cloned.rendered_user_message,
        injection.rendered_user_message
    );
}

#[test]
fn injection_equality_detects_each_changed_field() {
    let original = SkillInjection {
        skill_name: String::from("code-review"),
        rendered_user_message: String::from("Review the supplied change"),
    };
    let renamed = SkillInjection {
        skill_name: String::from("code_review"),
        ..original.clone()
    };
    let rerendered = SkillInjection {
        rendered_user_message: String::from("Review a different change"),
        ..original.clone()
    };

    assert_ne!(original, renamed);
    assert_ne!(original, rerendered);
    assert_eq!(original, original.clone());
}
