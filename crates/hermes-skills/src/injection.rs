//! Slash-command skill invocations rendered into the **user message channel**.
//!
//! Prompt-caching invariant (CRITICAL): invoking a skill with `/<skill-name>`
//! must NEVER mutate the system prompt. The system prompt - including the
//! compact skill catalog index - stays byte-stable across turns so provider
//! prompt caches keep hitting. Instead, the invoked skill's body is wrapped in
//! a clearly delimited `<skill_context>` block and prepended to the user's own
//! task text, producing a single self-contained user message.

use crate::frontmatter::{is_dangerous_invisible, is_line_break};
use crate::registry::SkillRecord;

/// A skill invocation rendered as a user-channel message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillInjection {
    /// Name of the invoked skill.
    pub skill_name: String,
    /// Fully rendered user message: `<skill_context>` block plus user prompt.
    pub rendered_user_message: String,
}

/// Extract a `/<skill-name>` invocation and its trailing task text from raw input.
///
/// Returns `None` when the input does not start with `/` or the skill-name
/// token contains characters outside `[A-Za-z0-9_-]`. The task text is the
/// remainder of the input, trimmed.
// The explicit lifetime is part of this crate's pinned public signature.
#[allow(clippy::needless_lifetimes)]
#[must_use]
pub fn parse_slash_skill<'a>(input: &'a str) -> Option<(&'a str, &'a str)> {
    let rest = input.trim_start().strip_prefix('/')?;
    let name_len = rest.find(char::is_whitespace).unwrap_or(rest.len());
    let name = &rest[..name_len];
    if !is_invocation_name(name) {
        return None;
    }
    Some((name, rest[name_len..].trim()))
}

/// Render the skill body and user prompt into one user-channel message.
///
/// The output is `<skill_context name="...">...</skill_context>` followed by a
/// blank line and the user's prompt verbatim. The system prompt is never
/// touched.
#[must_use]
pub fn build_user_message_injection(
    skill: &SkillRecord,
    body: &str,
    user_prompt: &str,
) -> SkillInjection {
    let skill_name = sanitize_skill_name(&skill.name);
    let sanitized_body = strip_disallowed_controls_and_invisibles(body);
    let safe_body = neutralize_skill_context_delimiters(&sanitized_body);
    let rendered_user_message = format!(
        "<skill_context name=\"{skill_name}\">\n{safe_body}\n</skill_context>\n\n{user_prompt}"
    );
    SkillInjection {
        skill_name,
        rendered_user_message,
    }
}

fn sanitize_skill_name(name: &str) -> String {
    const MAX_NAME_BYTES: usize = 64;

    let mut sanitized = String::new();
    let mut input_bytes = 0_usize;
    for ch in name.chars() {
        input_bytes = input_bytes.saturating_add(ch.len_utf8());
        if input_bytes > MAX_NAME_BYTES {
            break;
        }
        if ch.is_control() || is_line_break(ch) || is_dangerous_invisible(ch) {
            continue;
        }
        match ch {
            '"' => sanitized.push_str("&quot;"),
            '<' => sanitized.push_str("&lt;"),
            '>' => sanitized.push_str("&gt;"),
            _ => sanitized.push(ch),
        }
    }
    sanitized
}

fn strip_disallowed_controls_and_invisibles(body: &str) -> String {
    body.chars()
        .filter(|&ch| {
            matches!(ch, '\n' | '\r' | '\t') || (!ch.is_control() && !is_dangerous_invisible(ch))
        })
        .collect()
}

fn neutralize_skill_context_delimiters(body: &str) -> String {
    let mut sanitized = String::with_capacity(body.len());
    let mut cursor = 0_usize;
    while let Some(relative) = body[cursor..].find('<') {
        let index = cursor + relative;
        sanitized.push_str(&body[cursor..index]);
        if starts_skill_context_delimiter(&body.as_bytes()[index..]) {
            sanitized.push_str("&lt;");
        } else {
            sanitized.push('<');
        }
        cursor = index + 1;
    }
    sanitized.push_str(&body[cursor..]);
    sanitized
}

fn starts_skill_context_delimiter(bytes: &[u8]) -> bool {
    let name = if let Some(name) = bytes.strip_prefix(b"</") {
        name
    } else if let Some(name) = bytes.strip_prefix(b"<") {
        name
    } else {
        return false;
    };
    name.get(..b"skill_context".len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case(b"skill_context"))
}

fn is_invocation_name(name: &str) -> bool {
    let bytes = name.as_bytes();
    if bytes.is_empty() || !bytes[0].is_ascii_alphanumeric() {
        return false;
    }
    bytes[1..]
        .iter()
        .all(|b| b.is_ascii_alphanumeric() || *b == b'_' || *b == b'-')
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::registry::SkillSource;
    use std::path::PathBuf;

    fn test_record() -> SkillRecord {
        SkillRecord {
            name: "deploy".to_owned(),
            description: "Ship the stack.".to_owned(),
            category: None,
            tags: Vec::new(),
            triggers: Vec::new(),
            source: SkillSource::UserHome,
            path: PathBuf::from("SKILL.md"),
            content_sha256: String::new(),
            updated_at: time::OffsetDateTime::now_utc(),
        }
    }

    #[test]
    fn slash_skill_names_end_at_unicode_whitespace() {
        for space in ['\u{00a0}', '\u{2009}', '\u{3000}'] {
            let input = format!("/deploy{space}ship the stack");
            let parsed = parse_slash_skill(&input)
                .unwrap_or_else(|| panic!("unicode whitespace {space:?} must separate name"));
            assert_eq!(parsed, ("deploy", "ship the stack"));
        }
    }

    #[test]
    fn build_user_message_injection_strips_c0_c1_controls_and_invisibles() {
        let record = test_record();
        let body = "safe\nline\ttab\r\n\x1b]0;title\x07\u{009b}31m\u{009d}0;title\u{202e}hidden";
        let injection = build_user_message_injection(&record, body, "task");
        assert_eq!(
            injection.rendered_user_message,
            "<skill_context name=\"deploy\">\nsafe\nline\ttab\r\n]0;title31m0;titlehidden\n</skill_context>\n\ntask"
        );
        for forbidden in ['\x1b', '\x07', '\u{009b}', '\u{009d}', '\u{202e}'] {
            assert!(
                !injection.rendered_user_message.contains(forbidden),
                "forbidden character {forbidden:?} leaked into injection"
            );
        }

        // Control characters cannot smuggle a forged delimiter past neutralization.
        let smuggled = build_user_message_injection(&record, "<\x1b/skill_context>", "task");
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
}
