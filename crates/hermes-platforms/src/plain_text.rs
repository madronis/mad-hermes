//! Shared Markdown-to-plain-text conversion for transports without rich text.
//!
//! Code spans and fenced blocks lose only their delimiters. Their payloads are
//! protected before prose rules run, so literal asterisks, links, underscores,
//! blank lines, and placeholder-looking text survive byte-for-byte. The public
//! entry points differ only in link presentation; every adapter shares the
//! same code and emphasis scanner.

#![forbid(unsafe_code)]

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum LinkStyle {
    Discard,
    Parenthesize,
    KeepTargetOnNewLine,
}

/// Convert Markdown to plain text, discarding link destinations.
///
/// Real emphasis and heading markers are removed once. Markdown bullet markers
/// and literal arithmetic such as `a * b * c`, `5*3*2`, and `x**2` remain
/// intact. Fenced and inline code retains every payload character, including
/// asterisks, underscores, links, CRLF line endings, and repeated blank lines.
/// Runs of three or more newlines in prose collapse to two and the result is
/// trimmed. Conversion is not generally idempotent: after code delimiters are
/// removed, a previously protected payload such as `__init__.py` can look like
/// Markdown on another explicit pass. Adapters therefore convert only once.
#[must_use]
pub fn strip_markdown(text: &str) -> String {
    strip_with_links(text, LinkStyle::Discard)
}

/// Convert Markdown to IRC plain text, retaining link destinations in brackets.
///
/// Images become their destination and ordinary links become `label (target)`.
/// Code and emphasis follow [`strip_markdown`] exactly, and the conversion runs
/// only once at the outbound adapter boundary.
#[must_use]
pub fn strip_markdown_for_irc(text: &str) -> String {
    strip_with_links(text, LinkStyle::Parenthesize)
}

/// Convert Markdown to LINE plain text while preserving useful URLs.
///
/// Ordinary web links become `label (target)` and Markdown list bullets remain
/// intact. Code payloads are never link-expanded or reformatted.
#[must_use]
pub fn strip_markdown_for_line(text: &str) -> String {
    strip_with_links(text, LinkStyle::Parenthesize)
}

/// Convert Markdown with bare web targets preserved on a line below the label.
///
/// This is useful on plain transports that auto-link URLs. Non-web link targets
/// are discarded just as they are by [`strip_markdown`].
#[must_use]
pub fn strip_markdown_keeping_link_targets(text: &str) -> String {
    strip_with_links(text, LinkStyle::KeepTargetOnNewLine)
}

fn strip_with_links(text: &str, links: LinkStyle) -> String {
    let mut prefix = "\0HERMESCODE".to_owned();
    while text.contains(&prefix) {
        prefix.push('X');
    }
    let mut code = Vec::new();
    let protected = protect_code(text, &prefix, &mut code);
    // Expand link syntax before emphasis runs: a label can contain emphasis,
    // and a link destination can contain underscores that are URL data, not
    // Markdown delimiters. Extracted web targets are then protected from the
    // emphasis scanner until every prose rule has finished.
    let prose = strip_links(&protected, links);
    let prose = protect_urls(&prose, &prefix, &mut code);
    let prose = strip_emphasis(&prose);
    let prose = if links == LinkStyle::Discard || links == LinkStyle::KeepTargetOnNewLine {
        squeeze_newlines(&prose).trim().to_owned()
    } else {
        prose
    };
    restore_code(&prose, &prefix, &code)
}

/// Replace bare web targets with protected placeholders.
///
/// Link expansion runs first, so a target produced by [`strip_links`] is a
/// bare URL here. The placeholder shares the code-protection prefix and store,
/// so [`restore_code`] puts the URL back byte-for-byte after emphasis and
/// whitespace rules have run.
fn protect_urls(text: &str, prefix: &str, protected: &mut Vec<String>) -> String {
    let mut output = String::with_capacity(text.len());
    let mut copied_until = 0;
    let mut cursor = 0;
    while cursor < text.len() {
        let rest = &text[cursor..];
        let next = rest
            .find("https://")
            .map(|relative| cursor + relative)
            .into_iter()
            .chain(rest.find("http://").map(|relative| cursor + relative))
            .min();
        let Some(start) = next else {
            break;
        };
        let boundary = text[..start]
            .chars()
            .next_back()
            .is_none_or(|before| !before.is_alphanumeric() && before != '_' && before != '/');
        if !boundary {
            cursor = start + 1;
            continue;
        }
        let end = url_end(text, start);
        if end <= start {
            cursor = start + 1;
            continue;
        }
        output.push_str(&text[copied_until..start]);
        output.push_str(prefix);
        output.push_str(&protected.len().to_string());
        output.push('\0');
        protected.push(text[start..end].to_owned());
        copied_until = end;
        cursor = end;
    }
    output.push_str(&text[copied_until..]);
    output
}

/// Exclusive end of the URL starting at `start`, stopping at transport or
/// quoting delimiters that cannot be part of a bare target.
fn url_end(text: &str, start: usize) -> usize {
    let mut end = start;
    for (offset, character) in text[start..].char_indices() {
        if character.is_whitespace()
            || matches!(character, ')' | ']' | '}' | '"' | '\'' | '<' | '>' | '`')
        {
            break;
        }
        end = start + offset + character.len_utf8();
    }
    end
}

#[derive(Debug)]
struct ProtectedCode<'a> {
    consumed_end: usize,
    payload: &'a str,
}

fn protect_code(text: &str, prefix: &str, code: &mut Vec<String>) -> String {
    let mut output = String::with_capacity(text.len());
    let mut copied_until = 0;
    let mut cursor = 0;
    while let Some(relative) = text[cursor..].find(['`', '~']) {
        let start = cursor + relative;
        let found = fenced_code(text, start).or_else(|| inline_code(text, start));
        let Some(found) = found else {
            cursor = start + 1;
            continue;
        };
        output.push_str(&text[copied_until..start]);
        output.push_str(prefix);
        output.push_str(&code.len().to_string());
        output.push('\0');
        code.push(found.payload.to_owned());
        copied_until = found.consumed_end;
        cursor = found.consumed_end;
    }
    output.push_str(&text[copied_until..]);
    output
}

fn fenced_code(text: &str, start: usize) -> Option<ProtectedCode<'_>> {
    let bytes = text.as_bytes();
    let marker = *bytes.get(start)?;
    if marker != b'`' && marker != b'~' {
        return None;
    }
    let run = marker_run(bytes, start, marker);
    if run < 3 {
        return None;
    }
    let line_start = text[..start].rfind('\n').map_or(0, |index| index + 1);
    let at_line_start = text[line_start..start]
        .bytes()
        .all(|byte| byte == b' ' || byte == b'\t');
    let opening_end = start + run;
    let line_end = text[opening_end..]
        .find('\n')
        .map_or(text.len(), |relative| opening_end + relative);
    if text[opening_end..line_end].contains('`') {
        return None;
    }
    if line_end == text.len() {
        return None;
    }
    let body_start = line_end + 1;
    let closing = closing_fence(text, body_start, marker, run);
    if closing.is_none() && !at_line_start {
        return None;
    }
    let (payload_end, consumed_end) = match closing {
        Some((closing_start, closing_end)) => {
            let mut payload_end = closing_start;
            if payload_end > body_start && bytes.get(payload_end - 1) == Some(&b'\n') {
                payload_end -= 1;
                if payload_end > body_start && bytes.get(payload_end - 1) == Some(&b'\r') {
                    payload_end -= 1;
                }
            }
            (payload_end, closing_end)
        }
        None => (text.len(), text.len()),
    };
    Some(ProtectedCode {
        consumed_end,
        payload: text.get(body_start..payload_end)?,
    })
}

fn closing_fence(
    text: &str,
    body_start: usize,
    marker: u8,
    opening_run: usize,
) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut line_start = body_start;
    while line_start <= text.len() {
        let line_end = text[line_start..]
            .find('\n')
            .map_or(text.len(), |relative| line_start + relative);
        let content_end = if line_end > line_start && bytes.get(line_end - 1) == Some(&b'\r') {
            line_end - 1
        } else {
            line_end
        };
        let mut cursor = line_start;
        while matches!(bytes.get(cursor), Some(b' ' | b'\t')) {
            cursor += 1;
        }
        let run = marker_run(bytes, cursor, marker);
        let after = cursor + run;
        if run >= opening_run
            && bytes
                .get(after..content_end)
                .is_some_and(|tail| tail.iter().all(|byte| matches!(byte, b' ' | b'\t')))
        {
            return Some((line_start, content_end));
        }
        if line_end == text.len() {
            break;
        }
        line_start = line_end + 1;
    }
    None
}

fn inline_code(text: &str, start: usize) -> Option<ProtectedCode<'_>> {
    let bytes = text.as_bytes();
    if bytes.get(start) != Some(&b'`') || (start > 0 && bytes.get(start - 1) == Some(&b'`')) {
        return None;
    }
    let run = marker_run(bytes, start, b'`');
    let opening_end = start + run;
    let mut cursor = opening_end;
    while cursor < text.len() {
        let relative = text[cursor..].find('`')?;
        let close = cursor + relative;
        let close_run = marker_run(bytes, close, b'`');
        if close_run == run && bytes.get(close + close_run) != Some(&b'`') {
            let payload = text.get(opening_end..close)?;
            if !payload.is_empty() && !payload.contains(['\n', '\r']) {
                return Some(ProtectedCode {
                    consumed_end: close + run,
                    payload,
                });
            }
            return None;
        }
        cursor = close + close_run;
    }
    None
}

fn marker_run(bytes: &[u8], start: usize, marker: u8) -> usize {
    let mut end = start;
    while bytes.get(end) == Some(&marker) {
        end += 1;
    }
    end - start
}

fn restore_code(text: &str, prefix: &str, code: &[String]) -> String {
    let mut output = String::with_capacity(text.len());
    let mut copied_until = 0;
    let mut cursor = 0;
    while let Some(relative) = text[cursor..].find(prefix) {
        let start = cursor + relative;
        let digits_start = start + prefix.len();
        let Some(relative_end) = text[digits_start..].find('\0') else {
            break;
        };
        let digits_end = digits_start + relative_end;
        let index = text[digits_start..digits_end]
            .parse::<usize>()
            .ok()
            .filter(|index| *index < code.len());
        let Some(index) = index else {
            break;
        };
        output.push_str(&text[copied_until..start]);
        if let Some(payload) = code.get(index) {
            output.push_str(payload);
        }
        copied_until = digits_end + 1;
        cursor = copied_until;
    }
    output.push_str(&text[copied_until..]);
    output
}

fn strip_emphasis(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut copied_until = 0;
    let mut cursor = 0;
    while let Some(relative) = text[cursor..].find(['*', '_']) {
        let start = cursor + relative;
        let Some((opening_len, close)) = emphasis_span(text, start) else {
            cursor = start + 1;
            continue;
        };
        output.push_str(&text[copied_until..start]);
        output.push_str(&text[start + opening_len..close]);
        copied_until = close + opening_len;
        cursor = copied_until;
    }
    output.push_str(&text[copied_until..]);
    strip_headings(&output)
}

fn emphasis_span(text: &str, start: usize) -> Option<(usize, usize)> {
    let bytes = text.as_bytes();
    let marker = *bytes.get(start)?;
    let run = marker_run(bytes, start, marker);
    let opening_len = if marker == b'*' && run >= 3 {
        3
    } else if run >= 2 {
        2
    } else {
        1
    };
    if run != opening_len || start + opening_len >= text.len() {
        return None;
    }
    let before = text[..start].chars().next_back();
    let after = text[start + opening_len..].chars().next()?;
    if after.is_whitespace() || after == char::from(marker) {
        return None;
    }
    if marker == b'*' {
        if before == Some('*')
            || before.is_some_and(|ch| ch.is_ascii_alphanumeric()) && after.is_ascii()
        {
            return None;
        }
    } else if before.is_some_and(is_word_character) {
        return None;
    }
    let mut cursor = start + opening_len;
    while cursor < text.len() {
        let relative = text[cursor..].find(char::from(marker))?;
        let close = cursor + relative;
        let close_run = marker_run(bytes, close, marker);
        if close_run == opening_len {
            let before_close = text[start + opening_len..close].chars().next_back();
            let after_close = text[close + opening_len..].chars().next();
            let inside_valid =
                before_close.is_some_and(|ch| !ch.is_whitespace() && ch != char::from(marker));
            let outside_valid = if marker == b'*' {
                if opening_len == 1 {
                    after_close != Some('*')
                        && !(before_close.is_some_and(|ch| ch.is_ascii_alphanumeric())
                            && after_close.is_some_and(|ch| ch.is_ascii_alphanumeric()))
                } else {
                    true
                }
            } else {
                !after_close.is_some_and(is_word_character)
            };
            if inside_valid && outside_valid && close > start + opening_len {
                return emphasis_boundary(text, start + opening_len, close)
                    .is_none()
                    .then_some((opening_len, close));
            }
        }
        cursor = close + close_run.max(1);
    }
    None
}

fn emphasis_boundary(text: &str, start: usize, end: usize) -> Option<usize> {
    let span = text.get(start..end)?;
    let relative_newline = span.find('\n')?;
    let newline = start + relative_newline;
    let next = newline + 1;
    if next >= end || text[next..end].starts_with('\n') {
        return Some(newline);
    }
    let next_line_end = text[next..]
        .find('\n')
        .map_or(text.len(), |relative| next + relative);
    let tail = &text[next..next_line_end];
    let trimmed = tail.trim_start_matches([' ', '\t']);
    let starts_list = trimmed.starts_with(['-', '*', '+', '>', '#', '|'])
        || trimmed.chars().take_while(char::is_ascii_digit).count() > 0
            && trimmed
                .chars()
                .find(|ch| !ch.is_ascii_digit())
                .is_some_and(|ch| matches!(ch, '.' | ')'));
    starts_list.then_some(newline)
}

fn is_word_character(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn strip_headings(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let body = line.strip_suffix('\n').unwrap_or(line);
        let newline = if line.ends_with('\n') { "\n" } else { "" };
        let hashes = body.bytes().take_while(|byte| *byte == b'#').count();
        if (1..=6).contains(&hashes)
            && body[hashes..]
                .chars()
                .next()
                .is_some_and(char::is_whitespace)
        {
            output.push_str(body[hashes..].trim_start());
            output.push_str(newline);
        } else {
            output.push_str(line);
        }
    }
    output
}

fn strip_links(text: &str, style: LinkStyle) -> String {
    let mut output = String::with_capacity(text.len());
    let mut copied_until = 0;
    let mut cursor = 0;
    while let Some(relative) = text[cursor..].find('[') {
        let start = cursor + relative;
        let Some(label_end_relative) = text[start + 1..].find(']') else {
            break;
        };
        let label_end = start + 1 + label_end_relative;
        if text[label_end + 1..].starts_with('(')
            && let Some(target_end_relative) = text[label_end + 2..].find(')')
        {
            let target_end = label_end + 2 + target_end_relative;
            let label = &text[start + 1..label_end];
            let target = &text[label_end + 2..target_end];
            let image = start > 0 && text[..start].ends_with('!');
            output.push_str(&text[copied_until..if image { start - 1 } else { start }]);
            match style {
                LinkStyle::Discard => output.push_str(label),
                LinkStyle::Parenthesize => {
                    if image {
                        output.push_str(target);
                    } else if target.starts_with("http://") || target.starts_with("https://") {
                        output.push_str(label);
                        output.push_str(" (");
                        output.push_str(target);
                        output.push(')');
                    } else {
                        output.push_str(label);
                    }
                }
                LinkStyle::KeepTargetOnNewLine => {
                    output.push_str(label);
                    let web = target
                        .get(..7)
                        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("http://"))
                        || target
                            .get(..8)
                            .is_some_and(|prefix| prefix.eq_ignore_ascii_case("https://"));
                    if web && label != target {
                        output.push('\n');
                        output.push_str(target);
                    }
                }
            }
            copied_until = target_end + 1;
            cursor = copied_until;
            continue;
        }
        cursor = label_end + 1;
    }
    output.push_str(&text[copied_until..]);
    output
}

fn squeeze_newlines(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut newlines = 0;
    for character in text.chars() {
        if character == '\n' {
            newlines += 1;
            if newlines <= 2 {
                output.push(character);
            }
        } else {
            newlines = 0;
            output.push(character);
        }
    }
    output
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn fenced_and_inline_payloads_keep_every_literal_character() {
        for (wrapped, payload) in [
            (
                "`__init__.py` and `*args, **kwargs`",
                "__init__.py and *args, **kwargs",
            ),
            ("``value = `literal` * 2``", "value = `literal` * 2"),
            (
                "```python\n# comment\ndef __init__(self, *args, **kw):\n```",
                "# comment\ndef __init__(self, *args, **kw):",
            ),
            ("Do: ```sh\nrm *.a *.b\n```", "Do: rm *.a *.b"),
            ("~~~~\r\na * b * c\r\n~~~~", "a * b * c"),
            (
                "A lone ` here.\n```\n[a](b)\n```\nThen `ok`",
                "A lone ` here.\n[a](b)\nThen ok",
            ),
            (
                "````md\nfence = \"```\"\nx = \"**y**\"\n````",
                "fence = \"```\"\nx = \"**y**\"",
            ),
            (
                "```python\n[docs](https://example.com)\n\n\na * b\n```",
                "[docs](https://example.com)\n\n\na * b",
            ),
        ] {
            let text = format!("**Run:**\n{wrapped}\n**Done.**");
            for stripped in [
                strip_markdown(&text),
                strip_markdown_for_irc(&text),
                strip_markdown_for_line(&text),
            ] {
                assert_eq!(stripped, format!("Run:\n{payload}\nDone."), "{wrapped:?}");
            }
        }
    }

    #[test]
    fn literal_stars_bullets_and_real_emphasis_are_distinguished() {
        let text = "***both***, *a*, GPT**模型**\n2 * 3 * 4 = 24, 5*3*2 and x**2 + y**2\n* item\n- *.png\n- 1920*1080";
        assert_eq!(
            strip_markdown(text),
            "both, a, GPT模型\n2 * 3 * 4 = 24, 5*3*2 and x**2 + y**2\n* item\n- *.png\n- 1920*1080"
        );
    }

    #[test]
    fn closing_emphasis_before_a_newline_or_list_strips_inside_its_matched_span() {
        for (text, expected) in [
            ("**Run:**\n- bullet", "Run:\n- bullet"),
            ("**Done.**\n", "Done."),
            ("**Run:** body\n\nnext", "Run: body\n\nnext"),
        ] {
            assert_eq!(strip_markdown(text), expected, "{text:?}");
        }
    }

    #[test]
    fn prose_links_and_placeholders_work_without_double_stripping() {
        let text =
            "**Run** `run(*args, **kwargs)` and `a*b` \0HERMESCODE0\0 [docs](https://example.com)";
        let once = strip_markdown(text);
        assert_eq!(
            once,
            "Run run(*args, **kwargs) and a*b \0HERMESCODE0\0 docs"
        );
        assert_eq!(strip_markdown(&once), once);
        assert_eq!(
            strip_markdown_keeping_link_targets(text),
            "Run run(*args, **kwargs) and a*b \0HERMESCODE0\0 docs\nhttps://example.com"
        );
        assert_eq!(
            strip_markdown_for_line(text),
            "Run run(*args, **kwargs) and a*b \0HERMESCODE0\0 docs (https://example.com)"
        );
    }

    #[test]
    fn underscores_in_identifiers_survive_but_real_emphasis_strips() {
        assert_eq!(
            strip_markdown("my_config_file.yaml and _finish_"),
            "my_config_file.yaml and finish"
        );
        assert_eq!(
            strip_markdown("__bold__ and `__init__.py`"),
            "bold and __init__.py"
        );
    }

    #[test]
    fn underscore_bearing_link_targets_survive_every_link_style() {
        let target = "https://example.test/_next_/x?token=abc_def";
        let text = format!("[report]({target})");
        assert_eq!(strip_markdown(&text), "report");
        assert_eq!(strip_markdown_for_irc(&text), format!("report ({target})"));
        assert_eq!(strip_markdown_for_line(&text), format!("report ({target})"));
        assert_eq!(
            strip_markdown_keeping_link_targets(&text),
            format!("report\n{target}")
        );
    }
}
