//! Removes leaked structured tool-call markup from visible assistant text.
//!
//! The scanner is incremental, performs no look-around, and never executes or
//! reconstructs a call. Markdown code spans, fenced blocks, and indented code
//! remain visible. A reply cut inside a leaked call drops that partial call.

#![forbid(unsafe_code)]

const MAX_TAG_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TagKind {
    Wrapper,
    Invoke,
    Parameter,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Tag {
    end: usize,
    closing: bool,
    kind: TagKind,
    attrs_start: usize,
    attrs_end: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseTag {
    NotTag,
    Partial,
    Complete(Tag),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Literal {
    Match,
    Mismatch,
    Partial,
}

fn literal(input: &str, wanted: &str) -> Literal {
    if input.starts_with(wanted) {
        return Literal::Match;
    }
    if wanted.starts_with(input) {
        Literal::Partial
    } else {
        Literal::Mismatch
    }
}

fn bars(input: &str) -> Option<(usize, bool)> {
    let mut rest = input;
    let mut count = 0_usize;
    for _ in 0..2 {
        if let Some(tail) = rest.strip_prefix('|') {
            rest = tail;
            count = count.saturating_add(1);
        } else if let Some(tail) = rest.strip_prefix('\u{ff5c}') {
            rest = tail;
            count = count.saturating_add(1);
        } else {
            break;
        }
    }
    let consumed = input.len().checked_sub(rest.len())?;
    Some((consumed, count == 2))
}

fn kind(input: &str) -> Option<(TagKind, usize, bool)> {
    for (name, kind) in [
        ("function_calls", TagKind::Wrapper),
        ("tool_calls", TagKind::Wrapper),
        ("calls", TagKind::Wrapper),
        ("parameter", TagKind::Parameter),
        ("invoke", TagKind::Invoke),
    ] {
        if let Some(rest) = input.strip_prefix(name) {
            let complete = rest
                .chars()
                .next()
                .is_none_or(|character| !character.is_ascii_alphanumeric() && character != '_');
            return Some((kind, name.len(), complete));
        }
        if name.starts_with(input) {
            return Some((kind, input.len(), false));
        }
    }
    None
}

fn parse_tag(input: &str) -> ParseTag {
    if input.len() > MAX_TAG_BYTES && !input.as_bytes().contains(&b'>') {
        return ParseTag::NotTag;
    }
    let Some(mut rest) = input.strip_prefix('<') else {
        return ParseTag::NotTag;
    };
    if input == "<" {
        return ParseTag::Partial;
    }
    let mut closing = false;
    if let Some(tail) = rest.strip_prefix('/') {
        closing = true;
        rest = tail;
    } else if rest.is_empty() {
        return ParseTag::Partial;
    }
    let Some((first, _)) = bars(rest) else {
        return ParseTag::NotTag;
    };
    if first == 0 {
        return if literal(rest, "|") == Literal::Partial
            || literal(rest, "\u{ff5c}") == Literal::Partial
        {
            ParseTag::Partial
        } else {
            ParseTag::NotTag
        };
    }
    rest = &rest[first..];
    match literal(rest, "DSML") {
        Literal::Match => rest = &rest[4..],
        Literal::Partial => return ParseTag::Partial,
        Literal::Mismatch => return ParseTag::NotTag,
    }
    let Some((second, _)) = bars(rest) else {
        return ParseTag::NotTag;
    };
    if second == 0 {
        return if rest.is_empty() {
            ParseTag::Partial
        } else {
            ParseTag::NotTag
        };
    }
    rest = &rest[second..];
    let whitespace = rest.len() - rest.trim_start_matches([' ', '\t']).len();
    rest = &rest[whitespace..];
    let Some((tag_kind, name_len, name_complete)) = kind(rest) else {
        return ParseTag::NotTag;
    };
    if !name_complete {
        return ParseTag::Partial;
    }
    let attrs_start = input.len() - rest.len() + name_len;
    let mut relative_end = name_len;
    for (offset, character) in rest[name_len..].char_indices() {
        match character {
            '<' => return ParseTag::NotTag,
            '>' => {
                let attrs_end = name_len + offset;
                let end = attrs_end + 1;
                return ParseTag::Complete(Tag {
                    end: input.len() - rest.len() + end,
                    closing,
                    kind: tag_kind,
                    attrs_start,
                    attrs_end: input.len() - rest.len() + attrs_end,
                });
            }
            _ => relative_end = name_len + offset + character.len_utf8(),
        }
    }
    if relative_end >= MAX_TAG_BYTES {
        ParseTag::NotTag
    } else {
        ParseTag::Partial
    }
}

fn has_name_attribute(attrs: &str) -> bool {
    for word in attrs.split_whitespace() {
        if word == "name" || word.starts_with("name=") || word.starts_with("name=\"") {
            return true;
        }
        if let Some((name, _)) = word.split_once('=')
            && name == "name"
        {
            return true;
        }
    }
    false
}

fn is_closer(tag: &Tag, inside: TagKind) -> bool {
    tag.closing && (tag.kind == inside || tag.kind == TagKind::Wrapper)
}

fn partial_tag_start(input: &str) -> Option<usize> {
    let start = input.rfind('<')?;
    matches!(parse_tag(&input[start..]), ParseTag::Partial).then_some(start)
}

fn unquote(mut line: &str, limit: Option<usize>) -> (usize, &str) {
    let mut depth = 0_usize;
    loop {
        if limit.is_some_and(|limit| depth >= limit) {
            break;
        }
        let leading = line.len() - line.trim_start_matches(' ').len();
        if leading > 3 {
            break;
        }
        let after_indent = &line[leading..];
        let Some(rest) = after_indent.strip_prefix('>') else {
            break;
        };
        line = rest.strip_prefix(' ').unwrap_or(rest);
        depth = depth.saturating_add(1);
    }
    (depth, line)
}

fn list_marker(line: &str) -> Option<usize> {
    let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
    let body = &line[indent..];
    if let Some(rest) = body.strip_prefix(['-', '*', '+'])
        && rest.starts_with(char::is_whitespace)
    {
        return Some(indent + 1);
    }
    let digits = body.bytes().take_while(u8::is_ascii_digit).count();
    if digits > 0
        && body[digits..].starts_with(['.', ')'])
        && body[digits + 1..].starts_with(char::is_whitespace)
    {
        return Some(indent + digits + 1);
    }
    None
}

fn fence_run(line: &str) -> Option<(char, usize, usize)> {
    let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
    let body = &line[indent..];
    let marker = body.chars().next()?;
    if marker != '`' && marker != '~' {
        return None;
    }
    let count = body
        .chars()
        .take_while(|character| *character == marker)
        .count();
    (count >= 3).then_some((marker, count, indent))
}

fn open_span(text: &str, mut span: usize) -> usize {
    let bytes = text.as_bytes();
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] == b'\\' {
            index = index.saturating_add(2);
            continue;
        }
        if bytes[index] != b'`' {
            index = index.saturating_add(1);
            continue;
        }
        let start = index;
        while index < bytes.len() && bytes[index] == b'`' {
            index = index.saturating_add(1);
        }
        let run = index - start;
        if span == 0 {
            span = run;
        } else if span == run {
            span = 0;
        }
    }
    span
}

fn ends_in_code(text: &str) -> bool {
    let mut fence: Option<(char, usize, usize, usize)> = None;
    let mut span = 0_usize;
    let mut in_list = false;
    let mut quoted = 0_usize;
    let mut indented = false;
    let extended = format!("{text}<");
    for line in extended.split_inclusive('\n') {
        if let Some((marker, length, fence_indent, fence_quote)) = fence {
            let (depth, body) = unquote(line.trim_end_matches(['\n', '\r']), Some(fence_quote));
            if depth == fence_quote {
                let trimmed = body.trim();
                let closes = !trimmed.is_empty()
                    && trimmed.chars().all(|character| character == marker)
                    && trimmed.chars().count() >= length
                    && body.len() - body.trim_start_matches([' ', '\t']).len() <= fence_indent + 3;
                if closes {
                    fence = None;
                }
                indented = false;
                continue;
            }
            fence = None;
        }
        let previous_quote = quoted;
        let (now_quote, body) = unquote(line.trim_end_matches(['\n', '\r']), None);
        quoted = now_quote;
        let item = list_marker(body);
        if item.is_some() || now_quote > previous_quote || body.trim().is_empty() {
            span = 0;
        }
        in_list = item.is_some() || (in_list && body.starts_with([' ', '\t', '\n', '\r']));
        let after_item = item.map_or(0, |offset| {
            offset + body[offset..].chars().next().map_or(0, char::len_utf8)
        });
        let candidate = &body[after_item..];
        indented = after_item == 0
            && (body.starts_with("    ") || body.starts_with('\t'))
            && !body.trim().is_empty();
        if let Some((marker, length, indent)) = fence_run(candidate)
            && (in_list || indent <= 3)
        {
            fence = Some((marker, length, indent + after_item, now_quote));
            span = 0;
            indented = false;
        } else {
            span = open_span(body, span);
        }
    }
    fence.is_some() || span > 0 || indented
}

/// Incremental scrubber for leaked structured tool-call markup.
#[derive(Debug, Default)]
pub struct StreamingDsmlScrubber {
    held: String,
    shown: String,
    inside: Option<TagKind>,
    after_tag: bool,
}

impl StreamingDsmlScrubber {
    /// Construct an empty scrubber.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget a cut attempt and all text used for Markdown context.
    pub fn reset(&mut self) {
        self.held.clear();
        self.shown.clear();
        self.inside = None;
        self.after_tag = false;
    }

    /// Return the part of `text` that is safe to display now.
    #[must_use]
    pub fn feed(&mut self, text: &str) -> String {
        let input = std::mem::take(&mut self.held) + text;
        self.scan(&input, false)
    }

    /// End the reply, dropping a call cut off in the middle.
    #[must_use]
    pub fn flush(&mut self) -> String {
        let held = std::mem::take(&mut self.held);
        let output = self.scan(&held, true);
        self.reset();
        output
    }

    fn show(&mut self, output: &mut String, text: &str) {
        if !text.is_empty() {
            output.push_str(text);
            self.shown.push_str(text);
        }
    }

    #[allow(clippy::too_many_lines)]
    fn scan(&mut self, buffer: &str, final_chunk: bool) -> String {
        let mut output = String::new();
        let mut pos = 0_usize;
        while pos < buffer.len() {
            if let Some(inside) = self.inside {
                let mut cursor = pos;
                let mut closed = false;
                while let Some(relative) = buffer[cursor..].find('<') {
                    let start = cursor + relative;
                    match parse_tag(&buffer[start..]) {
                        ParseTag::Partial => break,
                        ParseTag::NotTag => cursor = start.saturating_add(1),
                        ParseTag::Complete(tag) => {
                            if is_closer(&tag, inside) {
                                pos = start + tag.end;
                                self.inside = None;
                                self.after_tag = true;
                                closed = true;
                                break;
                            }
                            cursor = start + tag.end;
                        }
                    }
                }
                if closed {
                    continue;
                }
                if !final_chunk {
                    self.held = partial_tag_start(&buffer[pos..])
                        .map_or_else(String::new, |start| buffer[pos + start..].to_owned());
                }
                break;
            }
            if self.after_tag {
                let remaining = &buffer[pos..];
                let rest = remaining.trim_start();
                if !final_chunk && (rest.is_empty() || partial_tag_start(rest) == Some(0)) {
                    remaining.clone_into(&mut self.held);
                    break;
                }
                self.after_tag = false;
                if matches!(parse_tag(rest), ParseTag::Complete(_)) {
                    pos += remaining.len().saturating_sub(rest.len());
                    continue;
                }
            }
            let remaining = &buffer[pos..];
            let Some(relative) = remaining.find('<') else {
                self.show(&mut output, remaining);
                break;
            };
            let start = pos + relative;
            let tag = parse_tag(&buffer[start..]);
            if matches!(tag, ParseTag::NotTag) {
                self.show(&mut output, &buffer[pos..=start]);
                pos = start + 1;
                continue;
            }
            if matches!(tag, ParseTag::Partial) {
                self.show(&mut output, &buffer[pos..start]);
                if final_chunk {
                    if !buffer[start..].contains("DSML") || ends_in_code(&self.shown) {
                        self.show(&mut output, &buffer[start..]);
                    }
                } else {
                    buffer[start..].clone_into(&mut self.held);
                }
                break;
            }
            let ParseTag::Complete(tag) = tag else {
                continue;
            };
            self.show(&mut output, &buffer[pos..start]);
            let raw = &buffer[start..start + tag.end];
            pos = start + tag.end;
            if ends_in_code(&self.shown) {
                self.show(&mut output, raw);
            } else if tag.closing {
                self.after_tag = true;
            } else if tag.kind != TagKind::Wrapper {
                let attrs_end = tag.attrs_end.saturating_sub(start);
                let attrs_start = tag.attrs_start.saturating_sub(start);
                if has_name_attribute(&raw[attrs_start..attrs_end]) {
                    self.inside = Some(tag.kind);
                } else {
                    self.show(&mut output, raw);
                }
            } else {
                let remaining = &buffer[pos..];
                let rest = remaining.trim_start();
                if !final_chunk && (rest.is_empty() || partial_tag_start(rest) == Some(0)) {
                    self.held = raw.to_owned() + remaining;
                    break;
                }
                if !rest.is_empty()
                    && !matches!(parse_tag(rest), ParseTag::Complete(_))
                    && !rest.contains("DSML")
                {
                    self.show(&mut output, raw);
                } else {
                    pos += remaining.len().saturating_sub(rest.len());
                }
            }
        }
        output
    }
}

/// Remove leaked structured tool calls from one complete reply.
#[must_use]
pub fn strip_dsml_markup(text: &str) -> String {
    if !text.contains("DSML") {
        return text.to_owned();
    }
    let mut scrubber = StreamingDsmlScrubber::new();
    scrubber.feed(text) + &scrubber.flush()
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    const BAR: char = '\u{ff5c}';

    fn call(bars: &str, gap: &str, wrapper: Option<&str>) -> String {
        let open = format!("<{bars}DSML{bars}{gap}");
        let close = format!("</{bars}DSML{bars}{gap}");
        let call = format!(
            "{open}invoke name=\"terminal\">\n{open}parameter name=\"command\" string=\"true\">ls ```{close}parameter>\n{close}invoke>"
        );
        wrapper.map_or(call.clone(), |wrapper| {
            format!("{open}{wrapper}>\n{call}\n{close}{wrapper}>")
        })
    }

    fn streamed(text: &str, size: usize) -> String {
        let mut scrubber = StreamingDsmlScrubber::new();
        let mut output = String::new();
        for chunk in text.chars().collect::<Vec<_>>().chunks(size) {
            output.push_str(&scrubber.feed(&chunk.iter().collect::<String>()));
        }
        output + &scrubber.flush()
    }

    #[test]
    fn leaked_calls_vanish_from_whole_and_incremental_replies() {
        let fullwidth = BAR.to_string();
        let cases = [
            (
                format!("Hello {} end", call(&fullwidth, "", None)),
                "Hello  end".to_owned(),
            ),
            (call(&fullwidth, "", None), String::new()),
            (
                format!(
                    "Hello\n{}\n\nDone.",
                    call(&fullwidth, "", Some("tool_calls"))
                ),
                "Hello\n\n\nDone.".to_owned(),
            ),
            (call(&fullwidth, " ", Some("calls")), String::new()),
            (
                call(&(fullwidth.clone() + &fullwidth), " ", Some("calls")),
                String::new(),
            ),
            (
                format!("{}ok", call("|", "", Some("function_calls"))),
                "ok".to_owned(),
            ),
            (
                format!("one</{BAR}DSML{BAR}invoke> two</{BAR}DSML{BAR}tool_calls>\n- three"),
                "one two\n- three".to_owned(),
            ),
            (
                format!("Waiting. <{BAR}DSML{BAR}invoke name=\"terminal\">partial"),
                "Waiting. ".to_owned(),
            ),
            (
                format!("Checking.\n\n<{BAR}DSML{BAR}function_calls"),
                "Checking.\n\n".to_owned(),
            ),
        ];
        for (input, expected) in cases {
            assert_eq!(strip_dsml_markup(&input), expected);
            for size in [1, 7, 33, input.chars().count().max(1)] {
                assert_eq!(streamed(&input, size), expected, "chunk size {size}");
            }
        }
    }

    #[test]
    fn markup_examples_in_code_and_prose_survive() {
        let fullwidth = BAR.to_string();
        let open = format!("<{BAR}DSML{BAR}invoke name=\"x\">");
        let examples = [
            format!(
                "Structured writes:\n````xml\n{}\n````\nand stops.",
                call(&fullwidth, "", Some("tool_calls")).replace(" ```", "")
            ),
            format!("Use `<{BAR}DSML{BAR}invoke name=\"x\">` to open a call."),
            format!("The <{BAR}DSML{BAR}invoke> tag sits inside <{BAR}DSML{BAR}tool_calls> tags."),
            "DSML is a markup language. a < b | c, <calls> too.".to_owned(),
            format!("    {open}\n    still code\nTrailing text."),
            format!("Use `a\n{open} b` here.\nTrailing text."),
            format!("~~~ a`b\n{open}\n~~~\nTrailing text."),
        ];
        for input in examples {
            assert_eq!(strip_dsml_markup(&input), input);
            for size in [1, 7, 33, input.chars().count().max(1)] {
                assert_eq!(streamed(&input, size), input, "chunk size {size}");
            }
        }
    }

    #[test]
    fn a_new_attempt_forgets_a_cut_call() {
        let mut scrubber = StreamingDsmlScrubber::new();
        assert_eq!(
            scrubber.feed(&format!(
                "before <{BAR}DSML{BAR}invoke name=\"terminal\">part"
            )),
            "before "
        );
        scrubber.reset();
        assert_eq!(scrubber.feed("The answer."), "The answer.");
        assert_eq!(scrubber.flush(), "");
    }

    #[test]
    fn non_markup_passes_through_without_allocation_sensitive_preservation() {
        for text in ["plain < text", "<tool>not this markup</tool>", "DSML prose"] {
            assert_eq!(strip_dsml_markup(text), text);
            assert_eq!(streamed(text, 1), text);
        }
    }

    #[test]
    fn angle_bracket_heavy_input_advances_without_recopying_the_tail() {
        let input = format!("DSML prose{}", "<".repeat(16 * 1024));
        assert_eq!(strip_dsml_markup(&input), input);
        for size in [1, 127, input.len()] {
            assert_eq!(streamed(&input, size), input, "chunk size {size}");
        }
    }
}
