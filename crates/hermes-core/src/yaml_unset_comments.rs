//! Unsetting a YAML key keeps every comment around it.
//!
//! A round-trip writer files the lines around a value that ends at a
//! bracket, or has no entries, in places of their own: on the next key, on
//! the value, or on the block list that ends in one. Removing a key next
//! to an inline collection dropped those lines or wrote them inside the
//! brackets; on the shipped example config, unsetting `stt` lost 251 comment
//! lines from other sections and left a lone `]` at column 0.
//!
//! This module edits the document text instead. The span of one mapping
//! entry is its key line plus every continuation line of its value: a
//! nested block or block scalar found by indentation, an inline collection
//! found by bracket balance whatever column its closing bracket sits at, and
//! a quoted scalar that runs over several lines. Only a value that starts
//! with a bracket opens an inline collection, once any anchor or tag
//! before it (`&items [...]`, `!!seq [...]`) is passed over: a bracket
//! inside a plain scalar, in the body of a block scalar, or after a `#` on
//! the key line opens nothing. A quote opens a quoted scalar only at the
//! start of a value, or inside an open collection. The lines of an open
//! collection or quoted scalar hold no keys. Comment and blank lines that
//! follow the last data line of an entry introduce the next key, so they
//! never leave the document.

#![forbid(unsafe_code)]

use std::ops::Range;

use crate::{HermesError, HermesResult};

/// Columns of leading spaces; YAML indentation never uses tabs.
fn indent_of(line: &str) -> usize {
    line.len() - line.trim_start_matches(' ').len()
}

fn is_space_or_comment(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.is_empty() || trimmed.starts_with('#')
}

/// The quote a scalar that runs over several lines was opened with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Quote {
    Single,
    Double,
}

/// What the lines read so far left open.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
struct Open {
    /// The quote a multi-line scalar still waits for.
    quote: Option<Quote>,
    /// Brackets of inline collections not closed yet.
    depth: i64,
}

impl Open {
    /// Whether the lines read so far closed every value, so that the next
    /// line can start a key.
    fn closed(&self) -> bool {
        self.quote.is_none() && self.depth == 0
    }
}

/// Whether a quote at bracket depth `depth`, after the last character that
/// is not whitespace, `significant`, opens a quoted scalar.
///
/// Outside an inline collection only the start of a value does: inside a
/// plain scalar, as the `'` of `it's` or the `"` of `foo,"bar`, a quote is
/// text. Inside one, it also follows an opening bracket, a comma, or the
/// `:` of a collection entry.
fn opens_quote(significant: char, depth: i64) -> bool {
    if depth == 0 {
        significant == ' '
    } else {
        matches!(significant, ' ' | '[' | '{' | ',' | ':')
    }
}

/// A character that ends the name of an anchor or of a tag.
fn ends_property_name(ch: char) -> bool {
    ch.is_whitespace() || matches!(ch, ',' | '[' | ']' | '{' | '}')
}

/// `value` after the anchor or tag it starts with, when it does.
///
/// The name holds at least one character, none of them whitespace or a
/// flow indicator (a `!<uri>` tag ends at its `>` instead), and whitespace
/// or the end of `value` follows the property.
fn after_node_property(value: &str) -> Option<&str> {
    let body = value.strip_prefix(['&', '!'])?;
    let name_end = if value.starts_with("!<") {
        body.find('>')? + 1
    } else {
        body.find(ends_property_name).unwrap_or(body.len())
    };
    let rest = &body[name_end..];
    let ends_property = rest.is_empty() || rest.starts_with(char::is_whitespace);
    (name_end > 0 && ends_property).then_some(rest)
}

/// `value` without the anchors and tags that precede it, and the
/// whitespace around them: `&items [` reads as `[`, `!!seq [` as `[`, and
/// `!text |` as `|`.
fn strip_yaml_node_properties(mut value: &str) -> &str {
    value = value.trim_start();
    while let Some(rest) = after_node_property(value) {
        value = rest.trim_start();
    }
    value
}

/// Read `text`, the content of a value without the anchor or tag before
/// it, from the state `open`, and return the state at its end.
///
/// Brackets are counted once an inline collection is open: `text` starts
/// with one, or one was open already. A `#` after whitespace ends the text
/// as a comment. Inside a double-quoted scalar `\` escapes the next
/// character; inside a single-quoted one `''` is a literal quote.
fn scan(text: &str, open: Open) -> Open {
    let mut open = open;
    let counting = open.depth > 0 || text.starts_with(['[', '{']);
    let mut previous = ' ';
    let mut significant = ' ';
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        match open.quote {
            Some(Quote::Double) => match ch {
                '\\' => {
                    chars.next();
                }
                '"' => open.quote = None,
                _ => {}
            },
            Some(Quote::Single) => {
                if ch == '\'' {
                    if chars.peek() == Some(&'\'') {
                        chars.next();
                    } else {
                        open.quote = None;
                    }
                }
            }
            None => match ch {
                '"' | '\'' if opens_quote(significant, open.depth) => {
                    open.quote = Some(if ch == '"' {
                        Quote::Double
                    } else {
                        Quote::Single
                    });
                }
                '#' if previous.is_whitespace() => break,
                '[' | '{' if counting => open.depth += 1,
                ']' | '}' if counting => open.depth = (open.depth - 1).max(0),
                _ => {}
            },
        }
        previous = ch;
        if !ch.is_whitespace() {
            significant = ch;
        }
    }
    open
}

/// Read a line without its indentation, from the state `open`.
///
/// A line that continues an open value is read whole. Any other line is
/// read from its value: after `key:`, after a `-` item marker, or from its
/// first character when it is content itself. A comment line reads as
/// nothing.
fn scan_line(trimmed: &str, open: Open) -> Open {
    if !open.closed() {
        return scan(trimmed, open);
    }
    if trimmed.is_empty() || trimmed.starts_with('#') {
        return open;
    }
    scan(value_of(trimmed), open)
}

/// The content of `trimmed`: the value after `key:`, the item after a `-`
/// marker, or the whole text when it is neither, each without the anchor
/// or tag that may precede it.
fn value_of(trimmed: &str) -> &str {
    let value = match split_key(trimmed) {
        Some((_, value)) => value,
        None => trimmed.strip_prefix("- ").unwrap_or(trimmed),
    };
    strip_yaml_node_properties(value)
}

/// Split a mapping line into its key and the text after `key:`.
///
/// Plain, single-quoted, and double-quoted keys are recognized. A colon
/// that is not followed by a space ends a plain scalar instead, so the line
/// is not a mapping entry. The line ending is not part of the value, so
/// `key:` alone is an entry that holds a block.
fn split_key(trimmed: &str) -> Option<(&str, &str)> {
    let trimmed = trimmed.trim_end_matches(['\r', '\n']);
    let (name, rest) = match trimmed.as_bytes().first()? {
        b'"' => {
            let close = trimmed[1..].find('"')? + 1;
            (&trimmed[1..close], &trimmed[close + 1..])
        }
        b'\'' => {
            let close = trimmed[1..].find('\'')? + 1;
            (&trimmed[1..close], &trimmed[close + 1..])
        }
        _ => {
            let colon = trimmed.find(':')?;
            (trimmed[..colon].trim_end(), &trimmed[colon..])
        }
    };
    let tail = rest.strip_prefix(':')?;
    let value = if tail.is_empty() || tail.starts_with(' ') {
        tail.trim_start_matches(' ')
    } else {
        return None;
    };
    Some((name, value))
}

/// Find the entry `key` at `indent` inside `range`.
///
/// The lines are read with the inline collections and quoted scalars
/// before them open, so a line inside either is no key, and the body of a
/// block scalar is skipped.
fn find_entry(lines: &[&str], range: &Range<usize>, indent: usize, key: &str) -> Option<usize> {
    let mut open = Open::default();
    let mut offset = range.start;
    while offset < range.end {
        let line = lines[offset];
        if open.closed() {
            if is_space_or_comment(line) {
                offset += 1;
                continue;
            }
            if indent_of(line) == indent
                && split_key(line.trim_start()).is_some_and(|(name, _)| name == key)
            {
                return Some(offset);
            }
            if holds_block_scalar(lines, offset) {
                offset = block_scalar_end(lines, offset, indent_of(line));
                continue;
            }
        }
        open = scan_line(line.trim_start(), open);
        offset += 1;
    }
    None
}

/// Whether a mapping value is a block scalar header: `|` or `>` with its
/// indentation and chomping indicators, then a space or nothing, so the
/// lines indented under it are plain text.
fn is_block_scalar(value: &str) -> bool {
    let mut rest = value.chars();
    if !matches!(rest.next(), Some('|' | '>')) {
        return false;
    }
    for ch in rest {
        if !matches!(ch, '1'..='9' | '+' | '-') {
            return ch.is_whitespace();
        }
    }
    true
}

/// The block scalar header of the line at `index`, when it holds one: the
/// value of a mapping line or of a `-` item.
fn block_scalar_header(trimmed: &str) -> Option<&str> {
    let header = value_of(trimmed);
    is_block_scalar(header).then_some(header)
}

/// Whether the line at `index` holds a block scalar.
fn holds_block_scalar(lines: &[&str], index: usize) -> bool {
    block_scalar_header(lines[index].trim_start()).is_some()
}

/// The indentation indicator of block scalar header `header`: how many more
/// spaces than its key the body is indented by.
fn explicit_indent(header: &str) -> Option<usize> {
    header.chars().find_map(|ch| match ch {
        '1'..='9' => Some(ch as usize - '0' as usize),
        _ => None,
    })
}

/// Exclusive end of the block scalar entry at `index`, whose key line is
/// indented by `indent`.
///
/// The body holds every line indented as far as its content: as many spaces
/// beyond the key as an indentation indicator gives, or else as far as the
/// first non-empty line, which must be deeper than the key. When that line
/// is not, the body is empty. A later non-empty line that is less indented
/// ends the body, a `#` line included, so a comment between the body and the
/// next key stays with the key.
fn block_scalar_end(lines: &[&str], index: usize, indent: usize) -> usize {
    let header = block_scalar_header(lines[index].trim_start()).unwrap_or("");
    let mut content_indent = explicit_indent(header).map(|more| indent + more);
    let mut end = index + 1;
    for (offset, line) in lines.iter().enumerate().skip(index + 1) {
        if line.trim().is_empty() {
            continue;
        }
        let line_indent = indent_of(line);
        if content_indent.is_none() {
            if line_indent <= indent {
                break;
            }
            content_indent = Some(line_indent);
        }
        if content_indent.is_some_and(|content| line_indent < content) {
            break;
        }
        end = offset + 1;
    }
    end
}

/// Exclusive end of the entry at `index`, whose key line is indented by
/// `indent`: the line after its last data line.
///
/// Continuation lines are indented deeper than the key, or belong to an
/// inline collection or a quoted scalar that is still open, whatever their
/// column. A nested mapping line opens a value of its own, so the bracket
/// that closes it in a shallower column is consumed too. The body of a
/// block scalar is text: its brackets open nothing and it holds no keys.
fn entry_end(lines: &[&str], index: usize, indent: usize) -> usize {
    if holds_block_scalar(lines, index) {
        return block_scalar_end(lines, index, indent);
    }
    let mut open = scan_line(lines[index].trim_start(), Open::default());
    let mut end = index + 1;
    let mut offset = index + 1;
    while offset < lines.len() {
        let line = lines[offset];
        if open.closed() {
            if is_space_or_comment(line) {
                offset += 1;
                continue;
            }
            if indent_of(line) <= indent {
                break;
            }
            if holds_block_scalar(lines, offset) {
                offset = block_scalar_end(lines, offset, indent_of(line));
                end = offset;
                continue;
            }
        }
        open = scan_line(line.trim_start(), open);
        offset += 1;
        end = offset;
    }
    end
}

/// Indent of the mapping held by the entry at `index`, or `None` when the
/// entry holds no block.
fn block_indent(lines: &[&str], index: usize, indent: usize) -> Option<usize> {
    // The body of a block scalar is text, not a mapping.
    if holds_block_scalar(lines, index) {
        return None;
    }
    // A quoted scalar that runs over several lines is a value, not a block.
    if scan_line(lines[index].trim_start(), Open::default())
        .quote
        .is_some()
    {
        return None;
    }
    let end = entry_end(lines, index, indent);
    let first_data = lines[index + 1..end]
        .iter()
        .find(|line| !is_space_or_comment(line))?;
    Some(indent_of(first_data))
}

/// The error for a key that cannot be unset at `path`, a dotted key path.
fn missing(path: &[&str]) -> HermesError {
    HermesError::Config(format!("cannot unset '{}': key not found", path.join(".")))
}

/// Remove the mapping entry `key` from the mapping at `path` in `yaml`.
///
/// Every comment and blank line outside the entry's own data lines is kept
/// in place, including the ones that introduce the next key. The data lines
/// are the key line, the lines of its nested block, the lines of an inline
/// collection or quoted scalar that runs over several lines, and the lines
/// of a block scalar body.
///
/// # Errors
///
/// Returns a configuration error when a segment of `path` is not a mapping
/// key or holds no block, or when `key` is absent.
pub fn unset_key(yaml: &str, path: &[&str], key: &str) -> HermesResult<String> {
    let lines: Vec<&str> = yaml.split_inclusive('\n').collect();
    let mut full_path: Vec<&str> = path.to_vec();
    full_path.push(key);
    let mut range = 0..lines.len();
    let mut indent = 0;
    for (depth, segment) in path.iter().enumerate() {
        let index = find_entry(&lines, &range, indent, segment)
            .ok_or_else(|| missing(&full_path[..=depth]))?;
        range = index + 1..entry_end(&lines, index, indent);
        indent =
            block_indent(&lines, index, indent).ok_or_else(|| missing(&full_path[..=depth]))?;
    }
    let index = find_entry(&lines, &range, indent, key).ok_or_else(|| missing(&full_path))?;
    let end = entry_end(&lines, index, indent);
    let mut kept = String::with_capacity(yaml.len());
    for (offset, line) in lines.iter().enumerate() {
        if offset < index || offset >= end {
            kept.push_str(line);
        }
    }
    Ok(kept)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn unset(yaml: &str, key: &str) -> String {
        unset_key(yaml, &[], key).unwrap()
    }

    /// Every comment line of `text`, in order.
    fn comments(text: &str) -> Vec<&str> {
        text.lines().filter(|line| line.starts_with('#')).collect()
    }

    #[test]
    fn removing_a_key_next_to_an_inline_collection_keeps_the_next_section() {
        let doc = "stt: [\n  a,\n  b\n]\n\n# === Next Section ===\nagent:\n  max_turns: 60\n";
        assert_eq!(
            unset(doc, "stt"),
            "\n# === Next Section ===\nagent:\n  max_turns: 60\n"
        );
        let inline = "stt: [a, b]  # note\n# next\nx: 1\n";
        assert_eq!(unset(inline, "stt"), "# next\nx: 1\n");
    }

    #[test]
    fn removing_the_first_key_keeps_the_second_keys_comment() {
        assert_eq!(
            unset("a: 1\n\n# NOTE below\nb: 2\n", "a"),
            "\n# NOTE below\nb: 2\n"
        );
        let nested = "sec:\n  a: 1\n  # NOTE below\n  b: 2\n";
        assert_eq!(
            unset_key(nested, &["sec"], "a").unwrap(),
            "sec:\n  # NOTE below\n  b: 2\n"
        );
        let commented = "sec:  # sec note\n  a:\n    x: 1\n\n  # NOTE below\n  b: 2\n";
        let after = unset_key(commented, &["sec"], "a").unwrap();
        assert_eq!(after, "sec:  # sec note\n\n  # NOTE below\n  b: 2\n");
        assert!(after.find("# NOTE below") < after.find("b: 2"));
    }

    #[test]
    fn a_marker_after_a_final_inline_list_survives() {
        let doc =
            "mcp_servers:\n  # tool:start\n  tool:\n    args: [\"mcp\", \"serve\"]\n  # tool:end\n";
        assert_eq!(
            unset_key(doc, &["mcp_servers"], "tool").unwrap(),
            "mcp_servers:\n  # tool:start\n  # tool:end\n"
        );
    }

    #[test]
    fn unsetting_a_section_keeps_every_comment_outside_it() {
        let doc = "# banner\nmodel: default\n# section one\none:\n  x: 1\n  # inner\n  y: 2\n\n# section two\ntwo:\n  z: 3\n# tail\n";
        let after = unset(doc, "one");
        assert_eq!(
            after,
            "# banner\nmodel: default\n# section one\n\n# section two\ntwo:\n  z: 3\n# tail\n"
        );
        assert_eq!(comments(&after), comments(doc));
    }

    #[test]
    fn block_scalars_and_list_values_leave_with_their_key() {
        assert_eq!(
            unset("text: |\n  line1\n  line2\n# next\nother: 1\n", "text"),
            "# next\nother: 1\n"
        );
        let list = "kanban:\n  profiles:  # note\n    - a\n\n  # interval note\n  interval: 60\n";
        // The blank line after the list introduces the next key and stays.
        assert_eq!(
            unset_key(list, &["kanban"], "profiles").unwrap(),
            "kanban:\n\n  # interval note\n  interval: 60\n"
        );
    }

    #[test]
    fn a_bracket_after_a_comment_marker_opens_nothing() {
        let doc = "stt: # notes [\n# next\nx: 1\n";
        assert_eq!(unset(doc, "stt"), "# next\nx: 1\n");
        // A comment line inside an open collection counts no brackets either.
        let open = "stt: [\n# notes [\n  b\n]\n# next\nx: 1\n";
        assert_eq!(unset(open, "stt"), "# next\nx: 1\n");
    }

    #[test]
    fn a_block_scalar_body_opens_no_brackets_and_holds_no_keys() {
        for header in ["|", ">", "|-", ">-", "|+", ">+"] {
            let doc = format!("prompt: {header}\n  use a [\n# next\nx: 1\n");
            assert_eq!(unset(&doc, "prompt"), "# next\nx: 1\n", "{header}");
        }
        // A `#` line in the body is text, and the body is no mapping.
        let body = "prompt: |\n  x: 1\n  # still text\n";
        assert_eq!(unset(body, "prompt"), "");
        assert!(unset_key(body, &["prompt"], "x").is_err());
    }

    #[test]
    fn quoted_keys_and_missing_keys() {
        assert_eq!(unset("\"a b\": 1\nc: 2\n", "a b"), "c: 2\n");
        assert_eq!(unset("'x': 1\ny: 2\n", "x"), "y: 2\n");
        let error = unset_key("a: 1\n", &[], "b").unwrap_err();
        assert!(error.to_string().contains("'b'"));
        assert!(unset_key("a: 1\n", &["a"], "b").is_err());
        assert!(unset_key("a: b:c\n", &[], "b").is_err());
    }

    #[test]
    fn a_missing_key_is_reported_at_its_own_path() {
        let doc = "outer:\n  inner:\n    a: 1\n";
        let absent = unset_key(doc, &["outer", "inner"], "b").unwrap_err();
        assert!(absent.to_string().contains("cannot unset 'outer.inner.b'"));
        let no_block = unset_key(doc, &["outer", "inner", "a"], "b").unwrap_err();
        assert!(
            no_block
                .to_string()
                .contains("cannot unset 'outer.inner.a'")
        );
        let wrong_path = unset_key(doc, &["outer", "missing"], "b").unwrap_err();
        assert!(
            wrong_path
                .to_string()
                .contains("cannot unset 'outer.missing'")
        );
        assert!(!wrong_path.to_string().contains("outer.missing.b"));
    }

    #[test]
    fn a_key_that_holds_a_block_ends_with_its_colon() {
        // A Windows line ending does not turn `key:` into a scalar.
        assert_eq!(unset("a:\r\n  b: 1\r\nc: 2\r\n", "a"), "c: 2\r\n");
        assert_eq!(unset("a: 1", "a"), "");
        assert_eq!(unset("a:\n  b: 1", "a"), "");
    }

    #[test]
    fn a_bracket_inside_a_plain_scalar_opens_no_collection() {
        for value in ["foo[", "notes [", "foo{", "notes {"] {
            let doc = format!("a: {value}\nb: 2\n");
            assert_eq!(unset(&doc, "a"), "b: 2\n", "{value}");
        }
        // A value that starts with a bracket on the next line opens one,
        // and its closing bracket may sit in any column.
        assert_eq!(unset("a:\n  [1,\n2]\nb: 2\n", "a"), "b: 2\n");
        assert_eq!(unset("a:\n  b: [1,\n]\nc: 2\n", "a"), "c: 2\n");
    }

    #[test]
    fn a_quoted_scalar_that_runs_over_lines_leaves_with_its_key() {
        for quote in ['"', '\''] {
            let doc = format!("a: {quote}foo\nbar{quote}\nb: 2\n");
            assert_eq!(unset(&doc, "a"), "b: 2\n", "{quote}");
        }
        // An escaped quote keeps the scalar open over the line break.
        assert_eq!(unset("a: \"it\\\"s\nfine\"\nb: 2\n", "a"), "b: 2\n");
        assert_eq!(unset("a: 'it''s\nfine'\nb: 2\n", "a"), "b: 2\n");
        // A quote inside a plain scalar opens nothing.
        assert_eq!(unset("a: it's fine\nb: 2\n", "b"), "a: it's fine\n");
        assert_eq!(unset("a: say \"hi\nb: 2\n", "b"), "a: say \"hi\n");
        // A quoted value holds no block.
        assert!(unset_key("a: \"foo\nbar\"\n", &["a"], "b").is_err());
    }

    #[test]
    fn a_quote_inside_a_plain_scalar_is_text() {
        assert_eq!(unset("a: foo,\"bar\nb: 2\n", "a"), "b: 2\n");
        // Outside an inline collection a comma or a colon opens no quote;
        // inside one each still does, so a `#` in that quote is no comment.
        for value in ["foo,\"bar", "foo,'bar", "foo:\"bar", "foo:'bar"] {
            let doc = format!("a: {value}\nb: 2\n");
            assert_eq!(unset(&doc, "a"), "b: 2\n", "{value}");
        }
        assert_eq!(
            unset("a: [foo,\"x # y\"]\n# keep\nb: 2\n", "a"),
            "# keep\nb: 2\n"
        );
        assert_eq!(unset("a: {x: 'y'}\nb: 2\n", "a"), "b: 2\n");
        // A bracket inside a plain scalar opens no quote after it either.
        assert_eq!(unset("a: notes [\"x\nb: 2\n", "b"), "a: notes [\"x\n");
    }

    #[test]
    fn an_anchored_or_tagged_value_is_read_by_what_follows_the_properties() {
        // An inline collection after an anchor or a tag is still one.
        assert_eq!(
            unset("a: &items [\n  one,\n  two\n]\nb: 2\n", "a"),
            "b: 2\n"
        );
        assert_eq!(unset("a: !!seq [\n  one\n]\nb: 2\n", "a"), "b: 2\n");
        // A quoted scalar that runs over lines, after an anchor.
        assert_eq!(unset("a: &msg \"hello\nworld\"\nb: 2\n", "a"), "b: 2\n");
        // A block scalar header after a tag.
        assert_eq!(unset("a: !text |\n  body\nb: 2\n", "a"), "b: 2\n");
        // An anchor and a tag together, in either order.
        for properties in ["&a !tag", "!tag &a"] {
            let doc = format!("a: {properties} [1,\n2]\nb: 2\n");
            assert_eq!(unset(&doc, "a"), "b: 2\n", "{properties}");
        }
        // The value may sit on the next line of an empty key value.
        assert_eq!(unset("a:\n  &items [\n  one\n]\nb: 2\n", "a"), "b: 2\n");
        // A `!<uri>` tag ends at its `>`, whichever punctuation it holds.
        assert_eq!(
            unset("a: !<tag:yaml.org,2002:seq> [\n  one\n]\nb: 2\n", "a"),
            "b: 2\n"
        );
        // An anchored quoted value holds no block.
        assert!(unset_key("a: &x \"foo\nbar\"\n", &["a"], "b").is_err());
    }

    #[test]
    fn a_line_inside_an_open_value_is_no_key() {
        let quoted = "a: \"foo\nb: 1\nx\"\nc: 2\n";
        assert!(unset_key(quoted, &[], "b").is_err());
        assert_eq!(unset(quoted, "c"), "a: \"foo\nb: 1\nx\"\n");
        let collection = "a: [\nb: 1\n]\nc: 2\n";
        assert!(unset_key(collection, &[], "b").is_err());
        assert_eq!(unset(collection, "c"), "a: [\nb: 1\n]\n");
        assert_eq!(unset(collection, "a"), "c: 2\n");
    }

    #[test]
    fn a_less_indented_line_ends_a_block_scalar_body() {
        let doc = "a: |\n    body\n  # between\nb: 2\n";
        assert_eq!(unset(doc, "a"), "  # between\nb: 2\n");
        // An indentation indicator sets the indentation the body needs,
        // beyond the key: a `#` line indented that far is body text.
        let shallow = "a: |2\n  body\n  # between\nb: 2\n";
        assert_eq!(unset(shallow, "a"), "b: 2\n");
        for header in [">-4", "|4-"] {
            let doc = format!("a: {header}\n    body\n  # between\nb: 2\n");
            assert_eq!(unset(&doc, "a"), "  # between\nb: 2\n", "{header}");
        }
        // A first line that is not deeper than the key leaves the body empty.
        assert_eq!(unset("a: |\nb: 2\n", "a"), "b: 2\n");
        assert_eq!(unset("a: |2\nb: 2\n", "a"), "b: 2\n");
    }

    #[test]
    fn a_block_scalar_inside_a_removed_section_holds_no_brackets_or_keys() {
        let doc = "a:\n  b: |\n    [not a collection\n  c: 3\nd: 2\n";
        assert_eq!(unset(doc, "a"), "d: 2\n");
        assert_eq!(
            unset(doc, "d"),
            "a:\n  b: |\n    [not a collection\n  c: 3\n"
        );
        // A `-` item holds a block scalar as well.
        assert_eq!(unset("a:\n  - |\n    \"not a quote\nb: 2\n", "a"), "b: 2\n");
    }
}
