//! Static syntax hints for saved skill helper scripts, without running an interpreter.
//!
//! `skill_manage` saved `scripts/*.py` helpers without the syntax check `write_file` and
//! `patch` already run, so a broken helper was found only when a later session ran it. A
//! successful save now carries an advisory list of `ScriptSyntaxWarning` findings.
//!
//! The check is a static hygiene pass over the bytes just saved: it checks UTF-8 validity,
//! NUL bytes, unbalanced quotes, brackets, and parentheses (comment-aware, with Python triple
//! strings, shell heredocs, and JavaScript template literals recognised), reports a multi-line
//! string, block comment, or heredoc that is never closed at the line that opened it, and reports
//! malformed or mixed indentation and an empty file. It never runs Python, a shell, or any
//! other process, it never fails or blocks the save, and every finding names a line with a
//! plain message. Only files under `scripts/` are checked: a `templates/` file may hold
//! placeholders that are not meant to parse.

#![forbid(unsafe_code)]

use std::collections::BTreeSet;

/// Directory whose files are checked as helper scripts.
pub const HELPER_DIR: &str = "scripts";

/// Maximum helper script size that is scanned; larger files are reported and skipped.
pub const MAX_HELPER_SCRIPT_BYTES: usize = 1 << 20;

/// One non-blocking diagnostic for a saved helper script.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptSyntaxWarning {
    /// One-based line the finding refers to.
    pub line: usize,
    /// Stable machine-readable code.
    pub code: ScriptWarningCode,
    /// Plain human-readable description.
    pub message: String,
}

/// Stable codes of [`ScriptSyntaxWarning`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum ScriptWarningCode {
    /// The file is not valid UTF-8.
    NotUtf8,
    /// The file contains a NUL byte.
    NulByte,
    /// A string literal is not closed on its line.
    UnclosedQuote,
    /// A Python triple-quoted string is never closed.
    UnclosedTripleQuote,
    /// A JavaScript template literal is never closed.
    UnclosedTemplateLiteral,
    /// A JavaScript block comment is never closed.
    UnclosedBlockComment,
    /// A shell heredoc is never terminated.
    UnclosedHeredoc,
    /// A bracket is never closed.
    UnclosedBracket,
    /// A parenthesis is never closed.
    UnclosedParen,
    /// A brace is never closed.
    UnclosedBrace,
    /// A closing delimiter does not match the open one.
    MismatchedDelimiter,
    /// Indentation mixes tabs and spaces.
    MixedIndentation,
    /// A line is indented after a statement that ended.
    UnexpectedIndent,
    /// The file holds nothing but whitespace.
    EmptyFile,
    /// The file is too large to scan.
    TooLarge,
}

impl ScriptWarningCode {
    /// Stable wire value of the code.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NotUtf8 => "not_utf8",
            Self::NulByte => "nul_byte",
            Self::UnclosedQuote => "unclosed_quote",
            Self::UnclosedTripleQuote => "unclosed_triple_quote",
            Self::UnclosedTemplateLiteral => "unclosed_template_literal",
            Self::UnclosedBlockComment => "unclosed_block_comment",
            Self::UnclosedHeredoc => "unclosed_heredoc",
            Self::UnclosedBracket => "unclosed_bracket",
            Self::UnclosedParen => "unclosed_paren",
            Self::UnclosedBrace => "unclosed_brace",
            Self::MismatchedDelimiter => "mismatched_delimiter",
            Self::MixedIndentation => "mixed_indentation",
            Self::UnexpectedIndent => "unexpected_indent",
            Self::EmptyFile => "empty_file",
            Self::TooLarge => "too_large",
        }
    }
}

/// The advisory result of checking one saved helper script. Never an error: the write stands.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScriptSyntaxReport {
    /// Findings in line order; empty for a script that parses cleanly.
    pub warnings: Vec<ScriptSyntaxWarning>,
}

impl ScriptSyntaxReport {
    /// Whether nothing was flagged.
    #[must_use]
    pub fn is_clean(&self) -> bool {
        self.warnings.is_empty()
    }

    /// The advisory text attached to a successful save, or `None` when the script is clean.
    #[must_use]
    pub fn render_syntax_error(&self, file_path: &str) -> Option<String> {
        let first = self.warnings.first()?;
        let findings: Vec<String> = self
            .warnings
            .iter()
            .map(|warning| format!("line {}: {}", warning.line, warning.message))
            .collect();
        Some(format!(
            "{file_path} was saved, but it has a syntax problem ({}: {}). Fix it with \
             skill_manage(action='patch') before relying on this script.",
            first.code.as_str(),
            findings.join("; ")
        ))
    }
}

/// The language family a helper script is scanned as.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ScriptLanguage {
    /// Python: `#` comments, triple-quoted strings, indentation-sensitive.
    Python,
    /// POSIX shell and bash: `#` comments, heredocs.
    Shell,
    /// JavaScript and TypeScript: `//` and block comments, template literals.
    JavaScript,
    /// Ruby: `#` comments.
    Ruby,
}

/// Whether a relative skill path names a helper script this module checks, and its language.
///
/// Only files under `scripts/` with a known extension count; `templates/`, `references/`, and
/// `SKILL.md` are never scanned.
#[must_use]
pub fn script_language(file_path: &str) -> Option<ScriptLanguage> {
    let mut components = file_path.split(['/', '\\']);
    if components.next() != Some(HELPER_DIR) {
        return None;
    }
    let file_name = components.next_back()?;
    let extension = file_name.rsplit_once('.')?.1;
    match extension.to_ascii_lowercase().as_str() {
        "py" | "pyw" => Some(ScriptLanguage::Python),
        "sh" | "bash" | "zsh" => Some(ScriptLanguage::Shell),
        "js" | "mjs" | "cjs" | "ts" | "mts" | "cts" | "jsx" | "tsx" => {
            Some(ScriptLanguage::JavaScript)
        }
        "rb" => Some(ScriptLanguage::Ruby),
        _ => None,
    }
}

/// Check the bytes of a saved helper script without running anything.
///
/// Advisory and total: any input yields a report, including bytes that are not UTF-8, a file
/// that is too large to scan, and a path that is not a helper script (which is clean). The
/// write already happened; nothing here can fail it.
#[must_use]
pub fn lint_helper_script(file_path: &str, content: &[u8]) -> ScriptSyntaxReport {
    let Some(language) = script_language(file_path) else {
        return ScriptSyntaxReport::default();
    };
    let mut report = ScriptSyntaxReport::default();
    if content.len() > MAX_HELPER_SCRIPT_BYTES {
        report.push(
            1,
            ScriptWarningCode::TooLarge,
            format!("file is larger than {MAX_HELPER_SCRIPT_BYTES} bytes and was not checked"),
        );
        return report;
    }
    let text = match std::str::from_utf8(content) {
        Ok(text) => text,
        Err(error) => {
            let line = 1 + content[..error.valid_up_to()]
                .iter()
                .fold(0usize, |acc, &byte| acc + usize::from(byte == b'\n'));
            report.push(
                line,
                ScriptWarningCode::NotUtf8,
                "file is not valid UTF-8 text".to_owned(),
            );
            return report;
        }
    };
    if let Some(nul) = content.iter().position(|&byte| byte == 0) {
        let line = 1 + content[..nul]
            .iter()
            .fold(0usize, |acc, &byte| acc + usize::from(byte == b'\n'));
        report.push(
            line,
            ScriptWarningCode::NulByte,
            "file contains a NUL byte".to_owned(),
        );
    }
    if text.trim().is_empty() {
        report.push(1, ScriptWarningCode::EmptyFile, "file is empty".to_owned());
        return report;
    }
    let mut scanner = Scanner::new(language);
    for (index, line) in text.lines().enumerate() {
        scanner.line(index + 1, line, &mut report);
    }
    scanner.finish(&mut report);
    report.warnings.sort_by_key(|warning| warning.line);
    report
}

impl ScriptSyntaxReport {
    fn push(&mut self, line: usize, code: ScriptWarningCode, message: String) {
        self.warnings.push(ScriptSyntaxWarning {
            line,
            code,
            message,
        });
    }
}

fn closer_for(opener: char) -> Option<char> {
    match opener {
        '(' => Some(')'),
        '[' => Some(']'),
        '{' => Some('}'),
        _ => None,
    }
}

fn opener_for(closer: char) -> Option<char> {
    match closer {
        ')' => Some('('),
        ']' => Some('['),
        '}' => Some('{'),
        _ => None,
    }
}

fn unclosed_code(opener: char) -> ScriptWarningCode {
    match opener {
        '(' => ScriptWarningCode::UnclosedParen,
        '[' => ScriptWarningCode::UnclosedBracket,
        _ => ScriptWarningCode::UnclosedBrace,
    }
}

/// End-of-line keywords after which an indented Python line is legitimate (a continuation of
/// the same statement), beyond the punctuation listed in [`CONTINUATION_CHARS`].
const CONTINUATION_KEYWORDS: [&str; 6] = ["and", "or", "else", "if", "for", "in"];

/// End-of-line characters after which an indented Python line is legitimate.
const CONTINUATION_CHARS: [char; 18] = [
    ':', ',', '=', '+', '-', '*', '/', '%', '<', '>', '&', '|', '^', '~', '\\', '(', '[', '{',
];

/// Line-oriented balance scanner with cross-line state.
///
/// Every construct that may span lines remembers the line that opened it, so a construct that is
/// never closed is reported where it starts.
#[derive(Debug)]
struct Scanner {
    language: ScriptLanguage,
    /// Open delimiters with the line that opened them.
    stack: Vec<(char, usize)>,
    /// An open `/*` block comment, with the line that opened it.
    block_comment: Option<usize>,
    /// An open Python triple-quoted string: its quote and the line that opened it.
    triple: Option<(char, usize)>,
    /// An open JavaScript template literal, with the line that opened it.
    template: Option<usize>,
    /// An open shell heredoc: its terminator and the line that opened it.
    heredoc: Option<(String, usize)>,
    /// Previous non-blank code line with its comment stripped, for indentation checks.
    previous_code: Option<String>,
    /// Previous non-blank line's indentation width.
    previous_indent: usize,
    /// Whether the file-level tab/space mix was already reported.
    mixed_reported: bool,
    /// Kinds of indentation whitespace seen so far.
    indent_kinds: BTreeSet<char>,
}

impl Scanner {
    fn new(language: ScriptLanguage) -> Self {
        Self {
            language,
            stack: Vec::new(),
            block_comment: None,
            triple: None,
            template: None,
            heredoc: None,
            previous_code: None,
            previous_indent: 0,
            mixed_reported: false,
            indent_kinds: BTreeSet::new(),
        }
    }

    fn line(&mut self, number: usize, line: &str, report: &mut ScriptSyntaxReport) {
        if let Some((tag, _)) = self.heredoc.as_ref()
            && line.trim() == tag.as_str()
        {
            self.heredoc = None;
            return;
        }
        if self.heredoc.is_some() {
            return;
        }
        if line.trim().is_empty() {
            return;
        }
        let indent = line.len() - line.trim_start_matches([' ', '\t']).len();
        if !self.inside_multiline() {
            self.check_indentation(number, &line[..indent], report);
        }
        let code = self.scan_line(number, line, report);
        if self.language == ScriptLanguage::Python {
            self.check_unexpected_indent(number, indent, &code, report);
        }
        if !code.trim().is_empty() {
            self.previous_code = Some(code.trim_end().to_owned());
            self.previous_indent = indent;
        }
    }

    /// Whether a block comment, triple-quoted string, or template literal is open: the lines
    /// inside one are text, not code, so their indentation is not checked.
    fn inside_multiline(&self) -> bool {
        self.block_comment.is_some() || self.triple.is_some() || self.template.is_some()
    }

    fn check_indentation(
        &mut self,
        number: usize,
        whitespace: &str,
        report: &mut ScriptSyntaxReport,
    ) {
        if whitespace.is_empty() {
            return;
        }
        if whitespace.contains('\t') && whitespace.contains(' ') {
            report.push(
                number,
                ScriptWarningCode::MixedIndentation,
                "indentation mixes tabs and spaces on this line".to_owned(),
            );
        }
        for kind in whitespace.chars() {
            self.indent_kinds.insert(kind);
        }
        if !self.mixed_reported && self.indent_kinds.len() > 1 {
            self.mixed_reported = true;
            report.push(
                number,
                ScriptWarningCode::MixedIndentation,
                "indentation mixes tabs and spaces in this file".to_owned(),
            );
        }
    }

    /// Resume scanning after an open block comment, triple-quoted string, or template literal
    /// closed on this line; `None` when the construct still spans this whole line.
    fn resume_after_multiline<'a>(&mut self, line: &'a str) -> Option<&'a str> {
        let rest = if self.block_comment.is_some() {
            let end = line.find("*/")?;
            self.block_comment = None;
            &line[end + 2..]
        } else {
            line
        };
        let rest = match self.triple {
            Some((quote, _)) => {
                let needle = if quote == '"' { "\"\"\"" } else { "'''" };
                let end = rest.find(needle)?;
                self.triple = None;
                &rest[end + 3..]
            }
            None => rest,
        };
        if self.template.is_some() {
            let end = rest.find('`')?;
            self.template = None;
            return Some(&rest[end + 1..]);
        }
        Some(rest)
    }

    /// Scan one line outside any heredoc; returns the line's code with comments stripped.
    fn scan_line(&mut self, number: usize, line: &str, report: &mut ScriptSyntaxReport) -> String {
        let mut code = String::new();
        let Some(rest) = self.resume_after_multiline(line) else {
            return code;
        };
        let chars: Vec<char> = rest.chars().collect();
        let mut index = 0;
        let mut quote: Option<char> = None;
        while index < chars.len() {
            let current = chars[index];
            if let Some(open) = quote {
                index = self.string_char(&mut code, &chars, index, &mut quote, open);
                continue;
            }
            if self.is_comment_start(&chars, index) {
                break;
            }
            if let Some(next) = self.open_multiline(&chars, index, current, number) {
                index = next;
                continue;
            }
            if matches!(current, '"' | '\'') {
                quote = Some(current);
            } else {
                self.delimiter(current, number, report);
            }
            code.push(current);
            index += 1;
        }
        if quote.is_some() {
            report.push(
                number,
                ScriptWarningCode::UnclosedQuote,
                "string literal is not closed on this line".to_owned(),
            );
        }
        if self.language == ScriptLanguage::Shell && self.heredoc.is_none() {
            self.note_heredoc(&code, number);
        }
        code
    }

    /// Consume one character of a string literal, honoring the escape rules of the language.
    fn string_char(
        &self,
        code: &mut String,
        chars: &[char],
        index: usize,
        quote: &mut Option<char>,
        open: char,
    ) -> usize {
        let current = chars[index];
        let escapes = self.language != ScriptLanguage::Shell || open == '"';
        if current == '\\' && escapes {
            code.extend(&chars[index..(index + 2).min(chars.len())]);
            return index + 2;
        }
        if current == open {
            *quote = None;
        }
        code.push(current);
        index + 1
    }

    /// Open a construct that may span lines at `index` (a block comment, a template literal, or
    /// a triple-quoted string); returns the index to resume at, or `None` when `current` does
    /// not open one. A construct still open at the end of the line remembers `number`.
    fn open_multiline(
        &mut self,
        chars: &[char],
        index: usize,
        current: char,
        number: usize,
    ) -> Option<usize> {
        let javascript = self.language == ScriptLanguage::JavaScript;
        if javascript && current == '/' && next_is(chars, index, '*') {
            return Some(if let Some(end) = find_after(chars, index + 2, "*/") {
                end + 2
            } else {
                self.block_comment = Some(number);
                chars.len()
            });
        }
        if javascript && current == '`' {
            return Some(if let Some(end) = find_after(chars, index + 1, "`") {
                end + 1
            } else {
                self.template = Some(number);
                chars.len()
            });
        }
        let triple = self.language == ScriptLanguage::Python
            && matches!(current, '"' | '\'')
            && next_is(chars, index, current)
            && next_is(chars, index + 1, current);
        if !triple {
            return None;
        }
        let needle = if current == '"' { "\"\"\"" } else { "'''" };
        Some(if let Some(end) = find_after(chars, index + 3, needle) {
            end + 3
        } else {
            self.triple = Some((current, number));
            chars.len()
        })
    }

    /// Track one delimiter outside strings and comments.
    fn delimiter(&mut self, current: char, number: usize, report: &mut ScriptSyntaxReport) {
        if closer_for(current).is_some() {
            self.stack.push((current, number));
        } else if opener_for(current).is_some() {
            self.close(current, number, report);
        }
    }

    fn close(&mut self, closer: char, number: usize, report: &mut ScriptSyntaxReport) {
        match self.stack.pop() {
            Some((opener, _)) if opener_for(closer) == Some(opener) => {}
            Some((opener, _)) => report.push(
                number,
                ScriptWarningCode::MismatchedDelimiter,
                format!("closing '{closer}' does not match the open '{opener}'"),
            ),
            None => report.push(
                number,
                ScriptWarningCode::MismatchedDelimiter,
                format!("closing '{closer}' has no matching opener"),
            ),
        }
    }

    fn is_comment_start(&self, chars: &[char], index: usize) -> bool {
        if self.language == ScriptLanguage::JavaScript {
            return chars[index] == '/' && next_is(chars, index, '/');
        }
        chars[index] == '#'
    }

    /// Remember a heredoc opened on `number`, so its body is not scanned as code and a missing
    /// terminator is reported where the heredoc starts.
    fn note_heredoc(&mut self, code: &str, number: usize) {
        let Some(start) = code.find("<<") else {
            return;
        };
        let after = code[start + 2..]
            .strip_prefix('-')
            .unwrap_or(&code[start + 2..])
            .trim_start()
            .strip_prefix(['\'', '"'])
            .unwrap_or_default();
        let tag: String = after
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        // A heredoc terminator starts with a letter or underscore; `x << 2` is a bit shift.
        let starts_terminator = tag
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphabetic() || c == '_');
        if starts_terminator {
            self.heredoc = Some((tag, number));
        }
    }

    fn check_unexpected_indent(
        &self,
        number: usize,
        indent: usize,
        code: &str,
        report: &mut ScriptSyntaxReport,
    ) {
        if indent <= self.previous_indent || !self.stack.is_empty() || code.trim().is_empty() {
            return;
        }
        let Some(previous) = self
            .previous_code
            .as_deref()
            .and_then(|code| code.chars().next_back())
        else {
            return;
        };
        if CONTINUATION_CHARS.contains(&previous) {
            return;
        }
        let last_word: String = self
            .previous_code
            .as_deref()
            .unwrap_or_default()
            .rsplit(|c: char| !(c.is_alphanumeric() || c == '_'))
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase();
        if CONTINUATION_KEYWORDS.contains(&last_word.as_str()) {
            return;
        }
        report.push(
            number,
            ScriptWarningCode::UnexpectedIndent,
            "line is indented after a statement that already ended".to_owned(),
        );
    }

    fn finish(&mut self, report: &mut ScriptSyntaxReport) {
        let mut reported = BTreeSet::new();
        for &(opener, line) in self.stack.iter().rev() {
            if reported.insert((line, opener)) {
                report.push(
                    line,
                    unclosed_code(opener),
                    format!("'{opener}' is opened here and never closed"),
                );
            }
        }
        // A multi-line construct that is still open swallowed every line after the one that
        // opened it, so its closing delimiter was never seen again: report it there.
        if let Some(line) = self.block_comment {
            report.push(
                line,
                ScriptWarningCode::UnclosedBlockComment,
                "block comment is opened here and never closed".to_owned(),
            );
        }
        if let Some((quote, line)) = self.triple {
            let open = quote.to_string().repeat(3);
            report.push(
                line,
                ScriptWarningCode::UnclosedTripleQuote,
                format!("triple-quoted string '{open}' is opened here and never closed"),
            );
        }
        if let Some(line) = self.template {
            report.push(
                line,
                ScriptWarningCode::UnclosedTemplateLiteral,
                "template literal is opened here and never closed".to_owned(),
            );
        }
        if let Some((tag, line)) = &self.heredoc {
            report.push(
                *line,
                ScriptWarningCode::UnclosedHeredoc,
                format!("heredoc '{tag}' is opened here and never terminated"),
            );
        }
    }
}

fn next_is(chars: &[char], index: usize, expected: char) -> bool {
    chars.get(index + 1) == Some(&expected)
}

fn find_after(chars: &[char], from: usize, needle: &str) -> Option<usize> {
    let needle: Vec<char> = needle.chars().collect();
    if needle.is_empty() || from > chars.len().saturating_sub(needle.len()) {
        return None;
    }
    (from..=chars.len() - needle.len())
        .find(|&start| chars[start..start + needle.len()] == needle[..])
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        HELPER_DIR, MAX_HELPER_SCRIPT_BYTES, ScriptLanguage, ScriptSyntaxReport, ScriptWarningCode,
        lint_helper_script, script_language,
    };

    fn codes(report: &ScriptSyntaxReport) -> Vec<ScriptWarningCode> {
        report.warnings.iter().map(|warning| warning.code).collect()
    }

    fn lines(report: &ScriptSyntaxReport) -> Vec<usize> {
        report.warnings.iter().map(|warning| warning.line).collect()
    }

    #[test]
    fn a_clean_python_helper_produces_no_warnings() {
        let script = r#"#!/usr/bin/env python3
"""Fetch a thing (or two) [safely]."""
import os  # (comment with an unbalanced bracket

def run(path):
    text = "it's a string with a ) inside"
    return [os.path.join(path, name) for name in os.listdir(path)]

run(".")
"#;
        let report = lint_helper_script("scripts/run.py", script.as_bytes());
        assert_eq!(report, ScriptSyntaxReport::default());
        assert!(report.is_clean());
        assert_eq!(report.render_syntax_error("scripts/run.py"), None);
    }

    #[test]
    fn a_clean_shell_helper_with_a_heredoc_produces_no_warnings() {
        let script = r#"#!/usr/bin/env bash
set -euo pipefail  # strict mode
if [[ -d "${HOME}" ]]; then
  cat <<'EOF'
not code: an unbalanced ( bracket and 'quote
EOF
  printf '%s\n' "ok"
fi
"#;
        let report = lint_helper_script("scripts/deploy.sh", script.as_bytes());
        assert_eq!(report, ScriptSyntaxReport::default(), "{report:?}");
    }

    #[test]
    fn a_clean_javascript_helper_with_a_template_literal_produces_no_warnings() {
        let script = r"// helper
/* block comment with an unbalanced { */
export function greet(name) {
  return `hello ${name} (yes)
second line of the template`;
}
";
        let report = lint_helper_script("scripts/greet.ts", script.as_bytes());
        assert_eq!(report, ScriptSyntaxReport::default(), "{report:?}");
    }

    #[test]
    fn an_unclosed_delimiter_is_reported_at_the_line_that_opened_it() {
        let paren = lint_helper_script("scripts/r.py", b"def f():\n    return (1\n");
        assert_eq!(codes(&paren), [ScriptWarningCode::UnclosedParen]);
        assert_eq!(lines(&paren), [2]);

        let brace = lint_helper_script("scripts/a.js", b"function f() {\n  return 1;\n");
        assert_eq!(codes(&brace), [ScriptWarningCode::UnclosedBrace]);
        assert_eq!(lines(&brace), [1]);

        let bracket = lint_helper_script("scripts/a.js", b"const xs = [1, 2;\n");
        assert_eq!(codes(&bracket), [ScriptWarningCode::UnclosedBracket]);
        assert_eq!(lines(&bracket), [1]);

        let mismatched = lint_helper_script("scripts/a.js", b"f([1, 2));\n");
        assert_eq!(codes(&mismatched), [ScriptWarningCode::MismatchedDelimiter]);
        assert_eq!(lines(&mismatched), [1]);
    }

    #[test]
    fn an_unclosed_quote_is_reported_on_its_line() {
        let report = lint_helper_script("scripts/r.py", b"x = 1\nmsg = 'hello\n");
        assert_eq!(codes(&report), [ScriptWarningCode::UnclosedQuote]);
        assert_eq!(lines(&report), [2]);
        let nested = lint_helper_script("scripts/r.py", b"x = 1\nprint('hello)\n");
        assert_eq!(
            codes(&nested),
            [
                ScriptWarningCode::UnclosedQuote,
                ScriptWarningCode::UnclosedParen,
            ]
        );
        assert_eq!(lines(&nested), [2, 2]);
        // A string that carries the other quote kind, or an escaped quote, is closed.
        let fine = lint_helper_script(
            "scripts/r.py",
            b"a = \"it's fine\"\nb = 'say \"hi\"'\nc = 'it\\'s fine'\n",
        );
        assert!(fine.is_clean(), "{fine:?}");
    }

    #[test]
    fn an_unterminated_multi_line_construct_is_reported_where_it_opens() {
        // Regression: a construct left open was silent. Every line after it was read as text,
        // so a broken helper saved with an unclosed string, comment, or heredoc looked clean.
        for (quote, source) in [
            (
                "\"\"\"",
                "import os\n\nx = \"\"\"unterminated\nstill inside\n",
            ),
            ("'''", "import os\n\nx = '''unterminated\nstill inside\n"),
        ] {
            let report = lint_helper_script("scripts/r.py", source.as_bytes());
            assert_eq!(codes(&report), [ScriptWarningCode::UnclosedTripleQuote]);
            assert_eq!(lines(&report), [3], "the line that opened it");
            assert!(
                report.warnings[0].message.contains(quote),
                "{}",
                report.warnings[0].message
            );
            let advisory = report
                .render_syntax_error("scripts/r.py")
                .expect("an unclosed string renders an advisory");
            assert!(advisory.contains("unclosed_triple_quote"));
            assert!(advisory.contains("line 3: triple-quoted string"));
        }

        let template = lint_helper_script(
            "scripts/a.js",
            b"const a = 1;\nconst s = `unterminated\nstill inside\n",
        );
        assert_eq!(
            codes(&template),
            [ScriptWarningCode::UnclosedTemplateLiteral]
        );
        assert_eq!(lines(&template), [2]);
        let comment = lint_helper_script("scripts/a.js", b"// fine\n/* never closed\n");
        assert_eq!(codes(&comment), [ScriptWarningCode::UnclosedBlockComment]);
        assert_eq!(lines(&comment), [2]);

        let heredoc = lint_helper_script(
            "scripts/run.sh",
            b"#!/bin/sh\ncat <<'EOF'\nnot code: an unbalanced ( bracket\nEOF2\n",
        );
        assert_eq!(codes(&heredoc), [ScriptWarningCode::UnclosedHeredoc]);
        assert_eq!(lines(&heredoc), [2]);
        assert!(heredoc.warnings[0].message.contains("EOF"));
    }

    #[test]
    fn an_open_construct_and_the_delimiters_around_it_are_both_reported() {
        let report = lint_helper_script("scripts/r.py", b"def f(:\n    return (\"\"\"abc\n");
        assert_eq!(
            codes(&report),
            [
                ScriptWarningCode::UnclosedParen,
                ScriptWarningCode::UnclosedParen,
                ScriptWarningCode::UnclosedTripleQuote,
            ]
        );
        assert_eq!(lines(&report), [1, 2, 2]);
        // The same construct, closed on a later line, is clean and its body is never scanned.
        let closed = lint_helper_script(
            "scripts/r.py",
            b"def f():\n    return (\"\"\"a string with ( and )\n    still the string\"\"\"\n    )\n",
        );
        assert!(closed.is_clean(), "{closed:?}");
    }

    #[test]
    fn nul_bytes_empty_files_and_invalid_utf8_are_reported() {
        let nul = lint_helper_script("scripts/r.py", b"x = 1\ny = \0 2\n");
        assert_eq!(codes(&nul), [ScriptWarningCode::NulByte]);
        assert_eq!(lines(&nul), [2]);

        for empty in ["", "   \n\t\n", "\n"] {
            let report = lint_helper_script("scripts/r.py", empty.as_bytes());
            assert_eq!(codes(&report), [ScriptWarningCode::EmptyFile]);
            assert_eq!(lines(&report), [1]);
        }

        let invalid = b"x = 1\ny = \xff\xfe\n";
        let report = lint_helper_script("scripts/r.py", invalid);
        assert_eq!(codes(&report), [ScriptWarningCode::NotUtf8]);
        assert_eq!(lines(&report), [2]);
    }

    #[test]
    fn only_helper_scripts_are_checked() {
        // A template may hold placeholders that are not meant to parse.
        let template = lint_helper_script("templates/t.py", b"x = {{ value }}}\n");
        assert!(template.is_clean());
        assert_eq!(script_language("templates/t.py"), None);
        assert_eq!(script_language("references/notes.py"), None);
        assert_eq!(script_language("SKILL.md"), None);
        assert_eq!(script_language("scripts"), None);
        assert_eq!(script_language("scripts/run.txt"), None);
        assert_eq!(
            script_language("scripts/run.py"),
            Some(ScriptLanguage::Python)
        );
        assert_eq!(
            script_language("scripts/sub/run.PY"),
            Some(ScriptLanguage::Python)
        );
        assert_eq!(
            script_language("scripts/run.sh"),
            Some(ScriptLanguage::Shell)
        );
        assert_eq!(
            script_language("scripts\\run.js"),
            Some(ScriptLanguage::JavaScript)
        );
        assert_eq!(
            script_language("scripts/run.rb"),
            Some(ScriptLanguage::Ruby)
        );
        assert_eq!(HELPER_DIR, "scripts");
    }

    #[test]
    fn a_too_large_file_is_reported_and_not_scanned() {
        let content = vec![b'a'; MAX_HELPER_SCRIPT_BYTES + 1];
        let report = lint_helper_script("scripts/big.py", &content);
        assert_eq!(codes(&report), [ScriptWarningCode::TooLarge]);
        assert_eq!(lines(&report), [1]);
    }

    #[test]
    fn malformed_indentation_is_reported_without_blocking_the_save() {
        let mixed = lint_helper_script("scripts/r.py", b"def f():\n    return 1\n\treturn 2\n");
        assert_eq!(codes(&mixed), [ScriptWarningCode::MixedIndentation]);
        assert_eq!(lines(&mixed), [3]);

        let unexpected = lint_helper_script("scripts/r.py", b"x = 1\n    y = 2\n");
        assert_eq!(codes(&unexpected), [ScriptWarningCode::UnexpectedIndent]);
        assert_eq!(lines(&unexpected), [2]);

        // Indentation after a block header or inside brackets is legitimate.
        let fine = lint_helper_script(
            "scripts/r.py",
            b"def f():\n    return 1\n\nx = [\n    1,\n]\nif x:\n    pass\n",
        );
        assert!(fine.is_clean(), "{fine:?}");
    }

    #[test]
    fn the_report_is_advisory_and_renders_the_findings() {
        let broken = "x = 1\ny = (2\n";
        let report = lint_helper_script("scripts/r.py", broken.as_bytes());
        let text = report
            .render_syntax_error("scripts/r.py")
            .expect("a broken script renders an advisory");
        assert!(text.starts_with("scripts/r.py was saved, but it has a syntax problem"));
        assert!(text.contains("line 2: '(' is opened here and never closed"));
        assert!(text.contains("skill_manage(action='patch')"));
        assert!(!text.contains('\n'));
        // The check never fails: the write stands and the advisory rides on the result.
        assert!(!lint_helper_script("scripts/r.py", b"").is_clean());
    }
}
