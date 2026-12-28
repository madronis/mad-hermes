//! Streaming fence state for a reply in flight and wrap-trim copy boundaries.
//!
//! While a reply streams, the TUI splits it into settled blocks at blank lines
//! outside code fences. The scanner must open and close fences by the same rule
//! the renderer applies, or a streamed reply renders differently from the
//! finished one: only a bare marker of the opener's character, at least as long
//! as the opener, closes a fence. A ````-fenced markdown example holding a
//! ```` ```bash ```` block therefore stays whole instead of committing a block
//! in the middle of the fence.
//!
//! The second half records what word wrap-trim removed from the screen: the
//! separator space at a soft-wrap boundary. The drag-copy path reads that mark
//! and re-inserts exactly those spaces, so a copied paragraph round-trips to
//! its source while a hard mid-word split stays glued.

#![forbid(unsafe_code)]

use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// The unclosed code fence at the scan position.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenFence {
    /// Fence marker: a backtick or a tilde.
    pub marker: char,
    /// Length of the opening run; a closer must be at least this long.
    pub len: usize,
}

/// The fence a line opens, by the renderer's own opener rule: leading
/// whitespace, then a run of at least three backticks or tildes.
#[must_use]
pub fn fence_opener(line: &str) -> Option<OpenFence> {
    let rest = line.trim_start();
    let marker = rest.chars().next()?;
    if !matches!(marker, '`' | '~') {
        return None;
    }
    let len = rest.chars().take_while(|ch| *ch == marker).count();
    (len >= 3).then_some(OpenFence { marker, len })
}

/// The bare closing run a line holds, by the renderer's own closer rule:
/// whitespace, a run of at least three markers, and nothing but whitespace.
#[must_use]
fn bare_closer(line: &str) -> Option<OpenFence> {
    let rest = line.trim();
    let closer = fence_opener(rest)?;
    (closer.len == rest.chars().count()).then_some(closer)
}

/// A streaming scanner's code-fence state: the fence left open at the scan
/// position, or nothing outside one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamingFence(Option<OpenFence>);

impl StreamingFence {
    /// True while a code fence is open, so a blank line does not commit a block.
    #[must_use]
    pub const fn is_open(&self) -> bool {
        self.0.is_some()
    }

    /// The open fence at the scan position, if any.
    #[must_use]
    pub const fn open(&self) -> Option<OpenFence> {
        self.0
    }

    /// Fold one complete line into the state.
    ///
    /// Inside a fence, only a bare marker of the opener's character at least as
    /// long as the opener closes it. Outside, an opener line opens one.
    pub fn apply_line(&mut self, line: &str) {
        match self.0 {
            Some(fence) => {
                let closed = bare_closer(line)
                    .is_some_and(|close| close.marker == fence.marker && close.len >= fence.len);
                if closed {
                    self.0 = None;
                }
            }
            None => self.0 = fence_opener(line),
        }
    }
}

/// Incremental scanner for a reply in flight.
///
/// [`StreamScan::advance`] consumes each newly arrived complete line and
/// commits a settled block at every blank line outside a fence and a math
/// block. Only newline-terminated lines are scanned: a partial trailing line
/// may yet become a fence opener and stays in the tail.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StreamScan {
    /// Settled top-level blocks, in order.
    pub blocks: Vec<String>,
    fence: StreamingFence,
    math_opener: Option<&'static str>,
    scanned: String,
    settled_len: usize,
}

impl StreamScan {
    /// An empty scanner.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The open fence at the scan position, if any.
    #[must_use]
    pub const fn fence(&self) -> Option<OpenFence> {
        self.fence.open()
    }

    /// The unsettled tail after the last committed block.
    #[must_use]
    pub fn tail<'a>(&self, text: &'a str) -> &'a str {
        text.get(self.settled_len..).unwrap_or_default()
    }

    /// Consume the complete lines of `text` not scanned before.
    ///
    /// `text` must start with the text already scanned (the caller resets the
    /// scanner otherwise). Whitespace-only runs stay with the next block and
    /// are never committed as empty blocks.
    pub fn advance(&mut self, text: &str) {
        let start = self.scanned.len();
        let mut index = start;
        while index < text.len() {
            let Some(newline) = text[index..].find('\n').map(|at| index + at) else {
                break;
            };
            if newline == index {
                if index > 0 && !self.fence.is_open() && self.math_opener.is_none() {
                    let block = &text[self.settled_len..=newline];
                    if block.chars().any(|ch| !ch.is_whitespace()) {
                        self.blocks.push(block.to_owned());
                        self.settled_len = newline + 1;
                    }
                }
            } else {
                self.apply_line(text[index..newline].trim());
            }
            index = newline + 1;
        }
        if index > start {
            self.scanned.push_str(&text[start..index]);
        }
    }

    fn apply_line(&mut self, line: &str) {
        self.fence.apply_line(line);
        if self.fence.is_open() {
            return;
        }
        let chars = line.chars().count();
        match self.math_opener {
            None if line.starts_with("$$") && !(chars >= 4 && line.ends_with("$$")) => {
                self.math_opener = Some("$$");
            }
            None if line.starts_with("\\[") && !line.ends_with("\\]") => {
                self.math_opener = Some("\\[");
            }
            Some("$$") if line.ends_with("$$") => self.math_opener = None,
            Some("\\[") if line.ends_with("\\]") => self.math_opener = None,
            Some(_) | None => {}
        }
    }
}

/// How the newline before a wrapped output row was produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrapMark {
    /// A hard break: the source has a newline here, or the row is the first.
    HardBreak,
    /// A soft continuation: word wrap inserted the newline and removed nothing.
    Continuation,
    /// A soft continuation whose separator space wrap-trim dropped.
    TrimmedBoundary,
}

impl WrapMark {
    /// The value stored beside a screen row: `0` for a hard break, the previous
    /// row's content end for a continuation, and the negation of that end when
    /// the separator space was dropped (never `-0`, which reads as a break).
    #[must_use]
    pub fn stored(self, previous_content_end: usize) -> i64 {
        let end = i64::try_from(previous_content_end).unwrap_or(i64::MAX);
        match self {
            Self::HardBreak => 0,
            Self::Continuation => end,
            Self::TrimmedBoundary => -end.max(1),
        }
    }
}

/// One wrapped text: its screen lines and, per boundary, whether wrap-trim
/// dropped the separator space there.
///
/// `trimmed[i]` belongs to the newline before line `i + 1`; a hard mid-word
/// split and a source newline record `false`, so a copier keeps them glued.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WrapEntry {
    /// The wrapped text, one screen line per line.
    pub text: String,
    /// Per-boundary flags, aligned with the line breaks of [`WrapEntry::text`].
    pub trimmed: Vec<bool>,
}

/// The word-wrap modes whose boundaries a copier must tell apart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WrapMode {
    /// Plain word wrap: nothing is removed at a soft boundary.
    Wrap,
    /// Word wrap that drops the single separator space at a soft boundary.
    WrapTrim,
}

fn char_width(ch: char) -> usize {
    ch.width().unwrap_or(0)
}

/// The longest leading run of `text` whose display width fits `limit`, holding
/// at least one character; return it and the rest.
#[must_use]
fn split_by_width(text: &str, limit: usize) -> (&str, &str) {
    let mut width = 0_usize;
    let mut end = text.len();
    for (offset, ch) in text.char_indices() {
        let next = width + char_width(ch);
        if offset > 0 && next > limit {
            end = offset;
            break;
        }
        width = next;
    }
    (&text[..end], &text[end..])
}

/// Append one word or whitespace run to the piece being built, cutting the
/// piece before it when it does not fit and hard-splitting a run wider than
/// the whole width.
fn push_chunk(
    chunk: &str,
    current: &mut String,
    width: &mut usize,
    pieces: &mut Vec<String>,
    max_width: usize,
) {
    if chunk.is_empty() {
        return;
    }
    if *width + chunk.width() > max_width && *width > 0 {
        pieces.push(std::mem::take(current));
        *width = 0;
    }
    let mut rest = chunk;
    while rest.width() > max_width {
        let (head, tail) = split_by_width(rest, max_width);
        pieces.push(head.to_owned());
        rest = tail;
    }
    current.push_str(rest);
    *width += rest.width();
}

/// Word-wrap one source line at `max_width` display columns.
///
/// Words and whitespace runs are packed greedily; a token wider than the whole
/// width is hard-split, so nothing is dropped.
#[must_use]
pub fn wrap_words(line: &str, max_width: usize) -> Vec<String> {
    let max_width = max_width.max(1);
    let mut pieces: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut width = 0_usize;
    let mut chunk = String::new();
    for ch in line.chars() {
        let whitespace = ch.is_whitespace();
        let switches = chunk.chars().last().is_some_and(char::is_whitespace) != whitespace;
        if switches && !chunk.is_empty() {
            push_chunk(&chunk, &mut current, &mut width, &mut pieces, max_width);
            chunk.clear();
        }
        chunk.push(ch);
    }
    push_chunk(&chunk, &mut current, &mut width, &mut pieces, max_width);
    if !current.is_empty() || pieces.is_empty() {
        pieces.push(current);
    }
    pieces
}

/// Drop the single separator space at each soft boundary of already wrapped
/// `pieces`, recording where one was dropped. The decisions run in order on
/// the pieces as they stand, as the upstream loop does.
fn trim_wrap_pieces(mut pieces: Vec<String>) -> WrapEntry {
    let mut trimmed: Vec<bool> = Vec::new();
    let mut index = 0_usize;
    while index + 1 < pieces.len() {
        let trailing = pieces[index].ends_with(char::is_whitespace);
        let leading = !trailing && pieces[index + 1].starts_with(char::is_whitespace);
        if trailing {
            pieces[index].pop();
        } else if leading {
            pieces[index + 1].remove(0);
        }
        trimmed.push(trailing || leading);
        index += 1;
    }
    WrapEntry {
        text: pieces.join("\n"),
        trimmed,
    }
}

/// Wrap `text` at `max_width` and report, per boundary, whether the mode
/// dropped the separator space there.
#[must_use]
pub fn wrap_text_with_trim(text: &str, max_width: usize, mode: WrapMode) -> WrapEntry {
    let max_width = max_width.max(1);
    let mut out: Vec<String> = Vec::new();
    let mut trimmed: Vec<bool> = Vec::new();
    for line in text.split('\n') {
        if !out.is_empty() {
            // A hard source newline is never a trimmed soft boundary.
            trimmed.push(false);
        }
        let pieces = wrap_words(line, max_width);
        match mode {
            WrapMode::Wrap => {
                out.push(pieces.join("\n"));
                trimmed.resize(trimmed.len() + pieces.len().saturating_sub(1), false);
            }
            WrapMode::WrapTrim => {
                let entry = trim_wrap_pieces(pieces);
                out.push(entry.text);
                trimmed.extend(entry.trimmed);
            }
        }
    }
    WrapEntry {
        text: out.join("\n"),
        trimmed,
    }
}

/// Extract the selected text of one screen row.
///
/// When the next row continues this one as a soft wrap (its stored mark is
/// nonzero), the row is read only up to its content end, the mark's absolute
/// value, so the word separator survives the join. Otherwise trailing
/// whitespace is trimmed. Columns are character positions in `row`.
#[must_use]
pub fn extract_row_text(row: &str, col_start: usize, col_end: usize, next_row_mark: i64) -> String {
    let last_col = if next_row_mark == 0 {
        col_end
    } else {
        let content_end = usize::try_from(next_row_mark.unsigned_abs()).unwrap_or(usize::MAX);
        col_end.min(content_end.saturating_sub(1))
    };
    let line: String = row
        .chars()
        .skip(col_start)
        .take(last_col.saturating_sub(col_start) + 1)
        .collect();
    if next_row_mark == 0 {
        line.trim_end().to_owned()
    } else {
        line
    }
}

/// Join one extracted row onto the accumulated logical lines.
///
/// A nonzero `stored_mark` concatenates the row onto the previous line: a
/// negative mark (wrap-trim dropped the boundary space) gets exactly one space
/// back, and only when selected content sits on both sides of the boundary,
/// so a drag that starts in the padding after a wrapped row adds no leading
/// space. A zero mark starts a new logical line.
pub fn join_rows(lines: &mut Vec<String>, text: &str, stored_mark: i64) {
    if stored_mark == 0 || lines.is_empty() {
        lines.push(text.to_owned());
        return;
    }
    let last = lines.len() - 1;
    let separator = if stored_mark < 0 && !lines[last].is_empty() && !text.is_empty() {
        " "
    } else {
        ""
    };
    lines[last].push_str(separator);
    lines[last].push_str(text);
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{
        OpenFence, StreamScan, StreamingFence, WrapEntry, WrapMark, WrapMode, extract_row_text,
        fence_opener, join_rows, wrap_text_with_trim,
    };

    #[test]
    fn never_splits_inside_a_fence_the_renderer_still_treats_as_open() {
        let cases = [
            (
                "Example:\n\n````markdown\n# Setup\n\n```bash\nnpm install\n\nnpm test\n```\n\nDone.\n````\n\nAfter the example.\n\n",
                "````markdown\n# Setup\n\n```bash\nnpm install\n\nnpm test\n```\n\nDone.\n````\n\n",
            ),
            (
                "~~~\n```\ninside tilde fence\n\nstill inside\n~~~\n\nprose after\n\n",
                "~~~\n```\ninside tilde fence\n\nstill inside\n~~~\n\n",
            ),
            (
                "```text\nfirst\n```python\n\nstill text\n```\n\nprose after\n\n",
                "```text\nfirst\n```python\n\nstill text\n```\n\n",
            ),
        ];
        for (text, fenced) in cases {
            let mut scan = StreamScan::new();
            scan.advance(text);
            assert_eq!(scan.fence(), None, "{text}");
            assert_eq!(scan.tail(text), "");
            assert!(
                scan.blocks.iter().any(|block| block.as_str() == fenced),
                "{:?}",
                scan.blocks
            );
        }
        assert_eq!(
            fence_opener("  ```python"),
            Some(OpenFence {
                marker: '`',
                len: 3
            })
        );
        assert_eq!(fence_opener("``pip install``"), None);
        assert_eq!(fence_opener("text ~~~"), None);
    }

    #[test]
    fn incremental_scan_commits_blocks_only_outside_a_fence() {
        let mut scan = StreamScan::new();
        scan.advance("para\n\n``");
        assert_eq!(scan.blocks, ["para\n\n"]);
        assert_eq!(scan.fence(), None);
        scan.advance("para\n\n```ts\ncode\n\nstill code");
        assert_eq!(scan.blocks, ["para\n\n"]);
        assert!(scan.fence().is_some());
        scan.advance("para\n\n```ts\ncode\n\nstill code\n```\n\nafter\n\n");
        assert_eq!(
            scan.blocks,
            [
                "para\n\n",
                "```ts\ncode\n\nstill code\n```\n\n",
                "after\n\n"
            ]
        );
        assert_eq!(scan.fence(), None);
        scan.advance("para\n\n```ts\ncode\n\nstill code\n```\n\nafter\n\n");
        assert_eq!(scan.blocks.len(), 3, "a repeated call is a no-op");
    }

    #[test]
    fn a_bare_closer_of_the_openers_character_closes_the_fence() {
        let mut fence = StreamingFence::default();
        fence.apply_line("~~~");
        assert!(fence.is_open());
        for line in ["```", "``````", " ~~~ more"] {
            fence.apply_line(line);
            assert!(fence.is_open(), "{line}");
        }
        fence.apply_line("  ~~~  ");
        assert!(!fence.is_open());
        let mut math = StreamScan::new();
        math.advance("text\n\n$$\nx = 1\n\nstill math\n$$\n\nafter\n\n");
        assert_eq!(
            math.blocks,
            ["text\n\n", "$$\nx = 1\n\nstill math\n$$\n\n", "after\n\n"]
        );
    }

    #[test]
    fn wrap_trim_flags_only_the_dropped_separator_space() {
        assert_eq!(
            wrap_text_with_trim("Let me", 5, WrapMode::WrapTrim),
            WrapEntry {
                text: "Let\nme".to_owned(),
                trimmed: vec![true]
            }
        );
        assert_eq!(
            wrap_text_with_trim("foo  bar", 5, WrapMode::WrapTrim),
            WrapEntry {
                text: "foo \nbar".to_owned(),
                trimmed: vec![true]
            }
        );
        let split = wrap_text_with_trim("abcdefghij", 7, WrapMode::WrapTrim);
        assert_eq!(split.trimmed, [false]);
        assert_eq!(split.text.replace('\n', ""), "abcdefghij");
        assert_eq!(
            wrap_text_with_trim("Let me", 5, WrapMode::Wrap).trimmed,
            [false]
        );
        assert_eq!(
            wrap_text_with_trim("Let me\nab cde", 5, WrapMode::WrapTrim),
            WrapEntry {
                text: "Let\nme\nab\ncde".to_owned(),
                trimmed: vec![true, false, true]
            }
        );
    }

    /// Copy the rows of a wrap-trim paragraph from `first_row` on, the way a
    /// drag-copy reads painted rows and their stored wrap marks.
    fn drag_copy(source: &str, wrap_width: usize, first_row: usize) -> String {
        let entry = wrap_text_with_trim(source, wrap_width, WrapMode::WrapTrim);
        let rows: Vec<&str> = entry.text.split('\n').collect();
        let mut marks: Vec<i64> = vec![0];
        for (index, &dropped) in entry.trimmed.iter().enumerate() {
            let mark = if dropped {
                WrapMark::TrimmedBoundary
            } else {
                WrapMark::Continuation
            };
            marks.push(mark.stored(rows[index].chars().count()));
        }
        let mut lines: Vec<String> = Vec::new();
        for index in first_row..rows.len() {
            let next_mark = marks.get(index + 1).copied().unwrap_or(0);
            let row = extract_row_text(rows[index], 0, wrap_width - 1, next_mark);
            let mark = if lines.is_empty() { 0 } else { marks[index] };
            join_rows(&mut lines, &row, mark);
        }
        lines.join("\n")
    }

    #[test]
    fn wrap_trim_drag_copy_round_trips_the_source() {
        assert_eq!(drag_copy("alpha beta", 7, 0), "alpha beta");
        assert_eq!(
            drag_copy("lorem ipsum dolor sit amet", 10, 0),
            "lorem ipsum dolor sit amet"
        );
        assert_eq!(drag_copy("abcdefghij", 7, 0), "abcdefghij");
    }

    #[test]
    fn a_drag_starting_in_the_padding_adds_no_leading_space() {
        assert_eq!(drag_copy("lorem ipsum dolor", 12, 1), "dolor");
        assert_eq!(WrapMark::TrimmedBoundary.stored(0), -1);
        assert_eq!(WrapMark::TrimmedBoundary.stored(5), -5);
        assert_eq!(WrapMark::Continuation.stored(5), 5);
        assert_eq!(WrapMark::HardBreak.stored(9), 0);
        let mut empty: Vec<String> = Vec::new();
        join_rows(&mut empty, "x", -3);
        assert_eq!(empty, ["x"]);
    }
}
