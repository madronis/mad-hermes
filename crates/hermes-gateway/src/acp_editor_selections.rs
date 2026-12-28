//! ACP editor selections and resident session boundaries.
//!
//! An editor sends a selection as a file URI with a line fragment such as
//! `file:///a.py#L15:21`, `#L15-L21`, or `#L15`. The saved file is clipped to
//! that one-based inclusive range and labelled with the total line count. An
//! out-of-range fragment keeps the whole file and says how many lines exist.
//!
//! The editor may also send its buffer through an embedded resource. That text
//! always wins, and its note says whether it still lies within the saved file.
//! A selection that starts or ends mid-line, or spans a blank line, counts as
//! saved when its text is contained in the saved lines. Unsaved edits and
//! untitled buffers are called out so a model never assumes a later file read
//! returns the same text.
//!
//! [`ResidentReuseBoundary`] captures the other half of the ACP lifecycle: a
//! resident process may be reused only within the same client, Hermes profile,
//! gateway session, workspace, CLI mode, and model.

#![forbid(unsafe_code)]

/// A one-based inclusive line range.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LineRange {
    start: usize,
    end: usize,
}

impl LineRange {
    /// Build a range when `start` is at least one and no greater than `end`.
    #[must_use]
    pub const fn new(start: usize, end: usize) -> Option<Self> {
        if start == 0 || start > end {
            return None;
        }
        Some(Self { start, end })
    }

    /// The first selected line, one-based.
    #[must_use]
    pub const fn start(self) -> usize {
        self.start
    }

    /// The last selected line, one-based and inclusive.
    #[must_use]
    pub const fn end(self) -> usize {
        self.end
    }

    /// A compact label such as `line 4` or `lines 2-3`.
    #[must_use]
    pub fn label(self) -> String {
        let (start, end) = (self.start, self.end);
        if start == end {
            format!("line {start}")
        } else {
            format!("lines {start}-{end}")
        }
    }
}

/// Parse the line fragment of an editor URI.
///
/// Accepted spellings are `#L15:21`, `#L15-L21`, `#L15-21`, `#L15`, and their
/// forms without the `L`. The fragment must be the last component of the URI.
/// Zero, reversed, overflowing, or trailing components return `None`.
#[must_use]
pub fn parse_line_range(uri: &str) -> Option<LineRange> {
    let (_, fragment) = uri.split_once('#')?;
    parse_fragment(fragment)
}

fn parse_fragment(fragment: &str) -> Option<LineRange> {
    let bytes = fragment.as_bytes();
    let mut index = 0;
    if bytes
        .first()
        .is_some_and(|byte| matches!(*byte, b'L' | b'l'))
    {
        index = 1;
    }
    let (start, next) = parse_decimal(bytes, index)?;
    index = next;
    let end = if index == bytes.len() {
        start
    } else {
        let separator = *bytes.get(index)?;
        if separator != b':' && separator != b'-' {
            return None;
        }
        index += 1;
        if bytes
            .get(index)
            .is_some_and(|byte| matches!(*byte, b'L' | b'l'))
        {
            index += 1;
        }
        let (end, next) = parse_decimal(bytes, index)?;
        index = next;
        end
    };
    if index != bytes.len() {
        return None;
    }
    LineRange::new(start, end)
}

fn parse_decimal(bytes: &[u8], mut index: usize) -> Option<(usize, usize)> {
    let start = index;
    let mut value = 0_usize;
    while let Some(byte) = bytes.get(index) {
        if !byte.is_ascii_digit() {
            break;
        }
        value = value
            .checked_mul(10)?
            .checked_add(usize::from(*byte - b'0'))?;
        index += 1;
    }
    (index > start).then_some((value, index))
}

/// A saved file clipped to an editor's line range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClippedSelection {
    /// The selected lines, with their original line endings.
    pub body: String,
    /// Provenance ending in the file's total line count.
    pub note: String,
}

/// Clip saved text to a one-based inclusive line range.
///
/// The body keeps the original line endings. When the range starts past the
/// end of the file, the whole text is returned and the note says the requested
/// range and the file's actual line count.
#[must_use]
pub fn clip_saved_text(text: &str, range: LineRange) -> ClippedSelection {
    let spans = line_spans(text);
    let count = spans.len();
    if range.start > count {
        let label = range.label();
        return ClippedSelection {
            body: text.to_owned(),
            note: format!("{label} requested; the file has {count} lines"),
        };
    }
    let end = range.end.min(count);
    let mut body = String::new();
    if let Some(window) = spans.get(range.start - 1..end) {
        for (start, finish) in window {
            body.push_str(text.get(*start..*finish).unwrap_or_default());
        }
    }
    let label = range.label();
    ClippedSelection {
        body,
        note: format!("{label} of {count}"),
    }
}

/// Provenance for selected text the editor sent, including its range.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectionNote {
    /// The human-readable provenance note.
    pub text: String,
    /// Whether a readable saved copy was available.
    pub saved_on_disk: bool,
    /// Whether the selected text lies outside the saved lines. Always false
    /// when no saved copy is available.
    pub differs_from_saved: bool,
}

/// Describe selected editor text against an optional saved copy.
///
/// `saved_text` is `None` for an untitled buffer or an unavailable saved file;
/// the note then says `not saved on disk`. A UTF-8 byte-order mark is ignored.
/// A selection that starts or ends mid-line, or spans a trailing blank line,
/// matches when its trimmed text is contained in the selected saved lines.
#[must_use]
pub fn describe_selection(
    saved_text: Option<&str>,
    selection: &str,
    range: LineRange,
) -> SelectionNote {
    let label = range.label();
    let Some(saved_text) = saved_text else {
        return SelectionNote {
            text: format!("{label}; not saved on disk"),
            saved_on_disk: false,
            differs_from_saved: false,
        };
    };
    let saved_text = saved_text.strip_prefix('\u{feff}').unwrap_or(saved_text);
    let spans = line_spans(saved_text);
    let normalized_selection = canonical_lines(selection);
    let saved_window = canonical_window(saved_text, &spans, range);
    let differs_from_saved = !saved_window.contains(normalized_selection.trim());
    let count = spans.len();
    let mut text = format!("{label} of {count}");
    if differs_from_saved {
        text.push_str("; differs from the saved file (unsaved edits)");
    }
    SelectionNote {
        text,
        saved_on_disk: true,
        differs_from_saved,
    }
}

/// Everything that scopes a reusable resident ACP process.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResidentReuseBoundary {
    /// ACP client identity.
    pub client: String,
    /// Active Hermes profile.
    pub profile: String,
    /// Gateway session, when the ACP launch belongs to one.
    pub gateway_session: Option<String>,
    /// Workspace directory.
    pub workspace: String,
    /// Explicit CLI permission mode.
    pub cli_mode: String,
    /// Selected model.
    pub model: String,
}

impl ResidentReuseBoundary {
    /// A resident process may be reused only when every boundary component
    /// matches, including the presence and value of the gateway session.
    #[must_use]
    pub fn can_reuse(&self, other: &Self) -> bool {
        self == other
    }
}

fn line_spans(text: &str) -> Vec<(usize, usize)> {
    let bytes = text.as_bytes();
    let mut spans = Vec::new();
    let mut start = 0;
    let mut index = 0;
    while let Some(byte) = bytes.get(index) {
        match *byte {
            b'\n' => {
                index += 1;
                spans.push((start, index));
                start = index;
            }
            b'\r' => {
                index += if bytes.get(index + 1) == Some(&b'\n') {
                    2
                } else {
                    1
                };
                spans.push((start, index));
                start = index;
            }
            _ => index += 1,
        }
    }
    if start < bytes.len() {
        spans.push((start, bytes.len()));
    }
    spans
}

fn line_content(text: &str, (start, end): (usize, usize)) -> &str {
    let mut content_end = end;
    if text.as_bytes().get(content_end.saturating_sub(1)) == Some(&b'\n') {
        content_end -= 1;
        if text.as_bytes().get(content_end.saturating_sub(1)) == Some(&b'\r') {
            content_end -= 1;
        }
    } else if text.as_bytes().get(content_end.saturating_sub(1)) == Some(&b'\r') {
        content_end -= 1;
    }
    text.get(start..content_end).unwrap_or_default()
}

fn canonical_lines(text: &str) -> String {
    let spans = line_spans(text);
    join_line_contents(text, &spans)
}

fn canonical_window(text: &str, spans: &[(usize, usize)], range: LineRange) -> String {
    if range.start > spans.len() {
        return String::new();
    }
    let start = range.start - 1;
    let end = range.end.min(spans.len());
    let Some(window) = spans.get(start..end) else {
        return String::new();
    };
    join_line_contents(text, window)
}

fn join_line_contents(text: &str, spans: &[(usize, usize)]) -> String {
    let mut output = String::new();
    let mut first = true;
    for entry in spans {
        if !first {
            output.push('\n');
        }
        first = false;
        output.push_str(line_content(text, *entry));
    }
    output
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]
mod tests {
    use std::time::{Duration, Instant};

    use super::{
        LineRange, ResidentReuseBoundary, clip_saved_text, describe_selection, line_spans,
        parse_line_range,
    };

    const SAVED: &str = "def greet():\n    return 'hello'\n\nprint(greet())\nzzz\n";

    #[test]
    fn parses_editor_line_fragment_spellings() {
        let expected = LineRange::new(15, 21).unwrap();
        for uri in [
            "file:///a.py#L15:21",
            "file:///a.py#L15-L21",
            "file:///a.py#L15-21",
            "file:///a.py#15:21",
        ] {
            assert_eq!(parse_line_range(uri), Some(expected));
        }
        assert_eq!(parse_line_range("file:///a.py#L15"), LineRange::new(15, 15));
        assert_eq!(
            parse_line_range("file:///a.py#L15:15"),
            LineRange::new(15, 15)
        );
    }

    #[test]
    fn rejects_invalid_or_missing_line_fragments() {
        for uri in [
            "file:///a.py",
            "file:///a.py#",
            "file:///a.py#L0",
            "file:///a.py#L0:2",
            "file:///a.py#L3:2",
            "file:///a.py#L15:",
            "file:///a.py#L:15",
            "file:///a.py#L15:21:30",
            "file:///a.py#L15x",
            "file:///a.py# L15",
            "file:///a.py#L15 ",
            "file:///a.py#L-2",
        ] {
            assert_eq!(parse_line_range(uri), None, "{uri}");
        }
    }

    #[test]
    fn clip_uses_the_selected_lines_and_reports_the_total() {
        let range = parse_line_range("file:///a.py#L2:3").unwrap();
        let clipped = clip_saved_text(SAVED, range);
        assert_eq!(clipped.body, "    return 'hello'\n\n");
        assert_eq!(clipped.note, "lines 2-3 of 5");
    }

    #[test]
    fn single_line_clip_counts_the_trailing_newline_correctly() {
        let range = parse_line_range("file:///a.py#L4").unwrap();
        let clipped = clip_saved_text(SAVED, range);
        assert_eq!(clipped.body, "print(greet())\n");
        assert_eq!(clipped.note, "line 4 of 5");
    }

    #[test]
    fn out_of_range_fragment_keeps_the_whole_file() {
        let range = parse_line_range("file:///a.py#L40:44").unwrap();
        let clipped = clip_saved_text(SAVED, range);
        assert_eq!(clipped.body, SAVED);
        assert_eq!(clipped.note, "lines 40-44 requested; the file has 5 lines");
    }

    #[test]
    fn crlf_and_lone_cr_line_endings_are_preserved() {
        let range = parse_line_range("file:///a.py#L2:3").unwrap();
        let clipped = clip_saved_text("a\r\nb\r\nc", range);
        assert_eq!(clipped.body, "b\r\nc");
        assert_eq!(clipped.note, "lines 2-3 of 3");
        assert_eq!(line_spans("a\rb\r").len(), 2);
    }

    #[test]
    fn partial_line_selection_matches_the_saved_file() {
        let range = parse_line_range("file:///a.py#L2:3").unwrap();
        let note = describe_selection(Some(SAVED), "return 'hello'\n", range);
        assert!(note.saved_on_disk);
        assert!(!note.differs_from_saved);
        assert_eq!(note.text, "lines 2-3 of 5");
    }

    #[test]
    fn unsaved_edits_are_called_out() {
        let range = parse_line_range("file:///a.py#L2").unwrap();
        let note = describe_selection(Some(SAVED), "    return 'changed'  # unsaved", range);
        assert!(note.saved_on_disk);
        assert!(note.differs_from_saved);
        assert_eq!(
            note.text,
            "line 2 of 5; differs from the saved file (unsaved edits)"
        );
    }

    #[test]
    fn untitled_buffer_is_not_claimed_as_saved() {
        let range = parse_line_range("file:///a.py#L2").unwrap();
        let note = describe_selection(None, "anything", range);
        assert!(!note.saved_on_disk);
        assert!(!note.differs_from_saved);
        assert_eq!(note.text, "line 2; not saved on disk");
    }

    #[test]
    fn utf8_bom_does_not_look_like_an_unsaved_edit() {
        let range = parse_line_range("file:///a.py#L1").unwrap();
        let note = describe_selection(Some("\u{feff}first\nsecond\n"), "first\n", range);
        assert!(!note.differs_from_saved);
        assert_eq!(note.text, "line 1 of 2");
    }

    #[test]
    fn long_selection_checks_stay_linear() {
        let saved = "line\n".repeat(200_000);
        let last_line = 200_000;
        let fragment = format!("file:///a.py#L1:{last_line}");
        let started = Instant::now();
        let range = parse_line_range(&fragment).unwrap();
        let clipped = clip_saved_text(&saved, range);
        assert_eq!(clipped.body.len(), saved.len());
        let note = describe_selection(Some(saved.as_str()), "line\n", range);
        assert!(!note.differs_from_saved);
        let digits = "9".repeat(1_000);
        assert_eq!(parse_line_range(&format!("file:///a.py#{digits}")), None);
        assert!(
            started.elapsed() < Duration::from_secs(5),
            "selection inspection must stay linear"
        );
    }

    fn boundary() -> ResidentReuseBoundary {
        ResidentReuseBoundary {
            client: "devin".to_owned(),
            profile: "default".to_owned(),
            gateway_session: None,
            workspace: "/workspace/project".to_owned(),
            cli_mode: "normal".to_owned(),
            model: "model-a".to_owned(),
        }
    }

    #[test]
    fn resident_reuse_requires_every_boundary_component() {
        let base = boundary();
        assert!(base.can_reuse(&boundary()));

        let variants = [
            ResidentReuseBoundary {
                client: "other-client".to_owned(),
                ..boundary()
            },
            ResidentReuseBoundary {
                profile: "other-profile".to_owned(),
                ..boundary()
            },
            ResidentReuseBoundary {
                gateway_session: Some("session-1".to_owned()),
                ..boundary()
            },
            ResidentReuseBoundary {
                workspace: "/workspace/other".to_owned(),
                ..boundary()
            },
            ResidentReuseBoundary {
                cli_mode: "allow-all".to_owned(),
                ..boundary()
            },
            ResidentReuseBoundary {
                model: "model-b".to_owned(),
                ..boundary()
            },
        ];
        for candidate in &variants {
            assert!(!base.can_reuse(candidate));
        }

        let mut session = boundary();
        session.gateway_session = Some("session-1".to_owned());
        let mut matching = boundary();
        matching.gateway_session = Some("session-1".to_owned());
        assert!(session.can_reuse(&matching));
        assert!(!session.can_reuse(&base));
    }
}
