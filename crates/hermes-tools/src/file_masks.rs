//! Masks in the text a patch looks for.
//!
//! File reads show a mask where the redactor hid a value. An agent that copies
//! such a line sends the mask as part of the text to find. Precise matching
//! cannot place it, but a whitespace-normalizing match can accept the real line
//! and the replacement would then write the mask over the hidden value.
//!
//! The comparison is made against the same redactor views a read renders, so a
//! value the redactor hides is refused while literal mask text in the file is
//! still editable.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::Path;
use std::sync::LazyLock;

use hermes_core::SecretScope;
use hermes_security::Redactor;
use regex::Regex;

/// Prefix of every refusal that names a mask standing for a hidden value.
pub const HIDDEN_VALUE_PREFIX: &str = "The text to find contains ";

/// Mask the redactor writes for a whole private-key block.
const KEY_MASK: &str = "[REDACTED PRIVATE KEY]";

/// Prefix of a placeholder that stands in for a redacted value.
const VALUE_MASK: &str = "[REDACTED";

/// Mask shapes a read or command output can show.
///
/// `[REDACTED]` and `[REDACTED ...]` are this port's redactor placeholders;
/// `***`, `«redacted:...»`, and `abcd...wxyz` are the upstream shapes kept for
/// transcripts imported from the Python agent. Ordinary text has these shapes
/// too (`main...feature`, `***Important***`), so a match only says that the
/// file's masked view is worth computing.
static MASK_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r#"\[REDACTED[^\]\n]*\]|\*{3,}|«redacted[^»\n]*»|[^\s"'`]{4,6}\.{3}[^\s"'`]{4}"#)
        .ok()
});

/// End marker of a PEM private-key block.
static KEY_END_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"-----END[A-Z ]*PRIVATE KEY").ok());

/// One shown line that holds a mask the same place of the file does not.
struct HiddenLine {
    /// First raw line the shown line stands for.
    first: usize,
    /// Last raw line the shown line stands for.
    last: usize,
    /// Line as the redacted view renders it.
    shown: String,
    /// Raw file lines the shown line replaced.
    raw: String,
    /// Masks the view adds, with how many times each occurs.
    masks: BTreeMap<String, usize>,
}

/// Count each mask shape in `text`, folding any longer star run into `***`.
fn masks(text: &str) -> BTreeMap<String, usize> {
    let Some(regex) = MASK_RE.as_ref() else {
        return BTreeMap::new();
    };
    let mut counts = BTreeMap::new();
    for found in regex.find_iter(text) {
        let mask = if found.as_str().starts_with("***") {
            "***"
        } else {
            found.as_str()
        };
        let count = counts.entry(mask.to_owned()).or_insert(0_usize);
        *count = count.saturating_add(1);
    }
    counts
}

/// `line` without whitespace and case, for a copied line that was retyped.
fn plain(line: &str) -> String {
    line.chars()
        .filter(|character| !character.is_whitespace())
        .flat_map(char::to_lowercase)
        .collect()
}

/// The masks in `shown` that `raw` does not hold, as a multiset difference.
fn added_masks(shown: &str, raw: &str) -> BTreeMap<String, usize> {
    let mut added = masks(shown);
    for (mask, count) in masks(raw) {
        if let Some(existing) = added.get_mut(&mask) {
            *existing = existing.saturating_sub(count);
        }
    }
    added.retain(|_, count| *count > 0);
    added
}

/// Whether `line` is the line where a private-key block starts.
fn begins_private_key(line: &str) -> bool {
    line.contains("-----BEGIN")
}

/// Index after the END line of the private-key block at `start`, or `None`.
fn key_end_line(raw: &[&str], start: usize) -> Option<usize> {
    let regex = KEY_END_RE.as_ref()?;
    if !raw.get(start).is_some_and(|line| begins_private_key(line)) {
        return None;
    }
    raw.iter()
        .enumerate()
        .skip(start)
        .find(|(_, line)| regex.is_match(line))
        .map(|(index, _)| index.saturating_add(1))
}

/// First place at or after `start + 1` where the next shown lines begin.
fn next_place(raw: &[&str], start: usize, following: &[&str]) -> Option<usize> {
    if following.is_empty() {
        return None;
    }
    (start.saturating_add(1)..=raw.len()).find(|&index| {
        raw.get(index..)
            .is_some_and(|tail| tail.starts_with(following))
    })
}

/// Lines of `view` that hold a mask the same place of `content` does not.
///
/// `None` means the masked view does not line up with the file, so no claim can
/// be made about which value a mask stands for.
fn hidden_lines(content: &str, view: &str) -> Option<Vec<HiddenLine>> {
    let raw: Vec<&str> = content.split('\n').collect();
    let shown: Vec<&str> = view.split('\n').collect();
    let mut hidden = Vec::new();
    let mut cursor = 0_usize;
    for (index, line) in shown.iter().enumerate() {
        if raw.get(cursor) == Some(line) {
            cursor = cursor.saturating_add(1);
            continue;
        }
        let mut end = cursor.saturating_add(1);
        if raw.len() != shown.len() {
            let following =
                &shown[index.saturating_add(1)..shown.len().min(index.saturating_add(3))];
            if line.contains(KEY_MASK) {
                end = key_end_line(&raw, cursor)
                    .or_else(|| next_place(&raw, cursor, following))
                    .unwrap_or(raw.len());
            } else if line.contains(VALUE_MASK) {
                // A configured secret can hold line breaks, so its mask can
                // stand for more than one raw line.
                end = next_place(&raw, cursor, following).unwrap_or(end);
            }
        }
        let end = end.min(raw.len());
        if cursor >= end {
            return None;
        }
        let raw_span = raw.get(cursor..end)?.join("\n");
        let hides = added_masks(line, &raw_span);
        if !hides.is_empty() {
            hidden.push(HiddenLine {
                first: cursor,
                last: end.saturating_sub(1),
                shown: (*line).to_owned(),
                raw: raw_span,
                masks: hides,
            });
        }
        cursor = end;
    }
    (cursor == raw.len()).then_some(hidden)
}

/// Find a mask from `lines` that hides a value in one of `hidden`.
fn find_hidden(
    lines: &[&str],
    content: &str,
    view: &str,
    spans: Option<&[(usize, usize)]>,
) -> Option<String> {
    let hidden = hidden_lines(content, view)?;
    let Some(spans) = spans else {
        let places: Vec<(String, String, &BTreeMap<String, usize>)> = hidden
            .iter()
            .map(|place| (plain(&place.shown), plain(&place.raw), &place.masks))
            .collect();
        for line in lines {
            let line_masks = masks(line);
            if line_masks.is_empty() {
                continue;
            }
            let needle = plain(line);
            for (shown, raw, hides) in &places {
                if shown.contains(needle.as_str()) && !raw.contains(needle.as_str()) {
                    for mask in line_masks.keys() {
                        if hides.contains_key(mask) {
                            return Some(mask.clone());
                        }
                    }
                }
            }
        }
        return None;
    };
    for (start, end) in spans {
        let before = content.get(..*start)?;
        let first = before.matches('\n').count();
        let region: Vec<&str> = content.get(*start..*end)?.split('\n').collect();
        let here: Vec<&BTreeMap<String, usize>> = hidden
            .iter()
            .filter(|place| place.first < first.saturating_add(region.len()) && place.last >= first)
            .map(|place| &place.masks)
            .collect();
        for index in 0..lines.len().max(region.len()) {
            let shown = lines.get(index).copied().unwrap_or_default();
            let actual = region.get(index).copied().unwrap_or_default();
            let shown_masks = masks(shown);
            if shown_masks.is_empty() {
                continue;
            }
            let actual_masks = masks(actual);
            for (mask, count) in shown_masks {
                let actual_count = actual_masks.get(&mask).copied().unwrap_or(0);
                if count > actual_count && here.iter().any(|hides| hides.contains_key(&mask)) {
                    return Some(mask);
                }
            }
        }
    }
    None
}

/// Error text when a mask in `search` stands for a value hidden in `content`.
///
/// It does where a read or command output shows the mask for `path` and the
/// same line of the text does not hold it. `spans` are the parts of `content`
/// matched line for line; only their lines count then.
#[must_use]
pub fn hidden_value_error(
    search: &str,
    content: &str,
    path: &Path,
    spans: Option<&[(usize, usize)]>,
    secrets: Option<&SecretScope>,
) -> Option<String> {
    let lines: Vec<&str> = search.split('\n').map(str::trim).collect();
    let candidate = lines.iter().any(|line| {
        let line_masks = masks(line);
        !line_masks.is_empty() && (spans.is_some() || !content.contains(*line))
    });
    if !candidate {
        return None;
    }
    let views = [
        Redactor::redact_file_content(content, secrets),
        Redactor::redact_text(content, secrets),
    ];
    let hidden = views
        .iter()
        .find_map(|view| find_hidden(&lines, content, view, spans))?;
    let target = if path.as_os_str().is_empty() {
        "the file".to_owned()
    } else {
        path.display().to_string()
    };
    Some(format!(
        "{HIDDEN_VALUE_PREFIX}{hidden}, a mask shown in place of a hidden value; {target} does not \
         hold that text there. Nothing was changed. Patch a smaller part that leaves the hidden \
         value out."
    ))
}

const ALL_HIDDEN: &str = "***";
/// Largest `mid_raw * mid_shown` product the exact line alignment solves.
///
/// Past it the middle is hidden wholesale: keeping a file's shape must never
/// cost quadratic time or memory on a hostile file.
const ALIGNMENT_CELLS: usize = 250_000;
const ROW_ENDS: &[char] = &[
    '\n', '\r', '\u{b}', '\u{c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}', '\u{2029}',
];

fn split_end(row: &str) -> (&str, &str) {
    if let Some(body) = row.strip_suffix("\r\n") {
        return (body, "\r\n");
    }
    let Some(last) = row.chars().last() else {
        return (row, "");
    };
    if ROW_ENDS.contains(&last) {
        let at = row.len().saturating_sub(last.len_utf8());
        return (row.get(..at).unwrap_or(row), row.get(at..).unwrap_or(""));
    }
    (row, "")
}

/// Length of the longest common subsequence of `left[row..]` and `right[column..]`.
fn lcs_cell(table: &[usize], width: usize, row: usize, column: usize) -> usize {
    table
        .get(row.saturating_mul(width).saturating_add(column))
        .copied()
        .unwrap_or(0)
}

/// Gaps `(i1, i2, j1, j2)` between the equal runs of a longest common
/// subsequence of `left` and `right`, in order.
fn alignment_gaps(left: &[String], right: &[String]) -> Vec<(usize, usize, usize, usize)> {
    let width = right.len().saturating_add(1);
    let mut table = vec![0_usize; left.len().saturating_add(1).saturating_mul(width)];
    for (i, row) in left.iter().enumerate().rev() {
        for (j, line) in right.iter().enumerate().rev() {
            let here = if row == line {
                lcs_cell(&table, width, i.saturating_add(1), j.saturating_add(1)).saturating_add(1)
            } else {
                lcs_cell(&table, width, i.saturating_add(1), j).max(lcs_cell(
                    &table,
                    width,
                    i,
                    j.saturating_add(1),
                ))
            };
            if let Some(slot) = table.get_mut(i.saturating_mul(width).saturating_add(j)) {
                *slot = here;
            }
        }
    }
    let mut pairs = Vec::new();
    let mut i = 0_usize;
    let mut j = 0_usize;
    while let (Some(row), Some(line)) = (left.get(i), right.get(j)) {
        if row == line {
            pairs.push((i, j));
            i = i.saturating_add(1);
            j = j.saturating_add(1);
        } else if lcs_cell(&table, width, i.saturating_add(1), j)
            >= lcs_cell(&table, width, i, j.saturating_add(1))
        {
            i = i.saturating_add(1);
        } else {
            j = j.saturating_add(1);
        }
    }
    let mut gaps = Vec::new();
    let mut start = (0_usize, 0_usize);
    for (equal_left, equal_right) in pairs {
        gaps.push((start.0, equal_left, start.1, equal_right));
        start = (equal_left.saturating_add(1), equal_right.saturating_add(1));
    }
    gaps.push((start.0, left.len(), start.1, right.len()));
    gaps
}

/// Replace every row with the placeholder that hides a whole span.
fn hide_rows(rows: &mut [String]) {
    for row in rows {
        row.replace_range(.., ALL_HIDDEN);
    }
}

fn redacted_lines(lines: &[String], ends: bool, secrets: Option<&SecretScope>) -> Vec<String> {
    let raw = lines
        .iter()
        .map(|line| {
            if ends {
                split_end(line).0.to_owned()
            } else {
                line.clone()
            }
        })
        .collect::<Vec<_>>();
    let text = raw.join("\n");
    let view = Redactor::redact_file_content(&text, secrets);
    if view == text {
        return raw;
    }
    let shown = view.split('\n').map(str::to_owned).collect::<Vec<_>>();
    if shown.len() == raw.len() {
        return shown;
    }
    let head = raw
        .iter()
        .zip(shown.iter())
        .take_while(|(left, right)| left == right)
        .count();
    let tail = raw
        .iter()
        .skip(head)
        .rev()
        .zip(shown.iter().skip(head).rev())
        .take_while(|(left, right)| left == right)
        .count();
    let raw_end = raw.len().saturating_sub(tail);
    let shown_end = shown.len().saturating_sub(tail);
    let mid_raw = raw.get(head..raw_end).unwrap_or(&[]);
    let mid_shown = shown.get(head..shown_end).unwrap_or(&[]);
    let mut placed = raw.clone();
    if mid_raw.is_empty() {
        return placed;
    }
    if mid_shown.is_empty() || mid_raw.len().saturating_mul(mid_shown.len()) > ALIGNMENT_CELLS {
        hide_rows(placed.get_mut(head..raw_end).unwrap_or(&mut []));
        return placed;
    }
    // Align the fold against the raw lines between the same head and tail, so
    // the lines the view left untouched keep their own row. Every row placed
    // here comes from the already redacted view or is `ALL_HIDDEN`; an equal
    // run keeps its raw line, which is the very text the view kept too.
    for (i1, i2, j1, j2) in alignment_gaps(mid_raw, mid_shown) {
        let Some(rows) = placed.get_mut(head.saturating_add(i1)..head.saturating_add(i2)) else {
            continue;
        };
        let gap_shown = mid_shown.get(j1..j2).unwrap_or(&[]);
        if i2.saturating_sub(i1) == j2.saturating_sub(j1) {
            for (row, line) in rows.iter_mut().zip(gap_shown) {
                row.clone_from(line);
            }
        } else if let [line] = gap_shown {
            for row in rows {
                row.clone_from(line);
            }
        } else {
            hide_rows(rows);
        }
    }
    placed
}

/// File lines rendered through the same redaction used by reads.
pub struct ShownLines<'a> {
    lines: Vec<String>,
    whole: Option<Vec<String>>,
    ends: bool,
    secrets: Option<&'a SecretScope>,
}

impl<'a> ShownLines<'a> {
    /// Prepare lines from `content`.
    ///
    /// The whole document is redacted once before any slice is taken, so a
    /// folded private-key block or a multiline registered secret cannot expose
    /// its interior through partial quotes.
    #[must_use]
    pub fn new(
        lines: Vec<String>,
        _path: &Path,
        _content: &str,
        ends: bool,
        secrets: Option<&'a SecretScope>,
    ) -> Self {
        let whole = Some(redacted_lines(&lines, ends, secrets));
        Self {
            lines,
            whole,
            ends,
            secrets,
        }
    }

    /// Return the redacted half-open range `start..end`.
    #[must_use]
    pub fn run(&self, start: usize, end: usize) -> Vec<String> {
        if let Some(whole) = &self.whole {
            return whole.get(start..end).unwrap_or(&[]).to_vec();
        }
        redacted_lines(
            self.lines.get(start..end).unwrap_or(&[]),
            self.ends,
            self.secrets,
        )
    }

    /// Redact selected zero-based line numbers, keeping adjacent rows together
    /// so a multiline secret cannot be exposed by splitting it apart.
    #[must_use]
    pub fn some(&self, numbers: impl IntoIterator<Item = usize>) -> BTreeMap<usize, String> {
        let numbers = numbers.into_iter().collect::<Vec<_>>();
        let mut sorted = numbers;
        sorted.sort_unstable();
        sorted.dedup();
        let mut shown = BTreeMap::new();
        let mut start = 0_usize;
        while start < sorted.len() {
            let mut end = start.saturating_add(1);
            while end < sorted.len()
                && sorted[end] == sorted[end.saturating_sub(1)].saturating_add(1)
            {
                end = end.saturating_add(1);
            }
            let first = sorted[start];
            let last = sorted[end.saturating_sub(1)];
            for (number, line) in (first..=last).zip(self.run(first, last.saturating_add(1))) {
                shown.insert(number, line);
            }
            start = end;
        }
        shown
    }
}

/// Render up to `cap` match positions without exposing redacted values.
#[must_use]
pub fn format_match_locations(
    content: &str,
    matches: &[(usize, usize)],
    cap: usize,
    path: &Path,
    secrets: Option<&SecretScope>,
) -> String {
    let lines = content.split('\n').map(str::to_owned).collect::<Vec<_>>();
    let numbers = matches
        .iter()
        .take(cap)
        .map(|(start, _)| content.get(..*start).unwrap_or("").matches('\n').count())
        .collect::<Vec<_>>();
    let shown = ShownLines::new(lines, path, content, false, secrets).some(numbers.iter().copied());
    let mut rows = String::new();
    for number in numbers {
        let Some(line) = shown.get(&number) else {
            continue;
        };
        let trimmed = line.trim();
        let snippet = if trimmed.chars().count() > 80 {
            format!("{}...", trimmed.chars().take(77).collect::<String>())
        } else {
            trimmed.to_owned()
        };
        let _ = writeln!(rows, "  L{}: {snippet}", number.saturating_add(1));
    }
    rows
}

#[allow(clippy::cast_precision_loss)]
fn hint_similarity(left: &str, right: &str) -> f64 {
    let left = plain(left);
    let right = plain(right);
    if left.is_empty() || right.is_empty() {
        return 0.0;
    }
    if left == right {
        return 1.0;
    }
    if left.contains(&right) || right.contains(&left) {
        return 0.8;
    }
    let prefix = left
        .chars()
        .zip(right.chars())
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = left
        .chars()
        .rev()
        .zip(right.chars().rev())
        .take_while(|(a, b)| a == b)
        .count();
    (prefix.saturating_add(suffix)) as f64 / left.len().max(right.len()) as f64
}

/// Numbered, redacted snippets closest to the first line of `old_string`.
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn find_closest_lines(
    old_string: &str,
    content: &str,
    context_lines: usize,
    max_results: usize,
    path: &Path,
    secrets: Option<&SecretScope>,
) -> String {
    let Some(anchor) = old_string.lines().next() else {
        return String::new();
    };
    let lines = content.split('\n').map(str::to_owned).collect::<Vec<_>>();
    let old_count = old_string.lines().count().max(1);
    let mut ranked = lines
        .iter()
        .enumerate()
        .map(|(index, line)| (hint_similarity(anchor, line), index))
        .filter(|(score, _)| *score >= 0.25)
        .collect::<Vec<_>>();
    ranked.sort_by(|(left_score, left), (right_score, right)| {
        right_score
            .total_cmp(left_score)
            .then_with(|| left.cmp(right))
    });
    let shown = ShownLines::new(lines.clone(), path, content, false, secrets);
    let old_lines = old_string.lines().collect::<Vec<_>>();
    let mut sections = Vec::new();
    let mut ranges = Vec::new();
    for (_, index) in ranked.into_iter().take(max_results) {
        let start = index.saturating_sub(context_lines);
        let end = lines.len().min(
            index
                .saturating_add(old_count)
                .saturating_add(context_lines),
        );
        if ranges.contains(&(start, end)) {
            continue;
        }
        ranges.push((start, end));
        let body = shown
            .run(start, end)
            .into_iter()
            .enumerate()
            .map(|(offset, line)| {
                format!(
                    "{:4}| {line}",
                    start.saturating_add(offset).saturating_add(1)
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        sections.push(body);
    }
    let mut result = sections.join("\n---\n");
    if let (Some((score, index)), Some(sent)) = (ranked_best(anchor, &lines), old_lines.first()) {
        let file = lines.get(index).map_or("", String::as_str);
        if score >= 1.0 && file.trim() == anchor.trim() && file != *sent {
            let file_shown = shown.run(index, index.saturating_add(1));
            let file_shown = file_shown.first().map_or("", String::as_str);
            let _ = write!(
                result,
                "\n\nWhitespace difference detected:\n  file has: {file_shown:?}\n  you sent: {sent:?}\nUse the exact whitespace shown in 'file has'."
            );
        }
    }
    result
}

fn ranked_best(anchor: &str, lines: &[String]) -> Option<(f64, usize)> {
    lines
        .iter()
        .enumerate()
        .map(|(index, line)| (hint_similarity(anchor, line), index))
        .max_by(|(left, _), (right, _)| left.total_cmp(right))
}

/// Append a redacted no-match hint only to a plain not-found error.
#[must_use]
pub fn format_no_match_hint(
    error: Option<&str>,
    match_count: usize,
    old_string: &str,
    content: &str,
    path: &Path,
    secrets: Option<&SecretScope>,
) -> String {
    let plain_error = error.is_some_and(|error| {
        error.starts_with("Could not find") || error.starts_with("search text was not found")
    });
    if match_count != 0 || !plain_error {
        return String::new();
    }
    let hint = find_closest_lines(old_string, content, 2, 3, path, secrets);
    if hint.is_empty() {
        String::new()
    } else {
        format!("\n\nDid you mean one of these sections?\n{hint}")
    }
}

/// Unified, redacted diff for ordinary patches and V4A add, update, and delete rows.
///
/// The real lines are compared, so a changed secret still shows as a change,
/// and only the lines a hunk shows are masked. Each side is redacted across the
/// whole file before hunks are sliced, so a multiline registered secret split
/// across a hunk context boundary cannot leak a line fragment. When hiding
/// fails every shown line is hidden: the edit has landed, and an empty diff
/// would have the display build its own from the raw files.
#[must_use]
pub fn shown_diff(
    old: &[String],
    new: &[String],
    fromfile: &str,
    tofile: &str,
    path: &Path,
    secrets: Option<&SecretScope>,
) -> String {
    if old == new {
        return String::new();
    }
    let old_shown = ShownLines::new(old.to_vec(), path, &old.concat(), true, secrets);
    let new_shown = ShownLines::new(new.to_vec(), path, &new.concat(), true, secrets);
    let mut output = format!("--- {fromfile}\n+++ {tofile}\n");
    for group in crate::line_diff::grouped_hunks(old, new) {
        let (Some(first), Some(last)) = (group.first(), group.last()) else {
            continue;
        };
        let _ = writeln!(
            output,
            "@@ -{} +{} @@",
            crate::line_diff::format_range(first.old_start, last.old_end),
            crate::line_diff::format_range(first.new_start, last.new_end)
        );
        for code in group {
            match code.tag {
                crate::line_diff::OpcodeTag::Equal => push_shown(
                    &mut output,
                    old_shown.run(code.old_start, code.old_end),
                    ' ',
                ),
                crate::line_diff::OpcodeTag::Delete => push_shown(
                    &mut output,
                    old_shown.run(code.old_start, code.old_end),
                    '-',
                ),
                crate::line_diff::OpcodeTag::Insert => push_shown(
                    &mut output,
                    new_shown.run(code.new_start, code.new_end),
                    '+',
                ),
                crate::line_diff::OpcodeTag::Replace => {
                    push_shown(
                        &mut output,
                        old_shown.run(code.old_start, code.old_end),
                        '-',
                    );
                    push_shown(
                        &mut output,
                        new_shown.run(code.new_start, code.new_end),
                        '+',
                    );
                }
            }
        }
    }
    output
}

/// Append masked `lines`, each under `marker`, keeping a line's own end.
fn push_shown(output: &mut String, lines: Vec<String>, marker: char) {
    for line in lines {
        output.push(marker);
        output.push_str(&line);
        if !ROW_ENDS.contains(&line.chars().last().unwrap_or('\0')) {
            output.push('\n');
        }
    }
}

/// Redacted lines of a file created by a patch.
#[must_use]
pub fn shown_new_lines(
    lines: &[String],
    path: &Path,
    secrets: Option<&SecretScope>,
) -> Vec<String> {
    ShownLines::new(lines.to_vec(), path, &lines.join("\n"), false, secrets).run(0, lines.len())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;

    use hermes_core::SecretScope;

    use super::{HIDDEN_VALUE_PREFIX, hidden_value_error};
    use crate::file_masks::{
        ShownLines, added_masks, find_closest_lines, format_match_locations, hidden_lines, masks,
        shown_diff, shown_new_lines,
    };

    fn synthetic_key() -> String {
        format!("sk-{}", "SyntheticWave63cValue".repeat(2))
    }

    #[test]
    fn match_locations_hide_values_before_truncating_a_line() {
        let secret = synthetic_key();
        let content = format!("safe\ntoken = {secret} = suffix\n");
        let matches = vec![(content.find("token").unwrap(), content.len())];
        let shown = format_match_locations(&content, &matches, 5, Path::new("x.toml"), None);
        assert!(shown.starts_with("  L2: token = [REDACTED"), "{shown}");
        assert!(!shown.contains(&secret), "{shown}");
    }

    #[test]
    fn shown_diff_and_new_lines_never_quote_changed_secrets() {
        let secret = synthetic_key();
        let old = vec![format!("token = {secret}\n")];
        let new = vec!["token = replacement\n".to_owned()];
        let diff = shown_diff(
            &old,
            &new,
            "a/config",
            "b/config",
            Path::new("config"),
            None,
        );
        assert!(diff.contains("-token = [REDACTED"));
        assert!(diff.contains("+token = replacement"));
        assert!(!diff.contains(&secret), "{diff}");
        let shown = shown_new_lines(&old, Path::new("config"), None);
        assert_eq!(shown.len(), 1);
        assert!(!shown[0].contains(&secret));
    }

    #[test]
    fn shown_diff_pairs_lines_into_one_hunk_per_edit() {
        // Two small edits far apart: the diff shows the changed lines and
        // their context, not the whole file twice.
        let old: Vec<String> = (0..40).map(|index| format!("line {index}\n")).collect();
        let mut new = old.clone();
        new[5] = "line 5 changed\n".to_owned();
        new[35] = "line 35 changed\n".to_owned();
        let diff = shown_diff(&old, &new, "a/file", "b/file", Path::new("file"), None);
        let hunks = diff.lines().filter(|row| row.starts_with("@@")).count();
        assert_eq!(hunks, 2, "{diff}");
        assert!(diff.contains("-line 5\n+line 5 changed\n"), "{diff}");
        assert!(diff.contains("-line 35\n+line 35 changed\n"), "{diff}");
        assert!(!diff.contains("\n line 20\n"), "{diff}");
    }

    #[test]
    fn shown_diff_redacts_a_multiline_secret_at_a_hunk_boundary() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("MULTILINE_SECRET", "first-secret\nsecond-secret")
            .unwrap();
        // The secret occupies lines 1 and 2; the edit on line 5 puts line 2 in
        // the three-line hunk context above the change.
        let old = vec![
            "first-secret\n".to_owned(),
            "second-secret\n".to_owned(),
            "line 3\n".to_owned(),
            "line 4\n".to_owned(),
            "old line\n".to_owned(),
            "tail 1\n".to_owned(),
            "tail 2\n".to_owned(),
            "tail 3\n".to_owned(),
            "tail 4\n".to_owned(),
        ];
        let mut new = old.clone();
        new[4] = "new line\n".to_owned();
        let diff = shown_diff(
            &old,
            &new,
            "a/file",
            "b/file",
            Path::new("file"),
            Some(&secrets),
        );
        assert!(
            diff.contains("-old line\n+new line\n"),
            "the edit itself must be shown: {diff}"
        );
        assert!(
            diff.contains(" [REDACTED]\n"),
            "the hunk context must carry the mask: {diff}"
        );
        assert!(
            !diff.contains("first-secret") && !diff.contains("second-secret"),
            "a multiline secret leaked across the hunk boundary: {diff}"
        );
    }

    #[test]
    fn private_key_folds_stay_aligned_and_hints_are_redacted() {
        let content = format!(
            "before\n{}after\ntoken = {}\n",
            synthetic_pem_block(),
            synthetic_key()
        );
        let lines = content.split('\n').map(str::to_owned).collect::<Vec<_>>();
        let shown = ShownLines::new(lines, Path::new("id.key"), &content, false, None);
        let rows = shown.run(0, 5);
        assert_eq!(rows.first().map(String::as_str), Some("before"));
        assert_eq!(rows.get(4).map(String::as_str), Some("after"));
        let hint = find_closest_lines("token = different", &content, 1, 1, Path::new("x"), None);
        assert!(!hint.contains(&synthetic_key()), "{hint}");
        assert!(!hint.contains("U1lOVEhFVElD"), "{hint}");
    }

    #[test]
    fn masks_count_redactor_and_foreign_placeholder_shapes() {
        let counts = masks("a [REDACTED] b *** c [REDACTED PRIVATE KEY] d «redacted:value»");
        assert_eq!(counts.get("[REDACTED]"), Some(&1));
        assert_eq!(counts.get("***"), Some(&1));
        assert_eq!(counts.get("[REDACTED PRIVATE KEY]"), Some(&1));
        assert_eq!(counts.get("«redacted:value»"), Some(&1));
        assert!(masks("main...feature and ***Important***").contains_key("***"));
    }

    #[test]
    fn a_view_that_adds_a_mask_names_the_hidden_line() {
        let content = format!("safe = 1\ntoken = {}\n", synthetic_key());
        let view = "safe = 1\ntoken = [REDACTED]\n";
        let hidden = hidden_lines(&content, view).unwrap();
        assert_eq!(hidden.len(), 1);
        assert_eq!(hidden[0].first, 1);
        assert_eq!(hidden[0].last, 1);
        assert!(hidden[0].masks.contains_key("[REDACTED]"));
    }

    fn synthetic_pem_block() -> String {
        [
            "-----BEGIN ",
            "PRIVATE KEY-----\n",
            "U1lOVEhFVElD\n",
            "-----END ",
            "PRIVATE KEY-----\n",
        ]
        .concat()
    }

    #[test]
    fn a_private_key_block_is_one_shown_line_over_several_raw_lines() {
        let content = format!("before\n{}after\n", synthetic_pem_block());
        let view = "before\n[REDACTED PRIVATE KEY]\nafter\n";
        let hidden = hidden_lines(&content, view).unwrap();
        assert_eq!(hidden.len(), 1);
        assert_eq!((hidden[0].first, hidden[0].last), (1, 3));
    }

    #[test]
    fn a_multiset_difference_keeps_the_masks_the_raw_text_lacks() {
        let added = added_masks("[REDACTED] [REDACTED]", "[REDACTED]");
        assert_eq!(added.get("[REDACTED]"), Some(&1));
        assert!(added_masks("[REDACTED]", "[REDACTED]").is_empty());
    }

    #[test]
    fn a_hidden_api_key_is_refused_and_names_the_mask() {
        let content = format!("API_KEY = {}\n", synthetic_key());
        let search = "API_KEY = [REDACTED]";
        let error = hidden_value_error(search, &content, Path::new("config.toml"), None, None)
            .expect("a hidden value must be refused");
        assert!(error.starts_with(HIDDEN_VALUE_PREFIX), "{error}");
        assert!(error.contains("[REDACTED]"), "{error}");
    }

    #[test]
    fn literal_mask_text_in_the_file_is_editable() {
        let content = "note = [REDACTED]\n";
        assert_eq!(
            hidden_value_error(
                "note = [REDACTED]",
                content,
                Path::new("notes.md"),
                None,
                None
            ),
            None
        );
    }

    #[test]
    fn a_mask_on_another_line_does_not_refuse_the_edit() {
        let content = format!("safe = 1\nAPI_KEY = {}\n", synthetic_key());
        assert_eq!(
            hidden_value_error(
                "safe = [REDACTED]",
                &content,
                Path::new("config.toml"),
                None,
                None
            ),
            None
        );
    }

    #[test]
    fn spans_restrict_the_refusal_to_the_matched_lines() {
        let content = format!("safe = 1\nAPI_KEY = {}\n", synthetic_key());
        let search = "API_KEY = [REDACTED]";
        let first_line_end = content.find('\n').unwrap();
        assert_eq!(
            hidden_value_error(
                search,
                &content,
                Path::new("config.toml"),
                Some(&[(0, first_line_end)]),
                None
            ),
            None,
            "the hidden line is outside the matched span"
        );
        let hidden_start = first_line_end.saturating_add(1);
        assert!(
            hidden_value_error(
                search,
                &content,
                Path::new("config.toml"),
                Some(&[(hidden_start, content.len())]),
                None
            )
            .is_some(),
            "the hidden line is inside the matched span"
        );
    }

    #[test]
    fn a_private_key_mask_is_refused_without_leaking_the_block() {
        let content = synthetic_pem_block();
        let error = hidden_value_error("[REDACTED]", &content, Path::new("id.key"), None, None)
            .expect("a hidden private key must be refused");
        assert!(error.contains("[REDACTED]"), "{error}");
        assert!(!error.contains("U1lOVEhFVElD"), "{error}");
    }
}
