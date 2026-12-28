//! Clean HTML `<br>` handling for terminal and chat Markdown surfaces.
//!
//! Prose breaks into physical lines. Table bodies expand into continuation
//! rows under each cell, while headers fold to one row before their divider.
//! Fenced and inline code remain verbatim, including literal break tags.
#![forbid(unsafe_code)]
const CELL_BREAK: char = '\u{e00b}';
fn break_tag_len(text: &str) -> Option<usize> {
    if !text
        .get(..3)
        .is_some_and(|head| head.eq_ignore_ascii_case("<br"))
    {
        return None;
    }
    let bytes = text.as_bytes();
    let mut index = 3_usize;
    while bytes.get(index).is_some_and(u8::is_ascii_whitespace) {
        index += 1;
    }
    if bytes.get(index) == Some(&b'/') {
        index += 1;
    }
    (bytes.get(index) == Some(&b'>')).then_some(index + 1)
}
fn backtick_run(bytes: &[u8], start: usize) -> usize {
    bytes
        .get(start..)
        .unwrap_or_default()
        .iter()
        .take_while(|byte| **byte == b'`')
        .count()
}
fn code_span_end(text: &str, start: usize, run: usize) -> Option<usize> {
    let marker = "`".repeat(run);
    let content_start = start.checked_add(run)?;
    text.get(content_start..)?
        .find(&marker)
        .map(|offset| content_start + offset + run)
}
fn replace_breaks_outside_code(text: &str, replacement: char) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let bytes = text.as_bytes();
    while cursor < text.len() {
        let rest = text.get(cursor..).unwrap_or_default();
        let run = backtick_run(bytes, cursor);
        if run > 0
            && let Some(end) = code_span_end(text, cursor, run)
        {
            output.push_str(text.get(cursor..end).unwrap_or_default());
            cursor = end;
            continue;
        }
        if let Some(length) = break_tag_len(rest) {
            output.push(replacement);
            cursor = cursor.saturating_add(length);
            continue;
        }
        let character = rest.chars().next();
        let length = character.map_or(1, char::len_utf8);
        if let Some(character) = character {
            output.push(character);
        }
        cursor = cursor.saturating_add(length);
    }
    output
}
/// Split one raw table cell at break tags, preserving bold independently on
/// each resulting line and leaving inline-code break tags unchanged.
#[must_use]
pub fn split_cell_lines(cell: &str) -> Vec<String> {
    let marked = replace_breaks_outside_code(cell, CELL_BREAK);
    if marked.len() >= 4 && marked.starts_with("**") && marked.ends_with("**") {
        let inner = marked.get(2..marked.len() - 2).unwrap_or_default();
        return inner
            .split(CELL_BREAK)
            .map(|line| {
                let line = line.trim();
                if line.is_empty() {
                    String::new()
                } else {
                    format!("**{line}**")
                }
            })
            .collect();
    }
    if marked.contains(CELL_BREAK) {
        marked
            .split(CELL_BREAK)
            .map(|line| line.trim().to_owned())
            .collect()
    } else {
        vec![marked.trim().to_owned()]
    }
}
fn split_table_row(row: &str) -> Vec<String> {
    let mut cells = Vec::new();
    let mut start = 0_usize;
    let mut cursor = 0_usize;
    let bytes = row.as_bytes();
    while cursor < row.len() {
        let run = backtick_run(bytes, cursor);
        if run > 0
            && let Some(end) = code_span_end(row, cursor, run)
        {
            cursor = end;
            continue;
        }
        if bytes.get(cursor) == Some(&b'|') {
            cells.push(row.get(start..cursor).unwrap_or_default().trim().to_owned());
            start = cursor.saturating_add(1);
        }
        cursor = cursor.saturating_add(1);
    }
    cells.push(row.get(start..).unwrap_or_default().trim().to_owned());
    if row.trim_start().starts_with('|') && cells.first().is_some_and(String::is_empty) {
        cells.remove(0);
    }
    if row.trim_end().ends_with('|') && cells.last().is_some_and(String::is_empty) {
        cells.pop();
    }
    cells
}
fn cell_rows(cells: &[Vec<String>]) -> Vec<Vec<String>> {
    let height = cells.iter().map(Vec::len).max().unwrap_or(1);
    (0..height)
        .map(|line| {
            cells
                .iter()
                .map(|cell| cell.get(line).cloned().unwrap_or_default())
                .collect()
        })
        .collect()
}
/// Expand raw table rows (header first) so body breaks become corresponding
/// cells in physical rows. Header breaks fold to spaces before the divider.
#[must_use]
pub fn split_table_line_breaks(rows: &[Vec<String>]) -> Vec<Vec<String>> {
    let Some(header) = rows.first() else {
        return Vec::new();
    };
    let mut output = vec![
        header
            .iter()
            .map(|cell| split_cell_lines(cell).join(" "))
            .collect(),
    ];
    for row in rows.get(1..).unwrap_or_default() {
        let cells: Vec<_> = row.iter().map(|cell| split_cell_lines(cell)).collect();
        output.extend(cell_rows(&cells));
    }
    output
}
fn is_table_divider(row: &str) -> bool {
    let cells = split_table_row(row);
    cells.len() > 1
        && cells.iter().all(|cell| {
            let dashes = cell.trim().trim_matches(':').trim();
            dashes.len() >= 3 && dashes.bytes().all(|byte| byte == b'-')
        })
}
fn fence_run(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start();
    let character = trimmed.chars().next()?;
    if !matches!(character, '`' | '~') {
        return None;
    }
    let count = trimmed
        .chars()
        .take_while(|char| *char == character)
        .count();
    (count >= 3).then_some((character, count))
}
fn closes_fence(line: &str, fence: (char, usize)) -> bool {
    fence_run(line).is_some_and(|run| {
        run.0 == fence.0 && run.1 >= fence.1 && line.trim().chars().all(|char| char == run.0)
    })
}
fn render_row(cells: &[String]) -> String {
    format!("| {} |", cells.join(" | "))
}
/// Convert `<br>` and `<br/>` case-insensitively across prose and GFM tables.
/// Tagged lines that are not actually tables keep their original tag, matching
/// the conservative streaming-table behavior.
#[must_use]
pub fn markdown_breaks(text: &str) -> String {
    if !text.to_ascii_lowercase().contains("<br") {
        return text.to_owned();
    }
    let mut lines = Vec::new();
    let mut fence = None;
    for line in text.split('\n') {
        if let Some(active) = fence {
            lines.push(line.to_owned());
            if closes_fence(line, active) {
                fence = None;
            }
            continue;
        }
        if let Some(active) = fence_run(line) {
            fence = Some(active);
            lines.push(line.to_owned());
            continue;
        }
        lines.push(if line.contains('|') {
            replace_breaks_outside_code(line, CELL_BREAK)
        } else {
            replace_breaks_outside_code(line, '\n')
        });
    }
    let mut output: Vec<String> = Vec::new();
    let mut index = 0_usize;
    while index < lines.len() {
        let line = &lines[index];
        if line.contains('|')
            && lines
                .get(index + 1)
                .is_some_and(|next| is_table_divider(next))
        {
            let header = split_table_row(line);
            let mut body = Vec::new();
            let divider = lines.get(index + 1).cloned().unwrap_or_default();
            let mut cursor = index + 2;
            while lines
                .get(cursor)
                .is_some_and(|row| row.contains('|') && !row.trim().is_empty())
            {
                body.push(split_table_row(&lines[cursor]));
                cursor += 1;
            }
            let mut raw = vec![header];
            raw.extend(body);
            let expanded = split_table_line_breaks(&raw);
            if let Some(header) = expanded.first() {
                output.push(render_row(header));
            }
            output.push(divider);
            output.extend(expanded.iter().skip(1).map(|row| render_row(row)));
            index = cursor;
            continue;
        }
        output.push(line.replace(CELL_BREAK, "<br>"));
        index += 1;
    }
    output.join("\n")
}
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    const TABLE: &str = "| Day | Tasks |\n|---|---|\n| Mon | Write **tests**<br>Fix bug<br/>Ship |\n| Tue | Use `<br>` here |";
    #[test]
    fn prose_and_table_cells_break_but_code_stays_verbatim() {
        let shown = markdown_breaks(&format!(
            "First<br>second\n\n{TABLE}\n\n```html\nkeep<br>me\n```"
        ));
        assert!(shown.starts_with("First\nsecond"));
        assert!(shown.contains("Fix bug"));
        assert!(shown.contains("Ship"));
        assert!(shown.contains("Use `<br>` here"));
        assert!(shown.contains("keep<br>me"));
        assert_eq!(shown.matches("<br/>").count(), 0);
        let fix = shown.find("Fix bug").unwrap();
        let ship = shown.find("Ship").unwrap();
        assert!(fix < ship);
    }
    #[test]
    fn headers_and_bold_columns_render_cleanly() {
        let header = markdown_breaks("| Name | Next<br>step |\n|---|---|\n| Ann | Ship |");
        assert!(header.contains("Next step"));
        assert!(!header.contains("Next<br>"));
        let bold =
            markdown_breaks("| Plan | Price |\n|---|---|\n| **Basic<br>Pro** | $10<br>$20 |");
        assert!(bold.contains("**Basic** | $10"));
        assert!(bold.contains("**Pro** | $20"));
        assert_eq!(split_cell_lines("2**10"), vec!["2**10"]);
        assert_eq!(split_cell_lines("`**kwargs`"), vec!["`**kwargs`"]);
    }
    #[test]
    fn nested_fences_and_non_table_pipe_lines_keep_literal_tags() {
        for text in [
            "````markdown\n```html\n<p>One<br>Two</p>\n```\n````",
            "[Way](https://example.com/?a=1&w=Paris|Lyon)<br>Continue",
        ] {
            assert!(markdown_breaks(text).contains("<br>"));
            assert!(!markdown_breaks(text).contains(CELL_BREAK));
        }
        assert_eq!(
            split_cell_lines("**Basic<br><br>Pro**"),
            vec!["**Basic**", "", "**Pro**"]
        );
    }
}
