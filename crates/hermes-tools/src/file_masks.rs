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

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::path::Path;

    use super::{HIDDEN_VALUE_PREFIX, hidden_value_error};
    use crate::file_masks::{added_masks, hidden_lines, masks};

    fn synthetic_key() -> String {
        format!("sk-{}", "SyntheticWave63cValue".repeat(2))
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
