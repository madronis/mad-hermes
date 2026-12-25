//! Clarify reply coercion.
//!
//! A clarify prompt can be answered with a numbered list, a label, free text,
//! or an explicit "Other" choice that asks the user to type an answer. Once
//! "Other" is tapped, a numeric reply is the answer itself rather than an
//! option number: with choices `1`, `2`, and `5`, typing `3` selects the third
//! option at the prompt but means the literal text `3` after "Other".

/// Sentinel returned when the user answers `skip`.
pub const SKIPPED: &str = "\u{0}skipped";

/// Word that asks to skip an open-ended clarify prompt.
pub const SKIP_WORD: &str = "skip";

/// A typed reply that did not resolve to a choice.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClarifyReply {
    /// Resolved choice text, literal answer text, a JSON array for a
    /// multi-select prompt, or [`SKIPPED`].
    Value(String),
    /// Selection-shaped text that named no in-range choice. The prompt stays
    /// armed so the user can retry.
    InvalidSelection,
    /// Free prose at a native choice prompt, which the gateway may release so
    /// the text can take the normal turn path.
    Prose,
}

/// One pending clarify prompt and its text-capture state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClarifyEntry {
    /// Choice labels in display order. An empty list is an open-ended prompt.
    pub choices: Vec<String>,
    /// Whether more than one choice may be selected.
    pub multi_select: bool,
    /// Whether the next typed message is captured as the answer.
    pub awaiting_text: bool,
    /// Whether text capture was entered through an explicit "Other" tap.
    ///
    /// This is the distinction that keeps a typed number literal. A
    /// numbered-list prompt that merely accepts free text leaves it off.
    pub literal_text: bool,
}

impl ClarifyEntry {
    /// Create a prompt with `choices`; an empty list is open-ended.
    #[must_use]
    pub fn new(choices: Vec<String>) -> Self {
        let multi_select = false;
        let awaiting_text = choices.is_empty();
        Self {
            choices,
            multi_select,
            awaiting_text,
            literal_text: false,
        }
    }

    /// Create an open-ended prompt whose next message is the answer.
    #[must_use]
    pub fn open_ended() -> Self {
        Self::new(Vec::new())
    }

    /// Enable or disable multi-select.
    #[must_use]
    pub fn with_multi_select(mut self, multi_select: bool) -> Self {
        self.multi_select = multi_select && !self.choices.is_empty();
        self
    }

    /// Enter text-capture mode. `literal` is true for an explicit "Other"
    /// choice, so a typed number is kept as typed.
    pub fn mark_awaiting_text(&mut self, literal: bool) {
        self.awaiting_text = true;
        self.literal_text = literal;
    }
}

/// Enter text-capture mode on `entry`; a thin module-level spelling for
/// gateways that route an "Other" tap through a free function.
pub fn mark_awaiting_text(entry: &mut ClarifyEntry, literal: bool) {
    entry.mark_awaiting_text(literal);
}

/// Coerce a typed reply against one prompt.
///
/// Open-ended prompts and prompts awaiting text accept any text. Exact labels
/// always resolve, and numeric picks do too unless the prompt was opened with
/// an explicit "Other" choice. A multi-select reply becomes a JSON array of
/// labels; one bad token rejects the whole reply.
#[must_use]
pub fn coerce_text_response(entry: &ClarifyEntry, response: &str) -> ClarifyReply {
    let text = response.trim();
    let is_skip = text.eq_ignore_ascii_case(SKIP_WORD);
    if entry.choices.is_empty() {
        return ClarifyReply::Value(if is_skip {
            SKIPPED.to_owned()
        } else {
            text.to_owned()
        });
    }
    let (coerced, selection_shaped) = if entry.multi_select {
        (
            coerce_multi_select(entry, text),
            selection_attempt_tokens(text, &entry.choices).is_some(),
        )
    } else {
        (coerce_single_select(entry, text), is_integer(text))
    };
    if let Some(value) = coerced {
        return ClarifyReply::Value(value);
    }
    if is_skip {
        return ClarifyReply::Value(SKIPPED.to_owned());
    }
    if entry.awaiting_text {
        return ClarifyReply::Value(text.to_owned());
    }
    if selection_shaped {
        ClarifyReply::InvalidSelection
    } else {
        ClarifyReply::Prose
    }
}

/// Resolve one token against a single-select prompt.
fn coerce_single_select(entry: &ClarifyEntry, text: &str) -> Option<String> {
    let index = if is_integer(text) && !entry.literal_text {
        integer_index(text)
    } else {
        None
    };
    index
        .and_then(|index| entry.choices.get(index))
        .map(|choice| choice.trim().to_owned())
        .or_else(|| match_label(text, &entry.choices))
}

/// Parse comma- or space-separated tokens into a JSON array of choice labels.
fn coerce_multi_select(entry: &ClarifyEntry, text: &str) -> Option<String> {
    if text.is_empty() {
        return None;
    }
    let tokens = split_tokens(text).unwrap_or_else(|| vec![text.to_owned()]);
    let mut selected = Vec::new();
    for token in tokens {
        let label = if is_integer(&token) && !entry.literal_text {
            integer_index(&token)
                .and_then(|index| entry.choices.get(index))
                .map(|choice| choice.trim().to_owned())
        } else {
            match_label(&token, &entry.choices)
        };
        let Some(label) = label else {
            return None;
        };
        if !selected.contains(&label) {
            selected.push(label);
        }
    }
    if selected.is_empty() {
        return None;
    }
    serde_json::to_string(&selected).ok()
}

/// The zero-based choice index a numeric token names, if it parses.
fn integer_index(text: &str) -> Option<usize> {
    let value = text.parse::<i64>().ok()?.checked_sub(1)?;
    usize::try_from(value).ok()
}

/// Whether `text` is an integer reply rather than prose.
fn is_integer(text: &str) -> bool {
    text.parse::<i64>().is_ok()
}

/// Comma-separated tokens, or space-separated all-numeric tokens (`1 3`).
fn split_tokens(text: &str) -> Option<Vec<String>> {
    if text.contains(',') {
        let tokens = text
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .map(str::to_owned)
            .collect::<Vec<_>>();
        return (!tokens.is_empty()).then_some(tokens);
    }
    let tokens = text
        .split_whitespace()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    (tokens.len() > 1 && tokens.iter().all(|token| is_integer(token))).then_some(tokens)
}

/// Whether `text` looks like a typed selection rather than free prose.
///
/// Comma-list labels may span up to the longest choice's word count, so a
/// label like `needs review, staging` is still treated as a selection attempt.
fn selection_attempt_tokens(text: &str, choices: &[String]) -> Option<Vec<String>> {
    let stripped = text.trim();
    if stripped.is_empty() {
        return None;
    }
    let Some(tokens) = split_tokens(stripped) else {
        return is_integer(stripped).then(|| vec![stripped.to_owned()]);
    };
    if !stripped.contains(',') {
        return Some(tokens);
    }
    let max_words = choices
        .iter()
        .map(|choice| choice.split_whitespace().count())
        .max()
        .unwrap_or(1)
        .max(1);
    tokens
        .iter()
        .all(|token| is_integer(token) || token.split_whitespace().count() <= max_words)
        .then_some(tokens)
}

/// Match a choice label case-insensitively, ignoring the `(Recommended)`
/// suffix the first choice carries by the time it reaches adapters.
fn match_label(text: &str, choices: &[String]) -> Option<String> {
    let wanted = strip_recommended(text).to_lowercase();
    choices
        .iter()
        .find(|choice| strip_recommended(choice).to_lowercase() == wanted)
        .map(|choice| choice.trim().to_owned())
}

/// Remove a trailing `(Recommended)` suffix from a label.
fn strip_recommended(value: &str) -> &str {
    const SUFFIX: &str = " (recommended)";
    let trimmed = value.trim();
    if trimmed.to_lowercase().ends_with(SUFFIX) {
        return trimmed
            .get(..trimmed.len().saturating_sub(SUFFIX.len()))
            .unwrap_or(trimmed);
    }
    trimmed
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn choices() -> Vec<String> {
        vec!["1".to_owned(), "2".to_owned(), "5".to_owned()]
    }

    #[test]
    fn number_selects_a_choice_until_other_makes_it_literal() {
        let mut entry = ClarifyEntry::new(choices());
        assert_eq!(
            coerce_text_response(&entry, "3"),
            ClarifyReply::Value("5".to_owned())
        );

        entry.mark_awaiting_text(true);
        assert_eq!(
            coerce_text_response(&entry, "3"),
            ClarifyReply::Value("3".to_owned())
        );
        assert_eq!(
            coerce_text_response(&entry, "5"),
            ClarifyReply::Value("5".to_owned()),
            "an exact label still resolves after Other"
        );
    }

    #[test]
    fn multi_select_keeps_numbers_literal_after_other() {
        let mut entry = ClarifyEntry::new(choices()).with_multi_select(true);
        assert_eq!(
            coerce_text_response(&entry, "1, 3"),
            ClarifyReply::Value(r#"["1","5"]"#.to_owned())
        );

        entry.mark_awaiting_text(true);
        assert_eq!(
            coerce_text_response(&entry, "1, 3"),
            ClarifyReply::Value("1, 3".to_owned())
        );
    }

    #[test]
    fn awaiting_text_accepts_prose_but_a_choice_prompt_reports_it() {
        let mut entry = ClarifyEntry::new(choices());
        assert_eq!(
            coerce_text_response(&entry, "a carousel actually"),
            ClarifyReply::Prose
        );
        assert_eq!(
            coerce_text_response(&entry, "9"),
            ClarifyReply::InvalidSelection
        );

        entry.mark_awaiting_text(false);
        assert_eq!(
            coerce_text_response(&entry, "a carousel actually"),
            ClarifyReply::Value("a carousel actually".to_owned())
        );
        assert_eq!(
            coerce_text_response(&entry, "9"),
            ClarifyReply::Value("9".to_owned()),
            "a numbered-list prompt that accepts text also keeps numbers literal"
        );
    }

    #[test]
    fn open_ended_and_recommended_labels_resolve_like_the_gateway() {
        assert_eq!(
            coerce_text_response(&ClarifyEntry::open_ended(), "42"),
            ClarifyReply::Value("42".to_owned())
        );
        assert_eq!(
            coerce_text_response(&ClarifyEntry::open_ended(), "skip"),
            ClarifyReply::Value(SKIPPED.to_owned())
        );

        let entry = ClarifyEntry::new(vec![
            "staging (Recommended)".to_owned(),
            "production".to_owned(),
        ]);
        assert_eq!(
            coerce_text_response(&entry, "STAGING"),
            ClarifyReply::Value("staging (Recommended)".to_owned())
        );
    }
}
