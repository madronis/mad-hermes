//! Long-paste policy for the terminal composer.
//!
//! A paste stays ordinary editable text below the configured thresholds. A
//! larger one becomes a collapsed placeholder, and a paste the composer would
//! run on Enter (a slash or shell command, or JSX interpolation) collapses
//! sooner. A read split inside `{!...}` collapses immediately: judged alone,
//! the unfinished piece looks inert, but once its pieces join the complete
//! expression would reach the composer as executable-looking text.
//!
//! The placeholder label is inert. It never carries a live `{!` sequence, so
//! the composer cannot read its own label as the start of an expression.

/// Lines at which an ordinary paste collapses by default.
pub const DEFAULT_PASTE_COLLAPSE_LINES: usize = 50;
/// Characters at which an ordinary paste collapses by default.
pub const DEFAULT_PASTE_COLLAPSE_CHARS: usize = 10_000;
/// Lines at which a paste that would run as a command collapses.
pub const COMMAND_PASTE_COLLAPSE_LINES: usize = 5;
/// Characters at which a paste that would run as a command collapses.
pub const COMMAND_PASTE_COLLAPSE_CHARS: usize = 2_000;

/// Why a paste crossed a collapse threshold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PasteCollapseReason {
    /// The configured ordinary line limit.
    Lines,
    /// The configured ordinary character limit.
    Characters,
    /// The tighter command line limit.
    CommandLines,
    /// The tighter command character limit.
    CommandCharacters,
    /// A split read ended inside `{!...}`, which must not join into text.
    SplitInterpolation,
}

/// Configured paste-collapse thresholds.
///
/// Each value is independent: `0` turns that check off, and a custom value is
/// never replaced by the tighter command default.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PasteLimits {
    /// Line threshold for an ordinary paste.
    pub lines: usize,
    /// Character threshold for an ordinary paste.
    pub chars: usize,
}

impl Default for PasteLimits {
    fn default() -> Self {
        Self {
            lines: DEFAULT_PASTE_COLLAPSE_LINES,
            chars: DEFAULT_PASTE_COLLAPSE_CHARS,
        }
    }
}

impl PasteLimits {
    /// Construct thresholds from configured line and character values.
    #[must_use]
    pub const fn new(lines: usize, chars: usize) -> Self {
        Self { lines, chars }
    }
}

/// What the composer should do with one paste read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PasteDecision {
    /// Whether the paste becomes a collapsed placeholder.
    pub collapse: bool,
    /// The threshold that decided a collapse, when one did.
    pub reason: Option<PasteCollapseReason>,
    /// Number of lines the read contains.
    pub line_count: usize,
    /// Number of Unicode scalar values the read contains.
    pub char_count: usize,
    /// Whether the read would run as a command if left as composer text.
    pub command: bool,
    /// The inert placeholder label to insert instead of the text.
    pub label: Option<String>,
}

/// One collapsed paste retained until its token is submitted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PastePlaceholder {
    /// Inert token inserted into the composer.
    pub token: String,
    /// Full original text sent in place of the token.
    pub text: String,
}

/// Count the lines one paste read carries.
///
/// A trailing newline opens a final line, matching the classic CLI's
/// `count('\n') + 1` accounting. An empty read counts as one line.
#[must_use]
pub fn paste_line_count(text: &str) -> usize {
    text.split('\n').count()
}

/// Whether `text` would be treated as a runnable command if left as composer
/// text.
///
/// A leading slash or shell bang is a command. `{!...}` is JSX interpolation
/// (or a shell-escape spelling) and is judged complete unless `partial` says
/// this read is one piece of a larger paste, in which case an unfinished
/// `{!` counts too.
#[must_use]
pub fn paste_is_command(text: &str, partial: bool) -> bool {
    if text.trim_start().starts_with(['/', '!']) {
        return true;
    }
    if partial {
        return text.contains("{!");
    }
    text.match_indices("{!")
        .any(|(index, _)| text[index + 2..].contains('}'))
}

/// Whether a paste read collapses, and why.
///
/// A split read that contains `{!` always collapses, even when both configured
/// checks are off: once the pieces join, the completed interpolation would be
/// composer input the person never reviewed as a whole.
#[must_use]
pub fn paste_decision(
    text: &str,
    limits: PasteLimits,
    partial: bool,
    placeholder_index: usize,
) -> PasteDecision {
    let line_count = paste_line_count(text);
    let char_count = text.chars().count();
    if partial && text.contains("{!") {
        return PasteDecision {
            collapse: true,
            reason: Some(PasteCollapseReason::SplitInterpolation),
            line_count,
            char_count,
            command: true,
            label: Some(paste_placeholder_label(placeholder_index, text, line_count)),
        };
    }
    let command = paste_is_command(text, partial);
    let lines = if command && limits.lines == DEFAULT_PASTE_COLLAPSE_LINES {
        COMMAND_PASTE_COLLAPSE_LINES
    } else {
        limits.lines
    };
    let chars = if command && limits.chars == DEFAULT_PASTE_COLLAPSE_CHARS {
        COMMAND_PASTE_COLLAPSE_CHARS
    } else {
        limits.chars
    };
    let reason = if lines > 0 && line_count >= lines {
        Some(if command {
            PasteCollapseReason::CommandLines
        } else {
            PasteCollapseReason::Lines
        })
    } else if chars > 0 && char_count >= chars {
        Some(if command {
            PasteCollapseReason::CommandCharacters
        } else {
            PasteCollapseReason::Characters
        })
    } else {
        None
    };
    PasteDecision {
        collapse: reason.is_some(),
        reason,
        line_count,
        char_count,
        command,
        label: reason.map(|_| paste_placeholder_label(placeholder_index, text, line_count)),
    }
}

/// Build the inert label that stands in for a collapsed paste.
///
/// The preview keeps the head and tail of the paste with terminal controls
/// removed. Every live `{!` becomes `{ !`, so the composer cannot read its own
/// placeholder as an interpolation expression.
#[must_use]
pub fn paste_placeholder_label(index: usize, text: &str, line_count: usize) -> String {
    let preview = edge_preview(text).replace("{!", "{ !");
    let char_count = text.chars().count();
    format!("[Pasted text #{index}: {line_count} lines, {char_count} chars: {preview}]")
}

/// Keep the first 16 and last 28 characters of a single-line preview.
fn edge_preview(text: &str) -> String {
    let sanitized: String = text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .collect();
    let compact = sanitized.split_whitespace().collect::<Vec<_>>().join(" ");
    let characters: Vec<char> = compact.chars().collect();
    if characters.len() <= 44 {
        return compact;
    }
    let head: String = characters.iter().copied().take(16).collect();
    let tail: String = characters
        .iter()
        .copied()
        .skip(characters.len().saturating_sub(28))
        .collect();
    format!("{head}...{tail}")
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    fn lines(count: usize) -> String {
        (0..count)
            .map(|index| format!("line {index}"))
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn ordinary_pastes_stay_text_below_fifty_lines_and_ten_thousand_chars() {
        let defaults = PasteLimits::default();
        for (name, text) in [
            ("49 lines", lines(49)),
            ("9,900 characters", "x".repeat(9_900)),
        ] {
            let decision = paste_decision(&text, defaults, false, 1);
            assert!(!decision.collapse, "{name} must stay editable text");
        }
        for (name, text, expected) in [
            ("50 lines", lines(50), PasteCollapseReason::Lines),
            (
                "10,000 characters",
                "x".repeat(10_000),
                PasteCollapseReason::Characters,
            ),
        ] {
            let decision = paste_decision(&text, defaults, false, 1);
            assert!(decision.collapse, "{name} must collapse");
            assert_eq!(decision.reason, Some(expected));
        }
    }

    #[test]
    fn a_command_paste_collapses_at_the_tighter_defaults() {
        let defaults = PasteLimits::default();
        for (name, text, reason) in [
            (
                "slash transcript",
                format!("/new\n{}", lines(25)),
                PasteCollapseReason::CommandLines,
            ),
            (
                "notebook cell",
                format!("!pip install x\n{}", lines(12)),
                PasteCollapseReason::CommandLines,
            ),
            (
                "JSX interpolation",
                format!("{}\n{{!loading && ready}}", lines(25)),
                PasteCollapseReason::CommandLines,
            ),
            (
                "long slash command",
                format!("/new {}", "x".repeat(2_000)),
                PasteCollapseReason::CommandCharacters,
            ),
        ] {
            let decision = paste_decision(&text, defaults, false, 1);
            assert!(decision.collapse, "{name} must collapse");
            assert_eq!(decision.reason, Some(reason), "{name}");
        }
        // A transcript that merely starts with a word is not a command.
        let plain = format!("make test\n{}", lines(25));
        assert!(!paste_decision(&plain, defaults, false, 1).collapse);
    }

    #[test]
    fn a_split_read_inside_interpolation_always_collapses() {
        let defaults = PasteLimits::default();
        let decision = paste_decision("const view = {!load", defaults, true, 3);
        assert!(decision.collapse);
        assert_eq!(
            decision.reason,
            Some(PasteCollapseReason::SplitInterpolation)
        );
        let label = decision.label.expect("a collapse carries a label");
        assert!(
            !label.contains("{!"),
            "placeholder label exposes {{!: {label:?}"
        );
        assert!(label.contains("{ !"));

        // The same unfinished spelling judged as a whole read is inert text.
        assert!(!paste_decision("const view = {!load", defaults, false, 1).collapse);
    }

    #[test]
    fn zero_disables_an_ordinary_check_but_never_the_split_interpolation_guard() {
        let disabled = PasteLimits::new(0, 0);
        let huge = "x".repeat(20_000);
        assert!(!paste_decision(&huge, disabled, false, 1).collapse);
        assert!(paste_decision("const view = {!load", disabled, true, 1).collapse);
    }

    #[test]
    fn a_custom_threshold_is_never_replaced_by_the_command_default() {
        let custom = PasteLimits::new(12, 4_000);
        let transcript = format!("/new\n{}", lines(9));
        assert!(
            !paste_decision(&transcript, custom, false, 1).collapse,
            "a custom line threshold below the command default is honored"
        );
        let ten_lines = format!("/new\n{}", lines(9));
        assert!(
            paste_decision(&ten_lines, PasteLimits::new(10, 4_000), false, 1).collapse,
            "the custom threshold itself still applies"
        );
    }

    #[test]
    fn the_label_never_contains_live_interpolation_or_terminal_controls() {
        let label = paste_placeholder_label(7, "head {!payload} tail\u{1b}[31m", 2);
        assert!(!label.contains("{!"));
        assert!(!label.contains('\u{1b}'));
        assert!(label.starts_with("[Pasted text #7: 2 lines"));
    }

    #[test]
    fn a_paste_at_the_default_boundary_keeps_its_whole_text() {
        let text = "x".repeat(9_900);
        let decision = paste_decision(&text, PasteLimits::default(), false, 1);
        assert!(!decision.collapse);
        assert_eq!(decision.char_count, 9_900);
        assert_eq!(decision.line_count, 1);
    }
}
