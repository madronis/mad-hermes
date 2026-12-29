//! Wave 27 parity helpers for terminal, file-tool, CLI, vault, GitHub, and UTF-16 behaviour.
//!
//! This module is a self-contained, pure-Rust port of the functional groups landed between
//! `a1e8d773f09` and `cb37012adb4`. It is intentionally independent of the rest of the crate so
//! each guard can be exercised without a backend, an operating-system keychain, or a network:
//!
//! - terminal command validation and tmux DCS passthrough for desktop notifications;
//! - missing-folder diagnostics, tool-schema JSON encodability, bounded search teardown, grep
//!   warning separation, patch non-regular-file refusal, notice command shortening, and visible
//!   edit-preview controls;
//! - clean broken-pipe handling, update failure classification, bounded keychain reads, and cron
//!   doctor credential re-checks;
//! - GitHub token capture, release job-listing retries, whitespace-only vault redaction, and empty
//!   UTF-16 files.
//!
//! Every helper is deterministic. Timeouts that need a real blocked thread are isolated in
//! `BoundedKeychain`; all other timing is modelled on a virtual clock.

#![forbid(unsafe_code)]
#![allow(clippy::similar_names)]

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, Write};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard};
use std::thread::{self, JoinHandle};
use std::time::Duration;

use serde_json::{Map, Number, Value};
use thiserror::Error;

// ---------------------------------------------------------------------------
// Group 1: terminal NUL guard and tmux OSC notifications
// ---------------------------------------------------------------------------

/// Diagnostic returned when a terminal command contains an embedded NUL byte.
pub const EMBEDDED_NUL_COMMAND_ERROR: &str = "Invalid command: embedded NUL bytes cannot be executed. Use an escaped shell sequence or write binary data through a file instead.";

/// Why a terminal command can never reach a backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum TerminalCommandError {
    /// The command contains an embedded NUL byte.
    #[error(
        "Invalid command: embedded NUL bytes cannot be executed. Use an escaped shell sequence or write binary data through a file instead."
    )]
    EmbeddedNul,
}

/// Return the malformed-command diagnostic for `command`, or `None` when it is valid.
///
/// The check is deliberately first: a caller must be able to reject a malformed command before it
/// resolves environment configuration or provisions any backend.
#[must_use]
pub fn malformed_command_error(command: &str) -> Option<String> {
    command
        .contains('\0')
        .then(|| EMBEDDED_NUL_COMMAND_ERROR.to_owned())
}

/// Return the malformed-command diagnostic for an optional command value.
///
/// A missing value is reported as a non-string command. The NUL check runs only for a present
/// value.
pub fn malformed_command_value_error(command: Option<&str>) -> Option<String> {
    match command {
        None => Some("Invalid command: expected string".to_owned()),
        Some(value) => malformed_command_error(value),
    }
}

/// Reject a malformed terminal command before any backend can be configured.
///
/// # Errors
///
/// Returns `TerminalCommandError` when `command` contains an embedded NUL byte.
pub fn validate_terminal_command(command: &str) -> Result<(), TerminalCommandError> {
    if command.contains('\0') {
        Err(TerminalCommandError::EmbeddedNul)
    } else {
        Ok(())
    }
}

/// A failure while preparing a terminal execution.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TerminalPreparationError<E> {
    /// The command itself is malformed, so no backend setup was attempted.
    InvalidCommand(TerminalCommandError),
    /// The command was valid and the backend setup failed.
    Backend(E),
}

/// Validate `command` first, then run `backend_setup`.
///
/// The ordering is part of the contract: a command carrying a NUL byte returns
/// `InvalidCommand` without invoking the closure, so no backend is provisioned for input that no
/// shell could execute.
///
/// # Errors
///
/// Returns `InvalidCommand` for a malformed command, or `Backend` when backend setup fails.
pub fn prepare_terminal_execution<B, E, F>(
    command: &str,
    backend_setup: F,
) -> Result<B, TerminalPreparationError<E>>
where
    F: FnOnce() -> Result<B, E>,
{
    validate_terminal_command(command).map_err(TerminalPreparationError::InvalidCommand)?;
    backend_setup().map_err(TerminalPreparationError::Backend)
}

/// The tmux DCS passthrough prefix.
pub const TMUX_PASSTHROUGH_PREFIX: &str = "\u{1b}Ptmux;";

/// The tmux DCS passthrough terminator.
pub const TMUX_PASSTHROUGH_SUFFIX: &str = "\u{1b}\\";

/// Wrap one terminal sequence in tmux's DCS passthrough.
///
/// tmux swallows a bare OSC notification instead of forwarding it. A passthrough carries the
/// sequence intact to the outer terminal, but every inner ESC byte must be doubled so tmux does
/// not end the DCS early.
#[must_use]
pub fn tmux_passthrough(sequence: &str) -> String {
    let escaped = sequence.replace('\u{1b}', "\u{1b}\u{1b}");
    let prefix = TMUX_PASSTHROUGH_PREFIX;
    let suffix = TMUX_PASSTHROUGH_SUFFIX;
    format!("{prefix}{escaped}{suffix}")
}

/// Build an OSC 9 desktop notification without the leading bell.
///
/// Every C0 control, DEL, and C1 control is removed from the message before it is placed inside
/// the OSC payload. In particular, an embedded ESC or BEL cannot terminate the notification early
/// or start a second terminal sequence.
#[must_use]
pub fn osc9_desktop_notification(context: &str) -> String {
    let context: String = context
        .chars()
        .filter(|character| !character.is_control())
        .collect();
    format!("\u{1b}]9;Hermes: {context}\u{7}")
}

/// Build the bell plus OSC 9 desktop notification, wrapped for tmux when requested.
#[must_use]
pub fn desktop_notification_sequence(context: &str, in_tmux: bool) -> String {
    let notification = osc9_desktop_notification(context);
    let body = if in_tmux {
        tmux_passthrough(&notification)
    } else {
        notification
    };
    format!("\u{7}{body}")
}

// ---------------------------------------------------------------------------
// Group 2: read_file missing-folder diagnostics
// ---------------------------------------------------------------------------

/// How the highest missing path component exists.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingComponentKind {
    /// The component is absent, so the missing folder is named.
    Folder,
    /// The component exists but is a file, not a folder.
    File,
}

/// A missing-folder diagnosis for a read that never reached the file itself.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MissingFolderDiagnosis {
    /// The highest path component that is missing.
    pub missing_path: String,
    /// The nearest ancestor that exists as a folder.
    pub nearest_existing: String,
    /// Whether the missing component is absent or is a file.
    pub kind: MissingComponentKind,
    /// The full `File not found` error, including the folder note.
    pub error: String,
    /// Up to five visible siblings of the missing component, best match first.
    pub similar_files: Vec<String>,
}

/// Maximum number of visible entries considered as suggestions.
pub const MAX_VISIBLE_SUGGESTIONS: usize = 50;

/// Maximum number of suggestions returned.
pub const MAX_SIMILAR_FILES: usize = 5;

/// Build a missing-folder diagnosis from injected path probes and a directory lister.
///
/// `list_visible` returns only names the current backend can actually see. Returning `None`
/// means the directory cannot be searched, in which case this function makes no claim at all.
/// The diagnostic names the highest missing component (the first absent folder from the root),
/// its nearest existing ancestor, and up to five visible sibling folders.
pub fn diagnose_missing_folder<D, F, L>(
    path: &str,
    mut is_dir: D,
    mut is_file: F,
    mut list_visible: L,
) -> Option<MissingFolderDiagnosis>
where
    D: FnMut(&str) -> bool,
    F: FnMut(&str) -> bool,
    L: FnMut(&str) -> Option<Vec<String>>,
{
    let parent = parent_path(path);
    if is_dir(&parent) {
        return None;
    }

    let mut missing = parent;
    let mut nearest = parent_path(&missing);
    while !is_dir(&nearest) {
        if nearest == missing {
            return None;
        }
        missing = nearest;
        nearest = parent_path(&missing);
    }

    let visible = list_visible(&nearest)?;
    let kind = if is_file(&missing) {
        MissingComponentKind::File
    } else {
        MissingComponentKind::Folder
    };
    let why = match kind {
        MissingComponentKind::File => format!("{missing} is a file, not a folder."),
        MissingComponentKind::Folder => format!(
            "The folder {missing} does not exist. The nearest folder that does is {nearest}."
        ),
    };
    let wanted = basename(&missing);
    let similar_files = similar_names(&visible, &wanted, &nearest);
    Some(MissingFolderDiagnosis {
        missing_path: missing,
        nearest_existing: nearest,
        kind,
        error: format!("File not found: {path}\n\n{why}"),
        similar_files,
    })
}

/// Build a missing-folder diagnosis for a real filesystem path.
///
/// Only names visible through a normal directory listing are suggested: dot entries are skipped
/// and the listing is capped at [`MAX_VISIBLE_SUGGESTIONS`]. An unreadable nearest folder produces
/// no diagnosis rather than a claim about entries that could not be seen.
pub fn diagnose_missing_folder_on_disk(path: &Path) -> Option<MissingFolderDiagnosis> {
    let shown_path = path.to_string_lossy().into_owned();
    diagnose_missing_folder(
        &shown_path,
        |candidate| Path::new(candidate).is_dir(),
        |candidate| Path::new(candidate).is_file(),
        list_visible_entries,
    )
}

fn list_visible_entries(dir_path: &str) -> Option<Vec<String>> {
    let entries = std::fs::read_dir(dir_path).ok()?;
    let names = entries
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().into_string().ok());
    Some(bounded_visible_names(names))
}

fn bounded_visible_names<I, S>(entries: I) -> Vec<String>
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let mut names = Vec::with_capacity(MAX_VISIBLE_SUGGESTIONS);
    let mut entries = entries.into_iter();
    while names.len() < MAX_VISIBLE_SUGGESTIONS {
        let Some(entry) = entries.next() else {
            break;
        };
        let entry = entry.as_ref();
        if !entry.starts_with('.') {
            names.push(entry.to_owned());
        }
    }
    names.sort();
    names
}

/// Join a directory listing name using the path syntax the listing came from.
///
/// A POSIX listing keeps `/` even on a Windows host talking to SSH or Docker. A local Windows
/// drive path keeps `\`.
#[must_use]
pub fn join_listing_path(dir_path: &str, name: &str) -> String {
    if name.is_empty() {
        return dir_path.to_owned();
    }
    if dir_path.is_empty() {
        return name.to_owned();
    }
    if is_bare_windows_drive(dir_path) {
        return format!("{dir_path}{name}");
    }
    if dir_path.ends_with('/') || dir_path.ends_with('\\') {
        return format!("{dir_path}{name}");
    }
    let separator = listing_separator(dir_path);
    format!("{dir_path}{separator}{name}")
}

fn listing_separator(dir_path: &str) -> char {
    if dir_path.starts_with('/') {
        '/'
    } else if dir_path.contains('\\') || looks_like_windows_drive(dir_path) {
        '\\'
    } else {
        '/'
    }
}

fn looks_like_windows_drive(path: &str) -> bool {
    let mut characters = path.chars();
    matches!(
        (characters.next(), characters.next()),
        (Some(letter), Some(':')) if letter.is_ascii_alphabetic()
    )
}

fn is_bare_windows_drive(path: &str) -> bool {
    path.len() == 2 && looks_like_windows_drive(path)
}

/// Return up to five entries from one directory listing that resemble `filename`.
///
/// The scoring mirrors the upstream tool: exact name, same stem with another extension, prefix,
/// substring in either direction, same extension with enough shared characters, then a near-miss
/// spelling. Tie order is the listing order.
#[must_use]
pub fn similar_names<S: AsRef<str>>(names: &[S], filename: &str, dir_path: &str) -> Vec<String> {
    let lower_name = filename.to_lowercase();
    let (name_stem, name_ext) = split_extension(&lower_name);
    let mut ranked: Vec<(u16, String)> = Vec::new();

    for candidate in names {
        let candidate = candidate.as_ref();
        if candidate.is_empty() {
            continue;
        }
        let lower = candidate.to_lowercase();
        let (candidate_stem, candidate_ext) = split_extension(&lower);
        let mut score = 0_u16;
        if lower == lower_name {
            score = 100;
        } else if candidate_stem == name_stem {
            score = 90;
        } else if lower.starts_with(lower_name.as_str()) || lower_name.starts_with(lower.as_str()) {
            score = 70;
        } else if lower.contains(lower_name.as_str()) {
            score = 60;
        } else if lower_name.contains(lower.as_str()) && lower.chars().count() > 2 {
            score = 40;
        } else if !name_ext.is_empty() && candidate_ext == name_ext {
            let candidate_chars: BTreeSet<char> = lower.chars().collect();
            let wanted_chars: BTreeSet<char> = lower_name.chars().collect();
            let common = candidate_chars.intersection(&wanted_chars).count();
            let longest = lower.chars().count().max(lower_name.chars().count());
            if common.saturating_mul(10) >= longest.saturating_mul(4) {
                score = 30;
            }
        }
        if score == 0 && similarity_at_least_80(&lower_name, &lower) {
            score = 50;
        }
        if score > 0 {
            ranked.push((score, join_listing_path(dir_path, candidate)));
        }
    }

    ranked.sort_by_key(|entry| std::cmp::Reverse(entry.0));
    ranked
        .into_iter()
        .take(MAX_SIMILAR_FILES)
        .map(|(_, path)| path)
        .collect()
}

fn split_extension(filename: &str) -> (&str, &str) {
    if let Some(index) = filename.rfind('.')
        && index > 0
    {
        return filename.split_at(index);
    }
    (filename, "")
}

fn similarity_at_least_80(source: &str, target: &str) -> bool {
    let source_len = source.chars().count();
    let target_len = target.chars().count();
    let lcs = longest_common_subsequence(source, target);
    lcs.saturating_mul(20) >= source_len.saturating_add(target_len).saturating_mul(8)
}

fn longest_common_subsequence(source: &str, target: &str) -> usize {
    let source_chars: Vec<char> = source.chars().collect();
    let target_chars: Vec<char> = target.chars().collect();
    let mut table = vec![
        vec![0_usize; target_chars.len().saturating_add(1)];
        source_chars.len().saturating_add(1)
    ];
    for (source_index, source_character) in source_chars.iter().enumerate() {
        for (target_index, target_character) in target_chars.iter().enumerate() {
            table[source_index + 1][target_index + 1] = if source_character == target_character {
                table[source_index][target_index] + 1
            } else {
                table[source_index + 1][target_index].max(table[source_index][target_index + 1])
            };
        }
    }
    table
        .get(source_chars.len())
        .and_then(|row| row.get(target_chars.len()))
        .copied()
        .unwrap_or(0)
}

fn unc_share_root(path: &str) -> Option<&str> {
    let rest = path
        .strip_prefix("\\\\")
        .or_else(|| path.strip_prefix("//"))?;
    let server_end = rest.find(&['/', '\\'][..])?;
    if server_end == 0 {
        return None;
    }
    let after_server = &rest[server_end + 1..];
    let share_end = after_server
        .find(&['/', '\\'][..])
        .unwrap_or(after_server.len());
    if share_end == 0 {
        return None;
    }
    Some(&path[..2 + server_end + 1 + share_end])
}

fn parent_path(path: &str) -> String {
    let trimmed = path.trim_end_matches(&['/', '\\'][..]);
    if trimmed.is_empty() {
        return if path.starts_with('\\') {
            "\\".to_owned()
        } else {
            "/".to_owned()
        };
    }
    if is_bare_windows_drive(trimmed) {
        return format!("{trimmed}\\");
    }
    if let Some(root) = unc_share_root(trimmed)
        && trimmed == root
    {
        return root.to_owned();
    }
    let Some(index) = trimmed.rfind(&['/', '\\'][..]) else {
        if looks_like_windows_drive(trimmed) {
            return trimmed
                .get(..2)
                .map_or_else(|| ".".to_owned(), str::to_owned);
        }
        return ".".to_owned();
    };
    if index == 0 {
        return if trimmed.starts_with('\\') {
            "\\".to_owned()
        } else {
            "/".to_owned()
        };
    }
    let parent = &trimmed[..index];
    if let Some(root) = unc_share_root(trimmed)
        && parent.len() < root.len()
    {
        return root.to_owned();
    }
    if parent.ends_with(':') {
        format!("{parent}\\")
    } else {
        parent.to_owned()
    }
}

fn basename(path: &str) -> String {
    let trimmed = path.trim_end_matches(&['/', '\\'][..]);
    trimmed
        .rsplit(&['/', '\\'][..])
        .next()
        .unwrap_or(trimmed)
        .to_owned()
}

/// Whether an error carries a missing-folder note rather than a plain missing-file result.
#[must_use]
pub fn is_missing_folder_note(error: &str) -> bool {
    error.starts_with("File not found:") && error.contains("\n\n")
}

/// Extract the inline file name from a `File not found` error.
///
/// Only the first paragraph is considered, so a following folder note full of paths cannot
/// replace the file name. Both `/` and `\` separators are understood.
pub fn inline_missing_file_name(error: &str) -> Option<String> {
    let (_, tail) = error.split_once("File not found:")?;
    let first_paragraph = tail.trim();
    let first_line = first_paragraph
        .split_once('\n')
        .map_or(first_paragraph, |(before, _)| before)
        .trim();
    if first_line.is_empty() {
        return None;
    }
    if first_line.contains('/') || first_line.contains('\\') {
        let normalized = first_line.replace('\\', "/");
        return normalized
            .rsplit('/')
            .next()
            .filter(|name| !name.is_empty())
            .map(str::to_owned);
    }
    Some(first_line.to_owned())
}

/// Build the inline transcript tag for a missing file, preserving the file name.
pub fn file_not_found_display_tag(error: &str) -> Option<String> {
    inline_missing_file_name(error).map(|name| format!(" [File not found: {name}]"))
}

/// A task-scoped cache of plain missing-file results.
///
/// A result carrying a missing-folder note is never recorded. The cache re-checks only the file,
/// so replaying a folder note after the folder has appeared would repeat a stale claim.
#[derive(Debug, Default)]
pub struct ReadMissCache {
    entries: BTreeMap<String, String>,
}

impl ReadMissCache {
    /// Create an empty miss cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a plain missing-file miss.
    ///
    /// Returns `false` for a folder note or any error that is not a missing-file result.
    pub fn record(&mut self, resolution: &str, error: &str) -> bool {
        if !error.starts_with("File not found:") || is_missing_folder_note(error) {
            return false;
        }
        self.entries.insert(resolution.to_owned(), error.to_owned());
        true
    }

    /// Return the cached error for a resolution, if any.
    pub fn get(&self, resolution: &str) -> Option<&str> {
        self.entries.get(resolution).map(String::as_str)
    }

    /// Drop every cached miss.
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

// ---------------------------------------------------------------------------
// Group 2: tool schema JSON encodability
// ---------------------------------------------------------------------------

/// Maximum schema nesting depth accepted for registration.
pub const MAX_SCHEMA_DEPTH: usize = 128;

/// A schema value that may be impossible to encode as JSON.
///
/// The variants mirror JSON values plus two explicit failure cases: a non-finite float and a
/// cyclic reference. An owned tree cannot contain a real cycle, so a cycle is represented by the
/// explicit `CyclicReference` variant.
#[derive(Debug, Clone, PartialEq)]
pub enum SchemaValue {
    /// A JSON null.
    Null,
    /// A JSON boolean.
    Bool(bool),
    /// A signed integer.
    Integer(i64),
    /// A floating-point number. NaN and infinities are refused.
    Float(f64),
    /// A string.
    String(String),
    /// An array of schema values.
    Array(Vec<SchemaValue>),
    /// An object of schema values.
    Object(BTreeMap<String, SchemaValue>),
    /// A self-reference that JSON cannot encode.
    CyclicReference(String),
}

/// Why a [`SchemaValue`] cannot be represented as JSON.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
pub enum SchemaValueError {
    /// The value contains NaN or infinity.
    #[error("non-finite float (NaN or infinity)")]
    NonFiniteFloat,
    /// The value contains a cyclic reference.
    #[error("cyclic reference")]
    CyclicReference,
    /// The value nests deeper than [`MAX_SCHEMA_DEPTH`].
    #[error("nesting exceeds {limit} levels")]
    TooDeep {
        /// The configured depth limit.
        limit: usize,
    },
}

impl SchemaValue {
    /// Convert this value into a JSON value, refusing non-encodable content.
    ///
    /// # Errors
    ///
    /// Returns [`SchemaValueError::NonFiniteFloat`] for NaN or infinity,
    /// [`SchemaValueError::CyclicReference`] for an explicit cycle, and
    /// [`SchemaValueError::TooDeep`] past [`MAX_SCHEMA_DEPTH`].
    pub fn to_json_value(&self) -> Result<Value, SchemaValueError> {
        self.to_json_value_at(0)
    }

    fn to_json_value_at(&self, depth: usize) -> Result<Value, SchemaValueError> {
        if depth > MAX_SCHEMA_DEPTH {
            return Err(SchemaValueError::TooDeep {
                limit: MAX_SCHEMA_DEPTH,
            });
        }
        match self {
            Self::Null => Ok(Value::Null),
            Self::Bool(flag) => Ok(Value::Bool(*flag)),
            Self::Integer(number) => Ok(Value::Number(Number::from(*number))),
            Self::Float(number) => Number::from_f64(*number)
                .map(Value::Number)
                .ok_or(SchemaValueError::NonFiniteFloat),
            Self::String(text) => Ok(Value::String(text.clone())),
            Self::Array(items) => {
                let mut converted = Vec::new();
                for child in items {
                    converted.push(child.to_json_value_at(depth.saturating_add(1))?);
                }
                Ok(Value::Array(converted))
            }
            Self::Object(fields) => {
                let mut converted = Map::new();
                for (key, value) in fields {
                    converted.insert(
                        key.clone(),
                        value.to_json_value_at(depth.saturating_add(1))?,
                    );
                }
                Ok(Value::Object(converted))
            }
            Self::CyclicReference(_) => Err(SchemaValueError::CyclicReference),
        }
    }
}

/// A rejected tool schema, naming only the tool that failed.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("Tool {name:?}: schema is not JSON-serializable: {source}")]
pub struct ToolSchemaError {
    /// The rejected tool name.
    pub name: String,
    /// The reason JSON could not encode the schema.
    #[source]
    pub source: SchemaValueError,
}

#[derive(Debug, Clone)]
struct RegisteredSchema {
    toolset: String,
    schema: Value,
}

/// A small registry that refuses only the tool whose schema JSON cannot encode.
#[derive(Debug, Default)]
pub struct ToolSchemaRegistry {
    tools: BTreeMap<String, RegisteredSchema>,
}

impl ToolSchemaRegistry {
    /// Create an empty schema registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one tool schema.
    ///
    /// # Errors
    ///
    /// Returns a [`ToolSchemaError`] naming `name` when its schema cannot be encoded.
    pub fn register(
        &mut self,
        name: &str,
        toolset: &str,
        schema: &SchemaValue,
    ) -> Result<(), ToolSchemaError> {
        let converted = schema.to_json_value().map_err(|source| ToolSchemaError {
            name: name.to_owned(),
            source,
        })?;
        self.tools.insert(
            name.to_owned(),
            RegisteredSchema {
                toolset: toolset.to_owned(),
                schema: converted,
            },
        );
        Ok(())
    }

    /// Register a plugin's tools, skipping a bad schema without dropping its siblings.
    ///
    /// Every tool is attempted independently. The returned errors name the rejected tools; all
    /// other tools in `plugin_tools` remain registered.
    pub fn register_plugin_tools(
        &mut self,
        toolset: &str,
        plugin_tools: &[(String, SchemaValue)],
    ) -> Vec<ToolSchemaError> {
        let mut rejections = Vec::new();
        for (name, schema) in plugin_tools {
            if let Err(rejection) = self.register(name, toolset, schema) {
                rejections.push(rejection);
            }
        }
        rejections
    }

    /// Return the registered tool names in deterministic order.
    #[must_use]
    pub fn definition_names(&self) -> Vec<String> {
        self.tools.keys().cloned().collect()
    }

    /// Return the registered JSON schemas in name order.
    #[must_use]
    pub fn definitions(&self) -> Vec<Value> {
        self.tools
            .values()
            .map(|entry| entry.schema.clone())
            .collect()
    }

    /// Return the plugin toolset that registered `name`.
    pub fn toolset_of(&self, name: &str) -> Option<&str> {
        self.tools.get(name).map(|entry| entry.toolset.as_str())
    }

    /// Whether no tool schema has been registered.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tools.is_empty()
    }
}

// ---------------------------------------------------------------------------
// Group 2: bounded search teardown and grep warning separation
// ---------------------------------------------------------------------------

/// Initial poll interval for a page-filled search teardown.
pub const FAST_POLL_INITIAL: Duration = Duration::from_millis(1);

/// Maximum poll interval for a page-filled search teardown.
pub const FAST_POLL_MAX: Duration = Duration::from_millis(50);

/// Poll interval for ordinary terminal group teardown.
pub const NORMAL_POLL_INTERVAL: Duration = Duration::from_millis(50);

/// Time allowed after TERM before KILL.
pub const TERM_GRACE: Duration = Duration::from_secs(1);

/// State of the search child when a page has filled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchProcessState {
    /// The child is still running and can be polled promptly.
    Running,
    /// The child has already exited, so no teardown is needed.
    Exited,
    /// The search hit its timeout and must keep the ordinary teardown timing.
    TimedOut,
}

/// Use the fast poll only when a bounded page filled while the child is still running.
#[must_use]
pub fn fast_poll_for_page_fill(page_filled: bool, state: SearchProcessState) -> bool {
    page_filled && state == SearchProcessState::Running
}

/// A stateful poll schedule that starts quickly and backs off to the normal interval.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundedExitProbe {
    pause: Duration,
    fast_poll: bool,
}

impl BoundedExitProbe {
    /// Create a probe for fast or ordinary teardown.
    #[must_use]
    pub fn new(fast_poll: bool) -> Self {
        Self {
            pause: if fast_poll {
                FAST_POLL_INITIAL
            } else {
                NORMAL_POLL_INTERVAL
            },
            fast_poll,
        }
    }

    /// Return the next poll interval and advance the fast schedule.
    pub fn next_pause(&mut self) -> Duration {
        let current = self.pause;
        if self.fast_poll {
            self.pause = (self.pause * 2).min(FAST_POLL_MAX);
        }
        current
    }
}

/// A deterministic model of a bounded search teardown wait.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SearchTeardownReport {
    /// Virtual time waited after TERM.
    pub waited: Duration,
    /// Number of polls made during the wait.
    pub polls: usize,
    /// Whether the process group needed SIGKILL.
    pub killed: bool,
}

/// Model a bounded search's TERM grace wait on a virtual clock.
///
/// This is the pure state machine the real teardown uses: a page-filled search polls every
/// millisecond (backing off to 50 ms), while an ordinary teardown keeps a fixed 50 ms interval.
#[must_use]
pub fn bounded_search_teardown(
    exit_after: Option<Duration>,
    fast_poll: bool,
) -> SearchTeardownReport {
    let mut probe = BoundedExitProbe::new(fast_poll);
    let mut waited = Duration::ZERO;
    let mut polls = 0_usize;
    loop {
        if exit_after.is_some_and(|deadline| waited >= deadline) {
            return SearchTeardownReport {
                waited,
                polls,
                killed: false,
            };
        }
        if waited >= TERM_GRACE {
            return SearchTeardownReport {
                waited,
                polls,
                killed: true,
            };
        }
        waited = waited.saturating_add(probe.next_pause());
        polls = polls.saturating_add(1);
    }
}

/// Result rows and diagnostics from one grep/find search.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct GrepOutput {
    /// Result rows, exactly as printed by the search engine.
    pub rows: Vec<String>,
    /// Warning and diagnostic lines, kept separate from result rows.
    pub warnings: Vec<String>,
}

impl GrepOutput {
    /// Join the warning lines for display or logging.
    #[must_use]
    pub fn warning_text(&self) -> String {
        self.warnings.join("\n")
    }
}

/// Whether a line is a grep, find, or ripgrep diagnostic.
#[must_use]
pub fn is_grep_warning(line: &str) -> bool {
    let trimmed = line.trim_start();
    trimmed.starts_with("grep:") || trimmed.starts_with("find:") || trimmed.starts_with("rg:")
}

/// Separate result rows from diagnostics written on a separate channel.
///
/// The search pipeline keeps diagnostics on their own descriptor (and in a held reader) so a
/// warning written in pieces can never land between a row's bytes and split that row. This
/// function models that separation: the row channel is copied verbatim, while every diagnostic
/// line stays in `warnings`, even if it looks like a result row.
#[must_use]
pub fn separate_grep_output(rows: &str, diagnostics: &str) -> GrepOutput {
    GrepOutput {
        rows: rows
            .lines()
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect(),
        warnings: diagnostics
            .lines()
            .filter(|line| !line.is_empty())
            .map(str::to_owned)
            .collect(),
    }
}

/// Split a merged stream into rows and recognized diagnostics.
///
/// Prefer [`separate_grep_output`] when the search engine can keep the channels separate; this
/// helper is for callers that only have a merged stream.
#[must_use]
pub fn split_grep_stream(stream: &str) -> GrepOutput {
    let mut output = GrepOutput::default();
    for line in stream.lines() {
        if line.is_empty() {
            continue;
        }
        if is_grep_warning(line) {
            output.warnings.push(line.to_owned());
        } else {
            output.rows.push(line.to_owned());
        }
    }
    output
}

// ---------------------------------------------------------------------------
// Group 2: patch FIFO/special-file refusal and error scrubbing
// ---------------------------------------------------------------------------

/// How a path exists for patch's byte-exact read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PatchPathKind {
    /// The path does not exist; the read will produce its own missing-file error.
    Missing,
    /// The path is a regular file and may be read.
    Regular,
    /// The path is a directory.
    Directory,
    /// The path is a FIFO, socket, device, or another special file.
    Special,
}

/// Classify a patch target without opening it.
///
/// `metadata` performs a stat, so a FIFO is classified without any reader-writer rendezvous and
/// cannot block patch.
///
/// # Errors
///
/// Returns the underlying I/O error for failures other than "not found".
pub fn classify_patch_path(path: &Path) -> io::Result<PatchPathKind> {
    match std::fs::metadata(path) {
        Ok(metadata) => {
            if metadata.is_file() {
                Ok(PatchPathKind::Regular)
            } else if metadata.is_dir() {
                Ok(PatchPathKind::Directory)
            } else {
                Ok(PatchPathKind::Special)
            }
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(PatchPathKind::Missing),
        Err(error) => Err(error),
    }
}

/// Why patch refused a byte-exact read.
#[derive(Debug, Error)]
pub enum PatchReadError {
    /// The target exists but is not a regular file.
    #[error("{path}: not a regular file")]
    NotRegular {
        /// The refused path.
        path: String,
    },
    /// The target could not be inspected.
    #[error("{path}: {source}")]
    Io {
        /// The path being inspected.
        path: String,
        /// The inspection failure.
        #[source]
        source: io::Error,
    },
}

/// Refuse a patch read of a FIFO or other special file before any byte-exact read starts.
///
/// A missing path and a regular file are allowed through; only an existing non-regular target is
/// refused. The check is a stat and never opens the file.
///
/// # Errors
///
/// Returns [`PatchReadError::NotRegular`] for an existing non-regular file, or
/// [`PatchReadError::Io`] when the target cannot be inspected.
pub fn patch_read_guard(path: &Path) -> Result<(), PatchReadError> {
    match classify_patch_path(path) {
        Ok(PatchPathKind::Missing | PatchPathKind::Regular) => Ok(()),
        Ok(PatchPathKind::Directory | PatchPathKind::Special) => Err(PatchReadError::NotRegular {
            path: path.to_string_lossy().into_owned(),
        }),
        Err(source) => Err(PatchReadError::Io {
            path: path.to_string_lossy().into_owned(),
            source,
        }),
    }
}

/// The exact message patch uses for an existing non-regular target.
#[must_use]
pub fn non_regular_file_error(path: &str) -> String {
    format!("{path}: not a regular file")
}

/// Whether a failed read's stdout looks like an encoded file payload.
#[must_use]
pub fn looks_like_encoded_read_payload(payload: &str) -> bool {
    payload.contains("__HERMES_RB_")
        || payload.contains("__HERMES_RF_")
        || payload.contains("[Command interrupted]")
}

/// Turn a failed patch read into a safe error message.
///
/// A cut-off remote transfer can leave base64-encoded file bytes in the failed read's stdout. The
/// only diagnostic safe to repeat is the exact non-regular-file reason; every other failure is
/// shown as the path alone, never as encoded payload.
#[must_use]
pub fn scrub_patch_read_error(path: &str, failure_stdout: Option<&str>) -> String {
    let not_regular = non_regular_file_error(path);
    let shown = failure_stdout
        .filter(|output| *output == not_regular.as_str())
        .unwrap_or(path);
    format!("Failed to read file: {shown}")
}

// ---------------------------------------------------------------------------
// Group 2: notice command shortening and visible edit-preview controls
// ---------------------------------------------------------------------------

/// Characters kept from the start of a notice command.
pub const NOTICE_COMMAND_HEAD: usize = 400;

/// Characters kept from the end of a notice command.
pub const NOTICE_COMMAND_TAIL: usize = 200;

const NOTICE_COMMAND_OVERHEAD: usize = 40;

/// Shorten a long command while preserving its start and end.
#[must_use]
pub fn notice_command(command: &str) -> String {
    let characters: Vec<char> = command.chars().collect();
    let total = characters.len();
    if total <= NOTICE_COMMAND_HEAD + NOTICE_COMMAND_TAIL + NOTICE_COMMAND_OVERHEAD {
        return command.to_owned();
    }
    let head: String = characters
        .iter()
        .take(NOTICE_COMMAND_HEAD)
        .copied()
        .collect();
    let tail: String = characters
        .iter()
        .skip(total - NOTICE_COMMAND_TAIL)
        .copied()
        .collect();
    let omitted = total - NOTICE_COMMAND_HEAD - NOTICE_COMMAND_TAIL;
    format!("{head} ...({omitted} chars omitted)... {tail}")
}

/// Build a background-process completion notice with a shortened command summary.
#[must_use]
pub fn background_process_notice(session_id: &str, command: &str, exit_code: i32) -> String {
    let summary = notice_command(command);
    format!("Background process {session_id} exited with code {exit_code}.\nCommand: {summary}")
}

/// Whether Python's `splitlines()` treats this character as a line boundary.
///
/// These are the characters the upstream preview must keep on their row long enough to render as
/// visible symbols. U+2028 and U+2029 are true separators and are removed from the row.
#[must_use]
pub fn is_splitlines_control(character: char) -> bool {
    matches!(
        character,
        '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{1c}'
            ..='\u{1e}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// Render one character in an edit preview without letting it drive the terminal.
///
/// C0 controls become Control Pictures (tab stays a tab), DEL becomes `␡`, C1 controls become
/// `\xNN`, and the Unicode line separators become their textual escapes if encountered directly.
#[must_use]
pub fn visible_diff_control(character: char) -> String {
    match character {
        '\u{00}'..='\u{08}' | '\n'..='\u{1f}' => control_picture(character),
        '\u{7f}' => "\u{2421}".to_owned(),
        '\u{80}'..='\u{9f}' => {
            let code = u32::from(character);
            format!("\\x{code:02x}")
        }
        '\u{2028}' => "\\u{2028}".to_owned(),
        '\u{2029}' => "\\u{2029}".to_owned(),
        _ => character.to_string(),
    }
}

fn control_picture(character: char) -> String {
    let code = u32::from(character).saturating_add(0x2400);
    char::from_u32(code).unwrap_or('\u{fffd}').to_string()
}

/// Render a unified diff for an inline edit preview.
///
/// Rows break where Python's `splitlines()` breaks, but VT, FF, FS, GS, RS, NEL, and a lone CR
/// stay on the row they end so they can be drawn as visible symbols. CRLF and U+2028/U+2029 are
/// consumed as line terminators.
#[must_use]
pub fn render_unified_diff_preview(diff: &str) -> Vec<String> {
    split_preview_rows(diff)
        .into_iter()
        .map(|row| {
            let mut rendered = String::new();
            for character in row.chars() {
                rendered.push_str(&visible_diff_control(character));
            }
            rendered
        })
        .collect()
}

fn split_preview_rows(diff: &str) -> Vec<String> {
    if diff.is_empty() {
        return Vec::new();
    }
    let mut rows = Vec::new();
    let mut pending = String::new();
    let mut cursor = diff.chars().peekable();
    while let Some(character) = cursor.next() {
        match character {
            '\r' => {
                if cursor.peek() == Some(&'\n') {
                    cursor.next();
                } else {
                    pending.push('\r');
                }
                rows.push(std::mem::take(&mut pending));
            }
            '\n' | '\u{2028}' | '\u{2029}' => {
                rows.push(std::mem::take(&mut pending));
            }
            '\u{0b}' | '\u{0c}' | '\u{1c}'..='\u{1e}' | '\u{85}' => {
                pending.push(character);
                rows.push(std::mem::take(&mut pending));
            }
            _ => pending.push(character),
        }
    }
    if !pending.is_empty() {
        rows.push(pending);
    }
    rows
}

// ---------------------------------------------------------------------------
// Group 3: broken pipe, update classification, bounded keychain, cron doctor
// ---------------------------------------------------------------------------

/// Why a CLI write stopped.
#[derive(Debug, Error)]
pub enum CliPipeError {
    /// The reader of standard output went away.
    #[error("standard output reader closed")]
    ClosedStdout,
    /// Another I/O failure.
    #[error(transparent)]
    Io(#[from] io::Error),
}

impl CliPipeError {
    /// Whether this is a quiet closed-stdout exit.
    #[must_use]
    pub fn is_quiet(&self) -> bool {
        matches!(self, Self::ClosedStdout)
    }

    /// The process exit code for this outcome.
    #[must_use]
    pub fn exit_code(&self) -> i32 {
        match self {
            Self::ClosedStdout => 1,
            Self::Io(_) => 2,
        }
    }
}

/// The I/O stream that produced an error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CliIoSource {
    /// Standard output, whose broken pipe means the downstream reader closed the pager or pipe.
    Stdout,
    /// Any other stream, such as stderr, a socket, or a child-process pipe.
    Other,
}

/// Whether an I/O error is a broken pipe.
///
/// The error kind alone does not identify which descriptor broke. Use it only together with the
/// source-aware classifiers below; a socket or child-process pipe can report the same kind.
#[must_use]
pub fn is_broken_pipe(error: &io::Error) -> bool {
    error.kind() == io::ErrorKind::BrokenPipe
}

/// Classify an I/O result from an explicitly identified stream.
///
/// # Errors
///
/// Returns [`CliPipeError::ClosedStdout`] only for a broken pipe on [`CliIoSource::Stdout`]. Every
/// error from another stream, including a non-stdout `BrokenPipe`, is preserved as
/// [`CliPipeError::Io`].
pub fn classify_cli_io_source<T>(
    source: CliIoSource,
    result: io::Result<T>,
) -> Result<T, CliPipeError> {
    result.map_err(|error| {
        if source == CliIoSource::Stdout && is_broken_pipe(&error) {
            CliPipeError::ClosedStdout
        } else {
            CliPipeError::Io(error)
        }
    })
}

/// Classify an I/O result from an unknown or non-stdout stream.
///
/// A `BrokenPipe` is preserved as [`CliPipeError::Io`], because a socket or child-process pipe may
/// have produced it. Standard-output writes must use [`classify_stdout_io`].
///
/// # Errors
///
/// Returns [`CliPipeError::Io`] for every I/O failure, including `BrokenPipe`.
pub fn classify_cli_io<T>(result: io::Result<T>) -> Result<T, CliPipeError> {
    classify_cli_io_source(CliIoSource::Other, result)
}

/// Classify an I/O result from standard output, turning its broken pipe into a quiet exit.
///
/// # Errors
///
/// Returns [`CliPipeError::ClosedStdout`] for a standard-output broken pipe and
/// [`CliPipeError::Io`] for every other I/O failure.
pub fn classify_stdout_io<T>(result: io::Result<T>) -> Result<T, CliPipeError> {
    classify_cli_io_source(CliIoSource::Stdout, result)
}

/// Write bytes, treating a broken pipe on stdout as a quiet `false`.
///
/// # Errors
///
/// Returns every I/O error other than a stdout `BrokenPipe`.
pub fn tolerate_closed_stdout_write<W: Write>(writer: &mut W, bytes: &[u8]) -> io::Result<bool> {
    tolerate_cli_write(CliIoSource::Stdout, writer, bytes)
}

/// Write bytes, swallowing a broken pipe only when `source` is standard output.
///
/// # Errors
///
/// Returns a non-stdout `BrokenPipe`, and every other I/O error, unchanged.
pub fn tolerate_cli_write<W: Write>(
    source: CliIoSource,
    writer: &mut W,
    bytes: &[u8],
) -> io::Result<bool> {
    match writer.write_all(bytes) {
        Ok(()) => Ok(true),
        Err(error) if source == CliIoSource::Stdout && is_broken_pipe(&error) => Ok(false),
        Err(error) => Err(error),
    }
}

/// The user-facing notice for an update that could not reach GitHub.
pub const GITHUB_UNREACHABLE_NOTICE: &str = "Update failed: GitHub couldn't be reached. There may be an outage, or your internet connection isn't working. Try again later.";

/// Transport phrases that mean nothing answered at all.
///
/// `unable to access` is deliberately absent: git also wraps a 403, a bad certificate, and a
/// proxy refusal in it, and retrying later fixes none of those.
pub const GITHUB_NO_ANSWER_PHRASES: &[&str] = &[
    "could not resolve host",
    "failed to connect to",
    "couldn't connect to server",
    "could not connect to server",
    "connection refused",
    "connection timed out",
    "operation timed out",
    "operation too slow",
    "connection reset",
    "connection reset by peer",
    "connection was reset",
    "connection aborted",
    "connection was aborted",
    "connection closed",
    "empty reply from server",
    "network is unreachable",
    "no route to host",
    "handshake timeout",
    "i/o timeout",
    "timed out after",
    "remote end hung up unexpectedly",
    "early eof",
];

/// The classified cause of an update transport failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UpdateFailureKind {
    /// GitHub (or the network path to it) never answered.
    GithubUnreachable,
    /// GitHub asked the caller to slow down.
    RateLimited,
    /// A certificate could not be verified.
    TlsCertificate,
    /// A proxy refused the tunneled request.
    ProxyRefusal,
    /// GitHub answered and rejected the credential.
    AuthenticationRejected,
    /// Another failure with its own diagnosis.
    Other,
}

fn contains_http_status(message: &str, status: u16) -> bool {
    let needle = status.to_string();
    message.match_indices(needle.as_str()).any(|(index, _)| {
        let preceding = message[..index].chars().next_back();
        let following = message[index + needle.len()..].chars().next();
        preceding.is_none_or(|character| !character.is_ascii_digit())
            && following.is_none_or(|character| !character.is_ascii_digit())
    })
}

/// Classify an update transport failure from its textual diagnostic.
#[must_use]
pub fn classify_update_failure(message: &str) -> UpdateFailureKind {
    let lower = message.to_ascii_lowercase();
    if lower.contains("rate limit") || contains_http_status(message, 429) {
        return UpdateFailureKind::RateLimited;
    }
    if lower.contains("ssl certificate problem")
        || lower.contains("certificate verify failed")
        || lower.contains("unable to get local issuer certificate")
        || lower.contains("self-signed certificate")
        || lower.contains("certificate has expired")
    {
        return UpdateFailureKind::TlsCertificate;
    }
    let proxy_hint = lower.contains("proxy");
    if lower.contains("tunnel connection failed: 4")
        || lower.contains("proxy authentication required")
        || lower.contains("proxy refused")
        || lower.contains("connect tunnel failed")
        || (proxy_hint
            && (lower.contains("after connect")
                || lower.contains("connect failed")
                || lower.contains("connect aborted")
                || contains_http_status(message, 407)))
    {
        return UpdateFailureKind::ProxyRefusal;
    }
    if lower.contains("authentication failed") {
        return UpdateFailureKind::AuthenticationRejected;
    }
    if contains_http_status(message, 401) || contains_http_status(message, 403) {
        return UpdateFailureKind::AuthenticationRejected;
    }
    if contains_http_status(message, 500)
        || contains_http_status(message, 502)
        || contains_http_status(message, 503)
        || contains_http_status(message, 504)
        || lower.contains("could not read username")
        || GITHUB_NO_ANSWER_PHRASES
            .iter()
            .any(|phrase| lower.contains(*phrase))
    {
        return UpdateFailureKind::GithubUnreachable;
    }
    UpdateFailureKind::Other
}

/// Whether a failure means GitHub did not answer at all.
#[must_use]
pub fn github_unreachable(message: &str) -> bool {
    classify_update_failure(message) == UpdateFailureKind::GithubUnreachable
}

/// Return the final update notice when the failure is a GitHub outage, never for a bad certificate
/// or a proxy refusal.
pub fn update_failure_notice(message: &str, updating: bool) -> Option<String> {
    (updating && github_unreachable(message)).then(|| {
        let notice = GITHUB_UNREACHABLE_NOTICE;
        format!("{notice} No update was applied.")
    })
}

/// A structured update failure with an inspectable cause chain.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateFailure {
    /// A textual diagnostic.
    Message(String),
    /// An HTTP status code answered by GitHub.
    HttpStatus(u16),
    /// A certificate verification failure.
    TlsCertificate(String),
    /// A proxy refusal or tunnel failure.
    ProxyRefusal(String),
    /// A request that timed out.
    Timeout,
    /// A connection-level failure with its text.
    Connection(String),
    /// A wrapped cause.
    Wrapped(Box<UpdateFailure>),
}

impl UpdateFailure {
    /// Whether this failure, or any wrapped cause, is a GitHub-unreachable outage.
    #[must_use]
    pub fn is_github_unreachable(&self) -> bool {
        match self {
            Self::Message(text) | Self::Connection(text) => github_unreachable(text),
            Self::HttpStatus(status) => *status >= 500,
            Self::TlsCertificate(_) | Self::ProxyRefusal(_) => false,
            Self::Timeout => true,
            Self::Wrapped(cause) => cause.is_github_unreachable(),
        }
    }
}

/// Default bounded wait for one operating-system keychain read.
pub const KEYCHAIN_ANSWER_TIMEOUT: Duration = Duration::from_secs(30);

/// A blocking operating-system keychain read.
pub trait KeychainBackend: Send + Sync + 'static {
    /// Read one password. An absent entry is `Ok(None)`.
    ///
    /// # Errors
    ///
    /// Returns the backend's own diagnostic when the read fails.
    fn get_password(&self, service: &str, account: &str) -> Result<Option<String>, String>;
}

/// Why a bounded keychain read did not produce a value.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum KeychainReadError {
    /// The keychain did not answer within the bounded wait.
    #[error(
        "the OS keychain did not answer within the bounded wait; the vault key is still saved there"
    )]
    NoAnswer,
    /// The backend returned an error.
    #[error("the OS keychain read failed: {0}")]
    Backend(String),
}

struct StalledRead {
    receiver: Receiver<Result<Option<String>, String>>,
    worker: JoinHandle<()>,
}

/// Process-wide storage for the one abandoned keychain read allowed at a time.
///
/// The default constructors share one process-wide slot. Callers that need an isolated,
/// deterministic test can create this slot and inject it into both readers.
#[derive(Default)]
pub struct StalledKeychainSlot {
    stalled: Mutex<Option<StalledRead>>,
}

impl StalledKeychainSlot {
    /// Create an empty stalled-read slot.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    fn lock(&self) -> MutexGuard<'_, Option<StalledRead>> {
        match self.stalled.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Whether one abandoned read is still outstanding in this slot.
    #[must_use]
    pub fn has_stalled_read(&self) -> bool {
        self.lock().is_some()
    }
}

static DEFAULT_STALLED_KEYCHAIN: LazyLock<Arc<StalledKeychainSlot>> =
    LazyLock::new(|| Arc::new(StalledKeychainSlot::new()));

/// A keychain reader that bounds every read and keeps at most one stalled read process-wide.
///
/// The abandoned read lives on a single daemon worker thread because keyring offers no cancel.
/// A later read waits on that same worker instead of piling up more threads, and the caller
/// regains its vault lock on timeout. Separate readers share the default slot unless they are
/// explicitly constructed with an injected [`StalledKeychainSlot`].
pub struct BoundedKeychain<B: KeychainBackend> {
    backend: Arc<B>,
    timeout: Duration,
    stalled: Arc<StalledKeychainSlot>,
}

impl<B: KeychainBackend> BoundedKeychain<B> {
    /// Create a reader with [`KEYCHAIN_ANSWER_TIMEOUT`] and the process-wide stalled-read slot.
    #[must_use]
    pub fn new(backend: B) -> Self {
        Self::with_timeout(backend, KEYCHAIN_ANSWER_TIMEOUT)
    }

    /// Create a reader with an explicit bounded wait and the process-wide stalled-read slot.
    #[must_use]
    pub fn with_timeout(backend: B, timeout: Duration) -> Self {
        Self::with_timeout_and_stalled_slot(backend, timeout, Arc::clone(&DEFAULT_STALLED_KEYCHAIN))
    }

    /// Create a reader with an injected shared stalled-read slot and the default bounded wait.
    #[must_use]
    pub fn with_stalled_slot(backend: B, stalled: Arc<StalledKeychainSlot>) -> Self {
        Self::with_timeout_and_stalled_slot(backend, KEYCHAIN_ANSWER_TIMEOUT, stalled)
    }

    /// Create a reader with an explicit bounded wait and an injected shared stalled-read slot.
    #[must_use]
    pub fn with_timeout_and_stalled_slot(
        backend: B,
        timeout: Duration,
        stalled: Arc<StalledKeychainSlot>,
    ) -> Self {
        Self {
            backend: Arc::new(backend),
            timeout,
            stalled,
        }
    }

    /// Read one keychain password with a bounded wait.
    ///
    /// # Errors
    ///
    /// Returns [`KeychainReadError::NoAnswer`] when the bounded wait expires, or
    /// [`KeychainReadError::Backend`] when the backend fails.
    pub fn read(
        &mut self,
        service: &str,
        account: &str,
    ) -> Result<Option<String>, KeychainReadError> {
        let mut stalled_slot = self.stalled.lock();
        if let Some(stalled) = stalled_slot.take() {
            match stalled.receiver.recv_timeout(self.timeout) {
                Ok(_completed) => {
                    let _ = stalled.worker.join();
                }
                Err(RecvTimeoutError::Timeout) => {
                    *stalled_slot = Some(stalled);
                    return Err(KeychainReadError::NoAnswer);
                }
                Err(RecvTimeoutError::Disconnected) => {
                    let _ = stalled.worker.join();
                    return Err(KeychainReadError::Backend(
                        "keychain read ended without a result".to_owned(),
                    ));
                }
            }
        }

        let (sender, receiver) = mpsc::channel();
        let backend = Arc::clone(&self.backend);
        let service_name = service.to_owned();
        let account_name = account.to_owned();
        let spawned = thread::Builder::new()
            .name("hermes-keychain-read".to_owned())
            .spawn(move || {
                let result = backend.get_password(&service_name, &account_name);
                let _ = sender.send(result);
            });
        let worker = spawned.map_err(|error| {
            KeychainReadError::Backend(format!("could not start keychain read: {error}"))
        })?;

        match receiver.recv_timeout(self.timeout) {
            Ok(result) => {
                let _ = worker.join();
                result.map_err(KeychainReadError::Backend)
            }
            Err(RecvTimeoutError::Timeout) => {
                *stalled_slot = Some(StalledRead { receiver, worker });
                Err(KeychainReadError::NoAnswer)
            }
            Err(RecvTimeoutError::Disconnected) => {
                let _ = worker.join();
                Err(KeychainReadError::Backend(
                    "keychain read ended without a result".to_owned(),
                ))
            }
        }
    }

    /// Whether the shared slot still has one abandoned read outstanding.
    #[must_use]
    pub fn has_stalled_read(&self) -> bool {
        self.stalled.has_stalled_read()
    }
}

/// Where a new vault key should live.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VaultKeyStorage {
    /// The operating-system keychain.
    Keychain,
    /// The owner-only key file.
    File,
}

/// The outcome of attempting to store a new vault key in the keychain.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeychainCreateOutcome {
    /// The key was stored and read back.
    Stored,
    /// No keychain is reachable, so the file fallback may be used.
    Unavailable,
    /// The keychain exists but did not answer; the write may have landed.
    NoAnswer,
}

/// What a vault creation may do with its key.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VaultCreationPlan {
    /// Whether the owner-only key file may be written.
    pub key_file_allowed: bool,
    /// Whether the keychain entry may already exist after an unanswered write.
    pub keychain_entry_may_exist: bool,
}

/// A vault creation that must not write a key file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error(
    "the OS keychain did not answer while the vault key was created; no key file was written and the key may still be in the keychain"
)]
pub struct VaultCreationError {
    /// Whether a key file may be written after this failure. Always false.
    pub key_file_allowed: bool,
}

/// Decide where a newly created vault key may live.
///
/// A keychain that never answers returns an error whose `key_file_allowed` is false. The key may
/// already be in the keychain, so falling back to a plaintext key file would violate the user's
/// storage choice, and a retry can read the saved pointer.
///
/// # Errors
///
/// Returns [`VaultCreationError`] when keychain storage was requested and the keychain stalled
/// during creation.
pub fn plan_vault_creation(
    storage: VaultKeyStorage,
    outcome: KeychainCreateOutcome,
) -> Result<VaultCreationPlan, VaultCreationError> {
    match (storage, outcome) {
        (VaultKeyStorage::File, _)
        | (VaultKeyStorage::Keychain, KeychainCreateOutcome::Unavailable) => {
            Ok(VaultCreationPlan {
                key_file_allowed: true,
                keychain_entry_may_exist: false,
            })
        }
        (VaultKeyStorage::Keychain, KeychainCreateOutcome::Stored) => Ok(VaultCreationPlan {
            key_file_allowed: false,
            keychain_entry_may_exist: true,
        }),
        (VaultKeyStorage::Keychain, KeychainCreateOutcome::NoAnswer) => Err(VaultCreationError {
            key_file_allowed: false,
        }),
    }
}

/// The result of re-checking a blocked job's credential.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CredentialProbeOutcome {
    /// The credential works now.
    Clear,
    /// The credential is still missing.
    Blocked,
    /// The check itself did not finish and must not be read as recovery.
    Unfinished,
}

/// Map a tri-state credential probe onto the doctor's outcome.
#[must_use]
pub fn credential_probe_outcome(configured: Option<bool>) -> CredentialProbeOutcome {
    match configured {
        Some(true) => CredentialProbeOutcome::Clear,
        Some(false) => CredentialProbeOutcome::Blocked,
        None => CredentialProbeOutcome::Unfinished,
    }
}

/// One cron job's doctor-relevant state.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CronJob {
    /// The job identifier.
    pub id: String,
    /// The recorded status of the last run.
    pub last_status: String,
    /// The recorded error of the last run.
    pub last_error: String,
    /// The next scheduled run, when known.
    pub next_run_at: Option<String>,
}

impl CronJob {
    /// Build the doctor line for a failed last run.
    ///
    /// Only a `blocked_config` reason that starts with `provider credential missing` is
    /// re-checked. A clear credential produces the fixed-now message; a blocked or unfinished
    /// probe keeps the recorded error. Skill, delivery, and MCP blocks keep their recorded error
    /// unchanged.
    #[must_use]
    pub fn last_failure_issue(&self, probe: CredentialProbeOutcome) -> String {
        let recorded_error = self.last_error.trim();
        let error = if recorded_error.is_empty() {
            "unknown error"
        } else {
            recorded_error
        };
        let status = self.last_status.trim().to_ascii_lowercase();
        let without_prefix = strip_blocked_config_prefix(error);
        let reason = without_prefix
            .split_once(". ")
            .map_or(without_prefix, |(before, _)| before);
        let credential_block =
            status == "blocked_config" && reason.starts_with("provider credential missing");
        if !credential_block || probe != CredentialProbeOutcome::Clear {
            return format!("last run failed: {error}");
        }
        let next = self
            .next_run_at
            .as_deref()
            .filter(|value| !value.is_empty())
            .unwrap_or("its next scheduled time");
        let id = &self.id;
        format!(
            "last run was blocked ({reason}), but that is fixed now. The job waits for its next run at {next}; run it now with `hermes cron run {id}`."
        )
    }
}

fn strip_blocked_config_prefix(error: &str) -> &str {
    let Some(rest) = error.strip_prefix("[blocked_config") else {
        return error;
    };
    let Some((_, reason)) = rest.split_once(']') else {
        return error;
    };
    reason.trim_start()
}

// ---------------------------------------------------------------------------
// Group 4: GitHub token capture, release retries, vault redaction, UTF-16
// ---------------------------------------------------------------------------

/// Minimum opaque body length after a GitHub token prefix.
pub const GITHUB_TOKEN_BODY_MIN_LEN: usize = 20;

const GITHUB_TOKEN_PREFIXES: [&str; 5] = ["ghp_", "gho_", "ghu_", "ghs_", "ghr_"];
const GITHUB_FINE_GRAINED_PREFIX: &str = "github_pat_";

/// Whether a candidate has a GitHub token shape.
///
/// Prefixed tokens accept any printable ASCII body of at least
/// [`GITHUB_TOKEN_BODY_MIN_LEN`], which preserves stateless `ghs_APPID_JWT` installation tokens
/// carrying dots, hyphens, and underscores. Legacy unprefixed tokens are 40 lowercase hex
/// characters.
#[must_use]
pub fn is_github_token_shaped(candidate: &str) -> bool {
    if candidate.len() == 40
        && candidate
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit() && !byte.is_ascii_uppercase())
    {
        return true;
    }
    let body = candidate
        .strip_prefix(GITHUB_FINE_GRAINED_PREFIX)
        .or_else(|| {
            GITHUB_TOKEN_PREFIXES
                .iter()
                .find_map(|prefix| candidate.strip_prefix(*prefix))
        });
    body.is_some_and(|body| {
        body.len() >= GITHUB_TOKEN_BODY_MIN_LEN
            && body.bytes().all(|byte| matches!(byte, 0x21..=0x7e))
    })
}

/// Whether a token can travel as an HTTP header value.
///
/// Spaces, control characters, and non-ASCII bytes make an Authorization header invalid before a
/// request is sent, so such a token is skipped up front instead of caught as a `ValueError` that
/// may quote the credential.
#[must_use]
pub fn token_is_sendable(token: &str) -> bool {
    !token.is_empty() && token.bytes().all(|byte| matches!(byte, 0x21..=0x7e))
}

/// Extract only the real token line from a `gh auth token` capture.
///
/// A wrapper around gh may print status lines before or after the token. Scanning backwards finds
/// the last token-shaped, sendable line, which is gh's own answer when an exec'ing wrapper leaves
/// it at the end. No token-shaped line means no token at all.
#[must_use]
pub fn token_from_gh_output(stdout: &str) -> Option<String> {
    for line in stdout.lines().rev() {
        let candidate = line.trim();
        if token_is_sendable(candidate) && is_github_token_shaped(candidate) {
            return Some(candidate.to_owned());
        }
    }
    None
}

/// Choose a GitHub credential, skipping an unsendable environment token up front.
///
/// A sendable environment token wins. Otherwise the gh capture is scanned for its token line; an
/// unsendable or malformed capture yields no token and the caller can fall back to anonymous.
pub fn select_github_token(env_token: Option<&str>, gh_capture: &str) -> Option<String> {
    if let Some(value) = env_token.map(str::trim)
        && token_is_sendable(value)
    {
        return Some(value.to_owned());
    }
    token_from_gh_output(gh_capture)
}

/// Build a Bearer header value only for a sendable token.
pub fn github_auth_header_value(token: &str) -> Option<String> {
    token_is_sendable(token).then(|| format!("Bearer {token}"))
}

/// Number of attempts used for a release run's job listing.
pub const RELEASE_JOB_LISTING_ATTEMPTS: usize = 5;

/// A failed page from the GitHub run-job listing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GithubPageError {
    /// The HTTP status answered for the page.
    pub status: u16,
}

impl GithubPageError {
    /// Whether this is the transient 502 page the release gates retry.
    #[must_use]
    pub const fn is_transient_502(self) -> bool {
        self.status == 502
    }
}

/// Whether a status is the transient 502 the release gates retry.
#[must_use]
pub const fn is_transient_github_status(status: u16) -> bool {
    status == 502
}

/// Fetch a release run's job listing, retrying only transient 502 pages.
///
/// `wait` receives the backoff before each retry. The function performs no sleeping itself, so a
/// caller can supply a real sleeper in production and a deterministic recorder in tests.
///
/// # Errors
///
/// Returns the final [`GithubPageError`] when the listing keeps failing or answers with a status
/// that is not a transient 502.
pub fn retry_job_listing<F, S>(
    max_attempts: usize,
    mut fetch: F,
    mut wait: S,
) -> Result<String, GithubPageError>
where
    F: FnMut() -> Result<String, GithubPageError>,
    S: FnMut(Duration),
{
    let attempt_limit = max_attempts.max(1);
    let mut try_number = 1_usize;
    loop {
        match fetch() {
            Ok(listing) => return Ok(listing),
            Err(error) => {
                if !error.is_transient_502() || try_number >= attempt_limit {
                    return Err(error);
                }
                let seconds = u64::try_from(try_number)
                    .unwrap_or(u64::MAX)
                    .saturating_mul(5);
                wait(Duration::from_secs(seconds));
                try_number = try_number.saturating_add(1);
            }
        }
    }
}

/// Placeholder substituted for every registered vault secret.
pub const VAULT_REDACTED_VALUE: &str = "[REDACTED]";

/// A registry of exact vault values that must be redacted from model-visible text.
///
/// Registration is the single door: whitespace-only values are rejected there, so a single space
/// can never scrub every ordinary space in a transcript. Non-blank values keep their surrounding
/// spaces and register the CR/LF-stripped form a browser text input would submit.
#[derive(Debug, Default)]
pub struct VaultRedactionRegistry {
    values: BTreeSet<String>,
}

impl VaultRedactionRegistry {
    /// Create an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register one vault value. Returns `false` for a whitespace-only value.
    pub fn register(&mut self, secret: &str) -> bool {
        if secret.trim().is_empty() {
            return false;
        }
        let normalized: String = secret
            .chars()
            .filter(|character| !matches!(*character, '\r' | '\n'))
            .collect();
        self.values.insert(secret.to_owned());
        if !normalized.trim().is_empty() {
            self.values.insert(normalized);
        }
        true
    }

    /// Return owned registered values longest first, with a deterministic tie order.
    #[must_use]
    pub fn values(&self) -> Vec<String> {
        self.values_in_order()
            .into_iter()
            .map(str::to_owned)
            .collect()
    }

    fn values_in_order(&self) -> Vec<&str> {
        let mut values: Vec<&str> = self.values.iter().map(String::as_str).collect();
        values.sort_by_key(|value| (std::cmp::Reverse(value.chars().count()), *value));
        values
    }

    /// Redact every registered value in one pass.
    ///
    /// Matching longest first prevents a shorter registered value from shadowing a longer one.
    #[must_use]
    pub fn redact(&self, text: &str) -> String {
        let values = self.values_in_order();
        if values.is_empty() {
            return text.to_owned();
        }
        let mut output = String::with_capacity(text.len());
        let mut index = 0_usize;
        while index < text.len() {
            let matched = values
                .iter()
                .copied()
                .find(|secret| text[index..].starts_with(*secret));
            if let Some(secret) = matched {
                output.push_str(VAULT_REDACTED_VALUE);
                index += secret.len();
            } else {
                let Some(character) = text[index..].chars().next() else {
                    break;
                };
                output.push(character);
                index += character.len_utf8();
            }
        }
        output
    }
}

/// A blank login credential was supplied.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("login items require identifier and password")]
pub struct VaultLoginError;

/// Reject a missing, empty, or whitespace-only login password.
///
/// A password with surrounding spaces is preserved and accepted.
///
/// # Errors
///
/// Returns [`VaultLoginError`] when `password` is absent or whitespace-only.
pub fn validate_login_password(password: Option<&str>) -> Result<(), VaultLoginError> {
    if password.is_some_and(|value| !value.trim().is_empty()) {
        Ok(())
    } else {
        Err(VaultLoginError)
    }
}

/// Reject a login with a blank identifier or a blank password.
///
/// # Errors
///
/// Returns [`VaultLoginError`] when either credential part is blank.
pub fn validate_login_credentials(
    identifier: &str,
    password: Option<&str>,
) -> Result<(), VaultLoginError> {
    if identifier.trim().is_empty() || password.is_none_or(|value| value.trim().is_empty()) {
        Err(VaultLoginError)
    } else {
        Ok(())
    }
}

/// UTF-16 little-endian byte-order mark.
pub const UTF16_LE_BOM: [u8; 2] = [0xFF, 0xFE];

/// UTF-16 big-endian byte-order mark.
pub const UTF16_BE_BOM: [u8; 2] = [0xFE, 0xFF];

/// UTF-16 byte order.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Utf16Endian {
    /// Little-endian.
    Little,
    /// Big-endian.
    Big,
}

impl Utf16Endian {
    /// The display label for this byte order.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Little => "UTF-16LE",
            Self::Big => "UTF-16BE",
        }
    }
}

/// One UTF-16 read result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Utf16Read {
    /// The detected byte order.
    pub endian: Utf16Endian,
    /// The selected UTF-8 content.
    pub content: String,
    /// Total lines in the file.
    pub total_lines: usize,
    /// A caller-facing note, including the empty-BOM and past-EOF hints.
    pub hint: Option<String>,
}

/// A malformed UTF-16 payload.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Error)]
#[error("UTF-16 payload has an odd number of bytes")]
pub struct Utf16Error;

/// Detect a UTF-16 byte-order mark.
#[must_use]
pub fn detect_utf16_endian(data: &[u8]) -> Option<Utf16Endian> {
    if data.starts_with(&UTF16_LE_BOM) {
        Some(Utf16Endian::Little)
    } else if data.starts_with(&UTF16_BE_BOM) {
        Some(Utf16Endian::Big)
    } else {
        None
    }
}

fn decode_utf16_payload(data: &[u8], endian: Utf16Endian) -> Result<String, Utf16Error> {
    let Some(payload) = data.get(2..) else {
        return Ok(String::new());
    };
    if !payload.len().is_multiple_of(2) {
        return Err(Utf16Error);
    }
    let mut units = Vec::new();
    for pair in payload.chunks(2) {
        let [low, high] = pair else {
            return Err(Utf16Error);
        };
        units.push(match endian {
            Utf16Endian::Little => u16::from_le_bytes([*low, *high]),
            Utf16Endian::Big => u16::from_be_bytes([*low, *high]),
        });
    }
    Ok(String::from_utf16_lossy(&units))
}

/// Decode a complete UTF-16 file, or return `None` when it has no UTF-16 BOM.
///
/// A BOM-only file decodes to `Some("")`, with no phantom U+FEFF or U+FFFD character.
///
/// # Errors
///
/// Returns [`Utf16Error`] for an odd-length payload.
pub fn full_utf16_text(data: &[u8]) -> Result<Option<String>, Utf16Error> {
    let Some(endian) = detect_utf16_endian(data) else {
        return Ok(None);
    };
    decode_utf16_payload(data, endian).map(Some)
}

/// Build the shared past-EOF recovery note.
#[must_use]
pub fn past_eof_note(offset: usize, total_lines: usize) -> String {
    format!(
        "Note: offset {offset} is beyond the end of the file ({total_lines} lines total). Retry with offset <= {total_lines}."
    )
}

/// Read one page from a UTF-16 file with a BOM.
///
/// A BOM-only little- or big-endian file returns empty content, zero lines, and an empty-file
/// hint. An offset past the last line returns empty content plus the past-EOF recovery note.
/// `None` means the bytes had no UTF-16 BOM.
///
/// # Errors
///
/// Returns [`Utf16Error`] for an odd-length payload.
pub fn read_utf16_page(
    data: &[u8],
    offset: usize,
    limit: usize,
) -> Result<Option<Utf16Read>, Utf16Error> {
    let Some(endian) = detect_utf16_endian(data) else {
        return Ok(None);
    };
    let payload = decode_utf16_payload(data, endian)?;
    let label = endian.label();
    if payload.is_empty() {
        return Ok(Some(Utf16Read {
            endian,
            content: String::new(),
            total_lines: 0,
            hint: Some(format!("File is empty (only a {label} byte-order mark).")),
        }));
    }

    let normalized = payload.replace("\r\n", "\n");
    let mut lines: Vec<&str> = normalized.split('\n').collect();
    if normalized.ends_with('\n') {
        let _ = lines.pop();
    }
    let total_lines = lines.len();
    let hint = format!("Transcoded from {label} to UTF-8 for display.");
    if offset > total_lines {
        let note = past_eof_note(offset, total_lines);
        return Ok(Some(Utf16Read {
            endian,
            content: String::new(),
            total_lines,
            hint: Some(format!("{note} {hint}")),
        }));
    }
    let start = offset.saturating_sub(1).min(total_lines);
    let end = start.saturating_add(limit).min(total_lines);
    let content = lines[start..end].join("\n");
    Ok(Some(Utf16Read {
        endian,
        content,
        total_lines,
        hint: Some(hint),
    }))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::io::{self, Write};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    use super::*;
    use tempfile::tempdir;

    // ----------------------------------------------------------------- group 1

    #[test]
    fn embedded_nul_is_rejected_before_backend_setup() {
        let mut setup_calls = 0_usize;
        let result = prepare_terminal_execution("echo before\0echo after", || {
            setup_calls += 1;
            Ok::<_, ()>("configured")
        });
        assert_eq!(
            result,
            Err(TerminalPreparationError::InvalidCommand(
                TerminalCommandError::EmbeddedNul
            ))
        );
        assert_eq!(setup_calls, 0);
        assert!(malformed_command_error("echo ok").is_none());
        assert!(malformed_command_error("\0").is_some());
        assert!(malformed_command_value_error(None).is_some());
    }

    #[test]
    fn valid_command_reaches_backend_setup() {
        let result = prepare_terminal_execution("printf '\\0'", || Ok::<_, ()>("configured"));
        assert_eq!(result, Ok("configured"));
    }

    #[test]
    fn tmux_notification_doubles_inner_escape_bytes() {
        assert_eq!(
            desktop_notification_sequence("approval", false),
            "\u{7}\u{1b}]9;Hermes: approval\u{7}"
        );
        assert_eq!(
            desktop_notification_sequence("approval", true),
            "\u{7}\u{1b}Ptmux;\u{1b}\u{1b}]9;Hermes: approval\u{7}\u{1b}\\"
        );
        let wrapped = tmux_passthrough("a\u{1b}b");
        assert_eq!(wrapped, "\u{1b}Ptmux;a\u{1b}\u{1b}b\u{1b}\\");
    }

    #[test]
    fn osc9_strips_terminal_controls_before_building_the_payload() {
        let injected = "ok\u{7}\u{1b}]0;attacker\u{7}";
        assert_eq!(
            osc9_desktop_notification(injected),
            "\u{1b}]9;Hermes: ok]0;attacker\u{7}"
        );

        for in_tmux in [false, true] {
            let sequence = desktop_notification_sequence(injected, in_tmux);
            let Some((_, after_marker)) = sequence.split_once("Hermes: ") else {
                panic!("notification has no message marker");
            };
            let Some((payload, _)) = after_marker.split_once('\u{7}') else {
                panic!("notification has no OSC terminator");
            };
            assert_eq!(payload, "ok]0;attacker");
            assert!(!payload.contains('\u{1b}'));
            assert!(!payload.contains('\u{7}'));
            assert!(!payload.chars().any(char::is_control));
        }

        let controls = "a\u{0}b\u{1f}c\u{7f}d\u{80}e\u{9f}f";
        assert_eq!(
            osc9_desktop_notification(controls),
            "\u{1b}]9;Hermes: abcdef\u{7}"
        );
    }

    // ----------------------------------------------------------------- group 2: read_file

    #[test]
    fn missing_folder_names_the_first_missing_component() {
        let Ok(dir) = tempdir() else {
            panic!("temporary directory could not be created");
        };
        let root = dir.path();
        assert!(std::fs::create_dir(root.join("src")).is_ok());
        let wanted = root.join("sr").join("deep").join("app.ts");
        let Some(diagnosis) = diagnose_missing_folder_on_disk(&wanted) else {
            panic!("expected a missing-folder diagnosis");
        };
        let missing = root.join("sr").to_string_lossy().into_owned();
        let nearest = root.to_string_lossy().into_owned();
        let suggestion = root.join("src").to_string_lossy().into_owned();
        assert_eq!(diagnosis.missing_path, missing);
        assert_eq!(diagnosis.nearest_existing, nearest);
        assert_eq!(diagnosis.kind, MissingComponentKind::Folder);
        assert!(diagnosis.error.contains("The folder"));
        assert!(diagnosis.error.contains("does not exist"));
        assert!(diagnosis.error.contains("nearest folder that does is"));
        assert_eq!(diagnosis.similar_files, vec![suggestion]);
    }

    #[test]
    fn missing_component_that_is_a_file_is_named_as_a_file() {
        let Ok(dir) = tempdir() else {
            panic!("temporary directory could not be created");
        };
        let root = dir.path();
        let blocker = root.join("repo");
        assert!(std::fs::write(&blocker, "not a folder").is_ok());
        let wanted = blocker.join("sub").join("app.ts");
        let Some(diagnosis) = diagnose_missing_folder_on_disk(&wanted) else {
            panic!("expected a file-not-folder diagnosis");
        };
        assert_eq!(diagnosis.kind, MissingComponentKind::File);
        assert!(diagnosis.error.contains("is a file, not a folder"));
    }

    #[test]
    fn folder_suggestions_keep_posix_and_windows_syntax() {
        assert_eq!(join_listing_path("/repo", "src"), "/repo/src");
        assert_eq!(join_listing_path("/repo/", "src"), "/repo/src");
        assert_eq!(join_listing_path("D:\\", "src"), "D:\\src");
        assert_eq!(join_listing_path("C:", "src"), "C:src");
        assert_eq!(join_listing_path("C:\\", "src"), "C:\\src");
        assert_eq!(join_listing_path("C:\\repo", "src"), "C:\\repo\\src");
        assert_eq!(
            similar_names(&["src"], "sr", "/repo"),
            vec!["/repo/src".to_owned()]
        );
        assert_eq!(
            similar_names(&["src"], "sr", "D:\\"),
            vec!["D:\\src".to_owned()]
        );
    }

    #[test]
    fn unc_paths_never_climb_above_the_share_root() {
        assert_eq!(
            parent_path("\\\\server\\share\\file.txt"),
            "\\\\server\\share"
        );
        assert_eq!(parent_path("\\\\server\\share"), "\\\\server\\share");
        assert_eq!(
            parent_path("\\\\server\\share\\deep\\file.txt"),
            "\\\\server\\share\\deep"
        );
        let Some(diagnosis) = diagnose_missing_folder(
            "\\\\server\\share\\missing\\file.txt",
            |candidate| candidate == "\\\\server\\share",
            |_candidate| false,
            |_candidate| Some(Vec::new()),
        ) else {
            panic!("expected a diagnosis rooted at the UNC share");
        };
        assert_eq!(diagnosis.missing_path, "\\\\server\\share\\missing");
        assert_eq!(diagnosis.nearest_existing, "\\\\server\\share");
    }

    #[test]
    fn visible_listing_stops_at_the_suggestion_budget() {
        let mut produced = 0_usize;
        let listing = bounded_visible_names(std::iter::from_fn(|| {
            produced += 1;
            if produced > 10_000 {
                None
            } else if produced <= 10 {
                Some(format!(".hidden-{produced}"))
            } else {
                Some(format!("entry-{produced:05}"))
            }
        }));
        assert_eq!(listing.len(), MAX_VISIBLE_SUGGESTIONS);
        assert_eq!(produced, 10 + MAX_VISIBLE_SUGGESTIONS);
        assert!(listing.windows(2).all(|pair| pair[0] <= pair[1]));
        assert!(listing.iter().all(|name| !name.starts_with('.')));
    }

    #[test]
    fn no_claim_is_made_when_the_nearest_folder_cannot_be_listed() {
        let diagnosis = diagnose_missing_folder(
            "/repo/gone/app.ts",
            |candidate| candidate == "/repo",
            |_candidate| false,
            |_candidate| None,
        );
        assert_eq!(diagnosis, None);
    }

    #[test]
    fn hidden_entries_are_not_claimed_as_visible_suggestions() {
        let Ok(dir) = tempdir() else {
            panic!("temporary directory could not be created");
        };
        let root = dir.path();
        assert!(std::fs::create_dir(root.join(".src")).is_ok());
        assert!(std::fs::create_dir(root.join("src")).is_ok());
        let wanted = root.join("sr").join("app.ts");
        let Some(diagnosis) = diagnose_missing_folder_on_disk(&wanted) else {
            panic!("expected a missing-folder diagnosis");
        };
        let suggestion = root.join("src").to_string_lossy().into_owned();
        assert_eq!(diagnosis.similar_files, vec![suggestion]);
    }

    #[test]
    fn inline_file_name_survives_the_folder_note_and_both_separators() {
        for path in ["/repo/gone/sub/foo.py", "C:\\repo\\gone\\foo.py", "foo.py"] {
            let error = format!(
                "File not found: {path}\n\nThe folder /repo/gone does not exist. The nearest folder that does is /repo."
            );
            assert_eq!(inline_missing_file_name(&error).as_deref(), Some("foo.py"));
            assert_eq!(
                file_not_found_display_tag(&error).as_deref(),
                Some(" [File not found: foo.py]")
            );
        }
    }

    #[test]
    fn folder_note_is_not_entered_in_the_miss_cache() {
        let note = "File not found: /repo/gone/a.py\n\nThe folder /repo/gone does not exist.";
        let mut cache = ReadMissCache::new();
        assert!(!cache.record("a.py", note));
        assert_eq!(cache.get("a.py"), None);
        assert!(cache.record("b.py", "File not found: /repo/b.py"));
        assert_eq!(cache.get("b.py"), Some("File not found: /repo/b.py"));
        cache.clear();
        assert_eq!(cache.get("b.py"), None);
    }

    // ----------------------------------------------------------------- group 2: schema

    #[test]
    fn non_finite_and_cyclic_schemas_are_refused() {
        assert_eq!(
            SchemaValue::Float(f64::NAN).to_json_value(),
            Err(SchemaValueError::NonFiniteFloat)
        );
        assert_eq!(
            SchemaValue::Float(f64::INFINITY).to_json_value(),
            Err(SchemaValueError::NonFiniteFloat)
        );
        assert_eq!(
            SchemaValue::CyclicReference("self".to_owned()).to_json_value(),
            Err(SchemaValueError::CyclicReference)
        );
    }

    #[test]
    fn one_bad_schema_leaves_the_other_plugin_tools_registered() {
        let mut registry = ToolSchemaRegistry::new();
        let tools = [
            ("before".to_owned(), SchemaValue::String("ok".to_owned())),
            ("bad3".to_owned(), SchemaValue::Float(f64::NAN)),
            ("after".to_owned(), SchemaValue::Integer(7)),
        ];
        let rejection_list = registry.register_plugin_tools("plug", &tools);
        assert_eq!(rejection_list.len(), 1);
        let Some(first_rejection) = rejection_list.first() else {
            panic!("expected one rejected schema");
        };
        assert!(first_rejection.to_string().contains("bad3"));
        assert!(
            first_rejection
                .to_string()
                .contains("not JSON-serializable")
        );
        assert_eq!(
            registry.definition_names(),
            vec!["after".to_owned(), "before".to_owned()]
        );
        assert_eq!(registry.toolset_of("after"), Some("plug"));
        assert!(serde_json::to_string(&registry.definitions()).is_ok());
    }

    #[test]
    fn valid_schema_registers_and_encodes() {
        let mut registry = ToolSchemaRegistry::new();
        let schema = SchemaValue::Object(BTreeMap::from([
            ("type".to_owned(), SchemaValue::String("object".to_owned())),
            ("count".to_owned(), SchemaValue::Integer(3)),
            ("ratio".to_owned(), SchemaValue::Float(0.5)),
        ]));
        assert_eq!(registry.register("good", "plug", &schema), Ok(()));
        assert_eq!(registry.definitions().len(), 1);
        assert_eq!(registry.definition_names(), vec!["good".to_owned()]);
        assert!(serde_json::to_string(&registry.definitions()).is_ok());
    }

    // ----------------------------------------------------------------- group 2: search

    #[test]
    fn page_filled_fast_poll_notices_a_prompt_exit() {
        assert!(fast_poll_for_page_fill(true, SearchProcessState::Running));
        assert!(!fast_poll_for_page_fill(true, SearchProcessState::Exited));
        assert!(!fast_poll_for_page_fill(true, SearchProcessState::TimedOut));
        assert!(!fast_poll_for_page_fill(false, SearchProcessState::Running));
        let report = bounded_search_teardown(Some(Duration::from_millis(3)), true);
        assert!(!report.killed);
        assert!(report.waited < Duration::from_millis(10));
    }

    #[test]
    fn ordinary_teardown_and_stubborn_group_keep_the_grace() {
        let normal = bounded_search_teardown(Some(Duration::from_millis(3)), false);
        assert_eq!(normal.waited, Duration::from_millis(50));
        let stubborn = bounded_search_teardown(None, true);
        assert!(stubborn.killed);
        assert!(stubborn.waited >= Duration::from_secs(1));
        assert!(stubborn.waited < Duration::from_millis(1_060));
        assert!(stubborn.polls < 40);
    }

    #[test]
    fn grep_warnings_never_split_result_rows() {
        let rows = "/r/a.txt:1:needle\n/r/b.txt:1:needle\n";
        let diagnostics = "grep: /r/locked: Permission denied\n/r/not-a-row:1:needle\n";
        let output = separate_grep_output(rows, diagnostics);
        assert_eq!(
            output.rows,
            vec![
                "/r/a.txt:1:needle".to_owned(),
                "/r/b.txt:1:needle".to_owned()
            ]
        );
        assert_eq!(output.warnings.len(), 2);
        assert!(output.warning_text().contains("Permission denied"));
        assert!(!output.rows.iter().any(|row| row.contains("not-a-row")));
    }

    #[test]
    fn merged_stream_keeps_warning_lines_out_of_rows() {
        let output = split_grep_stream(
            "/r/a.txt:1:needle\ngrep: /r/locked: Permission denied\n/r/b.txt:1:needle\n",
        );
        assert_eq!(
            output.rows,
            vec![
                "/r/a.txt:1:needle".to_owned(),
                "/r/b.txt:1:needle".to_owned()
            ]
        );
        assert_eq!(
            output.warnings,
            vec!["grep: /r/locked: Permission denied".to_owned()]
        );
    }

    // ----------------------------------------------------------------- group 2: patch

    #[test]
    fn patch_refuses_a_directory_without_opening_it() {
        let Ok(dir) = tempdir() else {
            panic!("temporary directory could not be created");
        };
        let result = patch_read_guard(dir.path());
        let Err(error) = result else {
            panic!("expected a non-regular-file refusal");
        };
        assert!(error.to_string().contains("not a regular file"));
    }

    #[test]
    fn patch_allows_missing_and_regular_targets() {
        let Ok(dir) = tempdir() else {
            panic!("temporary directory could not be created");
        };
        let missing = dir.path().join("missing.txt");
        assert!(patch_read_guard(&missing).is_ok());
        let regular = dir.path().join("regular.txt");
        assert!(std::fs::write(&regular, "hello").is_ok());
        assert!(patch_read_guard(&regular).is_ok());
    }

    #[test]
    fn cut_off_remote_payload_never_reaches_patch_error_text() {
        let path = "/tmp/a.txt";
        let payload = "__HERMES_RB_0__\naGVsbG8K\n[Command interrupted]";
        assert!(looks_like_encoded_read_payload(payload));
        assert_eq!(
            scrub_patch_read_error(path, Some(payload)),
            format!("Failed to read file: {path}")
        );
        let reason = non_regular_file_error(path);
        assert_eq!(
            scrub_patch_read_error(path, Some(reason.as_str())),
            format!("Failed to read file: {reason}")
        );
        assert!(!looks_like_encoded_read_payload("plain failure"));
    }

    // ----------------------------------------------------------------- group 2: notices and previews

    #[test]
    fn long_notice_command_keeps_start_and_end() {
        let filler = "x".repeat(5_000);
        let command = format!("START_MARK {filler} END_MARK");
        let summary = notice_command(&command);
        assert!(summary.starts_with("START_MARK"));
        assert!(summary.ends_with("END_MARK"));
        assert!(summary.contains("chars omitted"));
        assert!(summary.chars().count() < 800);
        let notice = background_process_notice("proc_long", &command, 0);
        assert!(notice.contains("proc_long"));
        assert!(notice.contains("Command: START_MARK"));
        assert!(notice.contains("END_MARK"));
    }

    #[test]
    fn short_notice_command_is_unchanged() {
        let command = "pytest tests/ -q";
        assert_eq!(notice_command(command), command);
    }

    #[test]
    fn edit_preview_renders_c0_c1_and_del_visibly() {
        let diff = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-t \u{1b}]0;PWNED\u{7}\n+t\there \u{1b}[2J\u{8}\u{9b}31m\u{7f}\n";
        let rendered = render_unified_diff_preview(diff);
        assert!(rendered.iter().any(|line| line == "-t ␛]0;PWNED␇"));
        assert!(
            rendered
                .iter()
                .any(|line| line == "+t\there ␛[2J␈\\x9b31m␡")
        );
        for line in &rendered {
            assert!(
                line.chars()
                    .all(|character| character == '\t' || !character.is_control())
            );
        }
    }

    #[test]
    fn edit_preview_renders_splitlines_controls_on_their_rows() {
        let diff =
            "--- a/x\n+++ b/x\n@@ -1 +1,5 @@\n-old\r\n+a\u{0b}+b\u{0c}+c\u{1c}+d\u{85}+e\rf\n";
        let rendered = render_unified_diff_preview(diff);
        let tail: Vec<String> = rendered.into_iter().skip(3).collect();
        let expected = vec![
            "-old".to_owned(),
            "+a␋".to_owned(),
            "+b␌".to_owned(),
            "+c␜".to_owned(),
            "+d\\x85".to_owned(),
            "+e␍".to_owned(),
            "f".to_owned(),
        ];
        assert_eq!(tail, expected);
        for character in [
            '\n', '\r', '\u{0b}', '\u{0c}', '\u{1c}', '\u{1d}', '\u{1e}', '\u{85}', '\u{2028}',
            '\u{2029}',
        ] {
            assert!(is_splitlines_control(character));
        }
        assert_eq!(visible_diff_control('\u{2028}'), "\\u{2028}".to_owned());
        assert_eq!(visible_diff_control('\u{2029}'), "\\u{2029}".to_owned());
    }

    // ----------------------------------------------------------------- group 3: broken pipe and updates

    struct ClosedPipeWriter;

    impl Write for ClosedPipeWriter {
        fn write(&mut self, _buffer: &[u8]) -> io::Result<usize> {
            Err(io::Error::new(io::ErrorKind::BrokenPipe, "closed"))
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    #[test]
    fn stdout_broken_pipe_is_a_quiet_exit_not_a_panic() {
        let mut sink = ClosedPipeWriter;
        let write_result = tolerate_closed_stdout_write(&mut sink, b"row\n");
        assert!(matches!(write_result, Ok(false)));
        let error = io::Error::new(io::ErrorKind::BrokenPipe, "closed");
        assert!(is_broken_pipe(&error));
        let classified = classify_stdout_io::<()>(Err(error));
        let Err(pipe_error) = classified else {
            panic!("expected a closed-stdout error");
        };
        assert!(pipe_error.is_quiet());
        assert_eq!(pipe_error.exit_code(), 1);
    }

    #[test]
    fn non_stdout_broken_pipe_is_preserved() {
        let socket_error = io::Error::new(io::ErrorKind::BrokenPipe, "socket peer closed");
        let classified = classify_cli_io::<()>(Err(socket_error));
        let Err(CliPipeError::Io(error)) = classified else {
            panic!("a non-stdout broken pipe must not become a quiet stdout exit");
        };
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
        assert_eq!(error.to_string(), "socket peer closed");
        let preserved = CliPipeError::Io(error);
        assert!(!preserved.is_quiet());
        assert_eq!(preserved.exit_code(), 2);

        let mut socket = ClosedPipeWriter;
        let write_result = tolerate_cli_write(CliIoSource::Other, &mut socket, b"row\n");
        let Err(error) = write_result else {
            panic!("a non-stdout write must propagate its broken pipe");
        };
        assert_eq!(error.kind(), io::ErrorKind::BrokenPipe);
    }

    #[test]
    fn other_io_errors_still_propagate() {
        let error = io::Error::new(io::ErrorKind::PermissionDenied, "denied");
        let classified = classify_cli_io::<()>(Err(error));
        let Err(pipe_error) = classified else {
            panic!("expected an I/O error");
        };
        assert!(!pipe_error.is_quiet());
        assert_eq!(pipe_error.exit_code(), 2);
    }

    #[test]
    fn outage_versus_certificate_and_proxy_classification() {
        assert!(github_unreachable(
            "fatal: unable to access 'https://github.com/x.git/': Could not resolve host: github.com"
        ));
        assert!(github_unreachable(
            "fatal: unable to access 'https://github.com/x.git/': Recv failure: Connection was reset"
        ));
        assert!(github_unreachable("git fetch timed out after 300s"));
        assert!(github_unreachable(
            "fatal: could not read Username for 'https://github.com': terminal prompts disabled"
        ));
        assert!(!github_unreachable(
            "fatal: unable to access 'https://github.com/x.git/': SSL certificate problem: unable to get local issuer certificate"
        ));
        assert!(!github_unreachable(
            "fatal: unable to access 'https://github.com/x.git/': The requested URL returned error: 403"
        ));
        assert!(!github_unreachable(
            "fatal: unable to access 'https://github.com/x.git/': Tunnel connection failed: 403 Forbidden"
        ));
        assert!(!github_unreachable(
            "fatal: unable to access 'https://github.com/x.git/': Received HTTP code 403 from proxy after CONNECT"
        ));
        assert_eq!(
            classify_update_failure(
                "fatal: unable to access 'https://github.com/x.git/': Received HTTP code 403 from proxy after CONNECT"
            ),
            UpdateFailureKind::ProxyRefusal
        );
        assert_eq!(
            classify_update_failure("HTTP 429 rate limit exceeded"),
            UpdateFailureKind::RateLimited
        );
        assert_eq!(
            classify_update_failure("SSL certificate problem: self-signed certificate"),
            UpdateFailureKind::TlsCertificate
        );
    }

    #[test]
    fn update_notice_is_only_for_an_outage() {
        let dns = "Could not resolve host: github.com";
        let notice = GITHUB_UNREACHABLE_NOTICE;
        assert_eq!(
            update_failure_notice(dns, true),
            Some(format!("{notice} No update was applied."))
        );
        assert_eq!(update_failure_notice(dns, false), None);
        assert_eq!(
            update_failure_notice(
                "SSL certificate problem: unable to get local issuer certificate",
                true
            ),
            None
        );
        let wrapped = UpdateFailure::Wrapped(Box::new(UpdateFailure::Message(dns.to_owned())));
        assert!(wrapped.is_github_unreachable());
        assert!(
            !UpdateFailure::Wrapped(Box::new(UpdateFailure::TlsCertificate(
                "bad cert".to_owned()
            )))
            .is_github_unreachable()
        );
    }

    // ----------------------------------------------------------------- group 3: keychain and vault creation

    #[derive(Clone)]
    struct BlockingBackend {
        calls: Arc<AtomicUsize>,
        entered: Arc<Mutex<mpsc::Sender<()>>>,
        release: Arc<Mutex<mpsc::Receiver<()>>>,
        answer: String,
    }

    impl KeychainBackend for BlockingBackend {
        fn get_password(&self, _service: &str, _account: &str) -> Result<Option<String>, String> {
            let call = self.calls.fetch_add(1, Ordering::SeqCst);
            if call == 0 {
                if let Ok(entered) = self.entered.lock() {
                    let _ = entered.send(());
                }
                if let Ok(release) = self.release.lock() {
                    let _ = release.recv();
                }
            }
            Ok(Some(self.answer.clone()))
        }
    }

    #[test]
    fn bounded_keychain_instances_share_one_stalled_read() {
        let calls = Arc::new(AtomicUsize::new(0));
        let (entered_sender, entered_receiver) = mpsc::channel();
        let (release_sender, release_receiver) = mpsc::channel();
        let backend = BlockingBackend {
            calls: Arc::clone(&calls),
            entered: Arc::new(Mutex::new(entered_sender)),
            release: Arc::new(Mutex::new(release_receiver)),
            answer: "vault-key".to_owned(),
        };
        let stalled_slot = Arc::new(StalledKeychainSlot::new());
        let mut first_keychain = BoundedKeychain::with_timeout_and_stalled_slot(
            backend.clone(),
            Duration::from_millis(200),
            Arc::clone(&stalled_slot),
        );
        let first = first_keychain.read("hermes-vault", "default");
        assert_eq!(first, Err(KeychainReadError::NoAnswer));
        assert!(
            entered_receiver
                .recv_timeout(Duration::from_secs(2))
                .is_ok()
        );

        let mut second_keychain = BoundedKeychain::with_timeout_and_stalled_slot(
            backend.clone(),
            Duration::from_millis(200),
            Arc::clone(&stalled_slot),
        );
        let second = second_keychain.read("hermes-vault", "default");
        assert_eq!(second, Err(KeychainReadError::NoAnswer));
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert!(first_keychain.has_stalled_read());
        assert!(second_keychain.has_stalled_read());

        let _ = release_sender.send(());
        let mut retry_keychain = BoundedKeychain::with_timeout_and_stalled_slot(
            backend,
            Duration::from_secs(2),
            stalled_slot,
        );
        let retry = retry_keychain.read("hermes-vault", "default");
        assert_eq!(retry, Ok(Some("vault-key".to_owned())));
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(!retry_keychain.has_stalled_read());
    }

    #[test]
    fn keychain_stall_during_creation_never_allows_a_key_file() {
        let result =
            plan_vault_creation(VaultKeyStorage::Keychain, KeychainCreateOutcome::NoAnswer);
        let Err(error) = result else {
            panic!("expected a keychain no-answer error");
        };
        assert!(!error.key_file_allowed);
        let stored = plan_vault_creation(VaultKeyStorage::Keychain, KeychainCreateOutcome::Stored);
        assert_eq!(
            stored,
            Ok(VaultCreationPlan {
                key_file_allowed: false,
                keychain_entry_may_exist: true,
            })
        );
        let fallback = plan_vault_creation(
            VaultKeyStorage::Keychain,
            KeychainCreateOutcome::Unavailable,
        );
        assert_eq!(
            fallback,
            Ok(VaultCreationPlan {
                key_file_allowed: true,
                keychain_entry_may_exist: false,
            })
        );
    }

    // ----------------------------------------------------------------- group 3: cron doctor

    fn blocked_job() -> CronJob {
        CronJob {
            id: "abc123".to_owned(),
            last_status: "blocked_config".to_owned(),
            last_error:
                "[blocked_config] provider credential missing: Set DEEPSEEK_API_KEY. Set it."
                    .to_owned(),
            next_run_at: Some("2026-12-07T08:00:00-08:00".to_owned()),
        }
    }

    #[test]
    fn cron_doctor_reports_a_cleared_credential_block() {
        let job = blocked_job();
        let fixed = job.last_failure_issue(CredentialProbeOutcome::Clear);
        assert!(fixed.contains("fixed now"));
        assert!(fixed.contains("2026-12-07T08:00:00-08:00"));
        assert!(fixed.contains("`hermes cron run abc123`"));
        assert!(!fixed.contains("Set it"));
        let blocked = job.last_failure_issue(CredentialProbeOutcome::Blocked);
        assert!(blocked.starts_with("last run failed: [blocked_config]"));
        let unfinished = job.last_failure_issue(CredentialProbeOutcome::Unfinished);
        assert!(unfinished.starts_with("last run failed:"));
        assert!(!unfinished.contains("fixed now"));
        assert_eq!(
            credential_probe_outcome(None),
            CredentialProbeOutcome::Unfinished
        );
        assert_eq!(
            credential_probe_outcome(Some(true)),
            CredentialProbeOutcome::Clear
        );
    }

    #[test]
    fn cron_doctor_does_not_recheck_skill_blocks() {
        let mut job = blocked_job();
        job.last_error = "[blocked_config] skill 'x' is not ready".to_owned();
        let issue = job.last_failure_issue(CredentialProbeOutcome::Clear);
        assert!(issue.starts_with("last run failed:"));
        assert!(!issue.contains("fixed now"));
    }

    // ----------------------------------------------------------------- group 4: gh tokens and release retries

    fn classic_token() -> String {
        concat!("ghp_", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa").to_owned()
    }

    fn fine_grained_token() -> String {
        concat!(
            "github_pat_",
            "zzzzzzzzzzzzzzzzzzzzzz_",
            "wwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwwww"
        )
        .to_owned()
    }

    fn stateless_token() -> String {
        concat!(
            "ghs_123456_",
            "abcdefghij.klmnopqrst-uvwxyz_0123456789.ABCDEFGHIJ"
        )
        .to_owned()
    }

    #[test]
    fn wrapper_noise_ahead_of_the_token_is_dropped() {
        let token = classic_token();
        let capture = format!("mise tools: gh@2.102.0\n{token}\nwrapper done\n");
        assert_eq!(
            token_from_gh_output(&capture).as_deref(),
            Some(token.as_str())
        );
        assert_eq!(
            select_github_token(None, &capture).as_deref(),
            Some(token.as_str())
        );
        assert!(github_auth_header_value(&token).is_some());
    }

    #[test]
    fn fine_grained_stateless_and_legacy_tokens_are_shaped() {
        let fine = fine_grained_token();
        let stateless = stateless_token();
        let legacy = concat!("01234567", "89abcdef", "01234567", "89abcdef", "01234567");
        assert!(is_github_token_shaped(&fine));
        assert!(is_github_token_shaped(&stateless));
        assert!(is_github_token_shaped(legacy));
        assert_eq!(
            token_from_gh_output(&format!("wrapper\n{stateless}\n")).as_deref(),
            Some(stateless.as_str())
        );
    }

    #[test]
    fn unsendable_token_is_skipped_up_front() {
        let token = classic_token();
        let capture = format!("{token}\n");
        let unsendable = concat!("ghp_", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "\ntail");
        assert!(!token_is_sendable(unsendable));
        assert_eq!(github_auth_header_value(unsendable), None);
        assert_eq!(
            select_github_token(Some(unsendable), &capture).as_deref(),
            Some(token.as_str())
        );
        assert_eq!(token_from_gh_output("mise tools: gh@2.102.0\n"), None);
    }

    #[test]
    fn release_listing_retries_only_transient_502_pages() {
        let mut attempts = 0_usize;
        let mut waits = Vec::new();
        let result = retry_job_listing(
            5,
            || {
                attempts += 1;
                if attempts <= 2 {
                    Err(GithubPageError { status: 502 })
                } else {
                    Ok("rows".to_owned())
                }
            },
            |delay| waits.push(delay),
        );
        assert_eq!(result, Ok("rows".to_owned()));
        assert_eq!(attempts, 3);
        assert_eq!(waits, vec![Duration::from_secs(5), Duration::from_secs(10)]);
    }

    #[test]
    fn release_listing_does_not_retry_permanent_errors_or_exhaust_forever() {
        let mut permanent_attempts = 0_usize;
        let permanent = retry_job_listing(
            5,
            || {
                permanent_attempts += 1;
                Err(GithubPageError { status: 403 })
            },
            |_delay| {},
        );
        assert_eq!(permanent, Err(GithubPageError { status: 403 }));
        assert_eq!(permanent_attempts, 1);

        let mut transient_attempts = 0_usize;
        let exhausted = retry_job_listing(
            3,
            || {
                transient_attempts += 1;
                Err(GithubPageError { status: 502 })
            },
            |_delay| {},
        );
        assert_eq!(exhausted, Err(GithubPageError { status: 502 }));
        assert_eq!(transient_attempts, 3);
        assert!(is_transient_github_status(502));
        assert!(GithubPageError { status: 502 }.is_transient_502());
    }

    // ----------------------------------------------------------------- group 4: vault redaction and UTF-16

    #[test]
    fn whitespace_only_vault_secrets_are_ignored_at_registration() {
        let mut registry = VaultRedactionRegistry::new();
        for blank in [" ", "   ", "\t\n", "\r\n", ""] {
            assert!(!registry.register(blank));
        }
        assert_eq!(registry.values(), Vec::<String>::new());
        let sample = "hello world\tline   two\t\nend\r\n";
        assert_eq!(registry.redact(sample), sample);
    }

    #[test]
    fn padded_password_is_still_redacted_but_blank_is_not() {
        let mut registry = VaultRedactionRegistry::new();
        assert!(!registry.register(" "));
        assert!(registry.register(" padded secret "));
        let redacted = registry.redact("token= padded secret  is ok");
        assert_eq!(redacted, "token=[REDACTED] is ok");
        assert_eq!(validate_login_password(Some(" padded ")), Ok(()));
        for blank in [" ", "   ", "\t\n", ""] {
            assert_eq!(validate_login_password(Some(blank)), Err(VaultLoginError));
        }
        assert_eq!(validate_login_password(None), Err(VaultLoginError));
        assert_eq!(
            validate_login_credentials("a@example.test", Some(" padded ")),
            Ok(())
        );
        assert_eq!(
            validate_login_credentials("a@example.test", Some(" ")),
            Err(VaultLoginError)
        );
    }

    #[test]
    fn empty_utf16_bom_files_have_zero_phantom_characters() {
        for (bom, label) in [(UTF16_LE_BOM, "UTF-16LE"), (UTF16_BE_BOM, "UTF-16BE")] {
            let Ok(Some(read)) = read_utf16_page(&bom, 1, 10) else {
                panic!("expected an empty UTF-16 read");
            };
            assert_eq!(read.content, "");
            assert_eq!(read.total_lines, 0);
            assert!(
                read.hint
                    .as_deref()
                    .is_some_and(|hint| hint.contains("empty") && hint.contains(label))
            );
        }
        assert_eq!(full_utf16_text(&UTF16_LE_BOM), Ok(Some(String::new())));
        assert_eq!(full_utf16_text(b"not utf-16"), Ok(None));
    }

    #[test]
    fn utf16_past_eof_names_the_recovery_offset() {
        let mut data = UTF16_LE_BOM.to_vec();
        for unit in "a\nb\n".encode_utf16() {
            data.extend_from_slice(&unit.to_le_bytes());
        }
        let Ok(Some(read)) = read_utf16_page(&data, 9, 10) else {
            panic!("expected a past-EOF UTF-16 read");
        };
        assert_eq!(read.content, "");
        assert_eq!(read.total_lines, 2);
        assert!(
            read.hint
                .as_deref()
                .is_some_and(|hint| hint.contains("Retry with offset <= 2")
                    && hint.contains("Transcoded from UTF-16LE"))
        );
        assert!(past_eof_note(9, 2).contains("Retry with offset <= 2"));
    }
}
