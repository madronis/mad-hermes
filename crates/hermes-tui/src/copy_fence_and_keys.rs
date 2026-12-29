//! TUI code-fence boundaries, `/copy` selection, keyboard chords, and bounded
//! plugin work.
//!
//! A line such as ```` ```npm test``` runs the suite. ```` is inline code, not
//! a fence opener: CommonMark forbids a backtick in a backtick fence's info
//! string. [`parse_fence_opener`] and [`fence_after_line`] keep streaming
//! scanners and row estimators from swallowing the rest of a reply.
//!
//! [`select_copy_target`] chooses the latest assistant row that carries an
//! answer, skipping failure cards and bare interrupt markers tagged
//! `CopyMessage::no_answer`. Explicit `/copy <n>` still indexes every
//! assistant row, and an index past the last row clamps to the newest one.
//! [`mark_failure_no_answer`], [`interrupted_row`],
//! [`apply_late_interrupted_reply`], [`untyped_failed_turn_display_kind`], and
//! [`resumed_failed_turn_is_no_answer`] keep that marker correct across
//! failures, resumes, legacy rows, and late replies.
//!
//! [`parse_kitty_key`] parses the kitty keyboard protocol's CSI u encoding,
//! including shifted and base-layout subfields. A Ctrl, Alt, or Super chord on
//! a non-Latin layout is named by its reported base-layout key, so Ctrl+C and
//! Ctrl+D keep working when the active layout types Cyrillic or another script.
//!
//! [`BoundedPluginCoordinator`] caps concurrent plugin updates and holds one
//! update or install permit per normalized plugin key at a time.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

/// A CommonMark code-fence opener found on one line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceOpener<'a> {
    /// The fence character, either a backtick or a tilde.
    pub character: char,
    /// The complete run of three or more fence characters.
    pub marker: &'a str,
    /// Everything after the marker, used as the optional info string.
    pub info: &'a str,
}

/// Parse a code-fence opener with CommonMark's info-string restriction.
///
/// Leading whitespace is allowed. A backtick run opens a fence only when no
/// later backtick appears on the same line. Tilde fences may contain any info
/// string. Returns `None` for an inline ```` ```code``` ```` line.
#[must_use]
pub fn parse_fence_opener(line: &str) -> Option<FenceOpener<'_>> {
    let rest = line.trim_start();
    let first = rest.chars().next()?;
    if !matches!(first, '`' | '~') {
        return None;
    }
    let marker_byte = if first == '`' { b'`' } else { b'~' };
    let run = rest.bytes().take_while(|byte| *byte == marker_byte).count();
    if run < 3 {
        return None;
    }
    let info = rest.get(run..)?;
    if first == '`' && info.contains('`') {
        return None;
    }
    Some(FenceOpener {
        character: first,
        marker: rest.get(..run)?,
        info,
    })
}

/// True for a line that looks like a backtick fence but is inline code.
///
/// This is the exact shape that used to swallow the rest of a TUI reply: at
/// least three leading backticks followed by another backtick.
#[must_use]
pub fn is_inline_backtick_line(line: &str) -> bool {
    let rest = line.trim_start();
    let run = rest.bytes().take_while(|byte| *byte == b'`').count();
    run >= 3 && rest.get(run..).is_some_and(|info| info.contains('`'))
}

/// Identity of an open fence, including the run length that can close it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FenceMarker {
    marker_byte: u8,
    run_len: usize,
}

impl FenceMarker {
    /// The fence character.
    #[must_use]
    pub const fn character(self) -> char {
        if self.marker_byte == b'`' { '`' } else { '~' }
    }

    /// The number of fence characters in the opening run.
    #[must_use]
    pub const fn run_len(self) -> usize {
        self.run_len
    }
}

/// Advance line-oriented fence state for a streaming reply.
///
/// Outside a fence, only [`parse_fence_opener`] can open one. Inside, a line
/// that is nothing but a run of the same fence character, at least as long as
/// the opener, closes it. A code line that merely starts with fence characters
/// stays inside, matching the TUI's closing rule.
#[must_use]
pub fn fence_after_line(open: Option<FenceMarker>, line: &str) -> Option<FenceMarker> {
    if let Some(marker) = open {
        let rest = line.trim();
        let run = rest
            .bytes()
            .take_while(|byte| *byte == marker.marker_byte)
            .count();
        let closes = run >= marker.run_len && run == rest.len();
        return (!closes).then_some(marker);
    }
    parse_fence_opener(line).map(|parsed| FenceMarker {
        marker_byte: if parsed.character == '`' { b'`' } else { b'~' },
        run_len: parsed.marker.len(),
    })
}

/// Who authored a transcript row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CopyRole {
    /// An assistant reply, failure card, or interrupt marker.
    Assistant,
    /// A user prompt.
    User,
    /// A local system notice.
    System,
}

/// One transcript row that `/copy` can inspect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CopyMessage {
    /// The row's author.
    pub role: CopyRole,
    /// The row's visible text.
    pub text: String,
    /// True when the row holds no answer, such as a failure card or a bare
    /// interrupt marker.
    pub no_answer: bool,
}

/// Select the row `/copy` should use.
///
/// With an explicit one-based `index`, every assistant row is counted, even
/// rows tagged `no_answer`; an index past the last assistant row clamps to the
/// newest one. Without an index, the latest assistant row that carries an
/// answer wins, so failure cards and bare interrupt markers are skipped. Zero
/// or no assistant rows returns `None`.
#[must_use]
pub fn select_copy_target(messages: &[CopyMessage], index: Option<usize>) -> Option<&CopyMessage> {
    match index {
        Some(number) => {
            let requested = number.checked_sub(1)?;
            let mut selected = None;
            for (position, row) in messages
                .iter()
                .filter(|row| row.role == CopyRole::Assistant)
                .enumerate()
            {
                if position == requested {
                    return Some(row);
                }
                selected = Some(row);
            }
            selected
        }
        None => messages
            .iter()
            .rev()
            .find(|row| row.role == CopyRole::Assistant && !row.no_answer),
    }
}

/// The terminal status of a turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TurnStatus {
    /// The turn completed normally.
    Complete,
    /// The provider or gateway reported a failure.
    Error,
}

/// Tag a trailing failed-turn row so bare `/copy` skips it.
///
/// Only the last row is considered, and only an assistant row on an errored
/// turn without a streamed partial reply is tagged. Returns whether the row is
/// now tagged, so a partial answer stays copyable.
pub fn mark_failure_no_answer(
    messages: &mut [CopyMessage],
    status: TurnStatus,
    partial: bool,
) -> bool {
    if status != TurnStatus::Error || partial {
        return false;
    }
    let Some(last) = messages.last_mut() else {
        return false;
    };
    if last.role != CopyRole::Assistant {
        return false;
    }
    last.no_answer = true;
    true
}

/// The marker a bare interrupted turn writes into the transcript.
pub const INTERRUPTED_MARKER: &str = "*[interrupted]*";

/// The assistant row sealed for an interrupted turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InterruptedRow {
    /// The visible row text.
    pub text: String,
    /// True when no partial reply preceded the interruption.
    pub no_answer: bool,
}

/// Build the assistant row for an interrupted turn.
///
/// A non-empty partial reply is kept and followed by the interrupt marker; it
/// remains copyable. A tools-only interruption writes a bare marker tagged
/// `no_answer`. With neither a partial reply nor tools, no assistant row is
/// written, so the caller can emit a system notice instead.
#[must_use]
pub fn interrupted_row(partial: &str, tool_count: usize) -> Option<InterruptedRow> {
    let partial = partial.trim_start();
    if !partial.is_empty() {
        return Some(InterruptedRow {
            text: format!("{partial}\n\n{INTERRUPTED_MARKER}"),
            no_answer: false,
        });
    }
    if tool_count == 0 {
        return None;
    }
    Some(InterruptedRow {
        text: INTERRUPTED_MARKER.to_owned(),
        no_answer: true,
    })
}

/// True when `text` is exactly the bare interrupt marker.
#[must_use]
pub fn is_bare_interrupt_marker(text: &str) -> bool {
    text.trim() == INTERRUPTED_MARKER
}

/// Apply a late persisted partial reply to an interrupted row.
///
/// The latest assistant row whose text equals `from` is replaced and its
/// `no_answer` marker is cleared, so `/copy` can take the recovered reply.
/// Returns whether a row was found.
pub fn apply_late_interrupted_reply(messages: &mut [CopyMessage], from: &str, to: &str) -> bool {
    let Some(target) = messages
        .iter_mut()
        .rev()
        .find(|row| row.role == CopyRole::Assistant && row.text == from)
    else {
        return false;
    };
    to.clone_into(&mut target.text);
    target.no_answer = false;
    true
}

/// Display kind of the Hermes-authored assistant row that closes a failed turn.
pub const FAILED_TURN_DISPLAY_KIND: &str = "failed_turn";

/// Canonical boundary notice for a failed turn that never started.
pub const FAILED_TURN_NOTICE: &str =
    "Your request was not processed. Send it again if you still want me to carry it out.";

/// Canonical boundary notice for a failed turn whose actions may have run.
pub const PARTIAL_FAILED_TURN_NOTICE: &str = "This turn did not complete. Some actions may already have run; verify their effects before resending.";

/// Canonical boundary notice for an interrupted automated delivery.
pub const AUTOMATION_INTERRUPTED_NOTICE: &str = "An automated delivery was interrupted and was not run again. Some actions may already have run; verify their effects.";

/// Canonical boundary notice for a chat turn interrupted before completion.
pub const LOST_CHAT_TURN_NOTICE: &str = "An earlier request in this chat was interrupted before Hermes finished it. It will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally.";

/// Boundary notice stored by older builds that blamed a restart.
pub const STORED_LOST_CHAT_TURN_NOTICE: &str = "Hermes restarted before it finished your last message, so that request was stopped and will not be run again. It may have partly run: check what it did before you send it again. The conversation is not paused, so your next message runs normally.";

/// Return [`FAILED_TURN_DISPLAY_KIND`] for an untyped failed-turn boundary row.
///
/// Legacy rows persisted before the closers tagged them carry no display kind.
/// Only assistant rows count, and the notice comparison trims surrounding
/// whitespace but is otherwise exact, so a real reply quoting a notice stays a
/// reply. Returns `None` for every other row.
#[must_use]
pub fn untyped_failed_turn_display_kind(role: CopyRole, content: &str) -> Option<&'static str> {
    (role == CopyRole::Assistant
        && matches!(
            content.trim(),
            FAILED_TURN_NOTICE
                | PARTIAL_FAILED_TURN_NOTICE
                | AUTOMATION_INTERRUPTED_NOTICE
                | LOST_CHAT_TURN_NOTICE
                | STORED_LOST_CHAT_TURN_NOTICE
        ))
    .then_some(FAILED_TURN_DISPLAY_KIND)
}

/// Whether a resumed transcript row is a failed-turn boundary notice.
///
/// The gateway history projection emits `display_kind = "failed_turn"` for
/// those rows. Legacy rows persisted with no display kind are recognized by
/// their exact canonical notice text via [`untyped_failed_turn_display_kind`].
/// Either way the row is failure copy, not an answer, so `/copy` must mark it
/// `no_answer` after reopening a session.
#[must_use]
pub fn resumed_failed_turn_is_no_answer(
    display_kind: Option<&str>,
    role: CopyRole,
    content: &str,
) -> bool {
    display_kind == Some(FAILED_TURN_DISPLAY_KIND)
        || (display_kind.is_none()
            && untyped_failed_turn_display_kind(role, content) == Some(FAILED_TURN_DISPLAY_KIND))
}

/// Modifier bits reported by the kitty keyboard protocol.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct KeyModifiers(u8);

impl KeyModifiers {
    /// No modifiers.
    pub const NONE: Self = Self(0);
    /// Shift.
    pub const SHIFT: Self = Self(1);
    /// Alt or Option.
    pub const ALT: Self = Self(2);
    /// Control.
    pub const CTRL: Self = Self(4);
    /// Super, Command, or Windows.
    pub const SUPER: Self = Self(8);

    /// True when every bit in `other` is present.
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        let masked = self.0 & other.0;
        masked == other.0
    }

    /// True when Control is part of the chord.
    #[must_use]
    pub const fn has_ctrl(self) -> bool {
        self.contains(Self::CTRL)
    }

    /// True when Alt is part of the chord.
    #[must_use]
    pub const fn has_alt(self) -> bool {
        self.contains(Self::ALT)
    }

    /// True when Shift is part of the chord.
    #[must_use]
    pub const fn has_shift(self) -> bool {
        self.contains(Self::SHIFT)
    }

    /// True when Super is part of the chord.
    #[must_use]
    pub const fn has_super(self) -> bool {
        self.contains(Self::SUPER)
    }
}

/// The key part of a decoded chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeyCode {
    /// A printable character.
    Char(char),
    /// Enter or Return.
    Enter,
    /// Escape.
    Escape,
    /// Tab.
    Tab,
    /// Backspace.
    Backspace,
}

/// A decoded kitty keyboard chord.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyChord {
    /// The key itself.
    pub code: KeyCode,
    /// Active modifiers.
    pub modifiers: KeyModifiers,
}

/// The kitty keyboard mode that reports alternate base-layout keys.
pub const ENABLE_KITTY_KEYBOARD: &str = "\x1b[>5u";

/// Parse one complete kitty keyboard protocol CSI u sequence.
///
/// The grammar is `ESC [ codepoint [:shifted[:base]] [; modifier[:event]] u`.
/// Modifiers are one plus the kitty bitmask. A non-ASCII codepoint typed with
/// Ctrl, Alt, or Super is replaced by the reported base-layout codepoint, so a
/// Russian layout's Ctrl+С (`CSI 1089::99;5u`) names Ctrl+C. The shifted
/// subfield is ignored, and chords without a base key keep the typed
/// character. Extra bytes after `u`, zero modifiers, and malformed or
/// overflowing fields return `None`.
#[must_use]
pub fn parse_kitty_key(input: &str) -> Option<KeyChord> {
    if !input.starts_with("\x1b[") {
        return None;
    }
    let bytes = input.as_bytes();
    let mut index = 2;
    let (codepoint, next) = parse_decimal(bytes, index)?;
    index = next;
    let mut base = None;
    if bytes.get(index) == Some(&b':') {
        index += 1;
        if !bytes
            .get(index)
            .is_some_and(|byte| matches!(*byte, b':' | b';' | b'u'))
        {
            let (_, next) = parse_decimal(bytes, index)?;
            index = next;
        }
        if bytes.get(index) == Some(&b':') {
            index += 1;
            let (parsed, next) = parse_decimal(bytes, index)?;
            base = Some(parsed);
            index = next;
        }
    }
    let mut modifier = 1_usize;
    if bytes.get(index) == Some(&b';') {
        index += 1;
        let (parsed, next) = parse_decimal(bytes, index)?;
        modifier = parsed;
        index = next;
        if bytes.get(index) == Some(&b':') {
            index += 1;
            let (_, next) = parse_decimal(bytes, index)?;
            index = next;
        }
    }
    if bytes.get(index) != Some(&b'u') || index + 1 != bytes.len() {
        return None;
    }
    let modifiers = key_modifiers(modifier)?;
    let effective = if codepoint > 127
        && (modifiers.has_ctrl() || modifiers.has_alt() || modifiers.has_super())
    {
        base.unwrap_or(codepoint)
    } else {
        codepoint
    };
    Some(KeyChord {
        code: keycode_from_codepoint(effective)?,
        modifiers,
    })
}

/// True when the chord is Ctrl+C without another modifier.
#[must_use]
pub fn is_ctrl_c(chord: KeyChord) -> bool {
    is_ctrl_letter(chord, 'c')
}

/// True when the chord is Ctrl+D without another modifier.
#[must_use]
pub fn is_ctrl_d(chord: KeyChord) -> bool {
    is_ctrl_letter(chord, 'd')
}

fn is_ctrl_letter(chord: KeyChord, letter: char) -> bool {
    chord.modifiers.has_ctrl()
        && !chord.modifiers.has_alt()
        && !chord.modifiers.has_shift()
        && !chord.modifiers.has_super()
        && matches!(
            chord.code,
            KeyCode::Char(typed) if typed.eq_ignore_ascii_case(&letter)
        )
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

fn key_modifiers(modifier: usize) -> Option<KeyModifiers> {
    let bits = modifier.checked_sub(1)?;
    u8::try_from(bits & 0b1111).ok().map(KeyModifiers)
}

fn keycode_from_codepoint(codepoint: usize) -> Option<KeyCode> {
    match codepoint {
        9 => Some(KeyCode::Tab),
        13 => Some(KeyCode::Enter),
        27 => Some(KeyCode::Escape),
        127 => Some(KeyCode::Backspace),
        _ => char::from_u32(u32::try_from(codepoint).ok()?).map(KeyCode::Char),
    }
}

/// Default number of plugin updates run at once.
pub const DEFAULT_PLUGIN_UPDATES_AT_ONCE: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PermitKind {
    Update,
    Install,
}

#[derive(Debug, Default)]
struct CoordinatorState {
    /// One entry per key currently holding a permit, with that permit's kind.
    active: BTreeMap<String, PermitKind>,
    /// The number of update permits, used to enforce the global update bound.
    active_updates: usize,
}

/// Normalize a plugin name or target path into one lock key.
///
/// Plugin names are trimmed, lowercased, and use `-` for `_` so equivalent
/// spellings share one key. Target paths are resolved with
/// [`std::fs::canonicalize`] when possible; otherwise `.` and `..` components
/// are removed lexically so two spellings of the same target share a key.
/// When canonicalizing the raw path fails, the lexically normalized path is
/// canonicalized instead, so a missing intermediate directory cannot split
/// equivalent spellings such as `subdir/../plugin-a` and `./plugin-a`.
fn plugin_lock_key(key: &str) -> String {
    let trimmed = key.trim();
    if !looks_like_target_path(trimmed) {
        return trimmed.to_lowercase().replace('_', "-");
    }
    if let Ok(canonical) = std::fs::canonicalize(trimmed) {
        return portable_lock_path(&canonical);
    }
    let normalized = lexically_normalize_path(trimmed);
    if let Ok(canonical) = std::fs::canonicalize(&normalized) {
        return portable_lock_path(&canonical);
    }
    portable_lock_path(&normalized)
}

fn portable_lock_path(path: &Path) -> String {
    path.to_string_lossy()
        .replace(std::path::MAIN_SEPARATOR, "/")
}

fn lexically_normalize_path(path: &str) -> PathBuf {
    let mut normalized = PathBuf::new();
    let mut rooted = false;
    for component in Path::new(path).components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                let last_is_normal = normalized
                    .components()
                    .next_back()
                    .is_some_and(|last| matches!(last, Component::Normal(_)));
                if last_is_normal {
                    normalized.pop();
                } else if !rooted {
                    normalized.push("..");
                }
            }
            Component::RootDir => {
                rooted = true;
                normalized.push(component.as_os_str());
            }
            Component::Prefix(_) | Component::Normal(_) => {
                normalized.push(component.as_os_str());
            }
        }
    }
    normalized
}

fn looks_like_target_path(key: &str) -> bool {
    key.starts_with('.')
        || key.contains('/')
        || key.contains('\\')
        || key.as_bytes().get(1) == Some(&b':')
}

/// Bounded concurrency gate for plugin updates and per-key publication.
///
/// Every permit is keyed by a normalized plugin name or canonicalized target
/// path. One key admits at most one permit, whether update or install, so an
/// update and an install for the same plugin can never overlap. Different keys
/// stay independent and run concurrently, subject to the global update limit.
/// Both kinds use RAII permits: dropping a [`PluginPermit`] releases its key
/// and wakes blocked acquirers.
#[derive(Debug)]
pub struct BoundedPluginCoordinator {
    max_updates: usize,
    state: Mutex<CoordinatorState>,
    changed: Condvar,
}

impl BoundedPluginCoordinator {
    /// Build a coordinator; a limit of zero is clamped to one.
    #[must_use]
    pub fn new(max_updates: usize) -> Self {
        Self {
            max_updates: max_updates.max(1),
            state: Mutex::new(CoordinatorState::default()),
            changed: Condvar::new(),
        }
    }

    /// The configured update limit.
    #[must_use]
    pub const fn max_updates(&self) -> usize {
        self.max_updates
    }

    /// Number of updates currently holding a permit.
    #[must_use]
    pub fn active_updates(&self) -> usize {
        self.lock().active_updates
    }

    /// Whether any install currently holds a permit.
    #[must_use]
    pub fn install_is_active(&self) -> bool {
        self.lock()
            .active
            .values()
            .any(|kind| *kind == PermitKind::Install)
    }

    /// Whether `key` currently holds an update or install permit.
    #[must_use]
    pub fn is_key_locked(&self, key: &str) -> bool {
        let key = plugin_lock_key(key);
        self.lock().active.contains_key(&key)
    }

    /// Take an update permit for `key` without waiting.
    #[must_use]
    pub fn try_acquire_update(&self, key: &str) -> Option<PluginPermit<'_>> {
        self.try_acquire(key, PermitKind::Update)
    }

    /// Wait for an update permit for `key`.
    pub fn acquire_update(&self, key: &str) -> PluginPermit<'_> {
        self.acquire(key, PermitKind::Update)
    }

    /// Take an install permit for `key` without waiting.
    #[must_use]
    pub fn try_acquire_install(&self, key: &str) -> Option<PluginPermit<'_>> {
        self.try_acquire(key, PermitKind::Install)
    }

    /// Wait for an install permit for `key`.
    pub fn acquire_install(&self, key: &str) -> PluginPermit<'_> {
        self.acquire(key, PermitKind::Install)
    }

    fn try_acquire(&self, key: &str, kind: PermitKind) -> Option<PluginPermit<'_>> {
        let key = plugin_lock_key(key);
        let mut state = self.lock();
        if !Self::admits(&state, self.max_updates, &key, kind) {
            return None;
        }
        Self::reserve(&mut state, key.clone(), kind);
        drop(state);
        Some(PluginPermit {
            coordinator: self,
            key,
            kind,
        })
    }

    fn acquire(&self, key: &str, kind: PermitKind) -> PluginPermit<'_> {
        let key = plugin_lock_key(key);
        let mut state = self.lock();
        while !Self::admits(&state, self.max_updates, &key, kind) {
            state = self
                .changed
                .wait(state)
                .unwrap_or_else(PoisonError::into_inner);
        }
        Self::reserve(&mut state, key.clone(), kind);
        drop(state);
        PluginPermit {
            coordinator: self,
            key,
            kind,
        }
    }

    fn admits(state: &CoordinatorState, max_updates: usize, key: &str, kind: PermitKind) -> bool {
        !state.active.contains_key(key)
            && (kind != PermitKind::Update || state.active_updates < max_updates)
    }

    fn reserve(state: &mut CoordinatorState, key: String, kind: PermitKind) {
        if kind == PermitKind::Update {
            state.active_updates += 1;
        }
        state.active.insert(key, kind);
    }

    fn lock(&self) -> MutexGuard<'_, CoordinatorState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn release(&self, key: &str, kind: PermitKind) {
        let mut state = self.lock();
        if state.active.get(key) == Some(&kind) {
            state.active.remove(key);
            if kind == PermitKind::Update {
                state.active_updates = state.active_updates.saturating_sub(1);
            }
        }
        drop(state);
        self.changed.notify_all();
    }
}

/// An RAII permit from a [`BoundedPluginCoordinator`].
#[derive(Debug)]
pub struct PluginPermit<'a> {
    coordinator: &'a BoundedPluginCoordinator,
    key: String,
    kind: PermitKind,
}

impl PluginPermit<'_> {
    /// The normalized key this permit locks.
    #[must_use]
    pub fn key(&self) -> &str {
        &self.key
    }

    /// Whether this permit is for an update rather than an install.
    #[must_use]
    pub const fn is_update(&self) -> bool {
        matches!(self.kind, PermitKind::Update)
    }
}

impl Drop for PluginPermit<'_> {
    fn drop(&mut self) {
        self.coordinator.release(&self.key, self.kind);
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::assert_is_empty,
    clippy::too_many_lines
)]
mod tests {
    use std::sync::Arc;
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::{
        AUTOMATION_INTERRUPTED_NOTICE, BoundedPluginCoordinator, CopyMessage, CopyRole,
        DEFAULT_PLUGIN_UPDATES_AT_ONCE, ENABLE_KITTY_KEYBOARD, FAILED_TURN_DISPLAY_KIND,
        FAILED_TURN_NOTICE, INTERRUPTED_MARKER, KeyCode, LOST_CHAT_TURN_NOTICE,
        PARTIAL_FAILED_TURN_NOTICE, STORED_LOST_CHAT_TURN_NOTICE, TurnStatus,
        apply_late_interrupted_reply, fence_after_line, interrupted_row, is_bare_interrupt_marker,
        is_ctrl_c, is_ctrl_d, is_inline_backtick_line, mark_failure_no_answer, parse_fence_opener,
        parse_kitty_key, plugin_lock_key, resumed_failed_turn_is_no_answer, select_copy_target,
        untyped_failed_turn_display_kind,
    };

    fn assistant(text: &str, no_answer: bool) -> CopyMessage {
        CopyMessage {
            role: CopyRole::Assistant,
            text: text.to_owned(),
            no_answer,
        }
    }

    fn user(text: &str) -> CopyMessage {
        CopyMessage {
            role: CopyRole::User,
            text: text.to_owned(),
            no_answer: false,
        }
    }

    #[test]
    fn inline_backtick_line_is_not_a_fence_opener() {
        let line = "```npm test``` runs the suite.";
        assert!(is_inline_backtick_line(line));
        assert_eq!(parse_fence_opener(line), None);
        assert_eq!(fence_after_line(None, line), None);
    }

    #[test]
    fn inline_backtick_line_does_not_swallow_later_paragraphs() {
        let prose = [
            "```npm test``` runs the suite.",
            "",
            "Then **check** the output.",
        ];
        let mut state = None;
        for line in prose {
            state = fence_after_line(state, line);
            assert_eq!(state, None, "unexpected open fence at {line:?}");
        }
        state = fence_after_line(state, "```");
        assert!(state.is_some());
        state = fence_after_line(state, "real code");
        assert!(state.is_some());
        state = fence_after_line(state, "```");
        assert_eq!(state, None);
        assert_eq!(fence_after_line(state, "after"), None);
        assert_eq!(parse_fence_opener("Then **check** the output."), None);
    }

    #[test]
    fn real_fences_open_close_and_keep_longer_runs() {
        let opener = parse_fence_opener("   ```rust").unwrap();
        assert_eq!(opener.character, '`');
        assert_eq!(opener.marker, "```");
        assert_eq!(opener.info, "rust");
        let marker = fence_after_line(None, "```rust").unwrap();
        assert_eq!(marker.character(), '`');
        assert_eq!(marker.run_len(), 3);
        assert_eq!(
            fence_after_line(Some(marker), "let fence = \"```\";").unwrap(),
            marker
        );
        assert_eq!(fence_after_line(Some(marker), "```bash").unwrap(), marker);
        assert_eq!(fence_after_line(Some(marker), "````"), None);
        assert_eq!(fence_after_line(Some(marker), "   ```   "), None);
        assert_eq!(fence_after_line(Some(marker), "~~~"), Some(marker));
    }

    #[test]
    fn long_fence_lines_are_scanned_once() {
        let filler = "x".repeat(1_000_000);
        let line = format!("```{filler}");
        let inline = format!("```{filler}`");
        let started = Instant::now();
        assert!(parse_fence_opener(&line).is_some());
        assert_eq!(parse_fence_opener(&inline), None);
        assert!(started.elapsed() < Duration::from_secs(5));
    }

    #[test]
    fn bare_copy_skips_failure_cards_and_interrupt_markers() {
        let messages = [
            user("question"),
            assistant("the real answer", false),
            assistant("Provider error", true),
            assistant(INTERRUPTED_MARKER, true),
        ];
        assert_eq!(
            select_copy_target(&messages, None).map(|row| row.text.as_str()),
            Some("the real answer")
        );
    }

    #[test]
    fn explicit_copy_index_still_counts_every_assistant_row() {
        let messages = [
            user("question"),
            assistant("the real answer", false),
            assistant("Provider error", true),
            assistant(INTERRUPTED_MARKER, true),
        ];
        assert_eq!(
            select_copy_target(&messages, Some(1)).map(|row| row.text.as_str()),
            Some("the real answer")
        );
        assert_eq!(
            select_copy_target(&messages, Some(2)).map(|row| row.text.as_str()),
            Some("Provider error")
        );
        assert_eq!(
            select_copy_target(&messages, Some(3)).map(|row| row.text.as_str()),
            Some(INTERRUPTED_MARKER)
        );
        assert_eq!(select_copy_target(&messages, Some(0)), None);
        assert_eq!(
            select_copy_target(&messages, Some(4)).map(|row| row.text.as_str()),
            Some(INTERRUPTED_MARKER)
        );
    }

    #[test]
    fn oversized_explicit_copy_index_clamps_to_newest_assistant_row() {
        let messages = [
            user("question"),
            assistant("the real answer", false),
            assistant("Provider error", true),
            assistant(INTERRUPTED_MARKER, true),
        ];
        assert_eq!(
            select_copy_target(&messages, Some(99)).map(|row| row.text.as_str()),
            Some(INTERRUPTED_MARKER)
        );
        assert_eq!(
            select_copy_target(&messages, Some(usize::MAX)).map(|row| row.text.as_str()),
            Some(INTERRUPTED_MARKER)
        );

        let empty: [CopyMessage; 0] = [];
        assert_eq!(select_copy_target(&empty, Some(99)), None);
        assert_eq!(select_copy_target(&empty, Some(0)), None);
    }

    #[test]
    fn no_answer_rows_leave_nothing_to_copy_bare() {
        let messages = [
            user("question"),
            assistant("Provider error", true),
            assistant(INTERRUPTED_MARKER, true),
        ];
        assert_eq!(select_copy_target(&messages, None), None);
    }

    #[test]
    fn failed_turn_marks_only_a_trailing_assistant_row() {
        let mut messages = [
            user("question"),
            assistant("partial answer", false),
            assistant("Provider error", false),
        ];
        assert!(mark_failure_no_answer(
            &mut messages,
            TurnStatus::Error,
            false
        ));
        assert!(!messages[1].no_answer);
        assert!(messages[2].no_answer);

        let mut complete = [assistant("answer", false)];
        assert!(!mark_failure_no_answer(
            &mut complete,
            TurnStatus::Complete,
            false
        ));
        assert!(!complete[0].no_answer);

        let mut partial = [assistant("partial answer", false)];
        assert!(!mark_failure_no_answer(
            &mut partial,
            TurnStatus::Error,
            true
        ));
        assert!(!partial[0].no_answer);

        let mut ends_with_user = [assistant("answer", false), user("next")];
        assert!(!mark_failure_no_answer(
            &mut ends_with_user,
            TurnStatus::Error,
            false
        ));
        assert!(!ends_with_user[0].no_answer);

        let mut empty: [CopyMessage; 0] = [];
        assert!(!mark_failure_no_answer(
            &mut empty,
            TurnStatus::Error,
            false
        ));
    }

    #[test]
    fn interrupted_turn_keeps_partial_and_tags_only_a_bare_marker() {
        let partial = interrupted_row("half an answer", 0).unwrap();
        assert_eq!(partial.text, "half an answer\n\n*[interrupted]*");
        assert!(!partial.no_answer);
        assert!(!is_bare_interrupt_marker(&partial.text));

        let bare = interrupted_row("", 2).unwrap();
        assert_eq!(bare.text, INTERRUPTED_MARKER);
        assert!(bare.no_answer);
        assert!(is_bare_interrupt_marker(&bare.text));

        assert_eq!(interrupted_row("   ", 0), None);
    }

    #[test]
    fn late_interrupted_reply_clears_the_marker() {
        let mut messages = [
            assistant("the real answer", false),
            assistant(INTERRUPTED_MARKER, true),
        ];
        assert!(apply_late_interrupted_reply(
            &mut messages,
            INTERRUPTED_MARKER,
            "the recovered partial"
        ));
        assert_eq!(messages[1].text, "the recovered partial");
        assert!(!messages[1].no_answer);
        assert_eq!(
            select_copy_target(&messages, None).map(|row| row.text.as_str()),
            Some("the recovered partial")
        );
        assert!(!apply_late_interrupted_reply(
            &mut messages,
            "missing",
            "replacement"
        ));
    }

    #[test]
    fn typed_failed_turn_boundary_is_not_an_answer() {
        assert!(resumed_failed_turn_is_no_answer(
            Some(FAILED_TURN_DISPLAY_KIND),
            CopyRole::Assistant,
            "anything"
        ));
        assert!(!resumed_failed_turn_is_no_answer(
            Some("notice"),
            CopyRole::Assistant,
            "anything"
        ));
    }

    #[test]
    fn legacy_untyped_failed_turn_notices_are_not_answers() {
        for notice in [
            FAILED_TURN_NOTICE,
            PARTIAL_FAILED_TURN_NOTICE,
            AUTOMATION_INTERRUPTED_NOTICE,
            LOST_CHAT_TURN_NOTICE,
            STORED_LOST_CHAT_TURN_NOTICE,
        ] {
            assert_eq!(
                untyped_failed_turn_display_kind(CopyRole::Assistant, notice),
                Some(FAILED_TURN_DISPLAY_KIND),
                "{notice:?}"
            );
            assert!(
                resumed_failed_turn_is_no_answer(None, CopyRole::Assistant, notice),
                "{notice:?}"
            );
        }

        let trimmed = format!("\n{LOST_CHAT_TURN_NOTICE}\t");
        assert_eq!(
            untyped_failed_turn_display_kind(CopyRole::Assistant, &trimmed),
            Some(FAILED_TURN_DISPLAY_KIND)
        );
        assert_eq!(
            untyped_failed_turn_display_kind(CopyRole::User, FAILED_TURN_NOTICE),
            None
        );
        assert_eq!(
            untyped_failed_turn_display_kind(
                CopyRole::Assistant,
                &format!("Quoted: {FAILED_TURN_NOTICE}")
            ),
            None
        );
        assert!(!resumed_failed_turn_is_no_answer(
            None,
            CopyRole::Assistant,
            "the real answer"
        ));
    }

    #[test]
    fn resumed_transcript_skips_typed_and_untyped_failure_rows() {
        let mut messages = [
            user("question"),
            assistant("the real answer", false),
            assistant("typed notice", false),
            assistant(FAILED_TURN_NOTICE, false),
            assistant(AUTOMATION_INTERRUPTED_NOTICE, false),
            assistant(LOST_CHAT_TURN_NOTICE, false),
            assistant(INTERRUPTED_MARKER, true),
        ];
        let display_kinds = [
            None,
            None,
            Some(FAILED_TURN_DISPLAY_KIND),
            None,
            None,
            None,
            None,
        ];
        for (row, display_kind) in messages.iter_mut().zip(display_kinds) {
            if resumed_failed_turn_is_no_answer(display_kind, row.role, row.text.as_str()) {
                row.no_answer = true;
            }
        }

        assert!(!messages[1].no_answer);
        assert!(messages[2..].iter().all(|row| row.no_answer));
        assert_eq!(
            select_copy_target(&messages, None).map(|row| row.text.as_str()),
            Some("the real answer")
        );
    }

    #[test]
    fn kitty_base_layout_key_names_ctrl_c_and_ctrl_d() {
        let chord = parse_kitty_key("\x1b[1089::99;5u").unwrap();
        assert_eq!(chord.code, KeyCode::Char('c'));
        assert!(chord.modifiers.has_ctrl());
        assert!(is_ctrl_c(chord));
        assert!(!is_ctrl_d(chord));

        let chord = parse_kitty_key("\x1b[1089::100;5u").unwrap();
        assert_eq!(chord.code, KeyCode::Char('d'));
        assert!(is_ctrl_d(chord));
    }

    #[test]
    fn chords_without_a_base_key_keep_their_typed_character() {
        let chord = parse_kitty_key("\x1b[1089;5u").unwrap();
        assert_eq!(chord.code, KeyCode::Char('\u{0441}'));
        assert!(chord.modifiers.has_ctrl());
        assert!(!is_ctrl_c(chord));
        assert!(!is_ctrl_d(chord));
    }

    #[test]
    fn latin_and_shifted_chords_still_parse_as_one_key() {
        let latin = parse_kitty_key("\x1b[99;5u").unwrap();
        assert!(is_ctrl_c(latin));

        let shifted = parse_kitty_key("\x1b[97:65;6u").unwrap();
        assert_eq!(shifted.code, KeyCode::Char('a'));
        assert!(shifted.modifiers.has_ctrl());
        assert!(shifted.modifiers.has_shift());
        assert!(!is_ctrl_c(shifted));

        let return_key = parse_kitty_key("\x1b[13;2u").unwrap();
        assert_eq!(return_key.code, KeyCode::Enter);
        assert!(return_key.modifiers.has_shift());
        assert_eq!(parse_kitty_key("\x1b[27u").unwrap().code, KeyCode::Escape);
        let repeat_event = parse_kitty_key("\x1b[1089::99;5:1u").unwrap();
        assert!(is_ctrl_c(repeat_event));
    }

    #[test]
    fn malformed_kitty_sequences_fail_closed() {
        for sequence in [
            "",
            "c",
            "\x1b[;5u",
            "\x1b[1089;;5u",
            "\x1b[1089::99;5",
            "\x1b[1089::99;0u",
            "\x1b[1089::99;5u trailing",
            "\x1b[999999999999999999999999;5u",
        ] {
            assert_eq!(parse_kitty_key(sequence), None, "{sequence:?}");
        }
        let enabled = ENABLE_KITTY_KEYBOARD;
        assert_eq!(enabled, "\x1b[>5u");
    }

    #[test]
    fn update_permits_are_bounded_and_recycled() {
        let coordinator = BoundedPluginCoordinator::new(DEFAULT_PLUGIN_UPDATES_AT_ONCE);
        assert_eq!(coordinator.max_updates(), 4);
        let keys = ["plugin-a", "plugin-b", "plugin-c", "plugin-d"];
        let permits: Vec<_> = keys
            .iter()
            .map(|key| coordinator.try_acquire_update(key).unwrap())
            .collect();
        assert_eq!(coordinator.active_updates(), 4);
        assert!(coordinator.try_acquire_update("plugin-e").is_none());
        drop(permits);
        assert_eq!(coordinator.active_updates(), 0);
        assert!(coordinator.try_acquire_update("plugin-e").is_some());
    }

    #[test]
    fn zero_update_limit_is_clamped_to_one() {
        let coordinator = BoundedPluginCoordinator::new(0);
        assert_eq!(coordinator.max_updates(), 1);
        let permit = coordinator.try_acquire_update("plugin-a").unwrap();
        assert!(coordinator.try_acquire_update("plugin-b").is_none());
        assert!(coordinator.try_acquire_update("plugin-a").is_none());
        drop(permit);
        assert!(coordinator.try_acquire_update("plugin-b").is_some());
    }

    #[test]
    fn update_and_install_on_the_same_key_are_mutually_exclusive() {
        let coordinator = BoundedPluginCoordinator::new(4);
        let update = coordinator.try_acquire_update("plugin-a").unwrap();
        assert!(coordinator.try_acquire_install("plugin-a").is_none());
        assert!(coordinator.try_acquire_update("plugin-a").is_none());
        drop(update);

        let install = coordinator.try_acquire_install(" Plugin-A ").unwrap();
        assert_eq!(install.key(), "plugin-a");
        assert!(!install.is_update());
        assert!(coordinator.try_acquire_update("plugin-a").is_none());
        assert!(coordinator.try_acquire_update("plugin_a").is_none());
        assert!(coordinator.try_acquire_install("PLUGIN-A").is_none());
        drop(install);
        assert!(coordinator.try_acquire_update("plugin_a").is_some());
    }

    #[test]
    fn update_and_update_on_the_same_key_are_mutually_exclusive() {
        let coordinator = BoundedPluginCoordinator::new(4);
        let first = coordinator.try_acquire_update("plugin-a").unwrap();
        assert!(first.is_update());
        assert!(coordinator.try_acquire_update("plugin-a").is_none());
        let other = coordinator.try_acquire_update("plugin-b").unwrap();
        drop(first);
        drop(other);
        assert!(coordinator.try_acquire_update("plugin-a").is_some());
    }

    #[test]
    fn install_and_install_on_the_same_key_are_mutually_exclusive() {
        let coordinator = BoundedPluginCoordinator::new(4);
        let first = coordinator.try_acquire_install("plugin-a").unwrap();
        assert!(coordinator.try_acquire_install("plugin-a").is_none());
        let other = coordinator.try_acquire_install("plugin-b").unwrap();
        drop(first);
        drop(other);
        assert!(coordinator.try_acquire_install("plugin-a").is_some());
    }

    #[test]
    fn different_keys_run_concurrently() {
        let coordinator = BoundedPluginCoordinator::new(4);
        let update_a = coordinator.try_acquire_update("plugin-a").unwrap();
        let update_b = coordinator.try_acquire_update("plugin-b").unwrap();
        let update_c = coordinator.try_acquire_update("plugin-c").unwrap();
        let update_d = coordinator.try_acquire_update("plugin-d").unwrap();
        let install_e = coordinator.try_acquire_install("plugin-e").unwrap();
        let install_f = coordinator.try_acquire_install("plugin-f").unwrap();
        assert_eq!(coordinator.active_updates(), 4);
        assert!(coordinator.install_is_active());
        for key in [
            "plugin-a", "plugin-b", "plugin-c", "plugin-d", "plugin-e", "plugin-f",
        ] {
            assert!(coordinator.is_key_locked(key), "{key}");
        }
        drop((update_a, update_b, update_c, update_d));
        drop((install_e, install_f));
        assert_eq!(coordinator.active_updates(), 0);
        assert!(!coordinator.install_is_active());
    }

    #[test]
    fn update_and_install_on_different_keys_run_concurrently() {
        let coordinator = BoundedPluginCoordinator::new(1);
        let update = coordinator.try_acquire_update("plugin-a").unwrap();
        let install = coordinator.try_acquire_install("plugin-b").unwrap();
        assert_eq!(coordinator.active_updates(), 1);
        assert!(coordinator.install_is_active());
        assert!(coordinator.is_key_locked("plugin-a"));
        assert!(coordinator.is_key_locked("plugin-b"));
        drop((update, install));
        assert_eq!(coordinator.active_updates(), 0);
        assert!(!coordinator.install_is_active());
    }

    #[test]
    fn dropping_a_permit_releases_the_key_cleanly() {
        let coordinator = BoundedPluginCoordinator::new(1);
        let update = coordinator.try_acquire_update("plugin-a").unwrap();
        assert!(coordinator.is_key_locked(" Plugin-A "));
        assert!(coordinator.try_acquire_install("plugin-a").is_none());
        drop(update);
        assert!(!coordinator.is_key_locked("plugin-a"));
        assert_eq!(coordinator.active_updates(), 0);

        let install = coordinator.try_acquire_install("plugin-a").unwrap();
        drop(install);
        assert!(!coordinator.install_is_active());
        assert!(coordinator.try_acquire_update("plugin-a").is_some());
    }

    #[test]
    fn target_path_keys_are_normalized_before_locking() {
        let coordinator = BoundedPluginCoordinator::new(4);
        let permit = coordinator
            .try_acquire_update("./missing-lock-fixture/../plugin-a")
            .unwrap();
        assert_eq!(permit.key(), "plugin-a");
        assert!(coordinator.try_acquire_install("plugin-a").is_none());
        drop(permit);

        for path in [
            "subdir/../plugin-a",
            "./plugin-a",
            "../plugin-a",
            "~/plugin-a",
            "C:\\plugins\\plugin-a",
            ".hidden-path",
        ] {
            assert!(super::looks_like_target_path(path), "{path}");
        }

        let via_subdir = coordinator
            .try_acquire_update("subdir/../plugin-a")
            .unwrap();
        assert_eq!(via_subdir.key(), "plugin-a");
        assert!(coordinator.try_acquire_install("./plugin-a").is_none());
        assert!(coordinator.try_acquire_update("plugin-a").is_none());
        assert_eq!(
            plugin_lock_key("subdir/../plugin-a"),
            plugin_lock_key("./plugin-a")
        );
        assert_eq!(
            plugin_lock_key("subdir/../plugin-a"),
            plugin_lock_key("plugin-a")
        );
        drop(via_subdir);
        assert!(coordinator.try_acquire_update("./plugin-a").is_some());
    }

    #[test]
    fn relative_parent_paths_keep_distinct_lock_keys_from_local_paths() {
        let coordinator = BoundedPluginCoordinator::new(4);
        let parent = coordinator.try_acquire_update("../plugin-a").unwrap();
        assert_eq!(parent.key(), "../plugin-a");
        let local = coordinator.try_acquire_update("./plugin-a").unwrap();
        assert_eq!(local.key(), "plugin-a");
        assert_ne!(parent.key(), local.key());
        assert_eq!(coordinator.active_updates(), 2);
        assert!(
            coordinator
                .try_acquire_install("subdir/../plugin-a")
                .is_none()
        );
        drop(local);
        let via_subdir = coordinator
            .try_acquire_update("subdir/../plugin-a")
            .unwrap();
        assert_eq!(via_subdir.key(), "plugin-a");
        drop((parent, via_subdir));
        assert_eq!(plugin_lock_key("../plugin-a"), "../plugin-a");
        assert_eq!(plugin_lock_key("./plugin-a"), "plugin-a");
        assert_eq!(plugin_lock_key("subdir/../plugin-a"), "plugin-a");
        assert_eq!(plugin_lock_key("../../plugin-a"), "../../plugin-a");
        assert_eq!(plugin_lock_key("/../plugin-a"), "/plugin-a");
    }

    #[test]
    fn existing_target_with_missing_subdir_shares_one_lock_key() {
        let dir = tempfile::tempdir().unwrap();
        let plugin = dir.path().join("plugin-a");
        std::fs::write(&plugin, "fixture").unwrap();
        let via_missing_subdir = dir.path().join("subdir").join("..").join("plugin-a");
        let via_dot = dir.path().join("./plugin-a");
        assert!(!dir.path().join("subdir").exists());

        let canonical = plugin_lock_key(&plugin.to_string_lossy());
        assert_eq!(
            plugin_lock_key(&via_missing_subdir.to_string_lossy()),
            canonical
        );
        assert_eq!(plugin_lock_key(&via_dot.to_string_lossy()), canonical);

        let coordinator = BoundedPluginCoordinator::new(4);
        let permit = coordinator
            .try_acquire_update(&via_missing_subdir.to_string_lossy())
            .unwrap();
        assert_eq!(permit.key(), canonical);
        assert!(
            coordinator
                .try_acquire_install(&via_dot.to_string_lossy())
                .is_none()
        );
        assert!(
            coordinator
                .try_acquire_install(&plugin.to_string_lossy())
                .is_none()
        );
    }

    #[test]
    fn blocking_update_acquire_waits_for_a_released_key() {
        let coordinator = Arc::new(BoundedPluginCoordinator::new(1));
        let reserved = coordinator.try_acquire_update("plugin-a").unwrap();
        let (send, receive) = mpsc::channel();
        let blocked = Arc::clone(&coordinator);
        let worker = thread::spawn(move || {
            let permit = blocked.acquire_update("plugin-a");
            send.send(true).unwrap();
            drop(permit);
        });
        assert!(receive.recv_timeout(Duration::from_millis(50)).is_err());
        drop(reserved);
        assert!(receive.recv_timeout(Duration::from_secs(5)).is_ok());
        worker.join().unwrap();
        assert_eq!(coordinator.active_updates(), 0);
        assert!(!coordinator.is_key_locked("plugin-a"));
    }

    #[test]
    fn blocking_install_acquire_waits_for_an_update_on_the_same_key() {
        let coordinator = Arc::new(BoundedPluginCoordinator::new(1));
        let reserved = coordinator.try_acquire_update("plugin-a").unwrap();
        let (send, receive) = mpsc::channel();
        let blocked = Arc::clone(&coordinator);
        let worker = thread::spawn(move || {
            let permit = blocked.acquire_install("plugin-a");
            send.send(true).unwrap();
            drop(permit);
        });
        assert!(receive.recv_timeout(Duration::from_millis(50)).is_err());
        drop(reserved);
        assert!(receive.recv_timeout(Duration::from_secs(5)).is_ok());
        worker.join().unwrap();
        assert!(!coordinator.install_is_active());
        assert!(!coordinator.is_key_locked("plugin-a"));
    }
}
