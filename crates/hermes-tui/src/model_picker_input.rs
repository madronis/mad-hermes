//! Key handling of the `/model` picker: `q` is text wherever text is
//! captured.
//!
//! The picker advertised type-to-filter, yet its own key handler still
//! cancelled on `q` while the filter was empty, so the first `q` of any
//! query (`qwen*`, `qwq*`) closed the overlay. The shared overlay handler
//! had the same fault on the API-key step, which is not a list stage: `q`
//! typed into a key quit the picker mid-entry.
//!
//! The rules, stated as a pure state machine over key events:
//!
//! * every stage that captures text (the provider, model and reasoning lists,
//!   the API-key step, and the loading stage) appends `q` like any other
//!   printable character;
//! * the fallback stages that render no filter line (load failure, no
//!   providers) keep `q` as a cancel key;
//! * `Esc` on a list walks clear filter, then back, then cancel; on the
//!   API-key step it goes back even while a save is still in flight;
//! * the shared overlay `q`/`Esc` handler serves the disconnect
//!   confirmation alone;
//! * an API-key save that answers after its step was left does not move the
//!   picker;
//! * inside the Sessions overlay, `Esc` belongs to a nested model picker and
//!   returns to the new-session draft; only `Esc` with no picker open closes
//!   Sessions.

#![forbid(unsafe_code)]

use crossterm::event::{KeyCode, KeyEvent, KeyEventKind, KeyModifiers};

/// Steps of the model picker.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerStage {
    /// Provider list.
    Provider,
    /// Model list.
    Model,
    /// Reasoning-effort list.
    Reasoning,
    /// API-key entry.
    Key,
    /// Disconnect confirmation.
    Disconnect,
    /// Providers are still loading; type-ahead is kept.
    Loading,
    /// Providers failed to load; no filter line is shown.
    LoadFailed,
    /// No provider is available; no filter line is shown.
    NoProviders,
}

impl PickerStage {
    /// Whether `q` with an empty filter still closes the picker.
    ///
    /// Only the fallback stages keep it: they render no filter line, so `q`
    /// is not text there. While loading, `q` stays filter text so
    /// type-ahead survives the provider request.
    #[must_use]
    pub const fn keeps_q_cancel(self) -> bool {
        matches!(self, Self::LoadFailed | Self::NoProviders)
    }

    /// Whether the shared overlay `q`/`Esc` handler is disabled on this
    /// stage. Only the disconnect confirmation still uses it.
    #[must_use]
    pub const fn owns_its_keys(self) -> bool {
        !matches!(self, Self::Disconnect)
    }
}

/// What one key made the picker do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PickerAction {
    /// The key changed nothing.
    None,
    /// A character joined the filter or the key input.
    Type,
    /// The last character left the filter or the key input.
    Backspace,
    /// The filter was cleared; the stage did not change.
    ClearFilter,
    /// The picker stepped back one stage.
    Back,
    /// The picker closed.
    Cancel,
    /// The key step submitted a non-empty key.
    SubmitKey,
    /// A list selection was submitted.
    Select,
}

/// Key state of one open model picker.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelPickerInput {
    /// Step the picker shows.
    pub stage: PickerStage,
    /// Filter typed on the list stages.
    pub filter: String,
    /// Key typed on the key step.
    pub key_input: String,
    /// Error the last key save reported.
    pub key_error: Option<String>,
    /// Whether a key save is waiting for its answer.
    pub key_saving: bool,
    /// Bumped whenever the key step is left, so a late answer is ignored.
    key_visit: u64,
}

impl Default for ModelPickerInput {
    fn default() -> Self {
        Self {
            stage: PickerStage::Provider,
            filter: String::new(),
            key_input: String::new(),
            key_error: None,
            key_saving: false,
            key_visit: 0,
        }
    }
}

impl ModelPickerInput {
    /// Token identifying the current visit of the key step.
    ///
    /// Hand it back with [`Self::finish_key_save`]; an answer that arrives
    /// for an earlier visit no longer moves the picker.
    #[must_use]
    pub const fn key_visit(&self) -> u64 {
        self.key_visit
    }

    /// Apply one key event and report what it did.
    pub fn handle_key(&mut self, key: KeyEvent) -> PickerAction {
        if key.kind == KeyEventKind::Release {
            return PickerAction::None;
        }
        let plain = key.modifiers == KeyModifiers::NONE || key.modifiers == KeyModifiers::SHIFT;
        match self.stage {
            PickerStage::Key => self.handle_key_step(key, plain),
            PickerStage::Disconnect => match key.code {
                KeyCode::Esc => self.back(),
                KeyCode::Char('q') if plain => PickerAction::Cancel,
                _ => PickerAction::None,
            },
            _ => self.handle_list_step(key, plain),
        }
    }

    fn handle_key_step(&mut self, key: KeyEvent, plain: bool) -> PickerAction {
        // Before the saving guard: a slow save can still be left.
        if key.code == KeyCode::Esc {
            return self.back();
        }
        if self.key_saving {
            return PickerAction::None;
        }
        if key.code == KeyCode::Enter {
            return if self.key_input.trim().is_empty() {
                PickerAction::None
            } else {
                self.key_saving = true;
                PickerAction::SubmitKey
            };
        }
        if !plain {
            return PickerAction::None;
        }
        match key.code {
            KeyCode::Char(ch) => {
                self.key_input.push(ch);
                PickerAction::Type
            }
            KeyCode::Backspace => {
                self.key_input.pop();
                PickerAction::Backspace
            }
            _ => PickerAction::None,
        }
    }

    fn handle_list_step(&mut self, key: KeyEvent, plain: bool) -> PickerAction {
        if key.code == KeyCode::Esc {
            return self.back();
        }
        if !plain {
            return PickerAction::None;
        }
        let q_cancel = matches!(key.code, KeyCode::Char('q'))
            && self.filter.is_empty()
            && self.stage.keeps_q_cancel();
        if q_cancel {
            return PickerAction::Cancel;
        }
        match key.code {
            KeyCode::Enter => PickerAction::Select,
            KeyCode::Backspace => {
                self.filter.pop();
                PickerAction::Backspace
            }
            KeyCode::Char(ch) => {
                self.filter.push(ch);
                PickerAction::Type
            }
            _ => PickerAction::None,
        }
    }

    fn back(&mut self) -> PickerAction {
        if !self.filter.is_empty() {
            self.filter.clear();
            return PickerAction::ClearFilter;
        }
        match self.stage {
            PickerStage::Reasoning => {
                self.stage = PickerStage::Model;
                PickerAction::Back
            }
            PickerStage::Model | PickerStage::Key | PickerStage::Disconnect => {
                self.key_visit = self.key_visit.saturating_add(1);
                self.stage = PickerStage::Provider;
                self.key_input.clear();
                self.key_error = None;
                self.key_saving = false;
                PickerAction::Back
            }
            _ => PickerAction::Cancel,
        }
    }

    /// Apply the answer of an API-key save made during visit `visit`.
    ///
    /// A save that answers after `Esc` left the key step belongs to a
    /// earlier visit and is dropped. Returns whether the answer was applied.
    pub fn finish_key_save(&mut self, visit: u64, result: Result<(), String>) -> bool {
        if visit != self.key_visit {
            return false;
        }
        self.key_saving = false;
        match result {
            Ok(()) => {
                self.key_input.clear();
                self.key_error = None;
                self.stage = PickerStage::Model;
            }
            Err(message) => self.key_error = Some(message),
        }
        true
    }
}

/// Who owns a key pressed while the Sessions overlay is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SessionsKeyOwner {
    /// A nested model picker is open: the key is the picker's own.
    Picker,
    /// `Esc` closes Sessions, including while a delete is pending.
    Close,
    /// The Sessions switcher handles the key itself.
    Switcher,
}

/// Decide who owns a key pressed while the Sessions overlay is shown.
///
/// With `q` now filter text, `Esc` is the picker's only way out; a global
/// `Esc` handler that closed Sessions under an open picker lost the typed
/// draft. The switcher closes Sessions on `Esc` by itself, with or without
/// a pending delete.
#[must_use]
pub fn sessions_key_owner(picker_open: bool, escape: bool) -> SessionsKeyOwner {
    if picker_open {
        SessionsKeyOwner::Picker
    } else if escape {
        SessionsKeyOwner::Close
    } else {
        SessionsKeyOwner::Switcher
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn plain(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn char_key(ch: char) -> KeyEvent {
        plain(KeyCode::Char(ch))
    }

    fn type_text(picker: &mut ModelPickerInput, text: &str) -> Vec<PickerAction> {
        text.chars()
            .map(|ch| picker.handle_key(char_key(ch)))
            .collect()
    }

    #[test]
    fn q_is_filter_text_on_the_list_stages() {
        let mut picker = ModelPickerInput::default();
        assert_eq!(type_text(&mut picker, "qwen"), [PickerAction::Type; 4]);
        assert_eq!(picker.filter, "qwen");
        assert_eq!(picker.stage, PickerStage::Provider);
        picker.stage = PickerStage::Model;
        assert_eq!(picker.handle_key(char_key('q')), PickerAction::Type);
        assert_eq!(
            picker.handle_key(plain(KeyCode::Backspace)),
            PickerAction::Backspace
        );
        // "qwen" + "q" - "q" leaves the query it started from.
        assert_eq!(picker.filter, "qwen");
    }

    #[test]
    fn q_typed_into_an_api_key_does_not_quit_the_picker() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Key,
            ..ModelPickerInput::default()
        };
        assert_eq!(type_text(&mut picker, "sk-q1"), [PickerAction::Type; 5]);
        assert_eq!(picker.key_input, "sk-q1");
        assert_eq!(picker.stage, PickerStage::Key);
        assert!(!picker.stage.keeps_q_cancel());
    }

    #[test]
    fn esc_walks_clear_filter_then_back_then_cancel() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Model,
            ..ModelPickerInput::default()
        };
        type_text(&mut picker, "ab");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Esc)),
            PickerAction::ClearFilter
        );
        assert_eq!(picker.stage, PickerStage::Model);
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);
        assert_eq!(picker.stage, PickerStage::Provider);
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Cancel);
    }

    #[test]
    fn esc_on_the_reasoning_list_steps_back_to_the_model_list() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Reasoning,
            ..ModelPickerInput::default()
        };
        type_text(&mut picker, "hi");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Esc)),
            PickerAction::ClearFilter
        );
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);
        assert_eq!(picker.stage, PickerStage::Model);
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);
        assert_eq!(picker.stage, PickerStage::Provider);
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Cancel);
    }

    #[test]
    fn fallback_stages_keep_the_q_cancel_and_loading_keeps_type_ahead() {
        for stage in [PickerStage::LoadFailed, PickerStage::NoProviders] {
            let mut picker = ModelPickerInput {
                stage,
                ..ModelPickerInput::default()
            };
            assert!(stage.keeps_q_cancel());
            assert_eq!(picker.handle_key(char_key('q')), PickerAction::Cancel);
        }
        let mut loading = ModelPickerInput {
            stage: PickerStage::Loading,
            ..ModelPickerInput::default()
        };
        assert_eq!(loading.handle_key(char_key('q')), PickerAction::Type);
        assert_eq!(loading.filter, "q");
    }

    #[test]
    fn esc_leaves_the_api_key_step_while_the_key_is_still_saving() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Key,
            ..ModelPickerInput::default()
        };
        type_text(&mut picker, "sk-1");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Enter)),
            PickerAction::SubmitKey
        );
        assert!(picker.key_saving);
        assert_eq!(picker.handle_key(char_key('x')), PickerAction::None);
        let visit = picker.key_visit();
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);
        assert_eq!(picker.stage, PickerStage::Provider);
        assert!(!picker.key_saving);
        assert!(picker.key_visit() > visit);
    }

    #[test]
    fn a_key_save_that_answers_after_esc_does_not_move_the_picker() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Key,
            ..ModelPickerInput::default()
        };
        type_text(&mut picker, "sk-1");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Enter)),
            PickerAction::SubmitKey
        );
        let visit = picker.key_visit();
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);

        assert!(!picker.finish_key_save(visit, Ok(())));
        assert_eq!(picker.stage, PickerStage::Provider);
        assert!(!picker.key_saving);

        picker.stage = PickerStage::Key;
        type_text(&mut picker, "sk-2");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Enter)),
            PickerAction::SubmitKey
        );
        let visit = picker.key_visit();
        assert!(picker.finish_key_save(visit, Ok(())));
        assert_eq!(picker.stage, PickerStage::Model);
        assert!(picker.key_input.is_empty());

        picker.stage = PickerStage::Key;
        type_text(&mut picker, "sk-3");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Enter)),
            PickerAction::SubmitKey
        );
        let visit = picker.key_visit();
        assert!(picker.finish_key_save(visit, Err("rejected".to_owned())));
        assert_eq!(picker.stage, PickerStage::Key);
        assert_eq!(picker.key_error.as_deref(), Some("rejected"));
        assert!(!picker.key_saving);
    }

    #[test]
    fn leaving_the_key_step_drops_its_error() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Key,
            ..ModelPickerInput::default()
        };
        type_text(&mut picker, "sk-1");
        assert_eq!(
            picker.handle_key(plain(KeyCode::Enter)),
            PickerAction::SubmitKey
        );
        assert!(picker.finish_key_save(picker.key_visit(), Err("rejected".to_owned())));
        assert_eq!(picker.key_error.as_deref(), Some("rejected"));

        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);
        assert_eq!(picker.stage, PickerStage::Provider);
        assert!(picker.key_input.is_empty());
        assert!(picker.key_error.is_none());
    }

    #[test]
    fn only_the_disconnect_confirmation_uses_the_shared_overlay_handler() {
        for stage in [
            PickerStage::Provider,
            PickerStage::Model,
            PickerStage::Reasoning,
            PickerStage::Key,
            PickerStage::Loading,
            PickerStage::LoadFailed,
            PickerStage::NoProviders,
        ] {
            assert!(stage.owns_its_keys(), "{stage:?}");
        }
        assert!(!PickerStage::Disconnect.owns_its_keys());
        let mut picker = ModelPickerInput {
            stage: PickerStage::Disconnect,
            ..ModelPickerInput::default()
        };
        assert_eq!(picker.handle_key(char_key('q')), PickerAction::Cancel);
        assert_eq!(picker.handle_key(plain(KeyCode::Esc)), PickerAction::Back);
        assert_eq!(picker.stage, PickerStage::Provider);
    }

    #[test]
    fn an_empty_key_is_not_submitted_and_releases_are_ignored() {
        let mut picker = ModelPickerInput {
            stage: PickerStage::Key,
            ..ModelPickerInput::default()
        };
        type_text(&mut picker, "  ");
        assert_eq!(picker.handle_key(plain(KeyCode::Enter)), PickerAction::None);
        assert!(!picker.key_saving);
        assert_eq!(
            picker.handle_key(KeyEvent::new_with_kind(
                KeyCode::Char('q'),
                KeyModifiers::NONE,
                KeyEventKind::Release
            )),
            PickerAction::None
        );
        assert_eq!(
            picker.handle_key(KeyEvent::new(KeyCode::Char('u'), KeyModifiers::CONTROL)),
            PickerAction::None
        );
    }

    #[test]
    fn esc_in_the_sessions_model_picker_returns_to_the_draft() {
        assert_eq!(sessions_key_owner(true, true), SessionsKeyOwner::Picker);
        assert_eq!(sessions_key_owner(true, false), SessionsKeyOwner::Picker);
        assert_eq!(sessions_key_owner(false, true), SessionsKeyOwner::Close);
        assert_eq!(sessions_key_owner(false, false), SessionsKeyOwner::Switcher);
    }
}
