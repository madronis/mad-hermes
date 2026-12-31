//! The user's emoji reactions as a one-time note on their next message.
//!
//! Ports upstream `gateway/reaction_notes.py`:
//!
//! - The note rides the next user message's model-bound input only, never an
//!   edit of the reacted row, so the provider's cached prefix holds.
//! - A gateway turn reads reactions while it is prepared and marks them seen
//!   only once the model answered it. A turn that never got that far
//!   (stopped, refused, sent through a Codex app-server, which takes no notes)
//!   leaves them for the next message.
//! - An internal notification turn leaves reactions for the user's next turn.

#![forbid(unsafe_code)]

use std::fmt;

use hermes_core::{HermesConfig, HermesHome, SessionId};
use hermes_storage::{StateStore, UnseenReaction};
use serde_json::Value;

/// Config key under `display` that enables reaction notes.
pub const MESSAGE_REACTIONS_CONFIG_KEY: &str = "message_reactions";

/// Maximum characters of reacted message text quoted in one note.
pub const REACTION_SNIPPET_CHARS: usize = 120;

/// The model-bound note for unseen reactions, with the entries it announces.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReactionNote {
    /// Rendered note text, empty when nothing is unseen.
    pub text: String,
    /// The unseen reactions this note announces, used to mark only them seen.
    pub entries: Vec<UnseenReaction>,
}

impl ReactionNote {
    /// Whether this note carries no reaction entries.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    /// The note text the model receives.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }
}

impl fmt::Display for ReactionNote {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.text)
    }
}

/// Render the model-bound note for unseen reactions.
///
/// Each entry names the emoji, whose message was reacted to (`their own` for
/// a user row, `your` for an assistant row), and a 120-character quoted
/// snippet when the row has text. An attachment-only or tool-call-only row
/// names the earlier message without an empty quote.
#[must_use]
pub fn reaction_notes_text(entries: &[UnseenReaction]) -> String {
    let mut notes = Vec::with_capacity(entries.len());
    for entry in entries {
        let normalized = entry.text.trim().replace('\n', " ");
        let truncated = normalized.chars().count() > REACTION_SNIPPET_CHARS;
        let snippet: String = normalized.chars().take(REACTION_SNIPPET_CHARS).collect();
        let snippet = if truncated {
            format!("{snippet}\u{2026}")
        } else {
            snippet
        };
        let emoji = entry.emoji.trim();
        let whose = if entry.role == "user" {
            "their own"
        } else {
            "your"
        };
        if snippet.is_empty() {
            notes.push(format!(
                "[The user reacted {emoji} to {whose} earlier message]"
            ));
        } else {
            notes.push(format!(
                "[The user reacted {emoji} to {whose} message: \"{snippet}\"]"
            ));
        }
    }
    notes.join("\n")
}

/// Whether `display.message_reactions` is enabled in the active config.
///
/// The typed [`HermesConfig`] does not retain the nested display key, so the
/// raw profile YAML is read when a home is attached. Missing or false reads as
/// disabled, matching the upstream gate.
#[must_use]
pub fn display_message_reactions_enabled(
    home: Option<&HermesHome>,
    typed_config: Option<&HermesConfig>,
) -> bool {
    if let Some(home) = home
        && let Some(raw) = crate::model_route::raw_config_json(Some(home))
    {
        return raw
            .get("display")
            .and_then(|display| display.get(MESSAGE_REACTIONS_CONFIG_KEY))
            .and_then(Value::as_bool)
            .unwrap_or(false);
    }
    typed_config
        .and_then(|config| serde_json::to_value(config).ok())
        .and_then(|value| {
            value
                .get("display")
                .and_then(|display| display.get(MESSAGE_REACTIONS_CONFIG_KEY))
                .and_then(Value::as_bool)
        })
        .unwrap_or(false)
}

/// Read the conversation's unseen reactions without marking them seen.
///
/// A failed or disabled read never fails the turn: the note is an annotation,
/// not a precondition.
#[must_use]
pub fn pending_reaction_note(
    store: Option<&StateStore>,
    session_id: &SessionId,
    home: Option<&HermesHome>,
    typed_config: Option<&HermesConfig>,
) -> ReactionNote {
    if !display_message_reactions_enabled(home, typed_config) {
        return ReactionNote::default();
    }
    let Some(store) = store else {
        return ReactionNote::default();
    };
    match store.take_unseen_reactions(session_id, "user", false, None) {
        Ok(entries) => ReactionNote {
            text: reaction_notes_text(&entries),
            entries,
        },
        Err(error) => {
            tracing::warn!(
                session_id = session_id.as_str(),
                error = %error,
                "could not read pending reactions"
            );
            ReactionNote::default()
        }
    }
}

/// Merge a reaction note into an existing model-bound surface note.
#[must_use]
pub fn merge_note(existing: Option<&str>, reaction_note: &ReactionNote) -> Option<String> {
    let existing = existing.map(str::trim).filter(|note| !note.is_empty());
    let reaction = reaction_note.text.trim();
    match (existing, reaction.is_empty()) {
        (Some(existing), false) => Some(format!("{existing}\n{reaction}")),
        (Some(existing), true) => Some(existing.to_owned()),
        (None, false) => Some(reaction.to_owned()),
        (None, true) => None,
    }
}

/// Whether a turn counted as answered by the model.
///
/// A pending API call or any streamed assistant text counts; an empty reply
/// with no model call (refusal, stop before dispatch) does not.
#[must_use]
pub fn model_answered(calls_before: u64, calls_after: u64, streamed_assistant_text: &str) -> bool {
    calls_after != calls_before || !streamed_assistant_text.trim().is_empty()
}

/// Mark the entries a turn announced seen when the model answered it.
///
/// Marking is skipped for a Codex app-server route (it takes no notes), an
/// unanswered turn, and empty entries. A storage failure leaves the note for
/// one possible repeat; the reply itself stands.
pub fn mark_reactions_seen(
    store: Option<&StateStore>,
    session_id: &SessionId,
    entries: &[UnseenReaction],
    answered: bool,
    api_mode: &str,
) -> bool {
    if entries.is_empty() || !answered || api_mode.trim() == "codex_app_server" {
        return false;
    }
    let Some(store) = store else {
        return false;
    };
    match store.take_unseen_reactions(session_id, "user", true, Some(entries)) {
        Ok(_) => true,
        Err(error) => {
            tracing::warn!(
                session_id = session_id.as_str(),
                error = %error,
                "could not mark reactions seen"
            );
            false
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use hermes_core::{DEFAULT_PROFILE, Message, TokenUsage};
    use tempfile::tempdir;
    use time::OffsetDateTime;

    use super::*;

    fn entry(row_id: i64, role: &str, emoji: &str, text: &str) -> UnseenReaction {
        UnseenReaction {
            row_id,
            role: role.to_owned(),
            emoji: emoji.to_owned(),
            text: text.to_owned(),
        }
    }

    fn session_store() -> (StateStore, SessionId) {
        let store = StateStore::open_in_memory().unwrap();
        let session_id = SessionId("local-react".to_owned());
        let now = OffsetDateTime::now_utc();
        store
            .create_session(&hermes_core::SessionMetadata {
                id: session_id.clone(),
                title: "Reactions".to_owned(),
                platform: "local".to_owned(),
                provider: "mock".to_owned(),
                model: "mock-model".to_owned(),
                cwd: ".".to_owned(),
                parent_session_id: None,
                usage: TokenUsage::default(),
                message_count: 0,
                created_at: now,
                updated_at: now,
                turn_started_at: None,
            })
            .unwrap();
        (store, session_id)
    }

    fn configured_home(enabled: bool) -> (tempfile::TempDir, HermesHome) {
        let dir = tempdir().unwrap();
        std::fs::create_dir_all(dir.path()).unwrap();
        std::fs::write(
            dir.path().join("config.yaml"),
            format!("display:\n  message_reactions: {enabled}\n"),
        )
        .unwrap();
        let home = HermesHome::new(dir.path(), DEFAULT_PROFILE).unwrap();
        (dir, home)
    }

    #[test]
    fn note_text_names_whose_message_and_quotes_the_snippet() {
        let entries = vec![
            entry(1, "assistant", "👍", "use flexbox"),
            entry(2, "user", "❤", "how do i\ncenter a div"),
            entry(3, "assistant", "🔥", "   "),
        ];
        assert_eq!(
            reaction_notes_text(&entries),
            concat!(
                "[The user reacted 👍 to your message: \"use flexbox\"]\n",
                "[The user reacted ❤ to their own message: \"how do i center a div\"]\n",
                "[The user reacted 🔥 to your earlier message]"
            )
        );
        let long = "x".repeat(REACTION_SNIPPET_CHARS + 10);
        let long_note = reaction_notes_text(&[entry(4, "assistant", "👍", &long)]);
        assert!(long_note.contains(&format!("{}\u{2026}", "x".repeat(REACTION_SNIPPET_CHARS))));
        assert!(!long_note.contains(&"x".repeat(REACTION_SNIPPET_CHARS + 1)));
        assert_eq!(reaction_notes_text(&[]), "");
    }

    #[test]
    fn reaction_is_announced_until_the_model_answered_it_once() {
        let (_dir, home) = configured_home(true);
        let (store, session_id) = session_store();
        let user_row = store
            .append_message(&session_id, &Message::user("how do i center a div"))
            .unwrap();
        let assistant_row = store
            .append_message(
                &session_id,
                &Message::assistant("use flexbox", None, Vec::new()),
            )
            .unwrap();
        store
            .set_message_reaction(&session_id, assistant_row, Some("👍"), "user")
            .unwrap();
        let expected = "[The user reacted 👍 to your message: \"use flexbox\"]";

        // Reading does not mark; a read-only failure never fails the turn.
        let note = pending_reaction_note(Some(&store), &session_id, Some(&home), None);
        assert_eq!(note.as_str(), expected);
        assert_eq!(note.entries.len(), 1);
        let again = pending_reaction_note(Some(&store), &session_id, Some(&home), None);
        assert_eq!(again.as_str(), expected);

        // A stopped/refused turn leaves them unseen.
        assert!(!mark_reactions_seen(
            Some(&store),
            &session_id,
            &note.entries,
            false,
            "chat_completions"
        ));
        // The Codex app-server route takes no notes, so it leaves them unseen.
        assert!(!mark_reactions_seen(
            Some(&store),
            &session_id,
            &note.entries,
            true,
            "codex_app_server"
        ));
        assert_eq!(
            pending_reaction_note(Some(&store), &session_id, Some(&home), None).as_str(),
            expected
        );
        // The answering turn marks the announced entries seen exactly once.
        assert!(mark_reactions_seen(
            Some(&store),
            &session_id,
            &note.entries,
            true,
            "chat_completions"
        ));
        assert!(pending_reaction_note(Some(&store), &session_id, Some(&home), None).is_empty());

        // A reaction on the user's own row names "their own".
        store
            .set_message_reaction(&session_id, user_row, Some("❤"), "user")
            .unwrap();
        assert_eq!(
            pending_reaction_note(Some(&store), &session_id, Some(&home), None).as_str(),
            "[The user reacted ❤ to their own message: \"how do i center a div\"]"
        );
    }

    #[test]
    fn message_reactions_setting_gates_reading_and_merge_keeps_surface_note() {
        let (_dir_off, home_off) = configured_home(false);
        let (_dir_on, home_on) = configured_home(true);
        let (store, session_id) = session_store();
        let assistant_row = store
            .append_message(
                &session_id,
                &Message::assistant("use flexbox", None, Vec::new()),
            )
            .unwrap();
        store
            .set_message_reaction(&session_id, assistant_row, Some("👍"), "user")
            .unwrap();
        assert!(pending_reaction_note(Some(&store), &session_id, Some(&home_off), None).is_empty());
        let note = pending_reaction_note(Some(&store), &session_id, Some(&home_on), None);
        assert!(!note.is_empty());
        assert_eq!(
            merge_note(Some("Surface note"), &note),
            Some(format!("Surface note\n{}", note.as_str()))
        );
        assert_eq!(
            merge_note(Some("Surface note"), &ReactionNote::default()),
            Some("Surface note".to_owned())
        );
        assert_eq!(merge_note(None, &ReactionNote::default()), None);
        assert!(model_answered(0, 1, ""));
        assert!(model_answered(0, 0, "partial reply"));
        assert!(!model_answered(0, 0, "  "));
    }
}
