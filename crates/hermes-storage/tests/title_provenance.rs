#![forbid(unsafe_code)]

//! Title provenance, unique-title numbering, and voice-chat naming contracts.

use hermes_core::{HermesError, HermesResult, SessionId, SessionMetadata, TokenUsage};
use hermes_storage::{CANONICAL_BOT_CHAT_TITLE, StateStore, TitleSource};
use time::OffsetDateTime;

fn session(id: &str, title: &str) -> SessionMetadata {
    let now = OffsetDateTime::now_utc();
    SessionMetadata {
        id: SessionId(id.to_owned()),
        title: title.to_owned(),
        platform: "cli".to_owned(),
        provider: "fixture".to_owned(),
        model: "fixture".to_owned(),
        cwd: "/".to_owned(),
        parent_session_id: None,
        usage: TokenUsage::default(),
        message_count: 0,
        created_at: now,
        updated_at: now,
        turn_started_at: None,
    }
}

#[test]
fn derived_replaces_derived_but_empty_derived_never_replaces() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let id = SessionId("derived".to_owned());
    store.create_session(&session("derived", ""))?;

    assert_eq!(
        store.set_auto_title(&id, "First pass", TitleSource::Derived)?,
        Some("First pass".to_owned())
    );
    assert_eq!(
        store.set_auto_title(&id, "Second pass", TitleSource::Derived)?,
        Some("Second pass".to_owned())
    );
    assert_eq!(
        store.set_auto_title(&id, "   ", TitleSource::Derived)?,
        None
    );
    assert_eq!(store.get_title(&id)?, Some("Second pass".to_owned()));
    assert_eq!(store.get_title_source(&id)?, Some(TitleSource::Derived));
    Ok(())
}

#[test]
fn llm_lands_over_derived_only_and_a_second_llm_is_refused() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let id = SessionId("llm".to_owned());
    store.create_session(&session("llm", ""))?;

    assert_eq!(
        store.set_auto_title(&id, "Untitled upgrade", TitleSource::Llm)?,
        Some("Untitled upgrade".to_owned())
    );
    assert_eq!(
        store.set_auto_title(&id, "Second model title", TitleSource::Llm)?,
        None
    );
    assert_eq!(
        store.set_auto_title(&id, "Third model title", TitleSource::Derived)?,
        None
    );
    assert_eq!(store.get_title(&id)?, Some("Untitled upgrade".to_owned()));
    assert_eq!(store.get_title_source(&id)?, Some(TitleSource::Llm));

    let derived_id = SessionId("derived-to-llm".to_owned());
    store.create_session(&session("derived-to-llm", ""))?;
    assert_eq!(
        store.set_auto_title(&derived_id, "Placeholder", TitleSource::Derived)?,
        Some("Placeholder".to_owned())
    );
    assert_eq!(
        store.set_auto_title(&derived_id, "Final model title", TitleSource::Llm)?,
        Some("Final model title".to_owned())
    );
    assert_eq!(store.get_title_source(&derived_id)?, Some(TitleSource::Llm));
    Ok(())
}

#[test]
fn user_title_wins_over_every_automatic_source() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let id = SessionId("user-owned".to_owned());
    store.create_session(&session("user-owned", ""))?;

    assert_eq!(
        store.set_auto_title(&id, "Model placeholder", TitleSource::Derived)?,
        Some("Model placeholder".to_owned())
    );
    assert!(store.rename_session(&id, "My own name")?);
    assert_eq!(store.get_title_source(&id)?, Some(TitleSource::User));

    assert_eq!(
        store.set_auto_title(&id, "Derived again", TitleSource::Derived)?,
        None
    );
    assert_eq!(
        store.set_auto_title(&id, "Llm again", TitleSource::Llm)?,
        None
    );
    assert_eq!(store.get_title(&id)?, Some("My own name".to_owned()));
    assert_eq!(store.get_title_source(&id)?, Some(TitleSource::User));

    assert!(matches!(
        store.set_auto_title(&id, "Impersonation", TitleSource::User),
        Err(HermesError::Validation(_))
    ));

    assert!(store.set_user_title(&id, "Renamed by user")?);
    assert_eq!(store.get_title(&id)?, Some("Renamed by user".to_owned()));
    assert!(store.set_user_title(&id, "   ")?);
    assert_eq!(store.get_title(&id)?, Some(String::new()));
    assert_eq!(store.get_title_source(&id)?, None);
    Ok(())
}

#[test]
fn legacy_titled_rows_rank_as_user_and_stay_untouched() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let id = SessionId("legacy".to_owned());
    store.create_session(&session("legacy", "Legacy title"))?;
    assert_eq!(store.get_title_source(&id)?, None);

    assert_eq!(
        store.set_auto_title(&id, "Model title", TitleSource::Llm)?,
        None
    );
    assert_eq!(
        store.set_auto_title(&id, "Derived title", TitleSource::Derived)?,
        None
    );
    assert_eq!(store.get_title(&id)?, Some("Legacy title".to_owned()));
    assert_eq!(store.get_title_source(&id)?, None);
    Ok(())
}

#[test]
fn missing_and_untitled_sessions_are_distinguished() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let missing = SessionId("missing".to_owned());
    assert_eq!(store.get_title(&missing)?, None);
    assert_eq!(store.get_title_source(&missing)?, None);
    assert_eq!(
        store.set_auto_title(&missing, "Nothing to name", TitleSource::Derived)?,
        None
    );

    let untitled = SessionId("untitled".to_owned());
    store.create_session(&session("untitled", ""))?;
    assert_eq!(store.get_title(&untitled)?, Some(String::new()));
    assert_eq!(store.get_title_source(&untitled)?, None);
    Ok(())
}

#[test]
fn collisions_use_lineage_numbering_with_the_original_as_one() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("taken", "Gateway restart"))?;
    store.create_session(&session("second", ""))?;
    store.create_session(&session("third", ""))?;

    assert_eq!(
        store.next_title_in_lineage("Gateway restart")?,
        "Gateway restart #2"
    );
    assert_eq!(
        store.set_auto_title(
            &SessionId("second".to_owned()),
            "Gateway restart",
            TitleSource::Derived
        )?,
        Some("Gateway restart #2".to_owned())
    );
    assert_eq!(
        store.next_title_in_lineage("Gateway restart")?,
        "Gateway restart #3"
    );
    assert_eq!(
        store.set_auto_title(
            &SessionId("third".to_owned()),
            "Gateway restart #2",
            TitleSource::Derived
        )?,
        Some("Gateway restart #3".to_owned())
    );
    assert_eq!(
        store.next_title_in_lineage("Gateway restart #9")?,
        "Gateway restart #4"
    );
    assert_eq!(store.next_title_in_lineage("Fresh topic")?, "Fresh topic");

    // A free name keeps the model's own number.
    let free = SessionId("free".to_owned());
    store.create_session(&session("free", ""))?;
    assert_eq!(
        store.set_auto_title(&free, "Gateway restart #42", TitleSource::Derived)?,
        Some("Gateway restart #42".to_owned())
    );
    Ok(())
}

#[test]
fn voice_chat_preserves_an_existing_name_and_numbers_an_untitled_collision() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    store.create_session(&session("named", "Existing voice title"))?;
    assert!(!store.set_voice_chat_title(&SessionId("named".to_owned()), "Replacement")?);
    assert_eq!(
        store.get_title(&SessionId("named".to_owned()))?,
        Some("Existing voice title".to_owned())
    );

    store.create_session(&session("holder", "Standup notes"))?;
    let untitled = SessionId("voice".to_owned());
    store.create_session(&session("voice", ""))?;
    assert!(store.set_voice_chat_title(&untitled, "Standup notes")?);
    assert_eq!(
        store.get_title(&untitled)?,
        Some("Standup notes #2".to_owned())
    );
    assert_eq!(
        store.get_title_source(&untitled)?,
        Some(TitleSource::Derived)
    );
    // A second voice naming pass keeps the name now present.
    assert!(!store.set_voice_chat_title(&untitled, "Another title")?);
    assert_eq!(
        store.get_title(&untitled)?,
        Some("Standup notes #2".to_owned())
    );
    Ok(())
}

#[test]
fn hidden_canonical_bot_chat_refuses_every_rename() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let id = SessionId("canonical-bot-chat".to_owned());
    store.create_session(&session("canonical-bot-chat", CANONICAL_BOT_CHAT_TITLE))?;
    assert!(store.set_session_hidden(&id, true)?);
    assert_eq!(store.session_hidden(&id)?, Some(true));

    // Provenance-blind: automatic derived/llm writes are quiet no-ops even
    // when the existing title was written at user authority.
    assert!(store.set_user_title(&id, CANONICAL_BOT_CHAT_TITLE)?);
    assert_eq!(
        store.set_auto_title(&id, "Derived rename", TitleSource::Derived)?,
        None
    );
    assert_eq!(
        store.set_auto_title(&id, "Model rename", TitleSource::Llm)?,
        None
    );
    assert!(!store.set_voice_chat_title(&id, "Voice rename")?);
    assert!(matches!(
        store.rename_session(&id, "User rename"),
        Err(HermesError::Validation(_))
    ));
    assert!(matches!(
        store.set_user_title(&id, "Another user rename"),
        Err(HermesError::Validation(_))
    ));
    assert!(matches!(
        store.set_user_title(&id, "   "),
        Err(HermesError::Validation(_))
    ));
    assert_eq!(
        store.get_title(&id)?,
        Some(CANONICAL_BOT_CHAT_TITLE.to_owned())
    );
    Ok(())
}

#[test]
fn visible_bot_chat_and_hidden_other_titles_remain_renameable() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let visible = SessionId("visible-bot-chat".to_owned());
    store.create_session(&session("visible-bot-chat", CANONICAL_BOT_CHAT_TITLE))?;
    assert_eq!(store.session_hidden(&visible)?, Some(false));
    assert_eq!(
        store.set_auto_title(&visible, "Visible placeholder", TitleSource::Derived)?,
        None
    );
    assert!(store.rename_session(&visible, "User visible name")?);
    assert_eq!(
        store.get_title(&visible)?,
        Some("User visible name".to_owned())
    );

    let hidden_other = SessionId("hidden-other".to_owned());
    store.create_session(&session("hidden-other", "Other hidden session"))?;
    assert!(store.set_session_hidden(&hidden_other, true)?);
    assert!(store.rename_session(&hidden_other, "Renamed hidden session")?);
    assert_eq!(
        store.get_title(&hidden_other)?,
        Some("Renamed hidden session".to_owned())
    );
    Ok(())
}

#[test]
fn control_characters_are_stripped_and_whitespace_collapsed() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let id = SessionId("sanitize".to_owned());
    store.create_session(&session("sanitize", ""))?;
    assert_eq!(
        store.set_auto_title(
            &id,
            "  Fix\u{0007}  the\nlogin\u{200B} button  ",
            TitleSource::Derived
        )?,
        Some("Fix the login button".to_owned())
    );
    assert_eq!(
        store.get_title(&id)?,
        Some("Fix the login button".to_owned())
    );
    Ok(())
}
