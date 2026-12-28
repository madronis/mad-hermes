#![forbid(unsafe_code)]
//! Grounded tests for repaired-reply display order across compactions.
//!
//! A repaired assistant reply joins separate stored replies into one
//! model-facing message. Display history must keep showing the original parts
//! in their conversation order, including after the same join is carried
//! through a second compaction, and must never show a part twice.

use std::collections::BTreeSet;

use hermes_core::{
    HIDDEN_MARKER_DISPLAY_KIND, HermesError, HermesResult, Message, SessionId, SessionMetadata,
    TokenUsage,
};
use hermes_storage::{MessagePage, StateStore};
use serde_json::{Map, Value};
use time::OffsetDateTime;

const SESSION: &str = "compaction-reply-order";
const HOLDER: &str = "reply-order";

fn session(name: &str) -> SessionMetadata {
    let now = OffsetDateTime::now_utc();
    SessionMetadata {
        id: SessionId(name.to_owned()),
        title: format!("Session {name}"),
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

fn user(content: &str, uid: &str) -> Message {
    let mut message = Message::user(content);
    message.uid = Some(uid.to_owned());
    message
}

fn assistant(content: &str, uid: &str) -> Message {
    let mut message = Message::assistant(content, None, Vec::new());
    message.uid = Some(uid.to_owned());
    message
}

fn absorbed(uids: &[&str]) -> Map<String, Value> {
    let mut metadata = Map::new();
    metadata.insert(
        "_absorbed_message_uids".to_owned(),
        Value::Array(
            uids.iter()
                .map(|uid| Value::String((*uid).to_owned()))
                .collect(),
        ),
    );
    metadata
}

fn compact(
    store: &StateStore,
    session_id: &SessionId,
    summary: &str,
    retained: &[Message],
) -> HermesResult<()> {
    let watermark = store.active_transcript_watermark(session_id)?;
    assert!(store.try_acquire_compression_lock(session_id, HOLDER, 300)?);
    store.replace_messages_in_place_compressed(
        session_id,
        &[Message::assistant(summary, None, Vec::new())],
        retained,
        watermark,
        HOLDER,
        "reply order",
    )?;
    Ok(())
}

fn display(store: &StateStore, session_id: &SessionId) -> HermesResult<Vec<String>> {
    Ok(store
        .load_display_history_page_bounded(session_id, None, 0, 64, 1024 * 1024)?
        .messages
        .into_iter()
        .map(|message| message.content)
        .collect())
}

fn live(store: &StateStore, session_id: &SessionId) -> HermesResult<Vec<String>> {
    Ok(store
        .load_messages(session_id)?
        .into_iter()
        .map(|message| message.content)
        .collect())
}

fn page(
    store: &StateStore,
    session_id: &SessionId,
    after_seq: Option<i64>,
    limit: usize,
    max_bytes: usize,
) -> HermesResult<MessagePage> {
    store.load_display_history_page_bounded(session_id, after_seq, 0, limit, max_bytes)
}

fn display_pages(
    store: &StateStore,
    session_id: &SessionId,
    limit: usize,
    max_bytes: usize,
) -> HermesResult<Vec<Vec<String>>> {
    let mut pages = Vec::new();
    let mut after_seq = None;
    let mut seen_cursors = BTreeSet::new();
    loop {
        if pages.len() >= 128 {
            return Err(HermesError::Storage(
                "display pagination did not terminate".to_owned(),
            ));
        }
        let current = page(store, session_id, after_seq, limit, max_bytes)?;
        pages.push(
            current
                .messages
                .into_iter()
                .map(|message| message.content)
                .collect(),
        );
        if !current.has_more {
            return Ok(pages);
        }
        let Some(cursor) = current.next_after_seq else {
            return Err(HermesError::Storage(
                "a page reporting more work had no continuation cursor".to_owned(),
            ));
        };
        if !seen_cursors.insert(cursor) {
            return Err(HermesError::Storage(
                "display pagination repeated its cursor".to_owned(),
            ));
        }
        after_seq = Some(cursor);
    }
}

fn mixed_repair_history(store: &StateStore, name: &str) -> HermesResult<SessionId> {
    let session_id = SessionId(name.to_owned());
    store.create_session(&session(name))?;

    // Create a real removed-identity tombstone for the constituent below.
    let removed = user("tombstone seed", "uid-victim");
    store.append_message(&session_id, &removed)?;
    let Some(takeback) = store.retry_last_user_turn(&session_id)? else {
        return Err(HermesError::Storage(
            "the tombstone seed was not taken back".to_owned(),
        ));
    };
    assert_eq!(takeback.prompt, "tombstone seed");

    let ping = user("ping", "uid-ping");
    let alpha = assistant("alpha", "uid-alpha");
    let mut silent = assistant("silent", "uid-silent");
    silent.display_kind = Some(HIDDEN_MARKER_DISPLAY_KIND.to_owned());
    silent.display_metadata = Some(Map::from_iter([(
        "model_only".to_owned(),
        Value::Bool(true),
    )]));
    let victim = assistant("victim", "uid-victim");
    let bravo = assistant("bravo", "uid-bravo");
    for message in [&ping, &alpha, &silent, &victim, &bravo] {
        store.append_message(&session_id, message)?;
    }

    let mut carrier = assistant("alpha\nsilent\nvictim\nbravo", "uid-alpha");
    carrier.display_metadata = Some(absorbed(&["uid-silent", "uid-victim", "uid-bravo"]));
    compact(store, &session_id, "summary", &[ping, carrier])?;
    Ok(session_id)
}

#[test]
fn repaired_replies_keep_their_display_order_across_repeated_compactions() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let session_id = SessionId(SESSION.to_owned());
    store.create_session(&session(SESSION))?;

    let ping = user("ping", "uid-ping");
    let alpha = assistant("alpha", "uid-alpha");
    let bravo = assistant("bravo", "uid-bravo");
    store.append_message(&session_id, &ping)?;
    store.append_message(&session_id, &alpha)?;
    store.append_message(&session_id, &bravo)?;
    assert_eq!(
        display(&store, &session_id)?,
        vec!["ping", "alpha", "bravo"]
    );

    let mut carrier = assistant("alpha\nbravo", "uid-alpha");
    carrier.display_metadata = Some(absorbed(&["uid-bravo"]));

    compact(
        &store,
        &session_id,
        "summary one",
        &[ping.clone(), carrier.clone()],
    )?;
    assert_eq!(
        display(&store, &session_id)?,
        vec!["summary one", "ping", "alpha", "bravo"],
        "the joined reply and its notification follow their question"
    );
    assert_eq!(
        live(&store, &session_id)?,
        vec!["summary one", "ping", "alpha\nbravo"],
        "the model-facing transcript keeps the joined body"
    );

    compact(
        &store,
        &session_id,
        "summary two",
        &[ping.clone(), carrier.clone()],
    )?;
    let repeated = display(&store, &session_id)?;
    assert_eq!(
        repeated,
        vec!["summary two", "ping", "alpha", "bravo"],
        "a second carry reuses the same display parts"
    );
    assert_eq!(
        repeated
            .iter()
            .filter(|content| *content == "bravo")
            .count(),
        1,
        "the archived notification is never duplicated"
    );
    assert_eq!(
        live(&store, &session_id)?,
        vec!["summary two", "ping", "alpha\nbravo"]
    );

    // An edited carry is one message again: its old constituents retire.
    let edited = assistant("edited", "uid-alpha");
    compact(
        &store,
        &session_id,
        "summary three",
        &[ping.clone(), edited.clone()],
    )?;
    assert_eq!(
        display(&store, &session_id)?,
        vec!["summary three", "ping", "edited"],
        "an edited join replaces its constituents instead of exposing them"
    );
    assert_eq!(
        live(&store, &session_id)?,
        vec!["summary three", "ping", "edited"]
    );

    // Even an accidental witness list on the edit cannot claim the old parts:
    // the archived copies no longer join into the carrier's text.
    let mut edited_with_witness = assistant("edited", "uid-alpha");
    edited_with_witness.display_metadata = Some(absorbed(&["uid-bravo"]));
    compact(
        &store,
        &session_id,
        "summary four",
        &[ping, edited_with_witness],
    )?;
    assert_eq!(
        display(&store, &session_id)?,
        vec!["summary four", "ping", "edited"],
        "a stale witness list fails the joined-text verification"
    );
    Ok(())
}

#[test]
fn a_standalone_model_only_part_stays_hidden_beside_visible_siblings() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let session_id = SessionId("compaction-reply-model-only".to_owned());
    store.create_session(&session("compaction-reply-model-only"))?;

    let ping = user("ping", "uid-ping");
    let alpha = assistant("alpha", "uid-alpha");
    let mut silent = assistant("silent", "uid-silent");
    silent.display_kind = Some(HIDDEN_MARKER_DISPLAY_KIND.to_owned());
    silent.display_metadata = Some(Map::from_iter([(
        "model_only".to_owned(),
        Value::Bool(true),
    )]));
    let bravo = assistant("bravo", "uid-bravo");
    for message in [&ping, &alpha, &silent, &bravo] {
        store.append_message(&session_id, message)?;
    }

    let mut carrier = assistant("alpha\nsilent\nbravo", "uid-alpha");
    carrier.display_metadata = Some(absorbed(&["uid-silent", "uid-bravo"]));
    compact(&store, &session_id, "summary", &[ping, carrier])?;

    assert_eq!(
        display(&store, &session_id)?,
        vec!["summary", "ping", "alpha", "bravo"],
        "only the model-only sibling is hidden"
    );
    assert_eq!(
        live(&store, &session_id)?,
        vec!["summary", "ping", "alpha\nsilent\nbravo"],
        "the model still receives the joined body"
    );
    Ok(())
}

#[test]
fn limit_one_pages_visit_only_visible_constituents_and_finish_on_the_latest() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let session_id = mixed_repair_history(&store, "compaction-reply-limit-one")?;

    let pages = display_pages(&store, &session_id, 1, 1024 * 1024)?;
    assert_eq!(
        pages,
        vec![
            vec!["summary".to_owned()],
            vec!["ping".to_owned()],
            vec!["alpha".to_owned()],
            vec!["bravo".to_owned()],
        ],
        "each limit-one page carries exactly one visible display entry"
    );
    assert_eq!(
        pages.last().map(Vec::len),
        Some(1),
        "the last page is the upstream-style latest-page slice"
    );
    assert_eq!(
        pages
            .last()
            .and_then(|page| page.first())
            .map(String::as_str),
        Some("bravo"),
        "the newest visible constituent must end the forward page walk"
    );
    let all: Vec<&str> = pages.iter().flatten().map(String::as_str).collect();
    assert!(
        !all.contains(&"silent") && !all.contains(&"victim"),
        "model-only and tombstoned constituents must never appear: {all:?}"
    );

    let multi = display_pages(&store, &session_id, 2, 1024 * 1024)?;
    assert_eq!(
        multi,
        vec![
            vec!["summary".to_owned(), "ping".to_owned()],
            vec!["alpha".to_owned(), "bravo".to_owned()],
        ],
        "a larger page expands the carrier without dropping its remaining parts"
    );
    Ok(())
}

#[test]
fn tight_byte_budget_pages_every_visible_constituent_exactly_once() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let session_id = mixed_repair_history(&store, "compaction-reply-tight-budget")?;

    let pages = display_pages(&store, &session_id, 16, 1)?;
    let all: Vec<String> = pages.into_iter().flatten().collect();
    assert_eq!(all, vec!["summary", "ping", "alpha", "bravo"]);
    assert_eq!(
        all.iter()
            .filter(|content| content.as_str() == "alpha")
            .count(),
        1,
        "tight-budget pagination must not repeat an emitted constituent"
    );
    assert_eq!(
        all.iter()
            .filter(|content| content.as_str() == "bravo")
            .count(),
        1,
        "tight-budget pagination must not repeat an emitted constituent"
    );
    Ok(())
}

#[test]
fn a_carrier_with_trailing_whitespace_never_matches_archived_originals() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let session_id = SessionId("compaction-reply-exact-carrier".to_owned());
    store.create_session(&session("compaction-reply-exact-carrier"))?;

    let ping = user("ping", "uid-ping");
    let alpha = assistant("alpha", "uid-alpha");
    let bravo = assistant("bravo", "uid-bravo");
    for message in [&ping, &alpha, &bravo] {
        store.append_message(&session_id, message)?;
    }

    let mut carrier = assistant("alpha\nbravo\n", "uid-alpha");
    carrier.display_metadata = Some(absorbed(&["uid-bravo"]));
    compact(&store, &session_id, "summary", &[ping, carrier])?;

    assert_eq!(
        display(&store, &session_id)?,
        vec!["summary", "ping", "alpha\nbravo\n"],
        "a trailing newline is an edit and cannot claim the trimmed originals"
    );
    assert_eq!(
        live(&store, &session_id)?,
        vec!["summary", "ping", "alpha\nbravo\n"],
        "the model-facing body keeps the edited carrier bytes"
    );
    Ok(())
}

#[test]
fn repeated_early_archive_copies_never_starve_or_expose_later_parts() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let name = "compaction-reply-archive-flood";
    let session_id = SessionId(name.to_owned());
    store.create_session(&session(name))?;

    let removed = user("tombstone seed", "uid-victim");
    store.append_message(&session_id, &removed)?;
    let Some(takeback) = store.retry_last_user_turn(&session_id)? else {
        return Err(HermesError::Storage(
            "the tombstone seed was not taken back".to_owned(),
        ));
    };
    assert_eq!(takeback.prompt, "tombstone seed");

    let ping = user("ping", "uid-ping");
    let alpha = assistant("alpha", "uid-alpha");
    let mut silent = assistant("silent", "uid-silent");
    silent.display_kind = Some(HIDDEN_MARKER_DISPLAY_KIND.to_owned());
    silent.display_metadata = Some(Map::from_iter([(
        "model_only".to_owned(),
        Value::Bool(true),
    )]));
    let victim = assistant("victim", "uid-victim");
    for message in [&ping, &alpha] {
        store.append_message(&session_id, message)?;
    }

    for _ in 0..32 {
        compact(
            &store,
            &session_id,
            "summary flood",
            &[ping.clone(), alpha.clone()],
        )?;
    }

    let bravo = assistant("bravo", "uid-bravo");
    for message in [&silent, &victim, &bravo] {
        store.append_message(&session_id, message)?;
    }
    let mut carrier = assistant("alpha\nsilent\nvictim\nbravo", "uid-alpha");
    carrier.display_metadata = Some(absorbed(&["uid-silent", "uid-victim", "uid-bravo"]));
    compact(&store, &session_id, "summary final", &[ping, carrier])?;

    let shown = display(&store, &session_id)?;
    assert_eq!(
        shown,
        vec!["summary final", "ping", "alpha", "bravo"],
        "each uid gets candidates despite 32 earlier archived alpha copies"
    );
    assert!(
        shown
            .iter()
            .all(|content| !content.contains("silent") && !content.contains("victim")),
        "the raw carrier must never expose hidden constituents: {shown:?}"
    );
    Ok(())
}

#[test]
fn a_stale_negative_cursor_does_not_drop_an_ordinary_row() -> HermesResult<()> {
    let store = StateStore::open_in_memory()?;
    let name = "display-stale-negative-cursor";
    let session_id = SessionId(name.to_owned());
    store.create_session(&session(name))?;
    store.append_message(&session_id, &user("first", "uid-first"))?;
    store.append_message(&session_id, &user("second", "uid-second"))?;

    let continued = page(&store, &session_id, Some(-65), 64, 1024 * 1024)?;

    assert_eq!(
        continued
            .messages
            .iter()
            .map(|message| message.content.as_str())
            .collect::<Vec<_>>(),
        vec!["first", "second"],
        "cursor -65 names part 1 of sequence 1, but sequence 1 has only part 0"
    );
    Ok(())
}
