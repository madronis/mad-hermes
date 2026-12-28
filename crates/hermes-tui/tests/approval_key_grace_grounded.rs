#![forbid(unsafe_code)]
//! A mandatory approval panel ignores approving keys until it has been drawn
//! for [`APPROVAL_KEY_GRACE`]. The clock is supplied by the test, so no sleep
//! or real terminal timing decides an outcome.

use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use hermes_core::{AgentEvent, ApprovalChoice, SessionId, ThemeName};
use hermes_tui::state::{APPROVAL_KEY_GRACE, AppState, ModalKind, UiAction};

fn state() -> AppState {
    AppState::new(
        "default",
        "openai",
        "fixture-model",
        ThemeName::Dark,
        false,
        SessionId("grace-session".to_owned()),
    )
}

fn request(state: &mut AppState, call_id: &str) {
    state.apply_agent_event(AgentEvent::ApprovalRequested {
        call_id: call_id.to_owned(),
        tool: "terminal".to_owned(),
        command_preview: "rm -rf build/".to_owned(),
        risk: "high".to_owned(),
        reason: "recursive delete".to_owned(),
        optional: false,
    });
}

fn key(code: KeyCode) -> KeyEvent {
    KeyEvent::new(code, KeyModifiers::NONE)
}

fn selected(state: &AppState) -> usize {
    match &state.modal {
        ModalKind::Approval { selected, .. } => *selected,
        other => panic!("expected an approval modal, got {other:?}"),
    }
}

fn still_open(state: &AppState) {
    assert!(
        matches!(state.modal, ModalKind::Approval { .. }),
        "approval modal closed unexpectedly"
    );
}

#[test]
fn approving_keys_do_nothing_until_the_panel_is_first_drawn() {
    let mut state = state();
    request(&mut state, "call-1");
    let requested_at = Instant::now();

    // Navigation is safe even before the first paint, so move to the
    // one-time allow choice and verify approving keys cannot reach it.
    assert_eq!(state.handle_key_at(key(KeyCode::Left), requested_at), None);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), requested_at), None);
    assert_eq!(selected(&state), 0);
    assert_eq!(state.handle_key_at(key(KeyCode::Enter), requested_at), None);
    // A long wait after the request is not a draw: the window never starts.
    assert_eq!(
        state.handle_key_at(
            key(KeyCode::Char('1')),
            requested_at + Duration::from_secs(30)
        ),
        None
    );
    assert_eq!(
        state.handle_key_at(
            key(KeyCode::Char('2')),
            requested_at + Duration::from_secs(30)
        ),
        None
    );
    still_open(&state);
    assert_eq!(selected(&state), 0);
}

#[test]
fn grace_swallows_approvals_but_navigation_and_deny_stay_live() {
    let mut state = state();
    request(&mut state, "call-2");
    let drawn_at = Instant::now();
    state.mark_approval_drawn_at(drawn_at);
    let inside = drawn_at + Duration::from_millis(100);

    // Default selection is deny (index 2), so Enter is a deny and stays live.
    assert_eq!(
        state.handle_key_at(key(KeyCode::Enter), inside),
        Some(UiAction::ApprovalDecision {
            call_id: "call-2".to_owned(),
            choice: ApprovalChoice::Deny,
        })
    );

    let mut second = self::state();
    request(&mut second, "call-3");
    second.mark_approval_drawn_at(drawn_at);
    // Navigation is safe during the window.
    assert_eq!(second.handle_key_at(key(KeyCode::Left), inside), None);
    assert_eq!(selected(&second), 1);
    assert_eq!(second.handle_key_at(key(KeyCode::Right), inside), None);
    assert_eq!(selected(&second), 2);
    assert_eq!(second.handle_key_at(key(KeyCode::Left), inside), None);
    assert_eq!(selected(&second), 1);

    // Approving keys are swallowed and never move the highlight.
    assert_eq!(second.handle_key_at(key(KeyCode::Enter), inside), None);
    assert_eq!(selected(&second), 1);
    assert_eq!(second.handle_key_at(key(KeyCode::Char('1')), inside), None);
    assert_eq!(selected(&second), 1);
    assert_eq!(second.handle_key_at(key(KeyCode::Char('2')), inside), None);
    for character in ['y', 'a', 's'] {
        assert_eq!(
            second.handle_key_at(key(KeyCode::Char(character)), inside),
            None
        );
        assert_eq!(selected(&second), 1);
    }
    still_open(&second);

    // Deny and cancel act immediately.
    assert_eq!(
        second.handle_key_at(key(KeyCode::Esc), inside),
        Some(UiAction::ApprovalDecision {
            call_id: "call-3".to_owned(),
            choice: ApprovalChoice::Deny,
        })
    );
    assert_eq!(second.modal, ModalKind::None);
}

#[test]
fn deny_key_is_live_during_the_grace_window() {
    let mut state = state();
    request(&mut state, "call-4");
    let drawn_at = Instant::now();
    state.mark_approval_drawn_at(drawn_at);

    assert_eq!(
        state.handle_key_at(key(KeyCode::Char('3')), drawn_at),
        Some(UiAction::ApprovalDecision {
            call_id: "call-4".to_owned(),
            choice: ApprovalChoice::Deny,
        })
    );
    assert_eq!(state.modal, ModalKind::None);
}

#[test]
fn approving_keys_work_once_the_window_has_passed() {
    let mut state = state();
    request(&mut state, "call-5");
    let drawn_at = Instant::now();
    state.mark_approval_drawn_at(drawn_at);

    // Move to the one-time allow choice while navigation is still safe.
    assert_eq!(state.handle_key_at(key(KeyCode::Left), drawn_at), None);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), drawn_at), None);
    assert_eq!(selected(&state), 0);

    // One millisecond before the deadline is still inside the window.
    assert_eq!(
        state.handle_key_at(
            key(KeyCode::Enter),
            drawn_at + APPROVAL_KEY_GRACE.saturating_sub(Duration::from_millis(1))
        ),
        None
    );
    still_open(&state);

    // At the deadline the approving key acts normally.
    assert_eq!(
        state.handle_key_at(key(KeyCode::Enter), drawn_at + APPROVAL_KEY_GRACE),
        Some(UiAction::ApprovalDecision {
            call_id: "call-5".to_owned(),
            choice: ApprovalChoice::ApproveOnce,
        })
    );

    let mut next = self::state();
    request(&mut next, "call-6");
    next.mark_approval_drawn_at(drawn_at);
    assert_eq!(
        next.handle_key_at(
            key(KeyCode::Char('2')),
            drawn_at + APPROVAL_KEY_GRACE + Duration::from_millis(1)
        ),
        Some(UiAction::ApprovalDecision {
            call_id: "call-6".to_owned(),
            choice: ApprovalChoice::ApproveSession,
        })
    );
}

#[test]
fn repaints_do_not_restart_the_window() {
    let mut state = state();
    request(&mut state, "call-7");
    let drawn_at = Instant::now();
    state.mark_approval_drawn_at(drawn_at);
    // A later repaint is not the first draw and must not extend the wait.
    state.mark_approval_drawn_at(drawn_at + Duration::from_millis(400));

    assert_eq!(state.handle_key_at(key(KeyCode::Left), drawn_at), None);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), drawn_at), None);
    assert_eq!(
        state.handle_key_at(
            key(KeyCode::Enter),
            drawn_at + APPROVAL_KEY_GRACE + Duration::from_millis(50)
        ),
        Some(UiAction::ApprovalDecision {
            call_id: "call-7".to_owned(),
            choice: ApprovalChoice::ApproveOnce,
        })
    );
}

#[test]
fn the_window_starts_at_first_draw_not_request_arrival() {
    let mut state = state();
    request(&mut state, "call-8");
    let requested_at = Instant::now();
    // Simulate a resize holding the redraw for a long time. Move to the
    // one-time allow choice first so Enter would approve if the request time
    // had wrongly started the window.
    let first_draw = requested_at + Duration::from_secs(10);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), first_draw), None);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), first_draw), None);
    assert_eq!(selected(&state), 0);
    assert_eq!(state.handle_key_at(key(KeyCode::Enter), first_draw), None);
    still_open(&state);

    state.mark_approval_drawn_at(first_draw);
    assert_eq!(
        state.handle_key_at(
            key(KeyCode::Enter),
            first_draw + APPROVAL_KEY_GRACE.saturating_sub(Duration::from_millis(1))
        ),
        None
    );
    assert_eq!(
        state.handle_key_at(key(KeyCode::Enter), first_draw + APPROVAL_KEY_GRACE),
        Some(UiAction::ApprovalDecision {
            call_id: "call-8".to_owned(),
            choice: ApprovalChoice::ApproveOnce,
        })
    );
}

#[test]
fn a_new_request_opens_its_own_window() {
    let mut state = state();
    request(&mut state, "call-9");
    let first = Instant::now();
    state.mark_approval_drawn_at(first);
    assert_eq!(
        state.handle_key_at(key(KeyCode::Enter), first + Duration::from_secs(1)),
        Some(UiAction::ApprovalDecision {
            call_id: "call-9".to_owned(),
            choice: ApprovalChoice::Deny,
        })
    );

    request(&mut state, "call-10");
    let second = first + Duration::from_secs(2);
    state.mark_approval_drawn_at(second);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), second), None);
    assert_eq!(state.handle_key_at(key(KeyCode::Left), second), None);
    assert_eq!(state.handle_key_at(key(KeyCode::Enter), second), None);
    assert_eq!(
        state.handle_key_at(key(KeyCode::Enter), second + APPROVAL_KEY_GRACE),
        Some(UiAction::ApprovalDecision {
            call_id: "call-10".to_owned(),
            choice: ApprovalChoice::ApproveOnce,
        })
    );
}
