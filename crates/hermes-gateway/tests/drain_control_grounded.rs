#![forbid(unsafe_code)]
//! Integration tests for drain-control marker evaluation and restart-wait gating.

use hermes_gateway::drain_control::{
    DrainMarkerState, RESTART_WAIT_WS_METHODS, evaluate_drain_marker, restart_wait_open,
    restart_wait_read, restart_wait_read_path_allowed, ws_method_refused_in_live_drain,
    ws_method_refused_while_draining,
};
use time::OffsetDateTime;

#[test]
fn restart_wait_open_requires_draining_running_and_reason() {
    assert!(restart_wait_open(true, true, Some("restart_wait")));
    assert!(!restart_wait_open(false, true, Some("restart_wait")));
    assert!(!restart_wait_open(true, false, Some("restart_wait")));
    assert!(!restart_wait_open(true, true, Some("other")));
    assert!(!restart_wait_open(true, true, None));
}

#[test]
fn restart_wait_read_path_allowed_accepts_allowlisted_and_session_routes() {
    assert!(restart_wait_read_path_allowed("/api/health"));
    assert!(restart_wait_read_path_allowed("/api/status"));
    assert!(restart_wait_read_path_allowed("/api/sessions/abc"));
    assert!(restart_wait_read_path_allowed("/api/sessions/abc/messages"));
    assert!(restart_wait_read_path_allowed(
        "/api/sessions/abc/messages/around"
    ));
    assert!(restart_wait_read_path_allowed("/api/sessions/abc/timeline"));
    assert!(restart_wait_read_path_allowed(
        "/api/sessions/abc/messages/42"
    ));
    assert!(!restart_wait_read_path_allowed("/api/sessions/../messages"));
    assert!(!restart_wait_read_path_allowed(
        "/api/sessions/abc/messages/abc"
    ));
    assert!(!restart_wait_read_path_allowed("/api/sessions/abc/other"));
    assert!(!restart_wait_read_path_allowed("/api/unknown"));
}

#[test]
fn restart_wait_read_requires_get_allowed_path_and_open_wait() {
    assert!(restart_wait_read(
        "GET",
        Some("/api/health"),
        true,
        true,
        Some("restart_wait")
    ));
    assert!(!restart_wait_read(
        "POST",
        Some("/api/health"),
        true,
        true,
        Some("restart_wait")
    ));
    assert!(!restart_wait_read(
        "GET",
        Some("/api/unknown"),
        true,
        true,
        Some("restart_wait")
    ));
    assert!(!restart_wait_read(
        "GET",
        None,
        true,
        true,
        Some("restart_wait")
    ));
    assert!(!restart_wait_read(
        "GET",
        Some("/api/health"),
        false,
        true,
        Some("restart_wait")
    ));
}

#[test]
fn ws_method_refusal_respects_draining_and_queued_successor_turns() {
    assert!(RESTART_WAIT_WS_METHODS.contains(&"ping"));
    assert!(RESTART_WAIT_WS_METHODS.contains(&"prompt.submit"));
    assert!(!ws_method_refused_while_draining(false, "prompt.submit"));
    assert!(!ws_method_refused_while_draining(true, "ping"));
    assert!(ws_method_refused_while_draining(true, "session.delete"));
    assert!(!ws_method_refused_in_live_drain(
        true,
        "prompt.submit",
        true
    ));
    assert!(ws_method_refused_in_live_drain(
        true,
        "prompt.submit",
        false
    ));
    assert!(ws_method_refused_in_live_drain(
        true,
        "session.delete",
        true
    ));
    assert!(!ws_method_refused_in_live_drain(
        false,
        "prompt.submit",
        false
    ));
}

#[test]
fn evaluate_drain_marker_handles_absent_and_malformed() -> Result<(), time::error::ComponentRange> {
    let now = OffsetDateTime::from_unix_timestamp(1_704_067_200)?;
    let absent = evaluate_drain_marker(None, "epoch-a", now);
    assert_eq!(
        absent,
        DrainMarkerState {
            active: false,
            suppress_notification: false,
        }
    );
    let malformed = evaluate_drain_marker(Some("not-json"), "epoch-a", now);
    assert_eq!(
        malformed,
        DrainMarkerState {
            active: true,
            suppress_notification: false,
        }
    );
    assert!(malformed.active);
    assert!(!malformed.suppress_notification);
    Ok(())
}

#[test]
fn evaluate_drain_marker_active_and_suppress_notification()
-> Result<(), time::error::ComponentRange> {
    let now = OffsetDateTime::from_unix_timestamp(1_704_067_200)?;
    let active_raw = r#"{"epoch":"epoch-a","requested_at":"2024-01-01T00:00:00Z"}"#;
    let active = evaluate_drain_marker(Some(active_raw), "epoch-a", now);
    assert_eq!(
        active,
        DrainMarkerState {
            active: true,
            suppress_notification: false,
        }
    );
    let suppress_raw =
        r#"{"epoch":"epoch-a","requested_at":"2024-01-01T00:00:00Z","suppress_notification":true}"#;
    let suppressed = evaluate_drain_marker(Some(suppress_raw), "epoch-a", now);
    assert_eq!(
        suppressed,
        DrainMarkerState {
            active: true,
            suppress_notification: true,
        }
    );
    Ok(())
}

#[test]
fn evaluate_drain_marker_rejects_epoch_mismatch_and_expired()
-> Result<(), time::error::ComponentRange> {
    let now = OffsetDateTime::from_unix_timestamp(1_704_067_200)?;
    let mismatch_raw = r#"{"epoch":"epoch-b","requested_at":"2024-01-01T00:00:00Z"}"#;
    let mismatch = evaluate_drain_marker(Some(mismatch_raw), "epoch-a", now);
    assert_eq!(
        mismatch,
        DrainMarkerState {
            active: false,
            suppress_notification: false,
        }
    );
    let expired_raw = r#"{"epoch":"epoch-a","requested_at":"2023-12-31T22:00:00Z"}"#;
    let expired = evaluate_drain_marker(Some(expired_raw), "epoch-a", now);
    assert_eq!(
        expired,
        DrainMarkerState {
            active: false,
            suppress_notification: false,
        }
    );
    Ok(())
}
