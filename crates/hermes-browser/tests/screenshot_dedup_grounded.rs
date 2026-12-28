#![forbid(unsafe_code)]
//! Integration tests for the session-scoped screenshot dedup ledger.

use hermes_browser::screenshot_dedup::{
    DeliveryTicket, FrameKey, MAX_CONSECUTIVE_OMISSIONS, ScreenshotDelivery, ScreenshotLedger,
};

fn delivered(delivery: ScreenshotDelivery) -> DeliveryTicket {
    match delivery {
        ScreenshotDelivery::Deliver(ticket) => ticket,
        ScreenshotDelivery::Omit { streak } => panic!("expected delivery, got omission {streak}"),
    }
}

fn omitted(delivery: &ScreenshotDelivery) -> u32 {
    match delivery {
        ScreenshotDelivery::Omit { streak } => *streak,
        ScreenshotDelivery::Deliver(_) => panic!("expected omission"),
    }
}

#[test]
fn frame_key_digest_is_stable_and_target_scoped() {
    let viewport = FrameKey::new("pixels-a", "viewport");
    let repeat = FrameKey::new("pixels-a", "viewport");
    let full_page = FrameKey::new("pixels-a", "full_page");
    let other = FrameKey::new("pixels-b", "viewport");
    assert_eq!(viewport, repeat);
    assert_eq!(viewport.digest().len(), 64);
    assert!(viewport.digest().chars().all(|c| c.is_ascii_hexdigit()));
    assert_eq!(viewport.target(), "viewport");
    assert_eq!(viewport.digest(), full_page.digest());
    assert_ne!(viewport, full_page);
    assert_ne!(viewport.digest(), other.digest());
}

#[test]
fn omission_streak_is_capped_by_max_consecutive_omissions() {
    let ledger = ScreenshotLedger::new();
    let frame = FrameKey::new("pixels", "viewport");
    let ticket = delivered(ledger.observe("session-a", frame.clone()));
    assert!(ledger.commit(&ticket));
    for expected in 1..=MAX_CONSECUTIVE_OMISSIONS {
        assert_eq!(
            omitted(&ledger.observe("session-a", frame.clone())),
            expected
        );
    }
    let redelivered = delivered(ledger.observe("session-a", frame));
    assert!(ledger.commit(&redelivered));
    let next = FrameKey::new("pixels", "viewport");
    assert_eq!(omitted(&ledger.observe("session-a", next)), 1);
}

#[test]
fn commit_and_confirm_record_delivery_for_matching_session() {
    let ledger = ScreenshotLedger::new();
    let frame = FrameKey::new("pixels", "viewport");
    let ticket = delivered(ledger.observe("session-a", frame.clone()));
    assert_eq!(ticket.session(), "session-a");
    assert!(ticket.is_tracked());
    assert!(ledger.commit(&ticket));
    assert_eq!(ledger.tracked_sessions(), 1);
    assert_eq!(omitted(&ledger.observe("session-a", frame.clone())), 1);
    let pending = delivered(ledger.observe("session-b", frame.clone()));
    assert!(!ledger.confirm("session-c", pending.id()));
    assert!(ledger.confirm("session-b", pending.id()));
    assert_eq!(ledger.tracked_sessions(), 2);
    assert_eq!(omitted(&ledger.observe("session-b", frame)), 1);
}

#[test]
fn abandoned_tickets_never_record_a_delivery() {
    let ledger = ScreenshotLedger::new();
    let frame = FrameKey::new("pixels", "viewport");
    let ticket = delivered(ledger.observe("session-a", frame.clone()));
    assert!(ticket.abandon());
    assert!(!ticket.abandon());
    assert!(ticket.is_abandoned());
    assert!(!ledger.commit(&ticket));
    assert_eq!(ledger.tracked_sessions(), 0);
    let retry = delivered(ledger.observe("session-a", frame.clone()));
    assert!(ledger.commit(&retry));
    assert!(retry.abandon());
    let after_void = delivered(ledger.observe("session-a", frame));
    assert!(ledger.commit(&after_void));
}

#[test]
fn forget_and_forget_all_clear_records_and_pending_tickets() {
    let ledger = ScreenshotLedger::new();
    let frame = FrameKey::new("pixels", "viewport");
    let ticket = delivered(ledger.observe("session-a", frame.clone()));
    assert!(ledger.commit(&ticket));
    assert!(ledger.forget("session-a"));
    assert!(!ledger.forget("session-a"));
    assert_eq!(ledger.tracked_sessions(), 0);
    let pending = delivered(ledger.observe("session-b", frame.clone()));
    assert!(ledger.forget("session-b"));
    assert!(!ledger.confirm("session-b", pending.id()));
    assert!(!ledger.commit(&pending));
    let other = delivered(ledger.observe("session-c", frame));
    assert!(ledger.commit(&other));
    assert_eq!(ledger.tracked_sessions(), 1);
    ledger.forget_all();
    assert_eq!(ledger.tracked_sessions(), 0);
}

#[test]
fn sessionless_captures_never_deduplicate() {
    let ledger = ScreenshotLedger::new();
    let frame = FrameKey::new("pixels", "viewport");
    let first = delivered(ledger.observe("", frame.clone()));
    assert!(!first.is_tracked());
    assert_eq!(first.session(), "");
    assert!(!ledger.commit(&first));
    let second = delivered(ledger.observe("", frame));
    assert!(!second.is_tracked());
    assert!(!ledger.commit(&second));
    assert_eq!(ledger.tracked_sessions(), 0);
}

#[test]
fn superseded_pending_ticket_cannot_commit_or_confirm() {
    let ledger = ScreenshotLedger::new();
    let first_frame = FrameKey::new("pixels-a", "viewport");
    let second_frame = FrameKey::new("pixels-b", "viewport");
    let stale = delivered(ledger.observe("session-a", first_frame));
    let fresh = delivered(ledger.observe("session-a", second_frame.clone()));
    assert!(!ledger.commit(&stale));
    assert!(!ledger.confirm("session-a", stale.id()));
    assert!(ledger.commit(&fresh));
    assert_eq!(omitted(&ledger.observe("session-a", second_frame)), 1);
}
