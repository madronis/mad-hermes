#![forbid(unsafe_code)]

//! Public-API regression checks for prompt and stream hardening.

use hermes_agent::{StreamDeliveryFence, StreamEmitDecision, StreamWriterToken};

#[test]
fn stream_writer_token_constructor_stays_public_for_contract_replay() {
    let token = StreamWriterToken::new(7);
    assert_eq!(token.value(), 7);
    assert_eq!(StreamWriterToken::MAX.value(), u64::MAX);
}

#[test]
fn public_commentary_cancel_releases_a_failed_delivery() {
    let mut fence = StreamDeliveryFence::new();
    let token = fence.claim_writer();
    assert_eq!(
        fence.try_emit_codex_commentary(token, "Checking tests now.", true),
        StreamEmitDecision::Deliver
    );
    assert!(fence.cancel_codex_commentary_delivery(token, "Checking tests now."));
    assert_eq!(
        fence.try_emit_codex_commentary(token, "Checking tests now.", true),
        StreamEmitDecision::Deliver
    );
    assert!(fence.confirm_codex_commentary_delivered(token, "Checking tests now."));
}
