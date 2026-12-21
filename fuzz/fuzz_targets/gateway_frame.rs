//! Fuzz target for the `hermes-gateway` inbound protocol parsers.
//!
//! Feeds bounded UTF-8 input through the frame decoders that accept remote
//! text: the typed JSON-RPC request frame (with its invariant validation),
//! the chat control-command and inline approval-callback parsers, and the
//! Slack Socket Mode envelope decoder at both its production size cap and
//! a deliberately small one that keeps the oversize rejection branch
//! reachable within the 64 KiB fuzz input cap.

#![no_main]
#![forbid(unsafe_code)]

use hermes_gateway::protocol::RpcRequest;
use libfuzzer_sys::fuzz_target;

/// Input byte cap; larger payloads are truncated before parsing.
const MAX_INPUT_BYTES: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let bounded = &data[..data.len().min(MAX_INPUT_BYTES)];
    let Ok(text) = std::str::from_utf8(bounded) else {
        return;
    };

    if let Ok(request) = serde_json::from_str::<RpcRequest>(text) {
        std::hint::black_box(request.validate().is_ok());
    }

    std::hint::black_box(hermes_gateway::guard::parse_control_command(text).is_some());

    std::hint::black_box(hermes_gateway::guard::parse_approval_callback_data(text).is_some());

    std::hint::black_box(
        hermes_gateway::slack_socket::parse_slack_socket_envelope(
            text,
            hermes_gateway::slack_socket::MAX_SLACK_ENVELOPE_BYTES,
        )
        .is_ok(),
    );

    // The production cap (256 KiB) can never be exceeded within the 64 KiB
    // input cap, so a second, deliberately small cap is what actually
    // exercises the oversize rejection branch.
    std::hint::black_box(
        hermes_gateway::slack_socket::parse_slack_socket_envelope(text, 256).is_ok(),
    );
});
