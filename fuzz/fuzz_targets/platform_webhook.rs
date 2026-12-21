//! Fuzz target for the `hermes-platforms` webhook parser surfaces.
//!
//! The first input byte selects one platform dispatch arm; the remaining
//! bytes (bounded to the shared 64 KiB cap) are fed to every public pure
//! webhook parsing and verification entrypoint of that platform: signature
//! and challenge verifiers, identifier validators, normalized JSON payload
//! parsers, the WeCom encrypted XML envelope, the shared callback-token and
//! echo-token checks, and the `MEDIA:` marker extraction and filtering
//! helpers. Text roles receive the bytes lossily decoded as UTF-8 and byte
//! roles receive them raw, so every arm runs on every input shape. The
//! WhatsApp and Microsoft Graph filtered parsers draw their expected
//! identifier and their JSON payload from separate parts of the input, so
//! matching and mismatching identifiers are both reachable. Outcomes are
//! ignored: the property under test is freedom from panics and unbounded
//! allocation on arbitrary adversarial input.

#![no_main]
#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::path::Path;

use hermes_platforms::{
    bluebubbles, delivery, dingtalk, email, feishu, google_chat, home_assistant, line, msgraph,
    ntfy, qq, sms, webhook, wecom, whatsapp,
};
use libfuzzer_sys::fuzz_target;
use serde_json::Value;

/// Input byte cap; larger payloads are truncated before parsing.
const MAX_INPUT_BYTES: usize = 64 * 1024;

/// Number of platform dispatch arms below.
const TARGETS: usize = 15;

/// Synthetic home directory that is never present, so the media-marker
/// helpers exercise their home-relative branches without touching a real
/// profile store.
const ABSENT_HOME: &str = "/nonexistent";

fuzz_target!(|data: &[u8]| {
    let Some((&selector, payload)) = data.split_first() else {
        return;
    };
    let bounded = &payload[..payload.len().min(MAX_INPUT_BYTES)];
    match selector as usize % TARGETS {
        0 => fuzz_whatsapp(bounded),
        1 => fuzz_msgraph(bounded),
        2 => fuzz_line(bounded),
        3 => fuzz_feishu(bounded),
        4 => fuzz_wecom(bounded),
        5 => fuzz_qq(bounded),
        6 => fuzz_sms(bounded),
        7 => fuzz_email(bounded),
        8 => fuzz_home_assistant(bounded),
        9 => fuzz_bluebubbles(bounded),
        10 => fuzz_dingtalk(bounded),
        11 => fuzz_google_chat(bounded),
        12 => fuzz_ntfy(bounded),
        13 => fuzz_shared_webhook(bounded),
        _ => fuzz_media_markers(bounded),
    }
});

/// Split `data` into `N` contiguous slices at fixed fractions of its length.
fn split_parts<const N: usize>(data: &[u8]) -> [&[u8]; N] {
    std::array::from_fn(|index| {
        let start = index * data.len() / N;
        let end = (index + 1) * data.len() / N;
        &data[start..end]
    })
}

/// Decode one part as UTF-8 text, replacing invalid sequences, so text
/// parsers always receive well-formed input.
fn as_text(part: &[u8]) -> Cow<'_, str> {
    String::from_utf8_lossy(part)
}

/// Parse the input as JSON when it forms a valid document.
fn as_json(data: &[u8]) -> Option<Value> {
    serde_json::from_slice::<Value>(data).ok()
}

fn fuzz_whatsapp(data: &[u8]) {
    let [secret, mode, token, challenge] = split_parts::<4>(data);
    std::hint::black_box(
        whatsapp::verify_webhook_challenge(
            secret,
            &as_text(mode),
            &as_text(token),
            &as_text(challenge),
        )
        .is_ok(),
    );

    let [secret, body, header] = split_parts::<3>(data);
    std::hint::black_box(whatsapp::verify_hub_signature(
        secret,
        body,
        &as_text(header),
    ));

    let [expected, payload_part] = split_parts::<2>(data);
    let expected = as_text(expected);
    if let Some(payload) = as_json(payload_part) {
        std::hint::black_box(
            whatsapp::parse_cloud_webhook(&payload, None).map(|messages| messages.len()),
        );
        std::hint::black_box(
            whatsapp::parse_cloud_webhook(&payload, Some(&expected)).map(|messages| messages.len()),
        );
    }
}

fn fuzz_msgraph(data: &[u8]) {
    let [secret, provided] = split_parts::<2>(data);
    std::hint::black_box(msgraph::verify_client_state(secret, &as_text(provided)));

    let [expected, payload_part] = split_parts::<2>(data);
    let expected = as_text(expected);
    if let Some(payload) = as_json(payload_part) {
        std::hint::black_box(msgraph::parse_notifications(&payload, None).len());
        std::hint::black_box(msgraph::parse_notifications(&payload, Some(&expected)).len());
    }
}

fn fuzz_line(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(line::validate_line_user_id(&text).is_ok());
    std::hint::black_box(line::validate_line_group_id(&text).is_ok());
    std::hint::black_box(line::validate_line_room_id(&text).is_ok());
    std::hint::black_box(line::validate_line_target(&text).is_ok());

    let [secret, body, signature] = split_parts::<3>(data);
    std::hint::black_box(line::verify_gateway_signature(
        secret,
        body,
        &as_text(signature),
    ));

    if let Some(payload) = as_json(data) {
        std::hint::black_box(line::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_feishu(data: &[u8]) {
    let [receive_id_type, receive_id] = split_parts::<2>(data);
    std::hint::black_box(
        feishu::validate_feishu_receive_id(&as_text(receive_id_type), &as_text(receive_id)).is_ok(),
    );
    std::hint::black_box(feishu::validate_receive_id_type(&as_text(data)).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(feishu::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_wecom(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(wecom::validate_wecom_user_id(&text).is_ok());
    std::hint::black_box(wecom::validate_wecom_party_id(&text).is_ok());
    std::hint::black_box(wecom::validate_wecom_chat_id(&text).is_ok());
    std::hint::black_box(wecom::validate_wecom_chatid(&text).is_ok());
    std::hint::black_box(wecom::validate_wecom_touser(&text).is_ok());
    std::hint::black_box(wecom::validate_wecom_toparty(&text).is_ok());

    std::hint::black_box(wecom::parse_encrypted_envelope(data).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(wecom::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_qq(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(qq::validate_qq_openid(&text).is_ok());
    std::hint::black_box(qq::validate_qq_group_openid(&text).is_ok());
    std::hint::black_box(qq::validate_qq_channel_id(&text).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(qq::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_sms(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(sms::validate_account_sid(&text).is_ok());
    std::hint::black_box(sms::validate_e164(&text).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(sms::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_email(data: &[u8]) {
    std::hint::black_box(email::validate_email_address(&as_text(data)).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(email::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_home_assistant(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(home_assistant::validate_home_assistant_service(&text).is_ok());
    std::hint::black_box(home_assistant::validate_home_assistant_entity_id(&text).is_ok());
    std::hint::black_box(home_assistant::validate_home_assistant_notify_target(&text).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(home_assistant::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_bluebubbles(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(bluebubbles::validate_bluebubbles_chat_guid(&text).is_ok());
    std::hint::black_box(bluebubbles::validate_bluebubbles_chat_id(&text).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(bluebubbles::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_dingtalk(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(dingtalk::validate_dingtalk_conversation_id(&text).is_ok());
    std::hint::black_box(dingtalk::validate_dingtalk_staff_id(&text).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(dingtalk::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_google_chat(data: &[u8]) {
    let text = as_text(data);
    std::hint::black_box(google_chat::validate_google_chat_space_name(&text).is_ok());
    std::hint::black_box(google_chat::validate_google_chat_thread_name(&text).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(google_chat::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_ntfy(data: &[u8]) {
    std::hint::black_box(ntfy::validate_ntfy_topic(&as_text(data)).is_ok());

    if let Some(payload) = as_json(data) {
        std::hint::black_box(ntfy::parse_gateway_webhook(&payload).is_ok());
    }
}

fn fuzz_shared_webhook(data: &[u8]) {
    let [secret, supplied] = split_parts::<2>(data);
    std::hint::black_box(webhook::verify_webhook_token(secret, &as_text(supplied)));
    std::hint::black_box(webhook::verify_webhook_bearer(secret, &as_text(supplied)));

    std::hint::black_box(webhook::validate_echo_token(&as_text(data)).is_ok());
}

fn fuzz_media_markers(data: &[u8]) {
    let text = as_text(data);
    let home = Some(Path::new(ABSENT_HOME));

    let (cleaned, markers) = delivery::extract_safe_media_markers(&text, None);
    std::hint::black_box((cleaned.len(), markers.len()));
    let (cleaned, markers) = delivery::extract_safe_media_markers(&text, home);
    std::hint::black_box((cleaned.len(), markers.len()));

    let markers: Vec<String> = text
        .lines()
        .take(delivery::MAX_MEDIA_ATTACHMENTS)
        .map(str::to_owned)
        .collect();
    std::hint::black_box(delivery::filter_safe_media_markers(markers.clone(), None).len());
    std::hint::black_box(delivery::filter_safe_media_markers(markers, home).len());
}
