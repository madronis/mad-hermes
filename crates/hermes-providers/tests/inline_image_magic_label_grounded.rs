#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Grounded integration tests for inline-image magic-byte labelling.
//!
//! Claude checks an inline image's declared media type against its payload bytes
//! and rejects a mismatch with HTTP 400, and the image stays in history, so one
//! mislabelled screenshot fails every later Claude request of the session.
//! These tests pin the final wire split: Claude routes (Anthropic Messages, and
//! an OpenAI-compatible chat route selecting a Claude model) declare a PNG,
//! JPEG, GIF, or WebP payload as the format its bytes carry, while non-Claude
//! OpenAI Chat Completions and Responses routes keep the stored label unchanged.
//! An unsupported declared label such as `image/bmp` is never silently
//! rewritten anywhere; it keeps its placeholder failure. Remote URLs,
//! unrecognized bytes, and already-matching labels are left alone.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use axum::extract::State;
use axum::{Json, Router, routing::post};
use hermes_core::{ImageInput, Message};
use hermes_providers::{
    AnthropicProvider, ChatRequest, CredentialPool, INLINE_IMAGE_SNIFF_BASE64_CHARS, LlmProvider,
    OpenAiCompatibleProvider, OpenAiResponsesProvider, RetryConfig,
    UNIVERSAL_INLINE_IMAGE_MEDIA_TYPES, data_url_labelled_by_bytes, inline_image_labelled_by_bytes,
    sniff_inline_image_base64_head, validated_inline_image,
};
use serde_json::Value;
use zeroize::Zeroizing;

/// JPEG magic bytes and a few payload bytes.
const JPEG: &str = "/9j/4AAQSkZJRg==";
/// PNG signature and a few payload bytes.
const PNG: &str = "iVBORw0KGgoAAA==";
/// `GIF89a` header and a few payload bytes.
const GIF: &str = "R0lGODlhAQA=";
/// `RIFF....WEBP` header and a few payload bytes.
const WEBP: &str = "UklGRgAAAABXRUJQVlA4IA==";
/// Well-formed base64 whose bytes name no supported format.
const UNKNOWN: &str = "AAAA";
/// Well-formed base64 of a BMP header, a format no vision wire takes inline.
const BMP: &str = "Qk0AAAAAAAAAAAAAAAAAAAAA";

fn image(media_type: &str, data_base64: &str) -> ImageInput {
    ImageInput {
        media_type: media_type.to_owned(),
        data_base64: data_base64.to_owned(),
        detail: None,
    }
}

#[test]
fn universal_media_types_are_exactly_the_four_sniffable_formats() {
    assert_eq!(
        UNIVERSAL_INLINE_IMAGE_MEDIA_TYPES,
        ["image/png", "image/jpeg", "image/gif", "image/webp"]
    );
    assert_eq!(INLINE_IMAGE_SNIFF_BASE64_CHARS, 16);
    for (payload, media_type) in [
        (PNG, "image/png"),
        (JPEG, "image/jpeg"),
        (GIF, "image/gif"),
        (WEBP, "image/webp"),
    ] {
        assert_eq!(sniff_inline_image_base64_head(payload), Some(media_type));
    }
    assert_eq!(sniff_inline_image_base64_head(UNKNOWN), None);
}

#[test]
fn relabeler_follows_the_bytes_for_every_supported_format() {
    for (payload, media_type) in [
        (JPEG, "image/jpeg"),
        (PNG, "image/png"),
        (GIF, "image/gif"),
        (WEBP, "image/webp"),
    ] {
        let wrong_label = if media_type == "image/png" {
            "image/jpeg"
        } else {
            "image/png"
        };
        assert_eq!(
            data_url_labelled_by_bytes(&format!("data:{wrong_label};base64,{payload}")),
            format!("data:{media_type};base64,{payload}"),
            "{payload} names {media_type} whatever the label says"
        );
        // An already-matching label is returned as the original borrow.
        let matching = format!("data:{media_type};base64,{payload}");
        assert!(matches!(
            data_url_labelled_by_bytes(&matching),
            Cow::Borrowed(_)
        ));
    }
}

#[test]
fn relabeler_leaves_remote_urls_unknown_bytes_and_the_jpg_alias_alone() {
    let remote = "https://example.invalid/frame.png";
    assert!(matches!(
        data_url_labelled_by_bytes(remote),
        Cow::Borrowed(_)
    ));

    for untouched in [
        format!("data:image/png;base64,{UNKNOWN}"),
        "data:image/png;base64,not*base64".to_owned(),
        "data:image/png;base64,".to_owned(),
        // An unsupported declared label is never rewritten to the sniffed type.
        format!("data:image/bmp;base64,{PNG}"),
        format!("data:image/tiff;base64,{JPEG}"),
    ] {
        assert!(
            matches!(data_url_labelled_by_bytes(&untouched), Cow::Borrowed(_)),
            "{untouched}"
        );
    }

    // `image/jpg` already names JPEG, so the URL is left exactly as it was.
    let aliased = format!("data:image/jpg;base64,{JPEG}");
    assert!(matches!(
        data_url_labelled_by_bytes(&aliased),
        Cow::Borrowed(_)
    ));
}

#[test]
fn image_validation_heals_a_mislabel_and_fails_closed_on_unknown_bytes() {
    let mislabelled = image("image/png", JPEG);
    let healed = validated_inline_image(&mislabelled).unwrap();
    assert_eq!(healed.media_type, "image/jpeg");
    assert_eq!(healed.data_base64, JPEG);

    let matching = image("image/png", PNG);
    assert!(matches!(
        validated_inline_image(&matching).unwrap(),
        Cow::Borrowed(_)
    ));

    // Unrecognized bytes under a supported label are never sent as a guess.
    assert!(validated_inline_image(&image("image/png", UNKNOWN)).is_err());
    assert!(validated_inline_image(&image("image/jpeg", UNKNOWN)).is_err());
    // A supported label over an unsupported format fails too.
    assert!(validated_inline_image(&image("image/png", BMP)).is_err());

    // An unsupported declared label stays exactly as stored; the caller keeps
    // its placeholder handling instead of a silent rewrite to the sniffed type.
    let unsupported = image("image/bmp", PNG);
    assert!(matches!(
        inline_image_labelled_by_bytes(&unsupported),
        Cow::Borrowed(_)
    ));
    assert_eq!(
        inline_image_labelled_by_bytes(&unsupported).media_type,
        "image/bmp"
    );
    assert!(validated_inline_image(&unsupported).is_err());
}

/// Request bodies captured by one loopback provider endpoint.
struct Capture {
    bodies: Mutex<Vec<Value>>,
    reply: &'static str,
}

type Shared = Arc<Capture>;

async fn capture(State(state): State<Shared>, Json(body): Json<Value>) -> Json<Value> {
    state.bodies.lock().unwrap().push(body);
    Json(serde_json::from_str(state.reply).unwrap())
}

/// Serve `route`, recording every request body and answering `reply`.
async fn capture_server(route: &str, reply: &'static str) -> (String, Shared) {
    let shared: Shared = Arc::new(Capture {
        bodies: Mutex::new(Vec::new()),
        reply,
    });
    let app = Router::new()
        .route(route, post(capture))
        .with_state(Arc::clone(&shared));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    (format!("http://{address}/v1"), shared)
}

fn retry() -> RetryConfig {
    RetryConfig {
        max_retries: 0,
        base_delay_ms: 1,
        max_delay_ms: 1,
    }
}

fn pool() -> CredentialPool {
    CredentialPool::new(vec![Zeroizing::new("synthetic-provider-key".to_owned())])
}

fn request(messages: Vec<Message>) -> ChatRequest {
    request_with_model("wire-model", messages)
}

fn request_with_model(model: &str, messages: Vec<Message>) -> ChatRequest {
    ChatRequest {
        model: model.to_owned(),
        messages,
        tools: Vec::new(),
        max_tokens: Some(16),
        temperature: None,
        stream: false,
        reasoning_effort: None,
        thinking_budget: None,
        tool_choice: None,
        service_tier: None,
        response_format: None,
        extra_body: std::collections::BTreeMap::new(),
        auxiliary_metadata: None,
        watched_turn_fast_retry: None,
    }
}

const ANTHROPIC_REPLY: &str = concat!(
    "{\"model\":\"wire-model\",\"content\":[",
    "{\"type\":\"text\",\"text\":\"ok\"}],",
    "\"stop_reason\":\"end_turn\"}"
);
const CHAT_REPLY: &str = concat!(
    "{\"model\":\"wire-model\",\"choices\":[",
    "{\"message\":{\"role\":\"assistant\",\"content\":\"ok\"},",
    "\"finish_reason\":\"stop\"}]}"
);
const RESPONSES_REPLY: &str = concat!(
    "{\"model\":\"wire-model\",\"status\":\"completed\",\"output\":[",
    "{\"type\":\"message\",\"role\":\"assistant\",\"content\":[",
    "{\"type\":\"output_text\",\"text\":\"ok\"}]}],",
    "\"usage\":{\"input_tokens\":1,\"output_tokens\":1,\"total_tokens\":2}}"
);

/// Every mislabelled image the wires must correct, in a fixed order, ending
/// with an image whose label already matches its bytes.
fn mislabelled_images() -> Vec<ImageInput> {
    vec![
        image("image/png", JPEG),
        image("image/jpeg", PNG),
        image("image/png", GIF),
        image("image/jpeg", WEBP),
        image("image/png", PNG),
    ]
}

/// The label each content part of `part_type` declares, in order.
fn declared_labels(parts: &Value, part_type: &str, label: &str) -> Vec<String> {
    parts
        .as_array()
        .expect("content parts")
        .iter()
        .filter(|part| part["type"] == part_type)
        .map(|part| {
            part.pointer(label)
                .and_then(Value::as_str)
                .expect("label")
                .to_owned()
        })
        .collect()
}

fn bodies(shared: &Shared) -> Vec<Value> {
    shared.bodies.lock().unwrap().clone()
}

#[tokio::test]
async fn anthropic_wire_labels_each_image_block_by_its_bytes() {
    let (base, shared) = capture_server("/v1/messages", ANTHROPIC_REPLY).await;
    let provider = AnthropicProvider::new(&base, true, pool(), retry()).expect("loopback provider");
    provider
        .complete(
            &request(vec![Message::with_images(
                "what is this?",
                mislabelled_images(),
            )]),
            None,
        )
        .await
        .expect("messages completion");

    let bodies = bodies(&shared);
    assert_eq!(bodies.len(), 1);
    let content = &bodies[0]["messages"][0]["content"];
    assert_eq!(
        declared_labels(content, "image", "/source/media_type"),
        [
            "image/jpeg",
            "image/png",
            "image/gif",
            "image/webp",
            "image/png"
        ]
    );
    // The payload is carried through unchanged; only the label follows the bytes.
    let data: Vec<&str> = content
        .as_array()
        .unwrap()
        .iter()
        .filter(|block| block["type"] == "image")
        .map(|block| block["source"]["data"].as_str().unwrap())
        .collect();
    assert_eq!(data, [JPEG, PNG, GIF, WEBP, PNG]);
}

#[tokio::test]
async fn openai_chat_wire_keeps_stored_labels_for_non_claude_models() {
    let (base, shared) = capture_server("/v1/chat/completions", CHAT_REPLY).await;
    let provider = OpenAiCompatibleProvider::new("synthetic", &base, true, pool(), retry())
        .expect("loopback provider");
    provider
        .complete(
            &request(vec![Message::with_images(
                "what is this?",
                mislabelled_images(),
            )]),
            None,
        )
        .await
        .expect("chat completion");

    let bodies = bodies(&shared);
    assert_eq!(bodies.len(), 1);
    assert_eq!(
        declared_labels(
            &bodies[0]["messages"][0]["content"],
            "image_url",
            "/image_url/url"
        ),
        [
            format!("data:image/png;base64,{JPEG}"),
            format!("data:image/jpeg;base64,{PNG}"),
            format!("data:image/png;base64,{GIF}"),
            format!("data:image/jpeg;base64,{WEBP}"),
            format!("data:image/png;base64,{PNG}"),
        ],
        "a non-Claude chat route resends the stored labels unchanged"
    );
}

#[tokio::test]
async fn openai_chat_wire_labels_a_claude_model_by_its_bytes() {
    let (base, shared) = capture_server("/v1/chat/completions", CHAT_REPLY).await;
    let provider = OpenAiCompatibleProvider::new("synthetic", &base, true, pool(), retry())
        .expect("loopback provider");
    provider
        .complete(
            &request_with_model(
                "anthropic/claude-sonnet-4",
                vec![Message::with_images("what is this?", mislabelled_images())],
            ),
            None,
        )
        .await
        .expect("chat completion");

    let bodies = bodies(&shared);
    assert_eq!(bodies.len(), 1);
    assert_eq!(
        declared_labels(
            &bodies[0]["messages"][0]["content"],
            "image_url",
            "/image_url/url"
        ),
        [
            format!("data:image/jpeg;base64,{JPEG}"),
            format!("data:image/png;base64,{PNG}"),
            format!("data:image/gif;base64,{GIF}"),
            format!("data:image/webp;base64,{WEBP}"),
            format!("data:image/png;base64,{PNG}"),
        ]
    );
}

#[tokio::test]
async fn responses_wire_keeps_stored_labels_even_for_claude_models() {
    let (base, shared) = capture_server("/v1/responses", RESPONSES_REPLY).await;
    let provider = OpenAiResponsesProvider::new("synthetic", &base, true, pool(), retry())
        .expect("loopback provider");
    for model in ["wire-model", "claude-sonnet-4"] {
        provider
            .complete(
                &request_with_model(
                    model,
                    vec![Message::with_images("what is this?", mislabelled_images())],
                ),
                None,
            )
            .await
            .expect("responses completion");
    }

    let bodies = bodies(&shared);
    assert_eq!(bodies.len(), 2);
    for body in &bodies {
        assert_eq!(
            declared_labels(&body["input"][0]["content"], "input_image", "/image_url"),
            [
                format!("data:image/png;base64,{JPEG}"),
                format!("data:image/jpeg;base64,{PNG}"),
                format!("data:image/png;base64,{GIF}"),
                format!("data:image/jpeg;base64,{WEBP}"),
                format!("data:image/png;base64,{PNG}"),
            ],
            "the Responses wire never rewrites a stored label"
        );
    }
}

#[tokio::test]
async fn anthropic_fails_closed_on_unrecognized_bytes_and_unsupported_labels() {
    let (base, shared) = capture_server("/v1/messages", ANTHROPIC_REPLY).await;
    let provider = AnthropicProvider::new(&base, true, pool(), retry()).expect("loopback provider");
    for (reason, images) in [
        (
            "unrecognized bytes",
            vec![image("image/png", UNKNOWN), image("image/png", BMP)],
        ),
        (
            "an unsupported declared label",
            vec![image("image/bmp", PNG), image("image/tiff", JPEG)],
        ),
    ] {
        let error = provider
            .complete(&request(vec![Message::with_images("refuse", images)]), None)
            .await
            .expect_err("Claude must fail closed");
        let message = error.to_string();
        assert!(
            message.contains("magic bytes") || message.contains("unsupported image media type"),
            "{reason}: {message}"
        );
    }
    assert!(
        bodies(&shared).is_empty(),
        "nothing is sent for an image the Anthropic wire cannot label"
    );
}

#[tokio::test]
async fn openai_chat_keeps_unrecognized_bytes_but_rejects_unsupported_labels() {
    let (base, shared) = capture_server("/v1/chat/completions", CHAT_REPLY).await;
    let provider = OpenAiCompatibleProvider::new("synthetic", &base, true, pool(), retry())
        .expect("loopback provider");
    provider
        .complete(
            &request(vec![Message::with_images(
                "unknown bytes",
                vec![image("image/png", UNKNOWN)],
            )]),
            None,
        )
        .await
        .expect("a non-Claude chat route keeps stored bytes");
    let sent = bodies(&shared);
    assert_eq!(sent.len(), 1);
    assert_eq!(
        declared_labels(
            &sent[0]["messages"][0]["content"],
            "image_url",
            "/image_url/url"
        ),
        [format!("data:image/png;base64,{UNKNOWN}")]
    );

    let error = provider
        .complete(
            &request(vec![Message::with_images(
                "unsupported label",
                vec![image("image/bmp", PNG)],
            )]),
            None,
        )
        .await
        .expect_err("an unsupported declared label is never relabelled");
    assert!(
        error.to_string().contains("unsupported image media type"),
        "{error}"
    );
    assert_eq!(
        bodies(&shared).len(),
        1,
        "the rejected image never reaches the wire"
    );
}

#[tokio::test]
async fn responses_keep_unrecognized_bytes_but_reject_unsupported_labels() {
    let (base, shared) = capture_server("/v1/responses", RESPONSES_REPLY).await;
    let provider = OpenAiResponsesProvider::new("synthetic", &base, true, pool(), retry())
        .expect("loopback provider");
    provider
        .complete(
            &request(vec![Message::with_images(
                "unknown bytes",
                vec![image("image/png", UNKNOWN)],
            )]),
            None,
        )
        .await
        .expect("a Responses route keeps stored bytes");
    let sent = bodies(&shared);
    assert_eq!(sent.len(), 1);
    assert_eq!(
        declared_labels(&sent[0]["input"][0]["content"], "input_image", "/image_url"),
        [format!("data:image/png;base64,{UNKNOWN}")]
    );

    let error = provider
        .complete(
            &request(vec![Message::with_images(
                "unsupported label",
                vec![image("image/tiff", JPEG)],
            )]),
            None,
        )
        .await
        .expect_err("an unsupported declared label is never relabelled");
    assert!(
        error.to_string().contains("unsupported image media type"),
        "{error}"
    );
    assert_eq!(
        bodies(&shared).len(),
        1,
        "the rejected image never reaches the wire"
    );
}
