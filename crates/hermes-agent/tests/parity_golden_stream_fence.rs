#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used)]

//! Golden stream callback fencing checks.

use std::collections::BTreeSet;
use std::error::Error;
use std::path::Path;

use hermes_agent::{
    StreamCallback, StreamDeliveryFence, StreamEmitDecision, StreamOutputKind, StreamWriterToken,
};
use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "43bc3bc3834cae559cf666d419f370f170282974";
const MIN_CASES: usize = 32;

const fn default_deliver_ok() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    family: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    steps: Vec<ContractStep>,
    expected: Vec<Value>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum ContractStep {
    Claim,
    ResetTurn,
    IsSuperseded {
        token: u64,
    },
    EmitContent {
        token: u64,
        text: String,
    },
    EmitReasoning {
        token: u64,
        text: String,
        inline: bool,
        has_callback: bool,
    },
    EmitCommentary {
        token: u64,
        text: String,
        has_callback: bool,
        #[serde(default = "default_deliver_ok")]
        deliver_ok: bool,
    },
    EmitToolGen {
        token: u64,
        tool: String,
    },
    RepeatContentDrop {
        token: u64,
        count: usize,
    },
    Snapshot,
    DroppedAudit,
}

fn snapshot_value(fence: &StreamDeliveryFence) -> Value {
    json!({
        "active_writer": fence.active_writer().map(StreamWriterToken::value),
        "dropped_callbacks": fence.dropped_callbacks(),
        "first_output_kind": fence.first_output_kind().map(StreamOutputKind::as_str),
        "generation": fence.generation(),
        "last_dropped_callback": fence.last_dropped_callback().map(StreamCallback::upstream_name),
        "native_reasoning_streamed": fence.native_reasoning_streamed(),
    })
}

fn dropped_audit_value(fence: &StreamDeliveryFence) -> Value {
    let entries = fence
        .dropped_callback_audit()
        .iter()
        .map(|entry| {
            json!({
                "callback": entry.callback.upstream_name(),
                "drop_number": entry.drop_number,
                "should_log": entry.should_log,
                "writer_token": entry.writer_token.value(),
            })
        })
        .collect::<Vec<_>>();
    json!({
        "by_callback": {
            "codex_commentary": fence.dropped_callback_count(StreamCallback::CodexCommentary),
            "content_delta": fence.dropped_callback_count(StreamCallback::ContentDelta),
            "reasoning_delta": fence.dropped_callback_count(StreamCallback::ReasoningDelta),
            "tool_gen_started": fence.dropped_callback_count(StreamCallback::ToolGenStarted),
        },
        "entries": entries,
        "total": fence.dropped_callbacks(),
    })
}

fn execute_step(fence: &mut StreamDeliveryFence, step: &ContractStep) -> Value {
    match step {
        ContractStep::Claim => {
            let token = fence.claim_writer();
            json!(token.value())
        }
        ContractStep::ResetTurn => {
            fence.reset_turn();
            Value::Null
        }
        ContractStep::IsSuperseded { token } => {
            json!(fence.is_superseded(StreamWriterToken::new(*token)))
        }
        ContractStep::EmitContent { token, text } => {
            let decision = fence.try_emit_content_delta(StreamWriterToken::new(*token), text);
            json!(decision.as_str())
        }
        ContractStep::EmitReasoning {
            token,
            text,
            inline,
            has_callback,
        } => {
            let decision = fence.try_emit_reasoning_delta(
                StreamWriterToken::new(*token),
                text,
                *inline,
                *has_callback,
            );
            json!(decision.as_str())
        }
        ContractStep::EmitCommentary {
            token,
            text,
            has_callback,
            deliver_ok,
        } => {
            let writer = StreamWriterToken::new(*token);
            let decision = fence.try_emit_codex_commentary(writer, text, *has_callback);
            if *deliver_ok && decision.allows_emission() {
                assert!(fence.confirm_codex_commentary_delivered(writer, text));
            }
            json!(decision.as_str())
        }
        ContractStep::EmitToolGen { token, tool } => {
            let decision = fence.try_emit_tool_gen_started(StreamWriterToken::new(*token), tool);
            json!(decision.as_str())
        }
        ContractStep::RepeatContentDrop { token, count } => {
            let writer = StreamWriterToken::new(*token);
            let mut last = StreamEmitDecision::Suppressed;
            for _ in 0..*count {
                last = fence.try_emit_content_delta(writer, "stale");
            }
            if *count == 0 {
                Value::Null
            } else {
                json!(last.as_str())
            }
        }
        ContractStep::Snapshot => snapshot_value(fence),
        ContractStep::DroppedAudit => dropped_audit_value(fence),
    }
}

fn evaluate(case: &ContractCase) -> Value {
    let mut fence = StreamDeliveryFence::new();
    Value::Array(
        case.steps
            .iter()
            .map(|step| execute_step(&mut fence, step))
            .collect(),
    )
}

#[test]
fn stream_callback_fencing_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>>
{
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/stream_callback_fencing_contract.json");
    let bytes = std::fs::read(path)?;
    let fixture: GoldenFixture = serde_json::from_slice(&bytes)?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "stream_callback_fencing_contract");
    assert_eq!(fixture.upstream_paths.len(), 1);
    assert_eq!(
        fixture.upstream_paths.first().map(String::as_str),
        Some("agent/stream_delivery.py")
    );
    assert_ne!(fixture.derivation.trim(), "");
    assert_ne!(fixture.description.trim(), "");
    let case_count = fixture.cases.len();
    assert!(
        case_count >= MIN_CASES,
        "expected at least {MIN_CASES} cases, found {case_count}"
    );

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        assert_eq!(case.steps.len(), case.expected.len(), "{name} step count");
        let first = serde_json::to_vec(&evaluate(case))?;
        let second = serde_json::to_vec(&evaluate(case))?;
        let expected = serde_json::to_vec(&case.expected)?;
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
    Ok(())
}
