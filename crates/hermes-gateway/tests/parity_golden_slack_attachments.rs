#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Golden Slack inbound attachment cap and notice parity checks.

use std::collections::BTreeSet;
use std::path::Path;

use hermes_gateway::slack_socket::{
    SlackAttachmentSizeGate, SlackInboundFileKind, gate_slack_inbound_file,
    parse_slack_inbound_files, slack_attachment_limit,
};
use hermes_platforms::{capped_attachment_notice, format_bytes, skipped_attachment_notice};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const UPSTREAM_SHA: &str = "9d3cb1c5457a64e1937f6db1ff4f3cdf6dd0c092";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "operation", rename_all = "snake_case", deny_unknown_fields)]
enum ContractCase {
    FormatBytes {
        name: String,
        size: u64,
        expected: Value,
    },
    SkippedAttachmentNotice {
        name: String,
        platform: String,
        label: String,
        size: Option<u64>,
        limit: u64,
        kind: String,
        expected: Value,
    },
    CappedAttachmentNotice {
        name: String,
        platform: String,
        label: String,
        limit: u64,
        expected: Value,
    },
    AttachmentLimit {
        name: String,
        kind: String,
        media_cap: u64,
        expected: Value,
    },
    SizeGate {
        name: String,
        kind: String,
        size: Option<u64>,
        limit: u64,
        expected: Value,
    },
    ParseFiles {
        name: String,
        files: Value,
        expected: Value,
    },
}

impl ContractCase {
    fn name_and_expected(&self) -> (&str, &Value) {
        let (name, expected) = match self {
            Self::FormatBytes { name, expected, .. }
            | Self::SkippedAttachmentNotice { name, expected, .. }
            | Self::CappedAttachmentNotice { name, expected, .. }
            | Self::AttachmentLimit { name, expected, .. }
            | Self::SizeGate { name, expected, .. }
            | Self::ParseFiles { name, expected, .. } => (name, expected),
        };
        (name.as_str(), expected)
    }
}

#[derive(Serialize)]
struct ParsedFileOutput<'a> {
    name: &'a str,
    mimetype: &'a str,
    size: Option<u64>,
    url: &'a str,
}

fn kind_from_wire(kind: &str) -> SlackInboundFileKind {
    match kind {
        "image" => SlackInboundFileKind::Image,
        "audio" => SlackInboundFileKind::Audio,
        "video" => SlackInboundFileKind::Video,
        _ => SlackInboundFileKind::Document,
    }
}

fn evaluate(case: &ContractCase) -> Value {
    match case {
        ContractCase::FormatBytes { size, .. } => Value::String(format_bytes(*size)),
        ContractCase::SkippedAttachmentNotice {
            platform,
            label,
            size,
            limit,
            kind,
            ..
        } => Value::String(skipped_attachment_notice(
            platform, label, *size, *limit, kind,
        )),
        ContractCase::CappedAttachmentNotice {
            platform,
            label,
            limit,
            ..
        } => Value::String(capped_attachment_notice(platform, label, *limit)),
        ContractCase::AttachmentLimit {
            kind, media_cap, ..
        } => Value::from(slack_attachment_limit(kind_from_wire(kind), *media_cap)),
        ContractCase::SizeGate {
            kind, size, limit, ..
        } => Value::String(
            match gate_slack_inbound_file(kind_from_wire(kind), *size, *limit) {
                SlackAttachmentSizeGate::Download => "download",
                SlackAttachmentSizeGate::Skip => "skip",
            }
            .to_owned(),
        ),
        ContractCase::ParseFiles { files, .. } => {
            let mut event = Map::new();
            event.insert("files".to_owned(), files.clone());
            let parsed = parse_slack_inbound_files(&event);
            Value::Array(
                parsed
                    .iter()
                    .map(|file| {
                        serde_json::to_value(ParsedFileOutput {
                            name: &file.name,
                            mimetype: &file.mimetype,
                            size: file.size,
                            url: &file.url,
                        })
                        .unwrap()
                    })
                    .collect(),
            )
        }
    }
}

#[test]
fn slack_attachment_contract_matches_every_golden_case_twice() {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/parity/slack_attachment_notice_contract.json");
    let bytes = std::fs::read(path).unwrap();
    let fixture: GoldenFixture = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "slack_attachment_notice_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 42);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name_and_expected().0)
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let (name, expected) = case.name_and_expected();
        let first = serde_json::to_vec(&evaluate(case)).unwrap();
        let second = serde_json::to_vec(&evaluate(case)).unwrap();
        let expected = serde_json::to_vec(expected).unwrap();
        assert_eq!(first, second, "{name}");
        assert_eq!(first, expected, "{name}");
    }
}
