#![forbid(unsafe_code)]

//! Golden FAL video `model_options` validation contracts.
//!
//! Every case evaluates the same pure fail-closed validation twice and
//! requires byte-identical serializations, locking the ported creative
//! control, operation setting, keyframe pairing, and payload normalization
//! behavior against the checked-in fixture.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

use hermes_core::{HermesError, HermesResult};
use hermes_media::video_controls::{
    GenerationModality, ReferenceInputs, apply_operation_settings, operation_keyframes,
    resolve_creative_controls, resolve_visual_options, validate_operation_settings,
    validate_video_model_options,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

const UPSTREAM_SHA: &str = "e3498dc77c6c37d62cf5c8433c43a02122593398";
const EXPECTED_CASES: usize = 81;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    input: Probe,
    expected: Vec<Outcome>,
}

#[derive(Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Probe {
    ValidateVideoModelOptions {
        family: String,
        modality: String,
        options: Value,
    },
    ResolveCreativeControls {
        family: String,
        modality: String,
        options: Value,
        duration: Option<i64>,
        resolution: Option<String>,
        end_image: bool,
    },
    ResolveVisualOptions {
        family: String,
        modality: String,
        options: Value,
        duration: Option<i64>,
        resolution: Option<String>,
        end_image: bool,
    },
    ValidateOperationSettings {
        family: String,
        options: Value,
        images: Vec<String>,
        videos: Vec<String>,
        audios: Vec<String>,
        duration: Option<i64>,
        resolution: Option<String>,
        aspect_ratio: Option<String>,
    },
    OperationKeyframes {
        images: Vec<String>,
        options: Value,
    },
    ApplyOperationSettings {
        payload: Value,
        options: Value,
    },
}

#[derive(Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Outcome {
    accepted: bool,
    value: Option<Value>,
}

fn evaluate(case: &ContractCase) -> Result<Vec<Outcome>, Box<dyn Error>> {
    let name = case.name.as_str();
    let outcome = match &case.input {
        Probe::ValidateVideoModelOptions {
            family,
            modality,
            options,
        } => {
            let modality = parse_modality(modality, name)?;
            outcome_for(
                validate_video_model_options(family, modality, options)
                    .map(|validated| object_from(&validated)),
            )
        }
        Probe::ResolveCreativeControls {
            family,
            modality,
            options,
            duration,
            resolution,
            end_image,
        } => {
            let modality = parse_modality(modality, name)?;
            outcome_for(
                resolve_creative_controls(
                    family,
                    modality,
                    options,
                    *duration,
                    resolution.as_deref(),
                    *end_image,
                )
                .map(|validated| object_from(&validated)),
            )
        }
        Probe::ResolveVisualOptions {
            family,
            modality,
            options,
            duration,
            resolution,
            end_image,
        } => {
            let modality = parse_modality(modality, name)?;
            outcome_for(
                resolve_visual_options(
                    family,
                    modality,
                    options,
                    *duration,
                    resolution.as_deref(),
                    *end_image,
                )
                .map(|validated| object_from(&validated)),
            )
        }
        Probe::ValidateOperationSettings {
            family,
            options,
            images,
            videos,
            audios,
            duration,
            resolution,
            aspect_ratio,
        } => {
            let references =
                ReferenceInputs::from_owned(images.clone(), videos.clone(), audios.clone())?;
            outcome_for(
                validate_operation_settings(
                    family,
                    options,
                    &references,
                    *duration,
                    resolution.as_deref(),
                    aspect_ratio.as_deref(),
                )
                .map(|validated| object_from(&validated)),
            )
        }
        Probe::OperationKeyframes { images, options } => {
            let references = ReferenceInputs::from_owned(images.clone(), Vec::new(), Vec::new())?;
            let validated: BTreeMap<String, Value> = serde_json::from_value(options.clone())?;
            outcome_for(operation_keyframes(&references, &validated))
        }
        Probe::ApplyOperationSettings { payload, options } => {
            let mut payload: Map<String, Value> = serde_json::from_value(payload.clone())?;
            let validated: BTreeMap<String, Value> = serde_json::from_value(options.clone())?;
            apply_operation_settings(&mut payload, &validated);
            Outcome {
                accepted: true,
                value: Some(Value::Object(payload)),
            }
        }
    };
    Ok(vec![outcome])
}

fn parse_modality(name: &str, case: &str) -> Result<GenerationModality, Box<dyn Error>> {
    GenerationModality::from_name(name)
        .ok_or_else(|| format!("{case} has an unknown modality {name:?}").into())
}

fn object_from(validated: &BTreeMap<String, Value>) -> Value {
    validated
        .iter()
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect()
}

fn outcome_for(result: HermesResult<Value>) -> Outcome {
    match result {
        Ok(value) => Outcome {
            accepted: true,
            value: Some(value),
        },
        Err(error) => Outcome {
            accepted: false,
            value: Some(Value::String(error_class(&error).to_owned())),
        },
    }
}

fn error_class(error: &HermesError) -> &'static str {
    match error {
        HermesError::Security(_) => "security",
        HermesError::Validation(_) => "validation",
        _ => "other",
    }
}

#[test]
fn video_controls_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/video_controls_contract.json"
    ))?;
    assert_eq!(fixture.family, "video_controls_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), EXPECTED_CASES);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    for case in &fixture.cases {
        let name = case.name.as_str();
        assert_eq!(
            case.expected.len(),
            1,
            "{name} has exactly one expected outcome"
        );
        let first = evaluate(case)?;
        let second = evaluate(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{name} repeat byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected byte output");
        assert_eq!(first, case.expected, "{name} expected outcomes");
    }
    Ok(())
}
