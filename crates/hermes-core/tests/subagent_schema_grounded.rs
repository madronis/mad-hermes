#![forbid(unsafe_code)]
//! Integration tests for subagent output schema validation.

use hermes_core::{
    MAX_OUTPUT_SCHEMA_BYTES, MAX_OUTPUT_SCHEMA_DEPTH, MAX_OUTPUT_SCHEMA_PROPERTIES,
    validate_subagent_schema_definition,
};
use serde_json::{Map, Value, json};

fn nested_schema(depth: usize) -> Value {
    let mut schema = json!({"type": "object"});
    for _ in 0..depth {
        schema = json!({
            "type": "object",
            "properties": { "child": schema }
        });
    }
    schema
}

#[test]
fn test_minimal_valid_object_schema() {
    let schema = json!({"type": "object"});
    assert!(validate_subagent_schema_definition(&schema).is_ok());
    let with_props = json!({"type": "object", "properties": {"name": {"type": "string"}}});
    assert!(validate_subagent_schema_definition(&with_props).is_ok());
}

#[test]
fn test_non_object_root_rejected() {
    for root in [json!("string"), json!([]), json!(42), json!(null)] {
        assert!(validate_subagent_schema_definition(&root).is_err());
    }
}

#[test]
fn test_unsupported_keyword_rejected() {
    let schema = json!({"type": "object", "oneOf": []});
    assert!(validate_subagent_schema_definition(&schema).is_err());
}

#[test]
fn test_wrong_property_type_rejected() {
    let schema = json!({"type": "object", "properties": []});
    assert!(validate_subagent_schema_definition(&schema).is_err());
}

#[test]
fn test_depth_limit_enforced() {
    let shallow = nested_schema(1);
    assert!(validate_subagent_schema_definition(&shallow).is_ok());
    let deep = nested_schema(MAX_OUTPUT_SCHEMA_DEPTH + 2);
    assert!(validate_subagent_schema_definition(&deep).is_err());
}

#[test]
fn test_bytes_limit_enforced() {
    let mut props = Map::new();
    let prefix = "a".repeat(250);
    for i in 0..60 {
        let key = format!("{prefix}{i}");
        props.insert(key, json!({"type": "string"}));
    }
    let schema = json!({"type": "object", "properties": props});
    let size = serde_json::to_string(&schema).map_or(0, |s| s.len());
    assert!(size > MAX_OUTPUT_SCHEMA_BYTES);
    assert!(validate_subagent_schema_definition(&schema).is_err());
}

#[test]
fn test_properties_limit_enforced() {
    let mut props = Map::new();
    for i in 0..=MAX_OUTPUT_SCHEMA_PROPERTIES {
        props.insert(format!("p{i}"), json!({"type": "string"}));
    }
    assert!(props.len() > MAX_OUTPUT_SCHEMA_PROPERTIES);
    let schema = json!({"type": "object", "properties": props});
    assert!(validate_subagent_schema_definition(&schema).is_err());
}
