#![forbid(unsafe_code)]
//! Grounded integration tests for gateway protocol frames and error mapping.

use hermes_gateway::protocol::{
    GatewayError, JSONRPC_INTERNAL_ERROR, JSONRPC_INVALID_PARAMS, JSONRPC_INVALID_REQUEST,
    JSONRPC_METHOD_NOT_FOUND, JSONRPC_PARSE_ERROR, JSONRPC_VERSION, PROTOCOL_VERSION, RpcError,
    RpcNotification, RpcRequest, RpcResponse,
};
use serde_json::json;

#[test]
fn test_protocol_and_jsonrpc_constants() {
    assert_eq!(PROTOCOL_VERSION, "hermes-gateway-v1");
    assert_eq!(JSONRPC_VERSION, "2.0");
    assert_eq!(JSONRPC_PARSE_ERROR, -32_700);
    assert_eq!(JSONRPC_INVALID_REQUEST, -32_600);
    assert_eq!(JSONRPC_METHOD_NOT_FOUND, -32_601);
    assert_eq!(JSONRPC_INVALID_PARAMS, -32_602);
    assert_eq!(JSONRPC_INTERNAL_ERROR, -32_603);
}

#[test]
fn test_gateway_error_constructors_and_rpc_codes() {
    let protocol = GatewayError::protocol("bad frame");
    assert!(matches!(protocol, GatewayError::Protocol(_)));
    assert_eq!(protocol.rpc_code(), JSONRPC_INVALID_REQUEST);
    assert!(protocol.to_string().contains("bad frame"));

    let security = GatewayError::security("denied");
    assert!(matches!(security, GatewayError::Security(_)));
    assert_eq!(security.rpc_code(), JSONRPC_INTERNAL_ERROR);
    assert!(security.to_string().contains("denied"));
}

#[test]
fn test_rpc_request_new_populates_fields() {
    let params = json!({"prompt": "hello"});
    let req = RpcRequest::new(json!("req-1"), "chat.send", params.clone());
    assert_eq!(req.jsonrpc, JSONRPC_VERSION);
    assert_eq!(req.id, json!("req-1"));
    assert_eq!(req.method, "chat.send");
    assert_eq!(req.params, params);
}

#[test]
fn test_rpc_request_validate_accepts_scalar_ids() {
    for id in [json!("req-1"), json!(42), json!(null)] {
        let req = RpcRequest::new(id, "chat.send", json!({"text": "hi"}));
        assert!(req.validate().is_ok());
    }
}

#[test]
fn test_rpc_request_validate_rejects_invalid_frames() {
    let mut wrong_version = RpcRequest::new(json!(1), "chat.send", json!({}));
    wrong_version.jsonrpc = "1.0".to_string();
    assert!(wrong_version.validate().is_err());

    let blank_method = RpcRequest::new(json!(1), "   ", json!({}));
    assert!(blank_method.validate().is_err());

    let empty_id = RpcRequest::new(json!(""), "chat.send", json!({}));
    assert!(empty_id.validate().is_err());

    let object_id = RpcRequest::new(json!({"id": 1}), "chat.send", json!({}));
    assert!(object_id.validate().is_err());

    let array_id = RpcRequest::new(json!([1, 2]), "chat.send", json!({}));
    assert!(array_id.validate().is_err());
}

#[test]
fn test_rpc_response_success_and_failure() {
    let success = RpcResponse::success(json!(7), json!({"ok": true}));
    assert_eq!(success.jsonrpc, JSONRPC_VERSION);
    assert_eq!(success.id, json!(7));
    assert_eq!(success.result, Some(json!({"ok": true})));
    assert!(success.error.is_none());
    assert!(success.is_success());

    let error = RpcError::new(JSONRPC_INVALID_REQUEST, "bad request");
    let failure = RpcResponse::failure(json!("req-2"), error.clone());
    assert_eq!(failure.jsonrpc, JSONRPC_VERSION);
    assert_eq!(failure.id, json!("req-2"));
    assert!(failure.result.is_none());
    assert_eq!(failure.error, Some(error));
    assert!(!failure.is_success());
}

#[test]
fn test_rpc_error_and_notification_constructors() {
    let plain = RpcError::new(JSONRPC_INVALID_PARAMS, "missing field");
    assert_eq!(plain.code, JSONRPC_INVALID_PARAMS);
    assert_eq!(plain.message, "missing field");
    assert!(plain.data.is_none());

    let detailed = RpcError::with_data(JSONRPC_INTERNAL_ERROR, "failed", json!({"detail": "x"}));
    assert_eq!(detailed.code, JSONRPC_INTERNAL_ERROR);
    assert_eq!(detailed.message, "failed");
    assert_eq!(detailed.data, Some(json!({"detail": "x"})));

    let note = RpcNotification::new("chat.delta", json!({"text": "hi"}));
    assert_eq!(note.jsonrpc, JSONRPC_VERSION);
    assert_eq!(note.method, "chat.delta");
    assert_eq!(note.params, json!({"text": "hi"}));
}
