//! Fuzz target for MCP JSON-RPC, tool-manifest, and server-config parsing.
//!
//! Feeds bounded input through the public MCP text surfaces in `hermes-tools`
//! and `hermes-core`: JSON-RPC request, response, and error decoding; remote
//! tool manifests and their SHA-256 pin verification; CIMD client-id URL
//! validation; and MCP server entries parsed from JSON tool configuration.
//! Text is decoded lossily so invalid bytes still reach the parsers. The
//! property under test is freedom from panics on arbitrary adversarial input.

#![no_main]
#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use hermes_core::{HermesConfig, McpServerConfig};
use hermes_tools::{
    JsonRpcError, JsonRpcRequest, JsonRpcResponse, McpCimdClientId, McpToolAdapter,
    McpToolDescriptor, ToolPinStore, sanitize_mcp_error_text,
};
use libfuzzer_sys::fuzz_target;

/// Input byte cap; larger payloads are truncated before parsing.
const MAX_INPUT_BYTES: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let bounded = &data[..data.len().min(MAX_INPUT_BYTES)];
    let text = String::from_utf8_lossy(bounded);
    let text = text.as_ref();

    fuzz_json_rpc(text);
    fuzz_tool_manifest(text);
    fuzz_server_config(text);
    fuzz_cimd_client_id(text);

    // The same bytes may also be an MCP-related YAML configuration document.
    let _ = hermes_core::yaml::reject_yaml_aliases(text);
    let _ = hermes_core::config::parse_and_classify_config_keys(text);
});

/// Decode JSON-RPC requests, errors, and responses, then hash or sanitize
/// every field the production transports read.
fn fuzz_json_rpc(text: &str) {
    if let Ok(request) = serde_json::from_str::<JsonRpcRequest>(text) {
        std::hint::black_box(request.jsonrpc.len());
        std::hint::black_box(request.method.len());
        std::hint::black_box(request.params.to_string().len());
        std::hint::black_box(request.id);
    }

    if let Ok(error) = serde_json::from_str::<JsonRpcError>(text) {
        std::hint::black_box(error.code);
        std::hint::black_box(sanitize_mcp_error_text(&error.message).len());
        if let Some(data) = &error.data {
            std::hint::black_box(data.to_string().len());
        }
    }

    if let Ok(response) = serde_json::from_str::<JsonRpcResponse>(text) {
        std::hint::black_box(response.jsonrpc.len());
        std::hint::black_box(response.id.to_string().len());
        if let Some(result) = &response.result {
            std::hint::black_box(result.to_string().len());
        }
        if let Some(error) = &response.error {
            std::hint::black_box(error.code);
            std::hint::black_box(sanitize_mcp_error_text(&error.message).len());
        }
    }
}

/// Parse one descriptor and a descriptor list, exercising descriptor
/// validation, pin hashing, pin verification, and server-name sanitization.
fn fuzz_tool_manifest(text: &str) {
    if let Ok(descriptor) = serde_json::from_str::<McpToolDescriptor>(text) {
        fuzz_descriptor(&descriptor);
    }

    if let Ok(descriptors) = serde_json::from_str::<Vec<McpToolDescriptor>>(text) {
        for descriptor in &descriptors {
            fuzz_descriptor(descriptor);
        }
        let store = ToolPinStore::new();
        let _ = store.pin_all(&descriptors);
        let _ = store.verify_known(&descriptors);
        let _ = store.snapshot();
    }
}

/// Exercise one MCP tool descriptor without panicking on malformed values.
fn fuzz_descriptor(descriptor: &McpToolDescriptor) {
    if let Ok(hash) = descriptor.pin_hash() {
        std::hint::black_box(hash.len());
        let mut pins = BTreeMap::new();
        pins.insert(descriptor.name.clone(), hash);
        if let Ok(store) = ToolPinStore::try_from_pins(pins) {
            let _ = store.verify(descriptor);
            let _ = store.pin_or_verify(descriptor);
            let _ = store.snapshot();
        }
    }
    let _ = McpToolAdapter::sanitize_server_segment(&descriptor.name);
    std::hint::black_box(descriptor.input_schema.to_string().len());
}

/// Parse MCP server entries and run the full `hermes-core` config validation
/// that rejects unsafe transports, credentials, pins, and tool lists.
fn fuzz_server_config(text: &str) {
    if let Ok(server) = serde_json::from_str::<McpServerConfig>(text) {
        let mut config = HermesConfig::default();
        config.mcp_servers.insert("fuzzed".to_owned(), server);
        let _ = config.validate();
    }

    if let Ok(servers) = serde_json::from_str::<BTreeMap<String, McpServerConfig>>(text) {
        let mut config = HermesConfig::default();
        config.mcp_servers = servers;
        let _ = config.validate();
    }

    if let Ok(config) = serde_json::from_str::<HermesConfig>(text) {
        let _ = config.validate();
        let _ = config.get_dot_path("mcp_servers");
    }
}

/// Validate client-id metadata URLs used by the MCP OAuth flow.
fn fuzz_cimd_client_id(text: &str) {
    if let Ok(client_id) = McpCimdClientId::parse(text) {
        std::hint::black_box(client_id.as_str().len());
        std::hint::black_box(client_id.to_string().len());
    }
}
