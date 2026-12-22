//! Fuzz target for CLI argument validation and config dot-path parsing.
//!
//! Feeds bounded input through the `hermes-tools` connector/tool argument
//! parsers and the `hermes-core` configuration text and dot-path helpers:
//! MCP target normalization and secret hygiene, status and action filters,
//! toolset aliases and deferred tool-call resolution, environment-reference
//! extraction, MCP launcher command and endpoint validation, and
//! `get_dot_path`/`set_dot_path` mutations on a default configuration. Text
//! is decoded lossily so invalid bytes still reach the parsers. The property
//! under test is freedom from panics on arbitrary adversarial input.

#![no_main]
#![forbid(unsafe_code)]

use hermes_core::HermesConfig;
use hermes_tools::{
    McpToolAdapter, bundle_non_core_tools, canonical_tool_name, canonical_toolset_name,
    check_mcp_remote, check_mcp_url, check_secret_hygiene, env_var_refs, is_known_toolset,
    normalize_targets, parse_status_filter, resolve_toolset_members, status_query_matches,
    upstream_toolset_members, validate_action,
};
use libfuzzer_sys::fuzz_target;

/// Input byte cap; larger payloads are truncated before parsing.
const MAX_INPUT_BYTES: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let bounded = &data[..data.len().min(MAX_INPUT_BYTES)];
    let text = String::from_utf8_lossy(bounded);
    let text = text.as_ref();

    fuzz_config_text(text);
    fuzz_dot_path(text);
    fuzz_json_arguments(text);
    fuzz_toolset_and_tool_names(text);
    fuzz_mcp_command(text);
});

/// Parse the raw YAML configuration shapes that back CLI config commands.
fn fuzz_config_text(text: &str) {
    let _ = hermes_core::yaml::reject_yaml_aliases(text);
    let _ = hermes_core::parse_and_classify_config_keys(text);
    let _ = hermes_core::config::ignored_top_level_keys(text);
    let _ = hermes_core::config::normalize_allowed_private_provider_host(text);
    let _ = hermes_core::systemd_env::parse_systemd_manager_environment(text);
}

/// Split input into a dot-path key and value, then read and mutate a default
/// configuration through the same helpers the CLI uses.
fn fuzz_dot_path(text: &str) {
    let (key, value) = match text.split_once('=') {
        Some((key, value)) => (key, value),
        None => (text, ""),
    };
    let mut config = HermesConfig::default();
    let _ = config.get_dot_path(key);
    let _ = config.set_dot_path(key, value);
    let _ = config.get_dot_path("display.theme");
}

/// Parse JSON tool arguments and run the connector, status, action, and
/// deferred tool-call validators that accept them.
fn fuzz_json_arguments(text: &str) {
    let Ok(value) = serde_json::from_str::<serde_json::Value>(text) else {
        return;
    };

    if let Some(object) = value.as_object() {
        let _ = parse_status_filter(object);
    }

    if let Ok((hosted, mcp)) = normalize_targets(Some(&value)) {
        for target in &mcp {
            let _ = check_secret_hygiene(target);
            let _ = target.to_server_config();
            if let Some(command) = &target.command {
                let _ = check_mcp_remote(command, &target.args);
            }
            if let Some(url) = &target.url {
                let _ = check_mcp_url(url);
            }
        }
        let _ = validate_action("status", &hosted, &mcp);
        let _ = validate_action("install", &hosted, &mcp);
    }

    let _ = hermes_core::replay_recovery::normalize_tool_call_entries(&value);
    if let Some(raw) = value.as_str() {
        let _ = hermes_core::config::normalize_allowed_private_provider_host(raw);
    }
}

/// Exercise toolset aliases and tool-name canonicalization used by CLI flags.
fn fuzz_toolset_and_tool_names(text: &str) {
    std::hint::black_box(canonical_tool_name(text));
    std::hint::black_box(canonical_toolset_name(text));
    std::hint::black_box(is_known_toolset(text));
    std::hint::black_box(upstream_toolset_members(text));
    std::hint::black_box(resolve_toolset_members(text));
    std::hint::black_box(bundle_non_core_tools(text));
    std::hint::black_box(env_var_refs(&[text.to_owned()]));
    std::hint::black_box(status_query_matches(Some(text), &["name", "state"]));
    let _ = McpToolAdapter::sanitize_server_segment(text);
}

/// Treat input as an MCP launcher command line and as a remote endpoint.
fn fuzz_mcp_command(text: &str) {
    let _ = check_mcp_url(text);
    let whole = [text.to_owned()];
    let _ = check_mcp_remote(text, &whole);
    let parts: Vec<String> = text.split_whitespace().map(str::to_owned).collect();
    let _ = check_mcp_remote(text, &parts);
}
