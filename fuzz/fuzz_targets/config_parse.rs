//! Fuzz target for the `hermes-core` YAML configuration parsers.
//!
//! Feeds bounded UTF-8 input through the raw-document parsers behind
//! configuration loading: the YAML alias pre-scan, the key-path classifier,
//! and the ignored top-level key listing.

#![no_main]
#![forbid(unsafe_code)]

use libfuzzer_sys::fuzz_target;

/// Input byte cap; larger payloads are truncated before parsing.
const MAX_INPUT_BYTES: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let bounded = &data[..data.len().min(MAX_INPUT_BYTES)];
    let Ok(text) = std::str::from_utf8(bounded) else {
        return;
    };

    let _ = hermes_core::reject_yaml_aliases(text);

    if let Ok(classified) = hermes_core::config::parse_and_classify_config_keys(text) {
        for entry in &classified {
            std::hint::black_box((entry.key.as_str(), entry.known));
        }
        std::hint::black_box(classified.len());
    }

    if let Ok(ignored) = hermes_core::config::ignored_top_level_keys(text) {
        std::hint::black_box(ignored.len());
    }
});
