//! Fuzz target for the `hermes-ecosystem` skill document parsers.
//!
//! Feeds bounded input through the in-memory skill security scanners: the
//! raw byte payload variant first (so non-UTF-8 binary payloads are
//! genuinely fuzzed), then a full `SKILL.md` document (frontmatter
//! included) and a document with a derived bundled script entry.

#![no_main]
#![forbid(unsafe_code)]

use hermes_ecosystem::SkillSecurityScanner;
use libfuzzer_sys::fuzz_target;

/// Input byte cap; larger payloads are truncated before parsing.
const MAX_INPUT_BYTES: usize = 64 * 1024;

fuzz_target!(|data: &[u8]| {
    let bounded = &data[..data.len().min(MAX_INPUT_BYTES)];

    let scanner = SkillSecurityScanner::new();

    // Raw bytes first: this scan accepts non-UTF-8 binary payloads too.
    let report = scanner.scan_bundle_bytes(bounded, &[]);
    std::hint::black_box(&report);

    let Ok(text) = std::str::from_utf8(bounded) else {
        return;
    };

    let report = scanner.scan_content(text, &[]);
    std::hint::black_box(&report);

    // Back up to a UTF-8 character boundary so multi-byte input can never
    // panic `split_at`.
    let mut mid = text.len() / 2;
    while mid > 0 && !text.is_char_boundary(mid) {
        mid -= 1;
    }
    let (markdown, script) = text.split_at(mid);
    let bundled = [(String::from("scripts/example.sh"), script.to_owned())];
    let report = scanner.scan_content(markdown, &bundled);
    std::hint::black_box(&report);
});
