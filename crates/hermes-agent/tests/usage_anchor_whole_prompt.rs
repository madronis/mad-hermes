#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! The anchored context reading prices the whole prompt on every Chat cache convention.
//!
//! OpenAI counts cached tokens inside `prompt_tokens`. Some OpenAI-compatible gateways leave
//! them out and report the real sum as `total_tokens`; the provider folds the proven cache read
//! back into the prompt figure. Either way the usage anchor must price the whole prompt, because a
//! prompt that reads too small delays compaction until the request overflows.
//!
//! A cache write is added exactly once by the anchor. Providers leave it out of the prompt figure,
//! so the anchored count is the reported input figure plus that field: never the figure alone
//! (which would undersize the prompt) and never the field twice (which would oversize it).

use hermes_agent::{anchored_context_tokens, capture_usage_anchor};
use hermes_core::{Message, TokenUsage};

fn transcript() -> Vec<Message> {
    vec![Message::system("SYSTEM"), Message::user("question")]
}

#[test]
fn an_anchor_prices_the_whole_prompt_whatever_the_cache_convention() {
    let cases = [
        // A gateway that leaves cached tokens out of prompt_tokens: the cache
        // the total proved is folded back in, so 110,000 tokens read as 110,000.
        (
            TokenUsage {
                input_tokens: 110_000,
                output_tokens: 100,
                cache_read_tokens: 50_000,
                ..TokenUsage::default()
            },
            110_000_u64,
        ),
        // OpenAI itself: prompt_tokens already contains the cached tokens, so
        // the same cache counter must not be counted a second time.
        (
            TokenUsage {
                input_tokens: 60_000,
                output_tokens: 100,
                cache_read_tokens: 50_000,
                ..TokenUsage::default()
            },
            60_000_u64,
        ),
        // Reasoning tokens added to the total alone change no prompt figure.
        (
            TokenUsage {
                input_tokens: 60_000,
                output_tokens: 100,
                cache_read_tokens: 500,
                reasoning_tokens: 500,
                ..TokenUsage::default()
            },
            60_000_u64,
        ),
    ];
    for (usage, whole_prompt) in cases {
        let output_tokens = usage.output_tokens;
        let anchor = capture_usage_anchor(&transcript(), usage)
            .unwrap_or_else(|| panic!("a prompt of {whole_prompt} tokens must anchor"));
        assert_eq!(anchor.prompt_tokens, whole_prompt);
        let expected = usize::try_from(whole_prompt.saturating_add(output_tokens))
            .unwrap_or_else(|error| panic!("prompt size must fit the platform: {error}"));
        assert_eq!(
            anchored_context_tokens(&transcript(), &anchor),
            Some(expected)
        );
    }
    // A usage-less reply anchors nothing: it would price no input.
    assert!(capture_usage_anchor(&transcript(), TokenUsage::default()).is_none());
}

#[test]
fn a_cache_write_beside_the_prompt_figure_is_counted_once() {
    // A gateway that leaves cached tokens out of prompt_tokens and also wrote
    // part of the prompt to its cache reports 7 + 10,427 + 100 + 5 in
    // `total_tokens`. The provider folds the proven read back into
    // `input_tokens`, 7 + 10,427 = 10,434, and leaves the write in its own
    // field. `processed_prompt_tokens` adds that write exactly once, so the
    // anchored prompt is 10,434 + 100 = 10,534, not 10,434 and not 10,634.
    let usage = TokenUsage {
        input_tokens: 10_434,
        output_tokens: 5,
        cache_read_tokens: 10_427,
        cache_write_tokens: 100,
        ..TokenUsage::default()
    };
    let anchor = capture_usage_anchor(&transcript(), usage)
        .unwrap_or_else(|| panic!("a prompt of 10,534 tokens must anchor"));
    // The anchor reads the provider input figure plus the cache write once.
    // The read is already inside `input_tokens`, so it must not be added here.
    assert_eq!(anchor.prompt_tokens, 10_534);
    // This is the same whole-prompt figure written from its source buckets:
    // the reported input plus the write beside it, never the write twice.
    assert_eq!(
        usage.input_tokens.saturating_add(usage.cache_write_tokens),
        10_534
    );
    assert_eq!(
        anchored_context_tokens(&transcript(), &anchor),
        Some(10_539)
    );
}
