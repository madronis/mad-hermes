#![forbid(unsafe_code)]

//! Grounded contracts for typed facts, route plans, recovery, and attempt invariants.

use std::error::Error;

use hermes_agent::{
    CompactionEventFact, CompactionEventKind, CompactionOutcomeFact, CompactionOutcomeKind,
    CompactionPolicy, CompactionSession, CompactionSpan, CompactionStatusKind, CompactionStrategy,
    ContextCompressor, ContextSnapshotFact, PersistedCompactionState, RouteCompactionFacts,
    TriggerClass, bound_summary_input, bound_summary_output, bounded_archive_list,
    is_summary_carrier, missing_archive_refs, nearest_tool_calls, ordered_archive_refs,
    prune_old_tool_results, resolve_route_compaction_plan, restore_frozen_rows, strip_archive_list,
    summary_output_cap,
};
use hermes_core::{COMPRESSED_SUMMARY_METADATA_KEY, CompressionConfig, Message, ToolCall};
use hermes_storage::{LostTurnAdmissionState, StoredLostTurnAdmissionRow};
use serde_json::json;

type TestResult = Result<(), Box<dyn Error>>;

fn policy(context_length: usize, threshold: usize) -> CompactionPolicy {
    CompactionPolicy {
        enabled: true,
        context_length,
        threshold,
        tail_budget: threshold / 4,
        protect_first_n: 3,
        protect_last_n: 20,
        max_attempts: 3,
        abort_on_failure: false,
        input_window: context_length,
        image_cost: 1_500,
    }
}

fn call(id: &str, name: &str, argument: &str) -> ToolCall {
    ToolCall {
        id: id.to_owned(),
        name: name.to_owned(),
        arguments: json!({"command": argument}),
    }
}

fn assistant_call(id: &str, name: &str, argument: &str) -> Message {
    Message::assistant("", None, vec![call(id, name, argument)])
}

fn compressor() -> ContextCompressor {
    ContextCompressor::new(CompressionConfig {
        enabled: true,
        threshold_pct: 50,
        keep_recent_turns: 1,
        prepare_ahead: true,
        model: None,
        post_tool_compaction: "cost-aware".to_owned(),
    })
}

#[test]
fn typed_facts_keep_unmeasured_counts_unknown() -> TestResult {
    let outcome = CompactionOutcomeFact::new(
        CompactionOutcomeKind::Committed,
        "provider_native_payload",
        Some("provider_native".to_owned()),
        Some(TriggerClass::Provider),
        None,
        None,
        None,
    );
    assert_eq!(outcome.before_tokens, None);
    assert_eq!(outcome.after_tokens, None);
    assert_eq!(outcome.compression_count, None);
    assert!(!outcome.is_error());
    assert_eq!(outcome.event_kind(), CompactionEventKind::Compacted);
    assert_eq!(outcome.notice(), "Compressed (provider).");

    let event = CompactionEventFact::new(
        CompactionEventKind::Deferred,
        "local",
        "prepared",
        None,
        None,
        10.0,
    )?;
    assert_eq!(event.before_tokens, None);
    assert_eq!(event.after_tokens, None);
    assert_eq!(event.status_kind(), CompactionStatusKind::Compacted);
    assert_eq!(event.status_update("Deferred")?.text, "Deferred");
    assert!(event.status_update("  ").is_err());

    let snapshot = ContextSnapshotFact::new(None, None, None, None, "local");
    assert_eq!(snapshot.prompt_tokens, None);
    assert_eq!(snapshot.context_window, None);
    assert_eq!(snapshot.threshold_tokens, None);
    assert_eq!(snapshot.compression_count, None);
    assert_eq!(snapshot.usage_ratio, None);
    Ok(())
}

#[test]
fn outcome_notices_are_computed_from_live_fields() {
    let mut outcome = CompactionOutcomeFact::new(
        CompactionOutcomeKind::Committed,
        "",
        Some("unknown".to_owned()),
        Some(TriggerClass::Auto),
        Some(120),
        Some(70),
        Some(1),
    );
    let first = outcome.notice();
    assert_eq!(first, "Compressed (auto): ~120 -> ~70 tokens.");

    outcome.after_tokens = Some(0);
    outcome.before_tokens = None;
    outcome.compression_count = None;
    let second = outcome.notice();
    assert_ne!(first, second);
    assert_eq!(second, "Compressed (auto).");
    assert!(!second.contains("~0"));

    let deferred = CompactionOutcomeFact::new(
        CompactionOutcomeKind::Deferred,
        "prepared pass running",
        None,
        None,
        None,
        None,
        None,
    );
    assert!(!deferred.is_error());
    assert!(deferred.notice().contains("not a failure"));
    let transient = CompactionOutcomeFact::new(
        CompactionOutcomeKind::FailedTransient,
        "timeout",
        None,
        None,
        Some(50),
        Some(20),
        None,
    );
    assert!(transient.is_error());
    assert!(transient.notice().contains("Retry with /compress"));
}

#[test]
fn persisted_compaction_state_is_typed_and_validated() -> TestResult {
    let raw = json!({
        "guard": {
            "summary_failure_cooldown_until": 12.5,
            "structural_no_op_backoff_until": 0.0,
            "ineffective_count": 2,
            "anti_thrash_recovery_deadline": 20.0,
            "anti_thrash_recovery_seconds": 600.0,
            "refill_tripped": false
        },
        "last_prompt_tokens": 8_000,
        "compaction_count": 3
    })
    .to_string();
    let state = PersistedCompactionState::from_json(&raw)?;
    let session = state.recover(policy(16_000, 8_000))?;
    assert_eq!(session.last_prompt_tokens, 8_000);
    assert_eq!(session.compaction_count, 3);
    assert_eq!(session.guard_snapshot.ineffective_count, 2);

    let unmeasured =
        PersistedCompactionState::capture(&CompactionSession::new(policy(16_000, 8_000)));
    assert_eq!(unmeasured.last_prompt_tokens, None);
    assert_eq!(unmeasured.compaction_count, None);
    let recaptured = PersistedCompactionState::capture(&unmeasured.recover(policy(16_000, 8_000))?);
    assert_eq!(recaptured.last_prompt_tokens, None);
    assert_eq!(recaptured.compaction_count, None);

    let negative = raw.replace("600.0", "-1.0");
    assert!(PersistedCompactionState::from_json(&negative).is_err());
    let wrong_type = raw.replace("8000", "\"not-a-count\"");
    assert!(PersistedCompactionState::from_json(&wrong_type).is_err());
    Ok(())
}

#[test]
fn corrupt_webhook_admission_row_is_skipped_during_recovery() {
    let corrupt = StoredLostTurnAdmissionRow {
        session_id: "webhook-session".to_owned(),
        admission_id: "corrupt".to_owned(),
        text: "payload".to_owned(),
        state: "{not-json-or-a-known-state".to_owned(),
        created_at: 1,
        updated_at: 1,
    };
    assert_eq!(corrupt.into_recovery_record(), None);

    let valid = StoredLostTurnAdmissionRow {
        session_id: "webhook-session".to_owned(),
        admission_id: "valid".to_owned(),
        text: "still recovered".to_owned(),
        state: "queued".to_owned(),
        created_at: 2,
        updated_at: 2,
    };
    let recovered = valid.into_recovery_record();
    assert_eq!(
        recovered.as_ref().map(|row| row.admission_id.as_str()),
        Some("valid")
    );
    assert_eq!(
        recovered.map(|row| row.state),
        Some(LostTurnAdmissionState::Queued)
    );
}

#[test]
fn spans_are_contiguous_and_frozen_rows_are_restored() {
    let first = CompactionSpan::new(0, 2, 5);
    let second = CompactionSpan::new(2, 5, 5);
    let spans = [first, second];
    let spans = spans.into_iter().flatten().collect::<Vec<_>>();
    assert!(CompactionSpan::is_contiguous(&spans, 5));
    assert_eq!(CompactionSpan::new(3, 3, 5), None);
    let overlap = [first, CompactionSpan::new(1, 3, 5)];
    let overlap = overlap.into_iter().flatten().collect::<Vec<_>>();
    assert!(!CompactionSpan::is_contiguous(&overlap, 5));

    let original = vec![
        Message::system("system"),
        Message::user("protected"),
        Message::assistant("rewritten", None, Vec::new()),
    ];
    let mut rewritten = original.clone();
    rewritten[1].content = "stub".to_owned();
    let restored = restore_frozen_rows(&original, &rewritten, &[0..2]);
    assert_eq!(restored.restored, 1);
    assert_eq!(restored.messages, original);
}

#[test]
fn summary_inputs_and_outputs_share_hard_budgets() {
    let input = bound_summary_input(&"p".repeat(100), &"t".repeat(100), 100);
    assert_eq!(input.previous.chars().count(), 50);
    assert_eq!(input.turns.chars().count(), 50);
    assert_eq!(
        input.previous.chars().count() + input.turns.chars().count(),
        100
    );

    let output = bound_summary_output(&"x".repeat(20_000), 10);
    assert_eq!(summary_output_cap(10), 8_000);
    assert!(output.chars().count() <= 8_000);
    assert!(output.contains("truncated"));
}

#[test]
fn only_compaction_authored_tool_rows_are_merge_carriers() {
    let quoted = Message::tool_result("call", "read", "[CONTEXT SUMMARY]: quoted output");
    assert!(!is_summary_carrier(&quoted));

    let merge = Message::tool_result(
        "call",
        "read",
        "[PRIOR CONTEXT \u{2014} for reference only; not a new message]\n\
         old task\n\
         [END OF PRIOR CONTEXT \u{2014} COMPACTION SUMMARY BELOW]\n\
         <compressed_context>summary</compressed_context>",
    );
    assert!(is_summary_carrier(&merge));
}

#[test]
fn repeated_tool_ids_pair_with_the_nearest_preceding_call() {
    let messages = vec![
        assistant_call("reused", "old_tool", "old"),
        Message::tool_result("reused", "old_tool", "first"),
        assistant_call("reused", "new_tool", "new"),
        Message::tool_result("reused", "new_tool", "second"),
    ];
    let calls = nearest_tool_calls(&messages);
    assert_eq!(
        calls
            .get(1)
            .and_then(Option::as_ref)
            .map(|call| call.name.as_str()),
        Some("old_tool")
    );
    assert_eq!(
        calls
            .get(3)
            .and_then(Option::as_ref)
            .map(|call| call.name.as_str()),
        Some("new_tool")
    );
    assert_eq!(
        calls
            .get(3)
            .and_then(Option::as_ref)
            .and_then(|call| call.arguments.get("command"))
            .and_then(serde_json::Value::as_str),
        Some("new")
    );
}

#[test]
fn archive_retention_keeps_newest_paths_and_never_restacks_lists() {
    let ordered = ordered_archive_refs([
        "old".to_owned(),
        "middle".to_owned(),
        "old".to_owned(),
        "new".to_owned(),
    ]);
    assert_eq!(ordered, ["middle", "old", "new"]);
    let missing = missing_archive_refs(ordered, ["old".to_owned()]);
    assert_eq!(missing, ["middle", "new"]);

    let mut paths = (0..200)
        .map(|index| format!("cache/pruned/path-{index:03}-{}", "x".repeat(80)))
        .collect::<Vec<_>>();
    paths.push("cache/pruned/newest-survives".to_owned());
    let rendered = bounded_archive_list(&paths);
    assert!(rendered.len() <= hermes_agent::ARCHIVE_LIST_MAX_CHARS);
    assert!(rendered.contains("newest-survives"));
    assert!(!rendered.contains("path-000"));
    assert!(rendered.contains("older archive(s) omitted"));
    assert_eq!(rendered.matches("## Archived Tool Results").count(), 1);
    let restacked = format!("summary before\n\n{rendered}");
    assert!(!strip_archive_list(&restacked).contains("## Archived Tool Results"));
    let with_following = format!(
        "summary before\n\n{}\n- cache/pruned/old\n## Next Section\nbody",
        hermes_agent::ARCHIVE_LIST_HEADING
    );
    assert_eq!(
        strip_archive_list(&with_following),
        "summary before\n\n## Next Section\nbody"
    );
}

#[test]
fn protected_head_and_signed_replay_rows_stay_verbatim() -> TestResult {
    let mut messages = vec![
        Message::system("system"),
        Message::user("tail"),
        assistant_call("head-call", "head_tool", "head"),
        Message::tool_result("head-call", "head_tool", "h".repeat(500)),
        Message::user("signed turn"),
        assistant_call("signed-call", "signed_tool", "signed"),
        Message::tool_result("signed-call", "signed_tool", "s".repeat(500)),
    ];
    messages[5].display_metadata = Some(serde_json::Map::from_iter([(
        "reasoning_details".to_owned(),
        json!([{"type": "thinking", "signature": "signed"}]),
    )]));

    let protected = compressor().prune_old_tool_results(&messages, 0, 32, None)?;
    assert_eq!(protected.messages[3].content, "h".repeat(500));
    assert_eq!(protected.messages[6].content, "s".repeat(500));

    let public = prune_old_tool_results(&messages, 0, 32, None)?;
    assert!(public.messages[3].content.len() < 500);
    assert_eq!(public.messages[6].content, "s".repeat(500));
    Ok(())
}

#[test]
fn route_plan_preserves_unset_trigger_and_adopts_over_window_trigger() -> TestResult {
    let unset = resolve_route_compaction_plan(
        &policy(1_000, 0),
        &RouteCompactionFacts {
            prepare_ahead: true,
            ..RouteCompactionFacts::default()
        },
    );
    assert_eq!(unset.threshold_tokens(), None);
    assert_eq!(unset.target_tokens(), None);
    assert!(!unset.should_fire(usize::MAX));
    assert!(unset.prepared_enabled());

    let over_window =
        resolve_route_compaction_plan(&policy(1_000, 5_000), &RouteCompactionFacts::default());
    assert_eq!(over_window.threshold_tokens(), Some(1_000));
    assert_eq!(over_window.strategy(), CompactionStrategy::Local);
    assert_eq!(over_window.adopt_plan_trigger(Some(5_000)), Some(1_000));
    assert_eq!(over_window.adopt_plan_trigger(None), None);
    let adopted = over_window.adopt_over_window_policy(&policy(1_000, 5_000));
    assert_eq!(adopted.threshold, 1_000);

    let mut session = CompactionSession::new(adopted);
    assert!(!session.before_request(999, 0.0, 0.0).allow);
    assert!(session.before_request(1_000, 0.0, 0.0).allow);
    Ok(())
}

#[test]
fn protected_head_covering_a_short_transcript_stays_frozen() -> TestResult {
    let payload = "h".repeat(500);
    let messages = vec![
        Message::system("system"),
        Message::user("ask"),
        assistant_call("head-call", "head_tool", "head"),
        Message::tool_result("head-call", "head_tool", payload.clone()),
    ];
    // `protect_first_n = 3` plus the system row covers this whole transcript.
    // With no rows outside the head, the pass must still freeze the in-head
    // tool row instead of treating the head as absent.
    let report = compressor().prune_old_tool_results(&messages, 0, 8, None)?;
    assert_eq!(report.pruned_count, 0);
    assert_eq!(report.messages[3].content, payload);
    Ok(())
}

#[test]
fn iterative_compaction_retains_previous_archive_references() -> TestResult {
    let archive_ref = "cache/pruned/prior-archive-01";
    let mut prior = Message::user(format!(
        "<compressed_context>\nprior summary\n\n## Archived Tool Results\n- {archive_ref}\n</compressed_context>"
    ));
    prior.display_metadata = Some(serde_json::Map::from_iter([(
        COMPRESSED_SUMMARY_METADATA_KEY.to_owned(),
        json!(true),
    )]));
    let mut messages = vec![Message::system("system"), prior];
    for index in 0..8 {
        let detail = "history detail ".repeat(60);
        messages.push(Message::user(format!("question {index} {detail}")));
        messages.push(Message::assistant(
            format!("answer {index} {detail}"),
            None,
            Vec::new(),
        ));
    }

    let first = compressor().compress_deterministic(&messages, 1);
    assert!(first.compressed, "first pass note: {}", first.note);
    assert!(
        first.messages.iter().any(|message| message
            .content
            .contains(hermes_agent::ARCHIVE_LIST_HEADING)
            && message.content.contains(archive_ref)),
        "the first compaction must keep the prior archive reference"
    );

    let mut grown = first.messages.clone();
    for index in 0..6 {
        grown.push(Message::user(format!(
            "follow-up {index} {}",
            "more detail ".repeat(60)
        )));
        grown.push(Message::assistant("follow-up answer", None, Vec::new()));
    }
    let second = compressor().compress_deterministic(&grown, 1);
    assert!(second.compressed, "second pass note: {}", second.note);
    let retained_summary = second
        .messages
        .iter()
        .find(|message| message.content.contains(hermes_agent::ARCHIVE_LIST_HEADING));
    assert!(
        retained_summary.is_some(),
        "second compaction dropped the archive list"
    );
    let Some(retained_summary) = retained_summary else {
        return Ok(());
    };
    assert!(
        retained_summary.content.contains(archive_ref),
        "the second compaction must retain the prior archive reference"
    );
    assert_eq!(
        retained_summary
            .content
            .matches(hermes_agent::ARCHIVE_LIST_HEADING)
            .count(),
        1,
        "the restored archive section must not be stacked"
    );
    Ok(())
}

#[test]
fn archive_heading_only_strips_at_a_real_line_outside_fences() {
    let prose_and_fence = "prose mentions ## Archived Tool Results inline\n\n\
        ```markdown\n\
        ## Archived Tool Results\n\
        - cache/pruned/fenced\n\
        ```\n\n\
        ## Next Section\nbody";
    assert_eq!(strip_archive_list(prose_and_fence), prose_and_fence);

    let fenced_only = "```\n## Archived Tool Results\n- cache/pruned/fenced\n```\n";
    assert_eq!(strip_archive_list(fenced_only), fenced_only);

    assert_eq!(
        strip_archive_list("## Archived Tool Results\n- cache/pruned/real\n"),
        ""
    );
    assert_eq!(
        strip_archive_list(
            "summary before\n\n## Archived Tool Results\n- cache/pruned/real\n## Next\nbody"
        ),
        "summary before\n\n## Next\nbody"
    );
}
