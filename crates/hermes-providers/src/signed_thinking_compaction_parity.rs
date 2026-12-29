#![forbid(unsafe_code)]
//! Retire signed thinking at every committed compaction boundary.
//!
//! A signature authenticates the complete request prefix. Compaction replaces
//! that prefix, including when a plugin engine or a verbatim tail supplies the
//! kept rows. The retirement set is therefore independent of the route that
//! compacted. Suppression remains specific to the route rebuilding the request.

use std::collections::BTreeSet;

use hermes_security::Redactor;
use serde_json::Value;

const CARRIERS: [&str; 3] = [
    "reasoning_details",
    "anthropic_content_blocks",
    "_anthropic_content_blocks",
];

/// Mirror carriers in `assistant_replay_carrier` precedence order (`_anthropic_content_blocks` is excluded).
const MIRROR_CARRIERS: [&str; 2] = ["anthropic_content_blocks", "reasoning_details"];

/// Provider replay policy for a newly built request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayRoute {
    /// Anthropic Messages or another route enforcing signed thinking replay.
    Signed,
    /// Chat-completions replay with sealed reasoning details.
    ChatCompletions,
    /// A route whose replay is not governed by this retirement set.
    Unsigned,
}

/// Result of removing refused chat-completions reasoning details.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RejectedDetailsOutcome {
    /// Number of messages whose `reasoning_details` member was removed.
    pub removed: usize,
    /// Sorted union to persist, absent when no sealed details were retired.
    pub persist: Option<Vec<String>>,
}

/// Restore a stored fingerprint list, ignoring malformed and empty entries.
#[must_use]
pub fn stored_thinking_fingerprints(raw: Option<&Value>) -> BTreeSet<String> {
    raw.and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .collect()
}

/// Fingerprint every signed block in the rows kept by a committed compaction.
#[must_use]
pub fn thinking_retired_by_compaction(kept: &[Value]) -> BTreeSet<String> {
    let mut retired = BTreeSet::new();
    for message in kept {
        for carrier in CARRIERS {
            if let Some(blocks) = message.get(carrier).and_then(Value::as_array) {
                retired.extend(blocks.iter().filter_map(signed_fingerprint));
            }
        }
    }
    retired
}

/// Merge the latest stored set into a client's cache without erasing either.
pub fn session_rejected_thinking(cached: &mut BTreeSet<String>, stored: Option<&Value>) {
    cached.extend(stored_thinking_fingerprints(stored));
}

/// Retire kept signed blocks at an in-session committed compaction boundary.
///
/// The returned sorted union is the optional persistence write. The cache is
/// updated even when the caller has persistence disabled. No committed rows
/// means no merge and no write.
pub fn retire_thinking_at_compaction(
    cached: &mut BTreeSet<String>,
    stored: Option<&Value>,
    kept: &[Value],
) -> Option<Vec<String>> {
    let current = thinking_retired_by_compaction(kept);
    if current.is_empty() {
        return None;
    }
    session_rejected_thinking(cached, stored);
    cached.extend(current);
    Some(cached.iter().cloned().collect())
}

/// Build the gateway `/compress` receipt's atomic retirement patch.
///
/// The union preserves concurrent rejections already stored on the receipt's
/// connection. An empty retirement produces no patch, so a commit that retires
/// nothing leaves the stored value untouched. Repeating this pure computation
/// yields the same idempotent receipt data.
#[must_use]
pub fn gateway_compress_retirement_patch(
    stored: Option<&Value>,
    kept: &[Value],
) -> Option<Vec<String>> {
    let current = thinking_retired_by_compaction(kept);
    if current.is_empty() {
        return None;
    }
    let mut merged = stored_thinking_fingerprints(stored);
    merged.extend(current);
    Some(merged.into_iter().collect())
}

/// Suppress retired thinking from a mutable copy of the next request.
///
/// Canonical history is not modified. Signed Anthropic Messages routes (`native`,
/// `minimax`) remove only matching signed blocks; routes without signed replay
/// tracking (such as Bedrock Converse or unsigned providers) remain byte-for-byte
/// unchanged. Chat-completions removes the complete details list only when one
/// of its sealed entries matches.
pub fn apply_rejected_thinking_suppression(
    messages: &mut [Value],
    cached: &mut BTreeSet<String>,
    stored: Option<&Value>,
    route: ReplayRoute,
) -> usize {
    if route == ReplayRoute::Unsigned
        || (route == ReplayRoute::ChatCompletions && !messages.iter().any(has_sealed_details))
    {
        return 0;
    }
    session_rejected_thinking(cached, stored);
    if cached.is_empty() {
        return 0;
    }
    match route {
        ReplayRoute::Signed => messages
            .iter_mut()
            .map(|message| strip_signed_thinking(message, cached))
            .sum(),
        ReplayRoute::ChatCompletions => strip_chat_details(messages, cached),
        ReplayRoute::Unsigned => 0,
    }
}

/// Drop refused details and remember their sealed entries for later requests.
pub fn drop_rejected_details(
    messages: &mut [Value],
    cached: &mut BTreeSet<String>,
    stored: Option<&Value>,
    chat_completions: bool,
) -> RejectedDetailsOutcome {
    let persist = if chat_completions {
        let current: BTreeSet<String> = messages.iter().flat_map(sealed_details).collect();
        if current.is_empty() {
            None
        } else {
            session_rejected_thinking(cached, stored);
            cached.extend(current);
            Some(cached.iter().cloned().collect())
        }
    } else {
        None
    };
    let removed = messages
        .iter_mut()
        .filter_map(Value::as_object_mut)
        .filter_map(|message| {
            message
                .remove("reasoning_details")
                .filter(|value| !value.is_null())
        })
        .count();
    RejectedDetailsOutcome { removed, persist }
}

fn signed_fingerprint(block: &Value) -> Option<String> {
    let block = block.as_object()?;
    let kind = block.get("type")?.as_str()?;
    let key = match kind {
        "thinking" => "signature",
        "redacted_thinking" => "data",
        _ => return None,
    };
    let value = block.get(key)?;
    let payload = match value {
        Value::Null => return None,
        Value::String(text) if text.is_empty() => return None,
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    Some(fingerprint(kind, &payload))
}

fn sealed_details(message: &Value) -> BTreeSet<String> {
    message
        .get("reasoning_details")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|detail| {
            let detail = detail.as_object()?;
            let value = detail
                .get("data")
                .filter(|value| json_truthy(value))
                .or_else(|| detail.get("signature").filter(|value| json_truthy(value)))?;
            let payload = value
                .as_str()
                .map_or_else(|| value.to_string(), str::to_owned);
            Some(fingerprint("chat", &payload))
        })
        .collect()
}

fn has_sealed_details(message: &Value) -> bool {
    !sealed_details(message).is_empty()
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Number(number) => number.as_f64().is_none_or(|number| number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
        Value::Bool(true) => true,
    }
}

fn strip_rejected_details(message: &Value, rejected: &BTreeSet<String>) -> usize {
    usize::from(!sealed_details(message).is_disjoint(rejected))
}

fn strip_signed_thinking(message: &mut Value, rejected: &BTreeSet<String>) -> usize {
    let mirror = mirrored_readable_thinking(message);
    let Some(object) = message.as_object_mut() else {
        return 0;
    };
    let mut removed = 0_usize;
    for carrier in CARRIERS {
        let Some(blocks) = object.get(carrier).and_then(Value::as_array).cloned() else {
            continue;
        };
        let mut kept = Vec::with_capacity(blocks.len());
        for block in blocks {
            if signed_fingerprint(&block).is_some_and(|value| rejected.contains(&value)) {
                removed = removed.saturating_add(1);
            } else {
                kept.push(block);
            }
        }
        if kept.is_empty() {
            object.remove(carrier);
        } else {
            object.insert(carrier.to_owned(), Value::Array(kept));
        }
    }
    if removed > 0
        && let Some(mirror) = mirror
    {
        let redacted = Redactor::redact_text(&mirror, None);
        for key in ["reasoning", "reasoning_content"] {
            if object
                .get(key)
                .and_then(Value::as_str)
                .is_some_and(|value| value == mirror.as_str() || value == redacted.as_str())
            {
                object.remove(key);
            }
        }
    }
    removed
}

fn mirrored_readable_thinking(message: &Value) -> Option<String> {
    if message.get("role").and_then(Value::as_str) != Some("assistant") {
        return None;
    }
    if message
        .get("reasoning_minted_outside_claude")
        .and_then(Value::as_bool)
        == Some(true)
    {
        return None;
    }
    for carrier in MIRROR_CARRIERS {
        let Some(blocks) = message.get(carrier).and_then(Value::as_array) else {
            continue;
        };
        let has_preserved = blocks.iter().filter_map(Value::as_object).any(|block| {
            matches!(
                block.get("type").and_then(Value::as_str),
                Some("thinking" | "redacted_thinking")
            )
        });
        if !has_preserved {
            continue;
        }
        let readable: Vec<&str> = blocks
            .iter()
            .filter_map(Value::as_object)
            .filter(|block| block.get("type").and_then(Value::as_str) == Some("thinking"))
            .filter_map(|block| block.get("thinking").and_then(Value::as_str))
            .filter(|thinking| !thinking.is_empty())
            .collect();
        return (!readable.is_empty()).then(|| readable.join("\n\n"));
    }
    None
}

fn strip_chat_details(messages: &mut [Value], rejected: &BTreeSet<String>) -> usize {
    let mut removed = 0_usize;
    for message in messages {
        if strip_rejected_details(message, rejected) == 1
            && let Some(object) = message.as_object_mut()
        {
            object.remove("reasoning_details");
            removed = removed.saturating_add(1);
        }
    }
    removed
}

fn fingerprint(kind: &str, payload: &str) -> String {
    sha256(format!("{kind}\0{payload}").as_bytes())
}

fn sha256(input: &[u8]) -> String {
    Redactor::sha256_hex(input)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::{Value, json};

    use super::*;

    fn assistant(index: usize) -> Value {
        let signature = format!("sig-{index}");
        if index.is_multiple_of(3) {
            json!({"role": "assistant", "content": format!("reply {index}"), "reasoning_details": [
                {"type": "thinking", "thinking": format!("thought {index}"), "signature": signature}
            ]})
        } else if index.is_multiple_of(3 - 1) {
            json!({"role": "assistant", "content": format!("reply {index}"), "anthropic_content_blocks": [
                {"type": "thinking", "thinking": format!("thought {index}"), "signature": signature},
                {"type": "text", "text": format!("reply {index}")}
            ]})
        } else {
            json!({"role": "assistant", "content": format!("reply {index}"), "_anthropic_content_blocks": [
                {"type": "redacted_thinking", "data": signature},
                {"type": "text", "text": format!("reply {index}")}
            ]})
        }
    }

    fn turns(count: usize, start: usize) -> Vec<Value> {
        (start..start.saturating_add(count))
            .flat_map(|index| {
                [
                    json!({"role": "user", "content": format!("question {index}")}),
                    assistant(index),
                ]
            })
            .collect()
    }

    fn compressed(rows: &[Value], keep: usize) -> Vec<Value> {
        let mut result = vec![json!({"role": "user", "content": "[Summary] earlier turns"})];
        result.extend(rows[rows.len().saturating_sub(keep)..].iter().cloned());
        result
    }

    fn opaques(rows: &[Value]) -> Vec<String> {
        rows.iter()
            .flat_map(|row| CARRIERS.iter().filter_map(move |key| row.get(*key)))
            .filter_map(Value::as_array)
            .flatten()
            .filter_map(Value::as_object)
            .filter_map(|block| match block.get("type")?.as_str()? {
                "thinking" => block.get("signature"),
                "redacted_thinking" => block.get("data"),
                _ => None,
            })
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect()
    }

    fn wire_opaques(
        rows: &[Value],
        cached: &mut BTreeSet<String>,
        stored: Option<&Value>,
        route: ReplayRoute,
    ) -> Vec<String> {
        let mut wire = rows.to_vec();
        apply_rejected_thinking_suppression(&mut wire, cached, stored, route);
        opaques(&wire)
    }

    fn persisted(patch: Option<Vec<String>>) -> Option<Value> {
        patch.map(|values| json!(values))
    }

    #[test]
    fn next_request_replays_only_blocks_produced_after_the_boundary() {
        for (before, after) in [(8, 0), (10, 2), (14, 3)] {
            let old = turns(before, 0);
            let kept = compressed(&old, 4);
            let new = turns(after, 100);
            let mut cached = BTreeSet::new();
            let patch = retire_thinking_at_compaction(&mut cached, None, &kept);
            assert_eq!(
                patch.as_ref().map(Vec::len),
                Some(thinking_retired_by_compaction(&kept).len())
            );
            let stored = persisted(patch);
            let later = [kept, new.clone()].concat();
            assert_eq!(
                wire_opaques(&later, &mut cached, stored.as_ref(), ReplayRoute::Signed),
                opaques(&new)
            );
        }
    }

    #[test]
    fn retirement_survives_a_restart_on_the_same_session() {
        let old = turns(10, 0);
        let kept = compressed(&old, 6);
        let new = turns(2, 100);
        let mut compacting = BTreeSet::new();
        let stored = persisted(retire_thinking_at_compaction(&mut compacting, None, &kept));
        let later = [kept, new.clone()].concat();
        let mut resumed = BTreeSet::new();
        assert_eq!(
            wire_opaques(&later, &mut resumed, stored.as_ref(), ReplayRoute::Signed),
            opaques(&new)
        );
    }

    #[test]
    fn a_compaction_that_commits_nothing_retires_nothing() {
        let rows = turns(2, 0);
        let mut cached = BTreeSet::new();
        assert!(retire_thinking_at_compaction(&mut cached, None, &[]).is_none());
        assert_eq!(
            wire_opaques(&rows, &mut cached, None, ReplayRoute::Signed),
            opaques(&rows)
        );
    }

    #[test]
    fn plugin_and_manual_verbatim_tail_boundaries_retire_every_kept_row() {
        for persisted_write in [false, true] {
            let rows = turns(14, 0);
            let tail = turns(2, 14);
            let mut kept = compressed(&rows, 6);
            kept.extend(tail.iter().cloned());
            let mut cached = BTreeSet::new();
            let patch = retire_thinking_at_compaction(&mut cached, None, &kept);
            let stored = if persisted_write {
                persisted(patch)
            } else {
                None
            };
            assert_eq!(
                wire_opaques(&kept, &mut cached, stored.as_ref(), ReplayRoute::Signed),
                Vec::<String>::new()
            );
        }
    }

    #[test]
    fn compacting_on_an_unsigned_route_still_retires_for_a_later_signed_route() {
        let old = turns(10, 0);
        let kept = compressed(&old, 4);
        let new = turns(2, 100);
        let later = [kept.clone(), new.clone()].concat();
        let mut compacting = BTreeSet::new();
        let stored = persisted(retire_thinking_at_compaction(&mut compacting, None, &kept));
        let mut unsigned = BTreeSet::new();
        assert_eq!(
            wire_opaques(
                &later,
                &mut unsigned,
                stored.as_ref(),
                ReplayRoute::Unsigned
            ),
            opaques(&later)
        );
        let mut signed = BTreeSet::new();
        assert_eq!(
            wire_opaques(&later, &mut signed, stored.as_ref(), ReplayRoute::Signed),
            opaques(&new)
        );
    }

    #[test]
    fn gateway_compress_retires_kept_signed_thinking_on_either_route() {
        for compacting_route in [ReplayRoute::Signed, ReplayRoute::Unsigned] {
            let rows = turns(6, 0);
            let kept = compressed(&rows, 4);
            assert_ne!(opaques(&kept), Vec::<String>::new());
            let stored = persisted(gateway_compress_retirement_patch(None, &kept));
            let mut client = BTreeSet::new();
            let mut before = kept.clone();
            apply_rejected_thinking_suppression(
                &mut before,
                &mut client,
                stored.as_ref(),
                compacting_route,
            );
            if compacting_route == ReplayRoute::Signed {
                assert_eq!(opaques(&before), Vec::<String>::new());
            } else {
                assert_eq!(opaques(&before), opaques(&kept));
            }
            let mut native = BTreeSet::new();
            assert_eq!(
                wire_opaques(&kept, &mut native, stored.as_ref(), ReplayRoute::Signed),
                Vec::<String>::new()
            );
        }
    }

    #[test]
    fn a_waiting_client_merges_what_another_client_retired() {
        let old = turns(10, 0);
        let new = turns(2, 100);
        let mut waiting = BTreeSet::new();
        assert_eq!(
            wire_opaques(&old, &mut waiting, None, ReplayRoute::Signed),
            opaques(&old)
        );
        let kept = compressed(&old, 4);
        let mut compacting = BTreeSet::new();
        let stored = persisted(retire_thinking_at_compaction(&mut compacting, None, &kept));
        let later = [kept, new.clone()].concat();
        assert_eq!(
            wire_opaques(&later, &mut waiting, stored.as_ref(), ReplayRoute::Signed),
            opaques(&new)
        );
    }

    #[test]
    fn a_compaction_keeps_rejections_another_client_stored() {
        let old = turns(10, 0);
        let mut compacting = BTreeSet::new();
        assert_eq!(
            wire_opaques(&old, &mut compacting, None, ReplayRoute::Signed),
            opaques(&old)
        );
        let mut refused = vec![
            json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.encrypted", "data": "sealed-a"}]}),
            json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.encrypted", "data": "sealed-b"}]}),
        ];
        let mut other_client = BTreeSet::new();
        let rejected = drop_rejected_details(&mut refused, &mut other_client, None, true);
        assert_eq!(rejected.removed, 2);
        let stored_by_other = rejected.persist.clone().unwrap_or_default();
        let other_store = persisted(rejected.persist);
        let kept = compressed(&old, 4);
        let merged = retire_thinking_at_compaction(&mut compacting, other_store.as_ref(), &kept)
            .unwrap_or_default();
        for fingerprint in stored_by_other {
            assert!(merged.contains(&fingerprint));
        }
        assert_eq!(
            merged.len(),
            2 + thinking_retired_by_compaction(&kept).len()
        );
    }

    #[test]
    fn chat_suppression_drops_only_lists_containing_a_retired_sealed_entry() {
        let old = json!({"type": "reasoning.encrypted", "data": "sealed-a"});
        let new = json!({"type": "reasoning.encrypted", "data": "sealed-b"});
        let mut refused = vec![json!({"role": "assistant", "reasoning_details": [old]})];
        let mut cached = BTreeSet::new();
        let persisted =
            persisted(drop_rejected_details(&mut refused, &mut cached, None, true).persist);
        let mut later = vec![
            json!({"role": "assistant", "reasoning_details": [{"type": "reasoning.encrypted", "data": "sealed-a"}, new.clone()]}),
            json!({"role": "assistant", "reasoning_details": [new]}),
        ];
        assert_eq!(
            apply_rejected_thinking_suppression(
                &mut later,
                &mut BTreeSet::new(),
                persisted.as_ref(),
                ReplayRoute::ChatCompletions,
            ),
            1
        );
        assert!(later[0].get("reasoning_details").is_none());
        assert_eq!(
            later[1]["reasoning_details"].as_array().map(Vec::len),
            Some(1)
        );
    }

    #[test]
    fn compress_receipt_unions_prior_entries_and_replays_idempotently() {
        let prior_rows = vec![assistant(0), assistant(1)];
        let kept = vec![assistant(1), assistant(2)];
        let prior = thinking_retired_by_compaction(&prior_rows);
        let expected: BTreeSet<String> = prior
            .union(&thinking_retired_by_compaction(&kept))
            .cloned()
            .collect();
        let stored = json!(prior.into_iter().collect::<Vec<_>>());
        let first = gateway_compress_retirement_patch(Some(&stored), &kept).unwrap_or_default();
        assert_eq!(first, expected.into_iter().collect::<Vec<_>>());
        let committed = json!(&first);
        let retry = gateway_compress_retirement_patch(Some(&committed), &kept).unwrap_or_default();
        assert_eq!(retry, first);
        assert!(gateway_compress_retirement_patch(None, &[]).is_none());
        assert_eq!(stored_thinking_fingerprints(None), BTreeSet::new());
    }

    #[test]
    fn a_refused_compress_retires_nothing() {
        let old = turns(8, 0);
        let kept = compressed(&old, 4);
        let refused_patch = gateway_compress_retirement_patch(None, &kept);
        assert!(refused_patch.is_some());
        let stored = None;
        let mut client = BTreeSet::new();
        assert_eq!(
            wire_opaques(&old, &mut client, stored, ReplayRoute::Signed),
            opaques(&old)
        );
    }

    #[test]
    fn stored_lists_ignore_malformed_entries_and_fingerprints_use_sha256() {
        let malformed = json!(["", "sig-hash", 7, null, true, ["nested"]]);
        assert_eq!(
            stored_thinking_fingerprints(Some(&malformed)),
            BTreeSet::from(["sig-hash".to_owned()])
        );
        assert_eq!(
            sha256(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn signed_suppression_removes_matching_readable_mirrors_and_empty_carriers() {
        let rows = vec![json!({
            "role": "assistant",
            "reasoning": "thought 0",
            "reasoning_details": [{"type": "thinking", "thinking": "thought 0", "signature": "sig-0"}]
        })];
        let retired = thinking_retired_by_compaction(&rows);
        let mut wire = rows;
        let mut cached = BTreeSet::new();
        let stored = json!(retired.into_iter().collect::<Vec<_>>());
        assert_eq!(
            apply_rejected_thinking_suppression(
                &mut wire,
                &mut cached,
                Some(&stored),
                ReplayRoute::Signed,
            ),
            1
        );
        assert!(wire[0].get("reasoning_details").is_none());
        assert!(wire[0].get("reasoning").is_none());
    }

    #[test]
    fn duplicate_carrier_mirror_precedence_and_external_mint_guard() {
        let duplicate = vec![json!({
            "role": "assistant",
            "reasoning": "plan",
            "reasoning_content": "plan",
            "anthropic_content_blocks": [{"type": "thinking", "thinking": "plan", "signature": "sig-0"}],
            "reasoning_details": [{"type": "thinking", "thinking": "plan", "signature": "sig-0"}]
        })];
        let retired = thinking_retired_by_compaction(&duplicate);
        assert!(
            retired.contains("061f8025d9a84452438e574de82399e1cb85d7f804e165652e688a1b4198da33")
        );
        assert!(
            retired
                .iter()
                .all(|digest| digest.len() == 64 && digest.bytes().all(|b| b.is_ascii_hexdigit()))
        );

        let mut wire = duplicate;
        let mut cached = BTreeSet::new();
        let stored = json!(retired.into_iter().collect::<Vec<_>>());
        assert_eq!(
            apply_rejected_thinking_suppression(
                &mut wire,
                &mut cached,
                Some(&stored),
                ReplayRoute::Signed,
            ),
            2
        );
        assert!(wire[0].get("anthropic_content_blocks").is_none());
        assert!(wire[0].get("reasoning_details").is_none());
        assert!(wire[0].get("reasoning").is_none());
        assert!(wire[0].get("reasoning_content").is_none());

        let mut external = vec![json!({
            "role": "assistant",
            "reasoning": "external-plan",
            "reasoning_minted_outside_claude": true,
            "anthropic_content_blocks": [{"type": "thinking", "thinking": "external-plan", "signature": "sig-0"}]
        })];
        assert_eq!(
            apply_rejected_thinking_suppression(
                &mut external,
                &mut cached,
                Some(&stored),
                ReplayRoute::Signed,
            ),
            1
        );
        assert_eq!(
            external[0].get("reasoning").and_then(Value::as_str),
            Some("external-plan")
        );

        let mut underscore_only = vec![json!({
            "role": "assistant",
            "reasoning": "internal-plan",
            "_anthropic_content_blocks": [{"type": "thinking", "thinking": "internal-plan", "signature": "sig-0"}]
        })];
        assert_eq!(
            apply_rejected_thinking_suppression(
                &mut underscore_only,
                &mut cached,
                Some(&stored),
                ReplayRoute::Signed,
            ),
            1
        );
        assert_eq!(
            underscore_only[0].get("reasoning").and_then(Value::as_str),
            Some("internal-plan")
        );
    }

    #[test]
    fn golden_domain_fingerprints_and_null_detail_drop_count() {
        assert_eq!(
            fingerprint("thinking", "sig-0"),
            "061f8025d9a84452438e574de82399e1cb85d7f804e165652e688a1b4198da33"
        );
        assert_eq!(
            fingerprint("redacted_thinking", "sig-0"),
            "a7957d7504c96aec1ec088cbc38a9fca160df6771191621f51be5bac4b2df204"
        );
        assert_eq!(
            fingerprint("chat", "sealed-a"),
            "e7a1d74576b7c0d7882121c6464db2f4c71103ddac673992ae918b5dd64638dd"
        );
        let mut null_details = vec![json!({"role": "assistant", "reasoning_details": null})];
        let mut cached = BTreeSet::new();
        let outcome = drop_rejected_details(&mut null_details, &mut cached, None, true);
        assert_eq!(outcome.removed, 0);
        assert_eq!(outcome.persist, None);
    }
}
