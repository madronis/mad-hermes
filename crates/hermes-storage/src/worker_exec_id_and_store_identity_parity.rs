#![forbid(unsafe_code)]

//! Worker execution ID grammar and durable store identity derivations.
//!
//! Admission workers and their delegated children share one execution-ID
//! prefix, but only the root worker names an admission. Cron/local identities
//! and profile namespaces use their persisted spellings so independently
//! reopened stores derive the same keys.

use serde_json::Value;
use sha2::{Digest, Sha256};

/// Separator between a parent worker execution ID and a delegated child suffix.
pub const CHILD_SEPARATOR: &str = "/child:";
/// Prefix of the execution ID reserved by an admission's own worker.
pub const ADMISSION_WORKER_PREFIX: &str = "admission-worker:";
/// Principal used by the cron scheduler.
pub const CRON_PRINCIPAL_ID: &str = "cron-owner";
/// Prefix of a cron fire's admission request ID.
pub const CRON_REQUEST_PREFIX: &str = "cron:";

/// Build the execution ID of the worker reserved for `admission_id`.
#[must_use]
pub fn admission_worker_execution_id(admission_id: &str) -> String {
    let mut execution_id =
        String::with_capacity(ADMISSION_WORKER_PREFIX.len() + admission_id.len());
    execution_id.push_str(ADMISSION_WORKER_PREFIX);
    execution_id.push_str(admission_id);
    execution_id
}

/// Return the admission named by a root worker execution ID.
///
/// Another worker kind, an empty admission ID, or any delegated child returns
/// `None`. Descendants run under their parent's admission but were not admitted
/// themselves.
#[must_use]
pub fn admission_id_from_worker_execution_id(execution_id: &str) -> Option<&str> {
    let admission_id = execution_id.strip_prefix(ADMISSION_WORKER_PREFIX)?;
    if admission_id.is_empty() || execution_id.contains(CHILD_SEPARATOR) {
        None
    } else {
        Some(admission_id)
    }
}

/// Whether an execution ID belongs to an admission worker or any descendant.
#[must_use]
pub fn is_admission_worker_execution_family(execution_id: &str) -> bool {
    execution_id.starts_with(ADMISSION_WORKER_PREFIX)
}

/// SQL `LIKE` pattern matching an admission worker and all its descendants.
#[must_use]
pub fn admission_worker_execution_like_pattern() -> String {
    format!("{ADMISSION_WORKER_PREFIX}%")
}

/// Build the admission request ID `cron:<job>:<execution>` for one cron fire.
#[must_use]
pub fn cron_request_id(job_id: &str, execution_id: &str) -> String {
    let mut request_id =
        String::with_capacity(CRON_REQUEST_PREFIX.len() + job_id.len() + 1 + execution_id.len());
    request_id.push_str(CRON_REQUEST_PREFIX);
    request_id.push_str(job_id);
    request_id.push(':');
    request_id.push_str(execution_id);
    request_id
}

/// Split a cron request into its job and execution IDs.
///
/// Without a supplied `job_id`, exactly one colon must follow the `cron:`
/// prefix. With a supplied `job_id`, that job's full prefix disambiguates
/// colons in either component. Empty components and foreign prefixes fail.
#[must_use]
pub fn cron_run_from_request(request_id: &str, job_id: Option<&str>) -> Option<(String, String)> {
    let rest = request_id.strip_prefix(CRON_REQUEST_PREFIX)?;
    let (parsed_job, execution_id) = if let Some(expected_job) = job_id {
        let prefix = cron_request_id(expected_job, "");
        (expected_job, request_id.strip_prefix(&prefix)?)
    } else {
        if rest.matches(':').count() != 1 {
            return None;
        }
        rest.split_once(':')?
    };
    if parsed_job.is_empty() || execution_id.is_empty() {
        None
    } else {
        Some((parsed_job.to_owned(), execution_id.to_owned()))
    }
}

/// Return the job named by a legacy `cron_<job>_<date>_<time>` run session ID.
#[must_use]
pub fn legacy_cron_run_job(session_id: &str) -> Option<&str> {
    let rest = session_id.strip_prefix("cron_")?;
    let (job_and_date, time) = rest.rsplit_once('_')?;
    let (job_id, date) = job_and_date.rsplit_once('_')?;
    if job_id.is_empty()
        || date.len() != 8
        || time.len() != 6
        || !date.bytes().all(|byte| byte.is_ascii_digit())
        || !time.bytes().all(|byte| byte.is_ascii_digit())
    {
        None
    } else {
        Some(job_id)
    }
}

/// Derive a local session ID from its profile, principal, and creation request.
///
/// The preimage is the compact, ASCII-escaped JSON array used by the persisted
/// identity contract, followed by SHA-256 and the `local-` prefix.
#[must_use]
pub fn local_identity(profile_id: &str, principal_id: &str, request_id: &str) -> String {
    let mut identity = String::from("[");
    push_ascii_json_string(&mut identity, profile_id);
    identity.push(',');
    push_ascii_json_string(&mut identity, principal_id);
    identity.push(',');
    push_ascii_json_string(&mut identity, request_id);
    identity.push(']');
    format!("local-{}", sha256_hex(identity.as_bytes()))
}

/// Compute the canonical target-and-payload admission fingerprint.
///
/// Object keys are recursively sorted and non-ASCII text is retained as UTF-8
/// before hashing. Serialization failures are returned to the caller.
pub fn admission_fingerprint(
    canonical_target: &str,
    payload: &Value,
) -> Result<String, serde_json::Error> {
    let encoded = serde_json::to_string(&serde_json::json!({
        "target": canonical_target,
        "payload": payload,
    }))?;
    Ok(sha256_hex(encoded.as_bytes()))
}

/// Return half-open key bounds covering every string beginning with `prefix`.
///
/// The upper bound increments the final Unicode scalar. An empty prefix or a
/// prefix ending in the largest scalar has no finite upper bound and returns
/// `None`.
#[must_use]
pub fn prefix_range(prefix: &str) -> Option<(String, String)> {
    let mut leading = prefix.chars();
    let final_character = leading.next_back()?;
    let upper_character = char::from_u32(u32::from(final_character) + 1)?;
    let mut upper = leading.collect::<String>();
    upper.push(upper_character);
    Some((prefix.to_owned(), upper))
}

/// Return half-open request-ID bounds for one cron job.
#[must_use]
pub fn cron_request_range(job_id: &str) -> Option<(String, String)> {
    prefix_range(&cron_request_id(job_id, ""))
}

/// Decode the profile represented by a gateway session-key namespace.
#[must_use]
pub fn profile_from_session_key_namespace(namespace: &str) -> &str {
    match namespace {
        "main" => "default",
        "main~" => "main",
        other => other,
    }
}

/// Extract the profile namespace from an `agent:<namespace>:...` session key.
#[must_use]
pub fn profile_from_session_key(session_key: &str) -> Option<&str> {
    let mut parts = session_key.split(':');
    if parts.next() != Some("agent") {
        return None;
    }
    let namespace = parts.next()?;
    Some(profile_from_session_key_namespace(
        if namespace.is_empty() {
            "main"
        } else {
            namespace
        },
    ))
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    format!("{digest:x}")
}

fn push_ascii_json_string(output: &mut String, value: &str) {
    output.push('"');
    for character in value.chars() {
        match character {
            '"' => output.push_str("\\\""),
            '\\' => output.push_str("\\\\"),
            '\u{08}' => output.push_str("\\b"),
            '\u{0c}' => output.push_str("\\f"),
            '\n' => output.push_str("\\n"),
            '\r' => output.push_str("\\r"),
            '\t' => output.push_str("\\t"),
            '\u{00}'..='\u{1f}' | '\u{7f}' => {
                push_unicode_escape(output, u32::from(character));
            }
            character if character.is_ascii() => output.push(character),
            character => {
                let code = u32::from(character);
                if code <= 0xFFFF {
                    push_unicode_escape(output, code);
                } else {
                    let supplementary = code - 0x1_0000;
                    push_unicode_escape(output, 0xD800 + (supplementary >> 10));
                    push_unicode_escape(output, 0xDC00 + (supplementary & 0x3FF));
                }
            }
        }
    }
    output.push('"');
}

fn push_unicode_escape(output: &mut String, code: u32) {
    output.push_str("\\u");
    for shift in [12, 8, 4, 0] {
        if let Some(character) = char::from_digit((code >> shift) & 0xF, 16) {
            output.push(character);
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    const ADMISSION: &str = "abababababababababababababababab";
    const CHILD_SUFFIX: &str = "cdcdcdcd";

    fn fingerprint(target: &str, payload: &Value) -> String {
        match admission_fingerprint(target, payload) {
            Ok(value) => value,
            Err(error) => panic!("canonical JSON serialization failed: {error}"),
        }
    }

    #[test]
    fn admission_ids_round_trip_through_worker_execution_ids() {
        for admission_id in [
            ADMISSION,
            " ",
            "admission-worker:nested",
            "0123456789abcdef0123456789abcdef",
            "a:b",
            "é/ 9",
        ] {
            let execution_id = admission_worker_execution_id(admission_id);
            assert_eq!(execution_id, format!("admission-worker:{admission_id}"));
            assert_eq!(
                admission_id_from_worker_execution_id(&execution_id),
                Some(admission_id)
            );
        }
    }

    #[test]
    fn delegated_children_name_no_admission() {
        let root = admission_worker_execution_id(ADMISSION);
        for suffixes in [
            vec![CHILD_SUFFIX],
            vec!["first", "second"],
            vec!["", "é/ 9", "third"],
        ] {
            let child = std::iter::once(root.clone())
                .chain(suffixes.into_iter().map(str::to_owned))
                .collect::<Vec<_>>()
                .join(CHILD_SEPARATOR);
            assert_eq!(admission_id_from_worker_execution_id(&child), None);
        }
    }

    #[test]
    fn invalid_worker_execution_grammar_is_rejected() {
        let upper = admission_worker_execution_id(ADMISSION).to_uppercase();
        for execution_id in [
            "",
            " ",
            ADMISSION_WORKER_PREFIX,
            " ADMISSION_WORKER_PREFIX",
            "exec-1",
            upper.as_str(),
        ] {
            assert_eq!(admission_id_from_worker_execution_id(execution_id), None);
        }
        assert_eq!(
            admission_id_from_worker_execution_id(&format!(
                " {ADMISSION_WORKER_PREFIX}{ADMISSION}"
            )),
            None
        );
    }

    #[test]
    fn managed_turn_admission_binding_accepts_only_root_workers() {
        let root = admission_worker_execution_id(ADMISSION);
        let child = format!("{root}{CHILD_SEPARATOR}{CHILD_SUFFIX}");
        for (execution_id, expected) in [
            (root, Some(ADMISSION)),
            (child, None),
            ("exec-1".to_owned(), None),
        ] {
            assert_eq!(
                admission_id_from_worker_execution_id(&execution_id),
                expected
            );
        }
    }

    #[test]
    fn admission_family_fence_and_reset_filter_include_descendants() {
        let root = admission_worker_execution_id(ADMISSION);
        let child = format!("{root}{CHILD_SEPARATOR}{CHILD_SUFFIX}");
        for execution_id in [&root, &child] {
            assert!(is_admission_worker_execution_family(execution_id));
        }
        assert!(is_admission_worker_execution_family(
            ADMISSION_WORKER_PREFIX
        ));
        assert!(!is_admission_worker_execution_family("exec-1"));
        assert!(admission_worker_execution_like_pattern().ends_with('%'));
    }

    #[test]
    fn cron_fires_round_trip_and_other_jobs_cannot_claim_them() {
        for (job_id, execution_id) in [
            ("job", "fire"),
            ("a:b", "fire"),
            ("job", "a:b"),
            ("a:b", "c:d"),
            ("", "fire"),
            ("job", ""),
            ("é/ 9", "a_b"),
        ] {
            let request_id = cron_request_id(job_id, execution_id);
            assert_eq!(request_id, format!("cron:{job_id}:{execution_id}"));
            let expected = if job_id.is_empty() || execution_id.is_empty() {
                None
            } else {
                Some((job_id.to_owned(), execution_id.to_owned()))
            };
            assert_eq!(cron_run_from_request(&request_id, Some(job_id)), expected);
            assert_eq!(cron_run_from_request(&request_id, Some("other-job")), None);
            let unambiguous = if format!("{job_id}{execution_id}").contains(':') {
                None
            } else {
                expected.clone()
            };
            assert_eq!(cron_run_from_request(&request_id, None), unambiguous);
            let Some((low, high)) = cron_request_range(job_id) else {
                panic!("cron request prefix must have a finite range");
            };
            assert!(low <= request_id && request_id < high);
        }
    }

    #[test]
    fn malformed_cron_requests_are_rejected() {
        for request_id in ["", "exec:job:fire", "cron:job", "cron:job:", "cron::fire"] {
            assert_eq!(cron_run_from_request(request_id, None), None);
        }
        assert_eq!(
            cron_run_from_request("cron:a:b:fire", Some("a:b")),
            Some(("a:b".to_owned(), "fire".to_owned()))
        );
    }

    #[test]
    fn legacy_cron_run_ids_parse_only_the_persisted_grammar() {
        assert_eq!(
            legacy_cron_run_job("cron_nightly_20261229_123456"),
            Some("nightly")
        );
        assert_eq!(
            legacy_cron_run_job("cron_job_part_20261229_123456"),
            Some("job_part")
        );
        for session_id in [
            "cron__20261229_123456",
            "cron_job_2026129_123456",
            "cron_job_20261229_12345",
            "cron_job_2026122x_123456",
            "other_job_20261229_123456",
            "cron_job_20261229_123456_extra",
        ] {
            assert_eq!(legacy_cron_run_job(session_id), None);
        }
    }

    #[test]
    fn key_ranges_normalize_and_isolate_prefixes() {
        assert_eq!(
            prefix_range("cron:job:"),
            Some(("cron:job:".to_owned(), "cron:job;".to_owned()))
        );
        assert_eq!(prefix_range("é"), Some(("é".to_owned(), "ê".to_owned())));
        assert_eq!(prefix_range(""), None);
        assert_eq!(prefix_range("\u{10ffff}"), None);
        let outside = cron_request_id("job-a", "fire");
        let Some((low, high)) = cron_request_range("job-b") else {
            panic!("cron request prefix must have a finite range");
        };
        assert!(outside < low || outside >= high);
    }

    #[test]
    fn profile_namespaces_normalize_and_do_not_leak_between_stores() {
        assert_eq!(profile_from_session_key_namespace("main"), "default");
        assert_eq!(profile_from_session_key_namespace("main~"), "main");
        assert_eq!(profile_from_session_key_namespace("other"), "other");
        for (key, expected) in [
            ("agent:main:session", Some("default")),
            ("agent:main~:session", Some("main")),
            ("agent::session", Some("default")),
            ("agent:", Some("default")),
            ("agent:other:session", Some("other")),
            ("other:main:session", None),
            ("agent", None),
            ("", None),
        ] {
            assert_eq!(profile_from_session_key(key), expected);
        }
    }

    #[test]
    fn local_identity_is_deterministic_and_input_scoped() {
        let identity = local_identity("default", "owner", "request-1");
        assert_eq!(identity, local_identity("default", "owner", "request-1"));
        assert!(identity.starts_with("local-"));
        assert_eq!(identity.len(), 70);
        assert!(identity[6..].bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_ne!(identity, local_identity("other", "owner", "request-1"));
        assert_ne!(identity, local_identity("default", "other", "request-1"));
        assert_ne!(identity, local_identity("default", "owner", "request-2"));
        assert_eq!(
            local_identity("défaut", " propriétaire ", "demande-🙂"),
            "local-38c568210beedcdd910b9153984bb5c3d52aaa4e431a69c46562c65400bffd7c"
        );
    }

    #[test]
    fn admission_fingerprints_are_canonical_and_input_scoped() {
        let first = json!({"z": 1, "a": {"b": [true, null], "a": "é"}});
        let reordered = json!({"a": {"a": "é", "b": [true, null]}, "z": 1});
        let first_digest = fingerprint("session:main", &first);
        assert_eq!(
            first_digest,
            "29389108d1090afbf1ef052e8a0b08e91d7caccd098b71a632600dad5e1d076d"
        );
        assert_eq!(first_digest, fingerprint("session:main", &reordered));
        assert_eq!(first_digest.len(), 64);
        assert!(first_digest.bytes().all(|byte| byte.is_ascii_hexdigit()));
        assert_ne!(first_digest, fingerprint("session:other", &first));
        assert_ne!(first_digest, fingerprint("session:main", &json!({"z": 2})));
    }
}
