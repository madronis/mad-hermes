//! Signal empty web extraction results at the tool boundary.
//!
//! A provider can hand back an entry with no error and no non-whitespace body
//! for a URL it could not really read. Passing that through as a successful
//! empty page invites the model to describe contents that were never returned.
//! This module names the failure state while preserving any provider-supplied
//! error verbatim.

#![forbid(unsafe_code)]

use hermes_core::HermesResult;
use serde_json::Value;

use crate::trait_def::{Tool, ToolContext, ToolOutputClass, ToolResult};
use crate::web_tools::{WebFetchTool, mark_challenge_pages};

/// Fixed notice for an entry whose body is empty and which carries no error.
pub const EMPTY_CONTENT_ERROR: &str = "No content was extracted from this URL: the backend \
returned an empty page body without reporting an error (the page may be JS-rendered, blocked, \
paywalled, or genuinely empty). Treat the page as NOT retrieved; do not infer or describe its \
contents; try browser tools or another source.";

/// Largest compact JSON accepted after annotating a web result.
const MAX_SIGNALED_OUTPUT_BYTES: usize = 512 * 1024;

/// Whether a provider's `error` field is truthy.
///
/// Null, false, zero, and whitespace-only strings all mean "no error"; every
/// other shape keeps the provider's own error verbatim.
fn error_is_present(error: &Value) -> bool {
    match error {
        Value::Null => false,
        Value::Bool(present) => *present,
        Value::String(error) => !error.trim().is_empty(),
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

/// Name the failure when one entry has no error and no visible body.
///
/// Provider-supplied errors are kept verbatim; only a missing error is filled.
/// Returns whether the entry was changed.
pub fn signal_empty_entry(entry: &mut Value) -> bool {
    let Some(object) = entry.as_object_mut() else {
        return false;
    };
    let has_error = object.get("error").is_some_and(error_is_present);
    if has_error {
        return false;
    }
    let body = ["content", "raw_content", "text"]
        .iter()
        .filter_map(|key| object.get(*key).and_then(Value::as_str))
        .collect::<String>();
    if !body.trim().is_empty() {
        return false;
    }
    object.insert(
        "error".to_owned(),
        Value::String(EMPTY_CONTENT_ERROR.to_owned()),
    );
    if object.contains_key("ok") {
        object.insert("ok".to_owned(), Value::Bool(false));
    }
    true
}

/// Signal every empty entry in `entries`. Returns whether any entry changed.
pub fn signal_empty_content(entries: &mut [Value]) -> bool {
    let mut changed = false;
    for entry in entries {
        changed |= signal_empty_entry(entry);
    }
    changed
}

/// `web_fetch`/`web_extract` wrapper that rejects a success-shaped empty page.
#[derive(Debug, Clone, Default)]
pub struct WebExtractSignalTool {
    inner: WebFetchTool,
}

impl WebExtractSignalTool {
    /// Construct a fetcher that refuses private and local destinations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            inner: WebFetchTool::new(),
        }
    }

    /// Construct a fetcher that also permits private destinations.
    ///
    /// This is intended for loopback unit tests and explicitly trusted local tools.
    #[must_use]
    pub const fn new_allow_private() -> Self {
        Self {
            inner: WebFetchTool::new_allow_private(),
        }
    }
}

#[async_trait::async_trait]
impl Tool for WebExtractSignalTool {
    fn name(&self) -> &str {
        self.inner.name()
    }

    fn description(&self) -> &str {
        self.inner.description()
    }

    fn toolset(&self) -> &str {
        self.inner.toolset()
    }

    fn parameters_schema(&self) -> Value {
        self.inner.parameters_schema()
    }

    fn output_class(&self) -> ToolOutputClass {
        self.inner.output_class()
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let mut result = self.inner.execute(args, ctx).await?;
        annotate_result(&mut result)?;
        Ok(result)
    }
}

/// Fold the empty-body and challenge-page signals into a completed fetch result.
fn annotate_result(result: &mut ToolResult) -> HermesResult<()> {
    if !result.metadata.is_object() {
        return Ok(());
    }
    let mut changed = false;
    let mut batch_all_errors = None;
    if let Some(Value::Array(entries)) = result.metadata.get_mut("results") {
        changed = mark_challenge_pages(entries);
        changed |= signal_empty_content(entries);
        if changed {
            batch_all_errors = Some(entries.iter().all(entry_is_error));
        }
    } else if result.metadata.get("text").is_some() {
        changed = mark_challenge_pages(std::slice::from_mut(&mut result.metadata));
        changed |= signal_empty_entry(&mut result.metadata);
        if changed {
            result.is_error = true;
        }
    }
    if let Some(all_errors) = batch_all_errors {
        result.is_error = all_errors;
    }
    if changed {
        result.output = crate::bounded_compact_json(
            &result.metadata,
            MAX_SIGNALED_OUTPUT_BYTES,
            "web extract output",
        )?;
    }
    Ok(())
}

/// Whether one result entry carries an error.
fn entry_is_error(entry: &Value) -> bool {
    entry.get("error").is_some_and(error_is_present)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn an_empty_body_without_error_is_signalled() {
        let mut entries = vec![
            json!({"url": "https://example.invalid/a", "content": "", "raw_content": "", "error": null}),
            json!({"url": "https://example.invalid/b", "title": "Real page", "content": "# Hello\n\nbody text", "error": null}),
        ];
        assert!(signal_empty_content(&mut entries));
        assert_eq!(entries[0]["error"], EMPTY_CONTENT_ERROR);
        assert_eq!(entries[0]["content"], "");
        assert!(entries[1]["error"].is_null());
        assert!(
            entries[1]["content"]
                .as_str()
                .unwrap()
                .starts_with("# Hello")
        );
    }

    #[test]
    fn provider_errors_and_whitespace_only_bodies_are_handled_separately() {
        let mut entries = vec![
            json!({"url": "https://example.invalid/a", "content": "", "error": "Target responded 403 Forbidden"}),
            json!({"url": "https://example.invalid/b", "content": "   \n\t", "error": null}),
        ];
        assert!(signal_empty_content(&mut entries));
        assert_eq!(entries[0]["error"], "Target responded 403 Forbidden");
        assert_eq!(entries[1]["error"], EMPTY_CONTENT_ERROR);
    }

    #[test]
    fn falsey_error_fields_still_mean_no_error() {
        for error in [json!(null), json!(false), json!(0), json!("   ")] {
            let mut entry = json!({"content": "", "error": error});
            assert!(signal_empty_entry(&mut entry), "{entry}");
            assert_eq!(entry["error"], EMPTY_CONTENT_ERROR);
        }
        for error in [json!(true), json!(1), json!("403 Forbidden")] {
            let mut entry = json!({"content": "", "error": error});
            assert!(!signal_empty_entry(&mut entry), "{entry}");
        }
    }

    #[test]
    fn batch_entries_keep_their_ok_flag_in_step_with_the_error() {
        let mut entries = vec![json!({"url": "https://example.invalid/a", "ok": true, "text": ""})];
        assert!(signal_empty_content(&mut entries));
        assert_eq!(entries[0]["ok"], false);
        assert_eq!(entries[0]["error"], EMPTY_CONTENT_ERROR);
    }

    #[test]
    fn a_cloudflare_interstitial_is_reported_as_not_read() {
        let mut result = ToolResult {
            output: String::new(),
            is_error: false,
            metadata: json!({
                "results": [
                    {"url": "https://example.invalid/page", "title": "Just a moment...", "raw_content": "##", "content": "##"},
                    {"url": "https://example.invalid/real", "title": "Real page", "content": "# Hello\n\nbody text"}
                ]
            }),
        };
        annotate_result(&mut result).unwrap();
        assert_eq!(
            result.metadata["results"][0]["error"],
            crate::web_tools::CHALLENGE_PAGE_ERROR
        );
        assert_eq!(result.metadata["results"][0]["content"], "");
        assert_eq!(result.metadata["results"][0]["raw_content"], "");
        assert_eq!(result.metadata["results"][1]["title"], "Real page");
        assert!(result.metadata["results"][1]["error"].is_null());
        assert!(
            !result.is_error,
            "a batch with a readable entry is not an error"
        );
    }

    #[test]
    fn a_short_body_with_two_challenge_phrases_is_reported_as_not_read() {
        let mut entries = vec![json!({
            "url": "https://example.invalid/page",
            "title": "Checking your browser",
            "content": "Please wait while we perform security verification. Verifying you are human."
        })];
        assert!(crate::web_tools::mark_challenge_pages(&mut entries));
        assert_eq!(entries[0]["error"], crate::web_tools::CHALLENGE_PAGE_ERROR);
        assert_eq!(entries[0]["content"], "");
    }

    #[test]
    fn a_help_page_quoting_challenge_phrases_is_not_reported() {
        let mut entries = vec![json!({
            "url": "https://example.invalid/help",
            "title": "How to fix a challenge page",
            "content": "The phrases \"performing security verification\" and \"verifying you are human\" mean a challenge page."
        })];
        assert!(!crate::web_tools::mark_challenge_pages(&mut entries));
        assert!(entries[0]["error"].is_null());
    }

    #[test]
    fn a_long_body_that_mentions_a_challenge_is_not_reported() {
        let mut entries = vec![json!({
            "url": "https://example.invalid/page",
            "title": "Just a moment...",
            "content": format!("{}x", "y".repeat(2_001))
        })];
        assert!(!crate::web_tools::mark_challenge_pages(&mut entries));
        assert!(entries[0]["error"].is_null());
    }

    #[test]
    fn an_entry_with_a_provider_error_is_never_rewritten() {
        let mut entries = vec![json!({
            "url": "https://example.invalid/page",
            "title": "Just a moment...",
            "content": "",
            "error": "Target responded 403 Forbidden"
        })];
        assert!(!crate::web_tools::mark_challenge_pages(&mut entries));
        assert_eq!(entries[0]["error"], "Target responded 403 Forbidden");
    }
}
