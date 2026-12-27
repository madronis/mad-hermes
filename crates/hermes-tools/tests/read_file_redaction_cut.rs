#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Secret-fragment regression tests for read_file and search_files cut edges.

use std::path::Path;
use std::sync::Arc;

use hermes_core::{HermesHome, SecretScope, SessionId};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{LocalTerminal, TerminalBackend};
use hermes_tools::trait_def::{Tool, ToolContext};
use hermes_tools::{ReadFileTool, SearchFilesTool};
use serde_json::json;
use tempfile::TempDir;

const READ_LIMIT: usize = 64 * 1024;
const LINE_LIMIT: usize = 64 * 1024;

fn context(root: &Path) -> ToolContext {
    let home = HermesHome::new(root, "default").unwrap();
    let terminal: Arc<dyn TerminalBackend> = Arc::new(LocalTerminal::new(root.to_path_buf()));
    ToolContext {
        call_id: None,
        cancel_rx: None,
        workspace_root: root.to_path_buf(),
        path_policy: hermes_security::PathPolicy::new(root).unwrap(),
        approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
            mode: hermes_core::ApprovalMode::Yolo,
            ..hermes_core::ApprovalConfig::default()
        })
        .unwrap(),
        store: Arc::new(StateStore::open_in_memory().unwrap()),
        skills: Arc::new(SkillManager::new(&home, Vec::new())),
        hermes_home: home,
        terminal,
        bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
            root.to_path_buf(),
        )),
        session_id: SessionId::generate(),
        secrets: Arc::new(SecretScope::in_memory()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
        secret_prompt_run: hermes_skills::SecretPromptRun::default(),
        secret_capture: None,
    }
}

fn synthetic_cases() -> Vec<(String, String)> {
    let github = format!("ghp_{}", "Q7wE9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm");
    let openai = format!("sk-{}", "syntheticValue731Q7wE9rT2yU5iO8pA3sD6f");
    let opaque = format!("syn{}_{}", "theticOpaque", "SessionValue431Q7wE9rT2yU5");
    vec![
        (github.clone(), github),
        (openai.clone(), openai),
        (format!("api_key={opaque}"), opaque.clone()),
        (
            format!(
                "Cookie: preferences={}; sid={opaque}",
                "prefs".repeat(3_000)
            ),
            opaque,
        ),
    ]
}

fn assert_safe(output: &str, secret: &str) {
    let without_masks = output.replace("[REDACTED]", "");
    assert!(
        !without_masks.contains("[REDACTED"),
        "partial mask prefix survived: {output:?}"
    );
    assert!(
        !without_masks.contains("REDACTED]"),
        "partial mask suffix survived: {output:?}"
    );
    for start in 0..=secret.len().saturating_sub(4) {
        let fragment = &secret[start..start + 4];
        assert!(
            !without_masks.contains(fragment),
            "secret fragment {fragment:?} at byte {start} survived: {without_masks:?}"
        );
    }
}

#[tokio::test]
async fn overlong_physical_lines_leave_no_secret_or_mask_fragment() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    for (case_index, (rendered, secret)) in synthetic_cases().into_iter().enumerate() {
        for offset in 0..=secret.len() + 2 {
            let secret_offset = rendered.find(&secret).unwrap_or(0);
            let rendered_start = LINE_LIMIT + offset - 2;
            let prefix_len = rendered_start.saturating_sub(secret_offset);
            let words = "word ".repeat(prefix_len / 5 + 1);
            let payload = format!(
                "{}{rendered}{}\nlast\n",
                &words[..prefix_len],
                "tail".repeat(2_048)
            );
            let name = format!("line-{case_index}-{offset}.toml");
            std::fs::write(directory.path().join(&name), payload).unwrap();
            let result = ReadFileTool::new()
                .execute(json!({"path": name, "limit": 2}), &ctx)
                .await
                .unwrap();
            assert_eq!(result.metadata["lines_returned"], 1);
            assert_safe(&result.output, &secret);
        }
    }
}

#[tokio::test]
async fn overlong_multibyte_lines_keep_valid_utf8_and_after_context() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let secret = format!("syn{}_{}", "theticUtf8", "SessionValue731Q7wE9rT2yU5");
    let payload = format!(
        "{}éCookie: preferences=visible; sid={secret}; after-context=visible\nlast\n",
        "a".repeat(LINE_LIMIT - 1)
    );
    std::fs::write(directory.path().join("utf8-overlong.txt"), payload).unwrap();
    let result = ReadFileTool::new()
        .execute(json!({"path": "utf8-overlong.txt", "limit": 2}), &ctx)
        .await
        .unwrap();
    assert_eq!(result.metadata["lines_returned"], 1);
    let output = &result.output;
    assert!(output.len() > "1\t".len(), "{output:?}");
    assert!(!output.contains('\u{fffd}'), "{output:?}");
    assert_safe(output, &secret);
}

#[tokio::test]
async fn page_truncated_first_lines_leave_no_secret_or_mask_fragment() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    for (case_index, (rendered, secret)) in synthetic_cases().into_iter().enumerate() {
        for offset in 0..=secret.len() + 2 {
            let secret_offset = rendered.find(&secret).unwrap_or(0);
            let rendered_start = READ_LIMIT - "1\t".len() + offset - 2;
            let prefix_len = rendered_start.saturating_sub(secret_offset);
            let words = "word ".repeat(prefix_len / 5 + 1);
            let payload = format!(
                "{}{rendered}{}\nlast\n",
                &words[..prefix_len],
                "tail".repeat(1_024)
            );
            let name = format!("page-{case_index}-{offset}.toml");
            std::fs::write(directory.path().join(&name), payload).unwrap();
            let result = ReadFileTool::new()
                .execute(json!({"path": name, "limit": 1}), &ctx)
                .await
                .unwrap();
            assert_eq!(result.metadata["lines_returned"], 1);
            assert_eq!(result.metadata["output_truncated"], true);
            assert_safe(&result.output, &secret);
        }
    }
}

#[tokio::test]
async fn search_snippets_never_slice_a_redaction_mask() {
    let directory = TempDir::new().unwrap();
    let mut ctx = context(directory.path());
    let secret = format!("Q7wE{}", "9rT2yU5iO8pA3sD6fG1hJ4kL0zXcVbNm");
    let mut scope = SecretScope::in_memory();
    scope.set("SNIPPET_SECRET", &secret).unwrap();
    ctx.secrets = Arc::new(scope);
    for offset in 0..=secret.len() + 2 {
        let token_start = 2_048 + offset - 2;
        let text = format!(
            "needle {}{secret}{}\n",
            "a".repeat(token_start - "needle ".len()),
            "b".repeat(512)
        );
        std::fs::write(directory.path().join(format!("snippet-{offset}.txt")), text).unwrap();
    }
    let result = SearchFilesTool::new()
        .execute(json!({"pattern": "needle"}), &ctx)
        .await
        .unwrap();
    assert!(result.metadata["hits"].as_u64().unwrap_or(0) > 0);
    assert_safe(&result.output, &secret);
}
