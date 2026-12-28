#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Grounded refusal tests for `patch_file` anchors.
//!
//! A missing token or numeric record must fail loudly instead of rewriting a
//! similar line, while exact and whitespace-normalized single-line patches
//! still apply through the real tool interface.

use std::path::Path;
use std::sync::Arc;

use hermes_core::{HermesHome, HermesResult, SecretScope, SessionId};
use hermes_skills::SkillManager;
use hermes_storage::StateStore;
use hermes_terminal::{BackgroundProcessRegistry, LocalTerminal, TerminalBackend};
use hermes_tools::trait_def::{Tool, ToolContext};
use hermes_tools::{PatchFileTool, ToolResult};
use serde_json::json;
use tempfile::TempDir;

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
        bg_processes: Arc::new(BackgroundProcessRegistry::new(root.to_path_buf())),
        session_id: SessionId::generate(),
        secrets: Arc::new(SecretScope::default()),
        delegation_depth: 0,
        max_delegation_depth: 2,
        subagent_runner: None,
        secret_prompt_run: hermes_skills::SecretPromptRun::default(),
        secret_capture: None,
    }
}

async fn patch(
    ctx: &ToolContext,
    path: &str,
    old_text: &str,
    new_text: &str,
) -> HermesResult<ToolResult> {
    PatchFileTool::new()
        .execute(
            json!({
                "path": path,
                "old_text": old_text,
                "new_text": new_text,
            }),
            ctx,
        )
        .await
}

fn read(path: &Path) -> String {
    std::fs::read_to_string(path).unwrap()
}

#[tokio::test]
async fn single_line_wrong_token_anchor_fails_loud_with_any_line_ending() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let path = directory.path().join("wrong-token.txt");
    let original = "def f(v):\n    return value.strip()\n";
    std::fs::write(&path, original).unwrap();

    for old_text in [
        "    return value.trim()",
        "    return value.trim()\n",
        "    return value.trim()\r\n",
    ] {
        let error = patch(
            &ctx,
            "wrong-token.txt",
            old_text,
            "    return value.fixed()",
        )
        .await
        .unwrap_err();
        assert!(
            error.to_string().contains("not found"),
            "{old_text:?}: {error}"
        );
        assert_eq!(read(&path), original, "{old_text:?} changed the file");
    }
}

#[tokio::test]
async fn numeric_record_mismatch_fails_loud_without_a_similar_row_rewrite() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let path = directory.path().join("records.txt");
    let original = "rate = 200\n| 2025 | 200 |\n";
    std::fs::write(&path, original).unwrap();

    for (old_text, new_text) in [
        ("rate = 100", "rate = 300"),
        ("rate = 100\n", "rate = 300\n"),
        ("| 2025 | 100 |", "| 2025 | 300 |"),
        ("| 2025 | 100 |\n", "| 2025 | 300 |\n"),
        ("| 2025 | 100 |\r\n", "| 2025 | 300 |\r\n"),
    ] {
        let error = patch(&ctx, "records.txt", old_text, new_text)
            .await
            .unwrap_err();
        assert!(
            error.to_string().contains("not found"),
            "{old_text:?}: {error}"
        );
        assert_eq!(read(&path), original, "{old_text:?} changed the file");
    }
}

#[tokio::test]
async fn exact_single_line_patch_still_applies() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());
    let path = directory.path().join("exact.txt");
    std::fs::write(&path, "def f(v):\n    return value.strip()\n").unwrap();

    let result = patch(
        &ctx,
        "exact.txt",
        "    return value.strip()",
        "    return value.fixed()",
    )
    .await
    .unwrap();

    assert_eq!(result.metadata["replacements"], 1);
    assert_eq!(result.metadata["fuzzy"], false);
    assert_eq!(read(&path), "def f(v):\n    return value.fixed()\n");
}

#[tokio::test]
async fn indentation_and_trailing_whitespace_normalized_patches_still_apply() {
    let directory = TempDir::new().unwrap();
    let ctx = context(directory.path());

    let indented = directory.path().join("indented.txt");
    std::fs::write(&indented, "if ready:\n    send()   \n").unwrap();
    let result = patch(&ctx, "indented.txt", "send()\t", "prepare()")
        .await
        .unwrap();
    assert_eq!(result.metadata["replacements"], 1);
    assert_eq!(result.metadata["fuzzy"], true);
    assert_eq!(read(&indented), "if ready:\n    prepare()\n");

    let spaced = directory.path().join("trailing.txt");
    std::fs::write(&spaced, "    let total = 1;   \n").unwrap();
    let result = patch(
        &ctx,
        "trailing.txt",
        "    let total = 1;\t",
        "    let total = 2;",
    )
    .await
    .unwrap();
    assert_eq!(result.metadata["replacements"], 1);
    assert_eq!(result.metadata["fuzzy"], true);
    assert_eq!(read(&spaced), "    let total = 2;\n");
}
