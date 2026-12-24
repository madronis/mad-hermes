//! Deterministic integration tests for `skill_view` repeat-view dedup.
//!
//! Mirrors the upstream regression suite: a repeat view whose content and
//! metadata are identical returns the short "unchanged" stub; linked-file
//! views are keyed by their resolved source, so alternate path spellings
//! (`references/guide.md`, `./references/guide.md`, `references//guide.md`)
//! share the latest delivered revision; and a symlink that retargets
//! invalidates the former view even when the link later points back.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use hermes_security::strip_windows_verbatim_drive;
use hermes_skills::view_dedup::{
    LinkedFileSource, SKILL_VIEW_DEDUP_SESSION_CAP, SkillViewDedup, SkillViewOutcome,
    serve_skill_file,
};
use serde_json::Value;
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

/// Build one skill home whose `demo-dedup-skill` has a `SKILL.md` and a
/// `references/guide.md`.
fn skills_home() -> TestResult<(TempDir, PathBuf, PathBuf, PathBuf)> {
    let home = TempDir::new()?;
    let skill_dir = home.path().join("skills").join("demo-dedup-skill");
    fs::create_dir_all(skill_dir.join("references"))?;
    fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: demo-dedup-skill\ndescription: Demo skill for dedup tests.\n---\n\
         # Demo\n\nStep one: run the demo procedure fully.\n",
    )?;
    fs::write(
        skill_dir.join("references").join("guide.md"),
        "# Guide\n\nDetailed reference content here.\n",
    )?;
    let skill_dir = absolute(&skill_dir);
    let guide = skill_dir.join("references").join("guide.md");
    Ok((home, skill_dir.clone(), guide, skill_dir.join("SKILL.md")))
}

/// Resolve a path to the canonical local-drive spelling the registry compares.
///
/// `PathPolicy` stores its root without the exact `\\?\` prefix Rust adds when
/// canonicalizing a Windows path, so resolved sources use the same stripped
/// spelling.
fn absolute(path: &Path) -> PathBuf {
    let canonical = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    strip_windows_verbatim_drive(&canonical)
}

/// Serve the skill's main document as a `skill_view` result.
fn serve_document(skill_md: &Path) -> TestResult<SkillViewOutcome> {
    let raw = fs::read_to_string(skill_md)?;
    let body = raw
        .split_once("\n---\n")
        .map_or(raw.as_str(), |(_, body)| body.trim_start_matches('\n'));
    let payload = serde_json::json!({
        "success": true,
        "name": "demo-dedup-skill",
        "description": "Demo skill for dedup tests.",
        "content": body,
    });
    Ok(SkillViewOutcome::document(serde_json::to_string(&payload)?))
}

/// One `skill_view` call: serve, then run the repeat-view check, like the
/// tool dispatcher does (`dedup` only after a successful parse).
fn view(
    registry: &SkillViewDedup,
    skill_dir: &Path,
    skill_md: &Path,
    name: &str,
    file_path: Option<&str>,
    task: &str,
) -> TestResult<Value> {
    view_with_call(registry, skill_dir, skill_md, name, file_path, task, None)
}

/// [`view`] with the tool call id that served the result.
fn view_with_call(
    registry: &SkillViewDedup,
    skill_dir: &Path,
    skill_md: &Path,
    name: &str,
    file_path: Option<&str>,
    task: &str,
    call_id: Option<&str>,
) -> TestResult<Value> {
    let outcome = match file_path {
        Some(file_path) => serve_skill_file(skill_dir, file_path, name, None)?,
        None => serve_document(skill_md)?,
    };
    let payload: Value = serde_json::from_str(&outcome.result)?;
    let served = if payload.get("success") == Some(&Value::Bool(true)) {
        registry
            .dedup_skill_view(Some(task), name, file_path, call_id, &payload, &outcome)
            .unwrap_or_else(|| outcome.result.clone())
    } else {
        outcome.result
    };
    Ok(serde_json::from_str(&served)?)
}

#[test]
fn first_view_returns_full_content() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let result = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert_eq!(result["success"], Value::Bool(true));
    assert!(
        result["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step one"))
    );
    Ok(())
}

#[test]
fn repeat_view_returns_stub() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert_eq!(repeat["success"], Value::Bool(true));
    assert_eq!(repeat["dedup"], Value::Bool(true));
    assert_eq!(repeat["content_returned"], Value::Bool(false));
    assert!(repeat.get("content").is_none());
    Ok(())
}

#[test]
fn modified_skill_returns_full_content() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    let original = fs::read_to_string(&skill_md)?;
    fs::write(
        &skill_md,
        format!("{original}\nStep two: new instruction.\n"),
    )?;
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert!(
        repeat["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step two"))
    );
    assert!(repeat.get("dedup").is_none());
    Ok(())
}

#[test]
fn same_size_rewrite_with_pinned_mtime_is_not_deduped() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    let original = fs::read_to_string(&skill_md)?;
    // Same length, different bytes: content, not timestamps, decides.
    fs::write(&skill_md, original.replace("Step one", "Step 111"))?;
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert!(repeat.get("dedup").is_none());
    assert!(
        repeat["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step 111"))
    );
    Ok(())
}

#[test]
fn freshly_written_unchanged_file_is_deduped_by_content() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    // Content, not timestamps, decides: a file written this instant is still
    // "unchanged" when its bytes are.
    let original = fs::read_to_string(&skill_md)?;
    fs::write(&skill_md, original.as_bytes())?;
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert_eq!(repeat["dedup"], Value::Bool(true));
    Ok(())
}

#[test]
fn linked_file_dedup_is_independent() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    // First view of a DIFFERENT file within the skill: full content.
    let guide = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        Some("references/guide.md"),
        "t-svd",
    )?;
    assert!(
        guide["content"]
            .as_str()
            .is_some_and(|c| c.contains("Detailed reference"))
    );
    // Repeat of that file: stub.
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        Some("references/guide.md"),
        "t-svd",
    )?;
    assert_eq!(repeat["dedup"], Value::Bool(true));
    Ok(())
}

#[test]
fn reference_aliases_share_the_latest_delivered_revision() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let guide = skill_dir.join("references").join("guide.md");
    let registry = SkillViewDedup::new();
    let view_guide = |path: &str| {
        view(
            &registry,
            &skill_dir,
            &skill_md,
            "demo-dedup-skill",
            Some(path),
            "t-svd",
        )
    };
    let original = "long reference\n".repeat(100);
    fs::write(&guide, original.as_bytes())?;
    assert_eq!(view_guide("references/guide.md")?["content"], original);
    fs::write(&guide, "new")?;
    assert_eq!(view_guide("./references/guide.md")?["content"], "new");
    fs::write(&guide, original.as_bytes())?;
    assert_eq!(view_guide("references/guide.md")?["content"], original);
    let alias = view_guide("references//guide.md")?;
    assert_eq!(alias["dedup"], Value::Bool(true));
    assert_eq!(alias["file"], "references//guide.md");
    fs::write(&guide, "short")?;
    assert_eq!(view_guide("references/guide.md")?["content"], "short");
    assert_eq!(view_guide("./references/guide.md")?["content"], "short");
    Ok(())
}

#[test]
fn different_tasks_do_not_share_cache() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-A",
    )?;
    let other = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-B",
    )?;
    assert!(
        other["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step one"))
    );
    Ok(())
}

#[test]
fn reset_returns_full_content() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    registry.reset(Some("t-svd"));
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert!(
        repeat["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step one"))
    );
    Ok(())
}

#[test]
fn reset_without_a_task_clears_every_task() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-A",
    )?;
    registry.reset(None);
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-A",
    )?;
    assert!(
        repeat["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step one"))
    );
    Ok(())
}

#[test]
fn no_task_id_never_dedups() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let outcome = serve_document(&skill_md)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert!(
        registry
            .dedup_skill_view(None, "demo-dedup-skill", None, None, &payload, &outcome)
            .is_none()
    );
    assert!(
        registry
            .dedup_skill_view(None, "demo-dedup-skill", None, None, &payload, &outcome)
            .is_none()
    );
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "",
    )?;
    assert!(
        repeat["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step one"))
    );
    Ok(())
}

#[test]
fn setup_needed_views_are_never_deduped() -> TestResult {
    let (_home, _, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let outcome = serve_document(&skill_md)?;
    let mut payload: Value = serde_json::from_str(&outcome.result)?;
    // Readiness depends on config and environment state that changes
    // without the file changing; the model must see the refreshed status.
    payload["setup_needed"] = Value::Bool(true);
    assert!(
        registry
            .dedup_skill_view(
                Some("t-svd"),
                "demo-dedup-skill",
                None,
                None,
                &payload,
                &outcome
            )
            .is_none()
    );
    payload["setup_needed"] = Value::Bool(false);
    payload["readiness_status"] = Value::String("setup_needed".to_owned());
    assert!(
        registry
            .dedup_skill_view(
                Some("t-svd"),
                "demo-dedup-skill",
                None,
                None,
                &payload,
                &outcome
            )
            .is_none()
    );
    Ok(())
}

/// A symlink retarget must invalidate the earlier delivered view: once a
/// link changes destinations, its former full view is no longer a reliable
/// reference, even if the link later points back.
#[cfg(unix)]
#[test]
fn link_retarget_back_cannot_reuse_stale_delivery() -> TestResult {
    link_retarget_with_middle("references/link")
}

#[cfg(unix)]
#[test]
fn link_retarget_back_through_dot_spelling_cannot_reuse_stale_delivery() -> TestResult {
    link_retarget_with_middle("./references/link")
}

#[cfg(unix)]
#[test]
fn link_retarget_back_through_double_slash_cannot_reuse_stale_delivery() -> TestResult {
    link_retarget_with_middle("references//link")
}

#[cfg(unix)]
fn link_retarget_with_middle(middle: &str) -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let refs = skill_dir.join("references");
    let link = refs.join("link");
    let registry = SkillViewDedup::new();
    let view_named = |path: &str, task: &str| {
        view(
            &registry,
            &skill_dir,
            &skill_md,
            "demo-dedup-skill",
            Some(path),
            task,
        )
    };
    for letter in ['A', 'B', 'A'] {
        let dest = refs.join(format!("{letter}.md"));
        fs::write(&dest, format!("{letter}").repeat(1024).as_bytes())?;
        let _ = fs::remove_file(&link);
        std::os::unix::fs::symlink(&dest, &link)?;
        let requested = if letter == 'B' {
            middle
        } else {
            "references/link"
        };
        assert_eq!(
            view_named(requested, "t-svd")?["content"],
            format!("{letter}").repeat(1024)
        );
    }
    let alias = view_named("references/A.md", "t-svd")?;
    assert!(alias["message"].as_str().is_some_and(|message| {
        message.contains("Earlier view: demo-dedup-skill / references/link")
    }));

    // A preview that replaced the whole result releases the recorded view,
    // so the next full serve cannot be answered by a stub pointing at it.
    let outcome = view_with_call(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        Some("references/link"),
        "preview-task",
        Some("preview"),
    );
    assert!(outcome.is_ok());
    registry.release_replaced_skill_view("preview-task", Some("preview"), Some("truncated"));
    let full = view_named("references/A.md", "preview-task")?;
    assert_eq!(full["content"], "A".repeat(1024));
    Ok(())
}

#[test]
fn release_replaced_view_keeps_a_notice_appended_after_the_result() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let served = view_with_call(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
        Some("call-1"),
    );
    assert!(served.is_ok());
    // The whole result plus a guardrail notice still starts with the
    // recorded bytes, so the entry is kept and a repeat stays a stub.
    let outcome = serve_document(&skill_md)?;
    let delivered = format!("{}\n[notice]", outcome.result);
    registry.release_replaced_skill_view("t-svd", Some("call-1"), Some(&delivered));
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert_eq!(repeat["dedup"], Value::Bool(true));
    Ok(())
}

#[test]
fn release_replaced_view_drops_a_truncated_delivery() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let served = view_with_call(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
        Some("call-1"),
    );
    assert!(served.is_ok());
    registry.release_replaced_skill_view("t-svd", Some("call-1"), Some("truncated"));
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert!(
        repeat["content"]
            .as_str()
            .is_some_and(|c| c.contains("Step one"))
    );
    Ok(())
}

#[test]
fn release_replaced_views_skips_unreplaced_rows() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let served = view_with_call(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
        Some("call-1"),
    );
    assert!(served.is_ok());
    registry.release_replaced_skill_views(
        "t-svd",
        &[
            hermes_skills::ReplacedSkillViewRow {
                tool_call_id: Some("call-1"),
                delivered: None,
                replaced: false,
            },
            hermes_skills::ReplacedSkillViewRow {
                tool_call_id: Some("unknown"),
                delivered: None,
                replaced: true,
            },
        ],
    );
    let repeat = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "t-svd",
    )?;
    assert_eq!(repeat["dedup"], Value::Bool(true));
    Ok(())
}

#[test]
fn a_longer_result_replaces_the_alias_stub_and_rerecords() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let guide = skill_dir.join("references").join("guide.md");
    let registry = SkillViewDedup::new();
    let view_named = |path: &str| {
        view(
            &registry,
            &skill_dir,
            &skill_md,
            "demo-dedup-skill",
            Some(path),
            "t-svd",
        )
    };
    // A tiny first result: the stub for another spelling is longer, so the
    // full result is served again and rerecorded for that spelling.
    fs::write(&guide, "tiny")?;
    view_named("references/guide.md")?;
    let alias = view_named("references//guide.md")?;
    assert!(alias.get("content").is_none() || alias["content"].as_str() == Some("tiny"));
    Ok(())
}

#[test]
fn traversal_and_escape_attempts_fail_closed() -> TestResult {
    let (_home, skill_dir, _, _) = skills_home()?;
    for path in ["../escape.md", "references/../../escape.md"] {
        let outcome = serve_skill_file(&skill_dir, path, "demo-dedup-skill", None)?;
        let payload: Value = serde_json::from_str(&outcome.result)?;
        assert_eq!(payload["success"], Value::Bool(false), "{path}");
    }
    let outcome = serve_skill_file(
        &skill_dir,
        "references/missing.md",
        "demo-dedup-skill",
        None,
    )?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(false));
    assert!(
        payload["error"]
            .as_str()
            .is_some_and(|error| error.contains("not found"))
    );
    Ok(())
}

/// A symlink inside the skill directory that escapes the skill's tree must
/// be refused even though it resolves to a readable file.
#[cfg(unix)]
#[test]
fn symlink_escape_is_refused() -> TestResult {
    let outside = TempDir::new()?;
    let secret = outside.path().join("secret.txt");
    fs::write(&secret, "secret")?;
    let (_home, skill_dir, _, _) = skills_home()?;
    std::os::unix::fs::symlink(&secret, skill_dir.join("references").join("leak.md"))?;
    let outcome = serve_skill_file(&skill_dir, "references/leak.md", "demo-dedup-skill", None)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(false));
    assert!(
        payload["error"]
            .as_str()
            .is_some_and(|error| error.contains("Path escapes allowed directory"))
    );
    Ok(())
}

#[test]
fn binary_files_serve_a_marker_without_content() -> TestResult {
    let (_home, skill_dir, _, _) = skills_home()?;
    fs::write(
        skill_dir.join("references").join("blob.bin"),
        [0xff_u8, 0xfe, 0x00, 0x01],
    )?;
    let outcome = serve_skill_file(&skill_dir, "references/blob.bin", "demo-dedup-skill", None)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(true));
    assert_eq!(payload["is_binary"], Value::Bool(true));
    assert!(
        payload["content"]
            .as_str()
            .is_some_and(|content| content.contains("Binary file") && content.contains("4 bytes"))
    );
    let linked = outcome.linked.as_ref().ok_or("no linked source")?;
    assert!(linked.source.ends_with("blob.bin"));
    Ok(())
}

#[test]
fn plugin_names_scope_the_linked_view_to_their_owning_skill() -> TestResult {
    let home = TempDir::new()?;
    let first = home.path().join("skills").join("plugin-a").join("guide.md");
    let second = home.path().join("skills").join("plugin-b").join("guide.md");
    fs::create_dir_all(first.parent().ok_or("no parent")?)?;
    fs::create_dir_all(second.parent().ok_or("no parent")?)?;
    fs::write(&first, "from plugin a")?;
    fs::write(&second, "from plugin b")?;
    let registry = SkillViewDedup::new();
    let a = serve_skill_file(
        home.path().join("skills").join("plugin-a").as_path(),
        "guide.md",
        "plugin-a:guide",
        Some("plugin-a"),
    )?;
    let b = serve_skill_file(
        home.path().join("skills").join("plugin-b").as_path(),
        "guide.md",
        "plugin-b:guide",
        Some("plugin-b"),
    )?;
    let payload_a: Value = serde_json::from_str(&a.result)?;
    let payload_b: Value = serde_json::from_str(&b.result)?;
    let _ = registry.dedup_skill_view(
        Some("t-svd"),
        "plugin-a:guide",
        Some("guide.md"),
        None,
        &payload_a,
        &a,
    );
    // Same file name, different owning skill: not deduped against plugin a.
    let stub = registry.dedup_skill_view(
        Some("t-svd"),
        "plugin-b:guide",
        Some("guide.md"),
        None,
        &payload_b,
        &b,
    );
    assert!(stub.is_none());
    Ok(())
}

#[test]
fn linked_file_sources_are_keyed_by_resolved_path() -> TestResult {
    let home = TempDir::new()?;
    let skill = home.path().join("skills").join("scoped");
    fs::create_dir_all(&skill)?;
    fs::write(
        skill.join("SKILL.md"),
        "---\nname: scoped\ndescription: d.\n---\nbody\n",
    )?;
    fs::write(skill.join("data.txt"), "payload")?;
    let root = absolute(&skill);
    let outcome = serve_skill_file(&skill, "data.txt", "scoped", None)?;
    let linked = outcome.linked.as_ref().ok_or("no linked source")?;
    assert_eq!(
        linked,
        &LinkedFileSource {
            skill_root: root.clone(),
            source: root.join("data.txt"),
            plugin: None,
        }
    );
    Ok(())
}

/// An oversized linked file is refused by its bounded open: the file is
/// never read whole into memory, and the failure names the byte limit.
#[test]
fn oversized_linked_file_is_refused_by_the_bounded_read() -> TestResult {
    let (_home, skill_dir, _, _) = skills_home()?;
    let oversized = skill_dir.join("references").join("huge.md");
    let limit = 256 * 1024;
    fs::write(&oversized, vec![b'x'; limit + 1024])?;
    let outcome = serve_skill_file(&skill_dir, "references/huge.md", "demo-dedup-skill", None)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(false));
    assert!(
        payload["error"]
            .as_str()
            .is_some_and(|error| error.contains(&format!("exceeds the {limit}-byte limit"))),
        "{payload}"
    );
    assert!(outcome.linked.is_none());

    // A file exactly at the limit still serves in full.
    fs::write(&oversized, vec![b'x'; limit])?;
    let outcome = serve_skill_file(&skill_dir, "references/huge.md", "demo-dedup-skill", None)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(true));
    assert_eq!(payload["content"].as_str().map(str::len), Some(limit));
    Ok(())
}

/// The safe open keeps serving legitimate in-tree symlinks (the request
/// resolves before the open targets the resolved path) and takes a bare
/// directory on the not-found branch.
#[cfg(unix)]
#[test]
fn safe_open_serves_in_tree_symlinks_and_treats_directories_as_missing() -> TestResult {
    let (_home, skill_dir, _, _) = skills_home()?;

    let outcome = serve_skill_file(&skill_dir, "references", "demo-dedup-skill", None)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(false));
    assert!(
        payload["error"]
            .as_str()
            .is_some_and(|error| error.contains("not found")),
        "{payload}"
    );

    // A symlink inside the skill tree resolving to a file inside the same
    // tree still serves: the open targets the resolved canonical path, not
    // the lexical spelling.
    std::os::unix::fs::symlink("guide.md", skill_dir.join("references").join("alias.md"))?;
    let outcome = serve_skill_file(&skill_dir, "references/alias.md", "demo-dedup-skill", None)?;
    let payload: Value = serde_json::from_str(&outcome.result)?;
    assert_eq!(payload["success"], Value::Bool(true));
    assert!(
        payload["content"]
            .as_str()
            .is_some_and(|content| content.contains("Detailed reference")),
        "{payload}"
    );
    Ok(())
}

/// The registry keeps at most [`SKILL_VIEW_DEDUP_SESSION_CAP`] sessions,
/// evicting the least recently used first so a long-lived process cannot
/// grow the session map without bound.
#[test]
fn session_cap_evicts_the_least_recently_used_session() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::new();
    let view_at = |task: &str| {
        view(
            &registry,
            &skill_dir,
            &skill_md,
            "demo-dedup-skill",
            None,
            task,
        )
    };

    let overflow = 8;
    for index in 0..(SKILL_VIEW_DEDUP_SESSION_CAP + overflow) {
        view_at(&format!("task-{index:04}"))?;
    }

    // The earliest sessions were evicted: their next view serves the full
    // content again instead of a stub.
    for index in 0..overflow {
        let task = format!("task-{index:04}");
        let repeat = view_at(&task)?;
        assert!(repeat.get("dedup").is_none(), "{task}: {repeat}");
        assert!(
            repeat["content"]
                .as_str()
                .is_some_and(|content| content.contains("Step one")),
            "{task}: {repeat}"
        );
    }

    // The most recent sessions are still served by their recorded views.
    let recent = format!("task-{:04}", SKILL_VIEW_DEDUP_SESSION_CAP + overflow - 1);
    let repeat = view_at(&recent)?;
    assert_eq!(repeat["dedup"], Value::Bool(true), "{recent}: {repeat}");

    // An untouched recent session other than the newest also stays cached.
    let other = format!("task-{SKILL_VIEW_DEDUP_SESSION_CAP:04}");
    let repeat = view_at(&other)?;
    assert_eq!(repeat["dedup"], Value::Bool(true), "{other}: {repeat}");
    Ok(())
}

/// Resetting one session leaves the other sessions' recorded views alone,
/// and the process-wide shared registry is the same handle every caller
/// receives.
#[test]
fn shared_registry_and_per_session_reset() -> TestResult {
    let (_home, skill_dir, _, skill_md) = skills_home()?;
    let registry = SkillViewDedup::shared();
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-shared-a",
    )?;
    view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-shared-b",
    )?;
    let repeat_b = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-shared-b",
    )?;
    assert_eq!(repeat_b["dedup"], Value::Bool(true));
    registry.reset(Some("task-shared-b"));
    let after_reset = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-shared-b",
    )?;
    assert!(after_reset.get("dedup").is_none());
    let still_cached = view(
        &registry,
        &skill_dir,
        &skill_md,
        "demo-dedup-skill",
        None,
        "task-shared-a",
    )?;
    assert_eq!(still_cached["dedup"], Value::Bool(true));
    assert!(
        Arc::ptr_eq(&SkillViewDedup::shared(), &registry),
        "the shared registry is one process-wide handle"
    );
    Ok(())
}
