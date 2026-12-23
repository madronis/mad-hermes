//! Deterministic integration tests for pending skill-write previews.
//!
//! A preview must show exactly what approval will write: a full-rewrite patch
//! (`patch` + `content`) previews as the rewrite approval applies, follow-up
//! patches fold against the staged rewrite rather than stale on-disk content,
//! and malformed rewrites or missing replacements warn *before* approval. A
//! consolidation delete waits while its destination still has a pending
//! write, and destination references resolve literal aliases before any
//! fallback without conflating explicit categories.
//!
//! Approval preflights the whole payload tree before the first mutation —
//! including a delete nested anywhere in a batch — and applies a
//! multi-operation record under snapshot and rollback, so a failed approval
//! never leaves partial writes on disk.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use hermes_core::HermesHome;
use hermes_skills::{
    PendingAction, PendingSkillOp, SkillFrontmatter, SkillGistInput, SkillManager,
    SkillPendingStore, skill_gist,
};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

const OLD: &str = "---\nname: probe\ndescription: Probe skill.\n---\n# Probe\nold body\n";
const NEW: &str = "---\nname: probe\ndescription: Probe skill.\n---\n# Probe\nNEW body\n";

fn frontmatter(name: &str, description: &str) -> SkillFrontmatter {
    SkillFrontmatter {
        name: name.to_owned(),
        description: description.to_owned(),
        ..SkillFrontmatter::default()
    }
}

fn gated_home_with_probe() -> TestResult<(TempDir, SkillManager, PathBuf)> {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let skill_dir = home.path().join("skills/custom/probe");
    fs::create_dir_all(&skill_dir)?;
    let skill_md = skill_dir.join("SKILL.md");
    fs::write(&skill_md, OLD)?;
    Ok((home, manager, skill_md))
}

fn stage_patch(
    content: Option<String>,
    old: Option<String>,
    new: Option<String>,
) -> PendingSkillOp {
    let mut op = PendingSkillOp::new(PendingAction::Patch, "probe");
    op.content = content;
    op.old_string = old;
    op.new_string = new;
    op
}

/// An explicit empty replacement is not a full rewrite: the preview warns,
/// the gist never claims a rewrite, approval refuses, and the disk stays put.
#[test]
fn explicit_empty_replacement_is_not_a_full_rewrite() -> TestResult {
    let (_home, manager, skill_md) = gated_home_with_probe()?;
    let mut store = SkillPendingStore::new();
    let id = store.stage(stage_patch(Some(NEW.to_owned()), None, Some(String::new())))?;

    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("would fail"), "{preview}");
    assert!(!preview.contains("rewrite 'probe'"), "{preview}");

    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(!outcome.success, "{outcome:?}");
    assert!(
        store.get_pending(&id).is_some(),
        "a rejected write stays pending"
    );
    assert_eq!(fs::read_to_string(&skill_md)?, OLD);
    Ok(())
}

/// Malformed rewrite content and missing replacements warn in the preview
/// before approval; approval refuses without touching the disk.
#[test]
fn preview_warns_about_rejected_patch() -> TestResult {
    let invalid = [
        stage_patch(Some("no frontmatter".to_owned()), None, None),
        stage_patch(None, Some("old body".to_owned()), None),
    ];
    for payload in invalid {
        let (_home, manager, skill_md) = gated_home_with_probe()?;
        let mut store = SkillPendingStore::new();
        let id = store.stage(payload)?;

        let preview = store
            .preview_diff(Some(&manager), &id)
            .ok_or("staged record missing")?;
        assert!(preview.contains("would fail"), "{preview}");
        assert!(!preview.contains("-old body"), "{preview}");

        let outcome = store
            .approve(&manager, &id)
            .ok_or("staged record missing")?;
        assert!(!outcome.success, "{outcome:?}");
        assert_eq!(fs::read_to_string(&skill_md)?, OLD);
    }
    Ok(())
}

/// A full-rewrite patch previews (and applies) as the rewrite it is, and a
/// follow-up patch of the same batch folds against the staged rewrite rather
/// than stale on-disk content.
#[test]
fn full_rewrite_preview_matches_what_approval_writes() -> TestResult {
    for batched in [false, true] {
        let (_home, manager, skill_md) = gated_home_with_probe()?;
        let mut store = SkillPendingStore::new();
        let rewrite = stage_patch(Some(NEW.to_owned()), None, None);
        let follow = stage_patch(
            None,
            Some("NEW body".to_owned()),
            Some("final body".to_owned()),
        );
        let id = if batched {
            store.stage(
                PendingSkillOp::new(PendingAction::Batch, "")
                    .with_operations(vec![rewrite, follow]),
            )?
        } else {
            store.stage(rewrite)?
        };
        assert!(store.get_pending(&id).is_some(), "the write must be staged");

        let preview = store
            .preview_diff(Some(&manager), &id)
            .ok_or("staged record missing")?;
        assert!(!preview.contains("would fail"), "{preview}");
        assert!(preview.contains("-old body"), "{preview}");
        assert!(preview.contains("+NEW body"), "{preview}");
        if batched {
            assert!(preview.contains("-NEW body"), "{preview}");
            assert!(preview.contains("+final body"), "{preview}");
        }

        let outcome = store
            .approve(&manager, &id)
            .ok_or("staged record missing")?;
        assert!(outcome.success, "{outcome:?}");
        let expected = if batched {
            NEW.replace("NEW body", "final body")
        } else {
            NEW.to_owned()
        };
        assert_eq!(fs::read_to_string(&skill_md)?, expected);
    }
    Ok(())
}

/// A rejected operation never contributes staged content: the operations after
/// it diff against the stage without it.
#[test]
fn rejected_operation_is_never_folded_into_the_stage() -> TestResult {
    let (_home, manager, skill_md) = gated_home_with_probe()?;
    let mut store = SkillPendingStore::new();
    // Missing `new_string`: shape-invalid, so it must not be folded.
    let rejected = stage_patch(None, Some("old body".to_owned()), None);
    let rewrite = stage_patch(Some(NEW.to_owned()), None, None);
    let id = store.stage(
        PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![rejected, rewrite]),
    )?;

    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("would fail"), "{preview}");
    // The rewrite after it still diffs against the untouched on-disk content.
    assert!(preview.contains("-old body"), "{preview}");
    assert!(preview.contains("+NEW body"), "{preview}");

    // Approval enforces the same shape: nothing is written.
    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(!outcome.success, "{outcome:?}");
    assert_eq!(fs::read_to_string(&skill_md)?, OLD);
    Ok(())
}

/// A consolidation delete waits while its destination still has a pending
/// write, keeping the source skill available until the covering update lands.
#[test]
fn consolidation_waits_for_pending_destination() -> TestResult {
    for approve_all in [false, true] {
        let home = TempDir::new()?;
        let hermes = HermesHome::new(home.path(), "default")?;
        let manager = SkillManager::new(&hermes, Vec::new());
        manager.create(&frontmatter("unrelated", "d."), "old body\n")?;
        manager.create(&frontmatter("leaf", "d."), "body\n")?;

        let mut store = SkillPendingStore::new();
        let patch_id = store.stage(
            PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![
                PendingSkillOp::new(PendingAction::Patch, "work/guide"),
            ]),
        )?;
        let delete_id = store.stage(
            PendingSkillOp::new(PendingAction::Delete, "leaf").with_absorbed_into("guide"),
        )?;
        let other_id = store.stage(
            PendingSkillOp::new(PendingAction::Patch, "unrelated")
                .with_replacement("old body", "new body"),
        )?;

        let outcomes = if approve_all {
            store.approve_all(&manager)
        } else {
            vec![
                store
                    .approve(&manager, &delete_id)
                    .ok_or("staged record missing")?,
            ]
        };
        let applied: Vec<&str> = outcomes
            .iter()
            .filter(|outcome| outcome.success)
            .map(|outcome| outcome.id.as_str())
            .collect();
        let expected_applied: Vec<&str> = if approve_all {
            vec![other_id.as_str()]
        } else {
            Vec::new()
        };
        assert_eq!(applied, expected_applied, "{outcomes:?}");
        assert!(store.get_pending(&delete_id).is_some(), "kept the source");
        assert!(store.get_pending(&patch_id).is_some(), "still pending");
        assert!(
            manager.get("leaf")?.is_some(),
            "the source skill stays available while its destination update is pending"
        );

        let delete_outcome = outcomes
            .iter()
            .find(|outcome| outcome.id == delete_id)
            .ok_or("delete outcome missing")?;
        let error = delete_outcome.error.as_deref().unwrap_or_default();
        assert!(error.contains("Kept the source skill"), "{error}");
        assert!(error.contains("guide"), "{error}");
        assert!(error.contains(&patch_id), "{error}");

        // Once the destination write is gone, the delete goes through.
        assert!(store.discard_pending(&patch_id));
        let outcome = store
            .approve(&manager, &delete_id)
            .ok_or("staged record missing")?;
        assert!(outcome.success, "{outcome:?}");
        assert!(store.get_pending(&delete_id).is_none());
        assert!(manager.get("leaf")?.is_none());
        let expected_unrelated = if approve_all {
            "new body\n"
        } else {
            "old body\n"
        };
        assert_eq!(
            manager.get("unrelated")?.ok_or("unrelated missing")?.1,
            expected_unrelated
        );
    }
    Ok(())
}

/// A delete nested inside a batch waits for a pending destination write just
/// like a top-level delete: nothing in the batch applies, the source skill
/// stays available, and once the covering write lands the whole batch —
/// including the delete — applies.
#[test]
fn batched_delete_waits_for_pending_destination() -> TestResult {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let guide = manager.create(&frontmatter("guide", "d."), "old guide body\n")?;
    let original_guide = fs::read_to_string(&guide.path)?;
    manager.create(&frontmatter("leaf", "d."), "leaf body\n")?;

    let mut store = SkillPendingStore::new();
    // A pending destination write on 'guide', staged by an earlier record.
    let patch_id = store.stage(
        PendingSkillOp::new(PendingAction::Patch, "guide")
            .with_replacement("old guide body", "new guide body"),
    )?;
    // A batch whose delete consolidates 'leaf' into 'guide'.
    let new_guide = "---\nname: guide\ndescription: d.\n---\n# Guide\nnew guide body\n";
    let batch_id = store.stage(
        PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![
            PendingSkillOp::new(PendingAction::Edit, "guide").with_content(new_guide),
            PendingSkillOp::new(PendingAction::Delete, "leaf").with_absorbed_into("guide"),
        ]),
    )?;

    let outcome = store
        .approve(&manager, &batch_id)
        .ok_or("staged record missing")?;
    assert!(!outcome.success, "{outcome:?}");
    let error = outcome.error.as_deref().unwrap_or_default();
    assert!(error.contains("Kept the source skill"), "{error}");
    assert!(error.contains("guide"), "{error}");
    assert!(error.contains(&patch_id), "{error}");
    // Nothing in the batch applied: 'guide' keeps its body, 'leaf' survives,
    // and both records stay pending.
    assert_eq!(fs::read_to_string(&guide.path)?, original_guide);
    assert!(manager.get("leaf")?.is_some(), "kept the source skill");
    assert!(store.get_pending(&patch_id).is_some());
    assert!(store.get_pending(&batch_id).is_some());

    // Once the destination write lands, the batched delete goes through.
    let outcome = store
        .approve(&manager, &patch_id)
        .ok_or("staged record missing")?;
    assert!(outcome.success, "{outcome:?}");
    let outcome = store
        .approve(&manager, &batch_id)
        .ok_or("staged record missing")?;
    assert!(outcome.success, "{outcome:?}");
    assert!(manager.get("leaf")?.is_none());
    assert_eq!(fs::read_to_string(&guide.path)?, new_guide);
    Ok(())
}

/// A multi-operation record applies under snapshot and rollback: when an
/// operation fails after an earlier one already wrote, every touched skill
/// directory is restored and the record stays pending.
#[test]
fn failed_batch_approval_leaves_no_partial_writes() -> TestResult {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let alpha = manager.create(&frontmatter("alpha", "d."), "alpha body\n")?;
    let beta = manager.create(&frontmatter("beta", "d."), "beta body\n")?;
    // Plant a nested SKILL.md inside beta's directory: the removal refuses
    // it, a refusal only the mutation itself can discover.
    let beta_dir = beta
        .path
        .parent()
        .ok_or("no skill directory")?
        .to_path_buf();
    fs::create_dir_all(beta_dir.join("references/deep"))?;
    fs::write(beta_dir.join("references/deep/SKILL.md"), "nested")?;
    let original_alpha = fs::read_to_string(&alpha.path)?;

    let mut store = SkillPendingStore::new();
    let rewritten = "---\nname: alpha\ndescription: d.\n---\n# Alpha\nrewritten body\n";
    let id = store.stage(
        PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![
            PendingSkillOp::new(PendingAction::Edit, "alpha").with_content(rewritten),
            PendingSkillOp::new(PendingAction::Delete, "beta"),
        ]),
    )?;

    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(!outcome.success, "{outcome:?}");
    let error = outcome.error.as_deref().unwrap_or_default();
    assert!(error.contains("rolled back"), "{error}");
    assert!(store.get_pending(&id).is_some(), "the record stays pending");
    // The earlier operation's write never survived the failed approval.
    assert_eq!(fs::read_to_string(&alpha.path)?, original_alpha);
    // The refused delete left the skill in place.
    assert!(manager.get("beta")?.is_some());
    Ok(())
}

/// A `replace_all` patch replaces every occurrence on approval, exactly as
/// the preview folds it; without the flag, an ambiguous anchor is refused
/// before any write.
#[test]
fn replace_all_approval_replaces_every_occurrence() -> TestResult {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    let probe = manager.create(&frontmatter("probe", "d."), "needle\nneedle\n")?;
    let original = fs::read_to_string(&probe.path)?;

    let mut store = SkillPendingStore::new();
    let id = store.stage(
        PendingSkillOp::new(PendingAction::Patch, "probe")
            .with_replacement("needle", "pin")
            .with_replace_all(),
    )?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(!preview.contains("would fail"), "{preview}");
    assert!(preview.contains("-needle"), "{preview}");
    assert!(preview.contains("+pin"), "{preview}");

    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(outcome.success, "{outcome:?}");
    assert_eq!(
        fs::read_to_string(&probe.path)?,
        original.replace("needle", "pin")
    );

    // Without the flag, the same ambiguous anchor is refused up front and
    // the disk stays put.
    let mut store = SkillPendingStore::new();
    let id = store.stage(
        PendingSkillOp::new(PendingAction::Patch, "probe").with_replacement("pin", "bolt"),
    )?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("would fail"), "{preview}");
    assert!(preview.contains("ambiguous"), "{preview}");
    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(!outcome.success, "{outcome:?}");
    assert_eq!(
        fs::read_to_string(&probe.path)?,
        original.replace("needle", "pin")
    );
    Ok(())
}

/// Nested batch previews share the outer staged view: an operation inside a
/// nested batch folds against the earlier outer operations' staged content,
/// not stale on-disk bytes, and approval writes exactly that.
#[test]
fn nested_batch_previews_fold_outer_staged_writes() -> TestResult {
    let (_home, manager, skill_md) = gated_home_with_probe()?;
    let mut store = SkillPendingStore::new();
    let rewrite = stage_patch(Some(NEW.to_owned()), None, None);
    let nested_patch = stage_patch(
        None,
        Some("NEW body".to_owned()),
        Some("final body".to_owned()),
    );
    let id = store.stage(
        PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![
            rewrite,
            PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![nested_patch]),
        ]),
    )?;

    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(!preview.contains("would fail"), "{preview}");
    assert!(preview.contains("-old body"), "{preview}");
    assert!(preview.contains("+NEW body"), "{preview}");
    assert!(preview.contains("+final body"), "{preview}");

    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(outcome.success, "{outcome:?}");
    assert_eq!(
        fs::read_to_string(&skill_md)?,
        NEW.replace("NEW body", "final body")
    );
    Ok(())
}

/// Staging enforces the pending-store bounds: batch nesting depth, flattened
/// operation count, per-operation and total payload bytes, and the queue
/// length. Nothing oversized is ever staged.
#[test]
fn staging_enforces_the_pending_bounds() -> TestResult {
    let mut store = SkillPendingStore::new();

    // Batches nested five levels deep are refused; four levels stage.
    let nested = |levels: usize| {
        let mut payload =
            PendingSkillOp::new(PendingAction::Patch, "probe").with_replacement("a", "b");
        for _ in 0..levels {
            payload = PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![payload]);
        }
        payload
    };
    assert!(store.stage(nested(5)).is_err());
    assert!(store.stage(nested(4)).is_ok());

    // A root batch plus 20 operations is 21 nodes and is refused; 19
    // operations plus their root batch fit the 20-node budget.
    let batch_of = |count: usize| {
        PendingSkillOp::new(PendingAction::Batch, "").with_operations(
            (0..count)
                .map(|_| {
                    PendingSkillOp::new(PendingAction::Patch, "probe").with_replacement("a", "b")
                })
                .collect(),
        )
    };
    assert!(store.stage(batch_of(20)).is_err());
    assert!(store.stage(batch_of(19)).is_ok());

    // A single operation above the per-operation byte bound is refused.
    let oversized = PendingSkillOp::new(PendingAction::Edit, "probe").with_content(format!(
        "---\nname: probe\ndescription: d.\n---\n{}",
        "x".repeat(256 * 1024)
    ));
    assert!(store.stage(oversized).is_err());

    // Operations below the per-operation bound but above the total bound
    // together are refused: 17 x 250 KiB exceeds 4 MiB.
    let total = PendingSkillOp::new(PendingAction::Batch, "").with_operations(
        (0..17)
            .map(|_| {
                PendingSkillOp::new(PendingAction::Edit, "probe").with_content(format!(
                    "---\nname: probe\ndescription: d.\n---\n{}",
                    "x".repeat(250_000)
                ))
            })
            .collect(),
    );
    assert!(store.stage(total).is_err());

    // The queue itself is bounded.
    let mut store = SkillPendingStore::new();
    for _ in 0..256 {
        store.stage(PendingSkillOp::new(PendingAction::Delete, "leaf"))?;
    }
    assert!(
        store
            .stage(PendingSkillOp::new(PendingAction::Delete, "leaf"))
            .is_err()
    );
    Ok(())
}

/// Staging measures all retained string fields, not just document bodies:
/// an oversized name, supporting-file path, or consolidation destination is
/// refused before anything enters the queue.
#[test]
fn staging_counts_every_retained_string_field() -> TestResult {
    let oversized = "x".repeat(256 * 1024 + 1);
    let payloads = [
        PendingSkillOp::new(PendingAction::Delete, oversized.clone()),
        PendingSkillOp::new(PendingAction::RemoveFile, "probe").with_file_path(oversized.clone()),
        PendingSkillOp::new(PendingAction::Delete, "probe").with_absorbed_into(oversized),
    ];
    for payload in payloads {
        let mut store = SkillPendingStore::new();
        let error = store
            .stage(payload)
            .err()
            .ok_or("an oversized retained field must be rejected")?;
        assert!(error.contains("payload limit"), "{error}");
        assert!(store.is_empty(), "nothing oversized may be staged");
    }
    Ok(())
}

/// Nested operations belong only to the `batch` action; attaching them to any
/// other action fails closed instead of being silently ignored.
#[test]
fn staging_rejects_nested_operations_on_non_batch_actions() -> TestResult {
    let actions = [
        PendingAction::Create,
        PendingAction::Edit,
        PendingAction::Patch,
        PendingAction::WriteFile,
        PendingAction::RemoveFile,
        PendingAction::Delete,
    ];
    for action in actions {
        let mut store = SkillPendingStore::new();
        let payload = PendingSkillOp::new(action, "probe")
            .with_operations(vec![PendingSkillOp::new(PendingAction::Delete, "leaf")]);
        let error = store
            .stage(payload)
            .err()
            .ok_or("non-batch nested operations must be rejected")?;
        assert!(error.contains("batch"), "{error}");
        assert!(error.contains("nested operations"), "{error}");
        assert!(store.is_empty(), "nothing may be staged");
    }
    Ok(())
}

/// Batch nodes count toward the operation/node budget even when their
/// operation lists are empty, so a wide or deep empty-batch tree cannot bypass
/// the staging bounds.
#[test]
fn staging_counts_empty_batch_nodes() -> TestResult {
    let mut store = SkillPendingStore::new();

    // Twenty empty child batches plus their root batch are twenty-one nodes.
    let wide = PendingSkillOp::new(PendingAction::Batch, "").with_operations(
        (0..20)
            .map(|_| PendingSkillOp::new(PendingAction::Batch, ""))
            .collect(),
    );
    let error = store
        .stage(wide)
        .err()
        .ok_or("a wide empty-batch tree must be rejected")?;
    assert!(error.contains("capped"), "{error}");
    assert!(store.is_empty(), "nothing may be staged");

    // A five-batch chain of empty batches exceeds the nesting bound.
    let mut deep = PendingSkillOp::new(PendingAction::Batch, "");
    for _ in 0..4 {
        deep = PendingSkillOp::new(PendingAction::Batch, "").with_operations(vec![deep]);
    }
    let error = store
        .stage(deep)
        .err()
        .ok_or("a deep empty-batch tree must be rejected")?;
    assert!(error.contains("nest"), "{error}");
    assert!(store.is_empty(), "nothing may be staged");
    Ok(())
}

/// A preview longer than the preview bound is truncated with a marker instead
/// of growing without limit.
#[test]
fn preview_is_truncated_at_the_length_bound() -> TestResult {
    let (_home, manager, _skill_md) = gated_home_with_probe()?;
    let mut store = SkillPendingStore::new();
    let id = store.stage(
        PendingSkillOp::new(PendingAction::Edit, "probe").with_content(format!(
            "---\nname: probe\ndescription: d.\n---\n{}",
            "x".repeat(100_000)
        )),
    )?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(
        preview.contains("(preview truncated at the length bound)"),
        "{preview}"
    );
    assert!(
        preview.chars().count() <= 64 * 1024 + 64,
        "{} chars",
        preview.chars().count()
    );
    Ok(())
}

/// Destination references resolve display-name aliases and directory
/// spellings, distinguish same-named skills in different categories, and let a
/// directory-named destination win over a pending create's declared name.
///
/// (The Rust skill grammar rejects path-shaped display names, so the upstream
/// slash- and backslash-carrying alias cases are exercised with a plain
/// display alias and a reference needing normalization instead.)
#[test]
fn pending_destination_names() -> TestResult {
    let home = TempDir::new()?;
    let hermes = HermesHome::new(home.path(), "default")?;
    let manager = SkillManager::new(&hermes, Vec::new());
    // A skill whose display name differs from its directory spelling.
    let skill_dir = home.path().join("skills/personal/guide");
    fs::create_dir_all(&skill_dir)?;
    let skill_md = skill_dir.join("SKILL.md");
    fs::write(&skill_md, "---\nname: handbook\ndescription: d.\n---\nBody")?;

    let mut store = SkillPendingStore::new();
    let resolve = |store: &mut SkillPendingStore,
                   payload: PendingSkillOp,
                   destination: &str|
     -> TestResult<Option<String>> {
        let id = store.stage(payload)?;
        let found = store.pending_destination_write(&manager, destination, "other");
        assert!(
            store.discard_pending(&id),
            "the staged record must still be pending"
        );
        Ok(found)
    };

    // A category-qualified reference to the same directory matches the skill
    // the display-name destination resolves to.
    let found = resolve(
        &mut store,
        PendingSkillOp::new(PendingAction::Patch, "personal/guide"),
        "handbook",
    )?;
    assert!(found.is_some());

    // A same-named skill in a different category never matches an explicitly
    // qualified destination.
    let found = resolve(
        &mut store,
        PendingSkillOp::new(PendingAction::Patch, "work/guide"),
        "personal/guide",
    )?;
    assert!(found.is_none());

    // A reference needing normalization (whitespace, backslashes, trailing
    // slash) resolves through the directory spelling.
    let found = resolve(
        &mut store,
        PendingSkillOp::new(PendingAction::Patch, " personal\\guide/ "),
        "handbook",
    )?;
    assert!(found.is_some());

    // Literal aliases resolve before any fallback, in both directions.
    let found = resolve(
        &mut store,
        PendingSkillOp::new(PendingAction::Patch, "handbook"),
        "personal/guide",
    )?;
    assert!(found.is_some());
    let found = resolve(
        &mut store,
        PendingSkillOp::new(PendingAction::Patch, "personal/guide"),
        "handbook",
    )?;
    assert!(found.is_some());

    // A directory-named destination wins over a pending create whose content
    // declares that directory's leaf name.
    let mut create = PendingSkillOp::new(PendingAction::Create, "new-guide");
    create.content = Some("---\nname: guide\n---\nBody".to_owned());
    let found = resolve(&mut store, create, "guide")?;
    assert!(found.is_none(), "the directory spelling must win");

    // A pending create whose declared document name matches the destination's
    // display alias resolves regardless of an explicit category: the check is
    // on the create's content, not on its qualified reference.
    let mut create = PendingSkillOp::new(PendingAction::Create, "new-guide");
    create.category = Some("personal".to_owned());
    create.content = Some("---\nname: handbook\n---\nBody".to_owned());
    let found = resolve(&mut store, create, "handbook")?;
    assert!(found.is_some(), "a create resolves by its declared name");
    Ok(())
}

/// Without a skill manager, patch previews degrade to placeholder text
/// instead of failing, and other actions still render.
#[test]
fn patch_preview_degrades_without_a_skill_manager() -> TestResult {
    let mut store = SkillPendingStore::new();
    let id = store.stage(stage_patch(Some(NEW.to_owned()), None, None))?;
    let preview = store
        .preview_diff(None, &id)
        .ok_or("staged record missing")?;
    assert!(
        preview.contains("(patch preview unavailable: skill manager could not load)"),
        "{preview}"
    );
    assert!(!preview.contains("would fail"), "{preview}");

    let fresh = "---\nname: fresh\ndescription: Fresh skill.\n---\n# Fresh\nbody\n";
    let create_id =
        store.stage(PendingSkillOp::new(PendingAction::Create, "fresh").with_content(fresh))?;
    let preview = store
        .preview_diff(None, &create_id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("# Fresh"), "{preview}");
    Ok(())
}

/// The one-line gist distinguishes an omitted replacement from an explicitly
/// empty one: only the former marks a patch as a full rewrite.
#[test]
fn gists_distinguish_omitted_from_empty_replacements() {
    let rewrite = SkillGistInput {
        content: Some(NEW),
        ..SkillGistInput::default()
    };
    let gist = skill_gist(PendingAction::Patch, "probe", rewrite);
    assert!(gist.starts_with("rewrite 'probe'"), "{gist}");
    assert!(gist.contains("Probe skill."), "{gist}");
    assert!(gist.contains("chars"), "{gist}");

    let explicit_empty = SkillGistInput {
        content: Some(NEW),
        new_string: Some(""),
        ..SkillGistInput::default()
    };
    let gist = skill_gist(PendingAction::Patch, "probe", explicit_empty);
    assert!(!gist.contains("rewrite 'probe'"), "{gist}");

    let gist = skill_gist(PendingAction::Create, "fresh", rewrite);
    assert!(gist.starts_with("create 'fresh'"), "{gist}");

    // Documents past a kilobyte are sized in whole kilobytes.
    let large = format!(
        "---\nname: big\ndescription: Big skill.\n---\n# Big\n{}\n",
        "x".repeat(1500)
    );
    let gist = skill_gist(
        PendingAction::Edit,
        "big",
        SkillGistInput {
            content: Some(&large),
            ..SkillGistInput::default()
        },
    );
    assert!(gist.contains("(2 KB)"), "{gist}");
}

/// Supporting-file actions and deletes render their own preview lines, and
/// an unchanged rewrite reports no textual change.
#[test]
fn previews_render_file_actions_and_no_change() -> TestResult {
    let (_home, manager, _skill_md) = gated_home_with_probe()?;
    let mut store = SkillPendingStore::new();

    let id = store.stage(
        PendingSkillOp::new(PendingAction::RemoveFile, "probe").with_file_path("references/api.md"),
    )?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(
        preview.contains("remove file: references/api.md from skill 'probe'"),
        "{preview}"
    );

    let id = store.stage(PendingSkillOp::new(PendingAction::Delete, "probe"))?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("delete skill 'probe'"), "{preview}");

    // A targeted patch whose anchor is missing warns before approval.
    let id = store.stage(stage_patch(
        None,
        Some("absent anchor".to_owned()),
        Some("replacement".to_owned()),
    ))?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("would fail"), "{preview}");
    assert!(preview.contains("not found"), "{preview}");

    // An edit that writes the current bytes reports no textual change.
    let id = store.stage(PendingSkillOp::new(PendingAction::Edit, "probe").with_content(OLD))?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("(no textual change)"), "{preview}");
    Ok(())
}

/// A write_file preview diffs the staged file content against the on-disk
/// supporting file, and its approval writes the file.
#[test]
fn write_file_preview_and_approval_target_the_supporting_file() -> TestResult {
    let (_home, manager, skill_md) = gated_home_with_probe()?;
    let skill_dir = skill_md.parent().ok_or("no skill directory")?;
    fs::create_dir_all(skill_dir.join("references"))?;
    fs::write(skill_dir.join("references/api.md"), "old api\n")?;

    let mut store = SkillPendingStore::new();
    let id = store.stage(
        PendingSkillOp::new(PendingAction::WriteFile, "probe")
            .with_file_path("references/api.md")
            .with_file_content("new api\n"),
    )?;
    let preview = store
        .preview_diff(Some(&manager), &id)
        .ok_or("staged record missing")?;
    assert!(preview.contains("-old api"), "{preview}");
    assert!(preview.contains("+new api"), "{preview}");

    let outcome = store
        .approve(&manager, &id)
        .ok_or("staged record missing")?;
    assert!(outcome.success, "{outcome:?}");
    assert_eq!(
        fs::read_to_string(skill_dir.join("references/api.md"))?,
        "new api\n"
    );
    Ok(())
}
