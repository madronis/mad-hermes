//! Workspace-confined resolution of files declared in Kanban handoffs.
//!
//! Relative paths belong to the task workspace, never the completing process's
//! directory. A caller working in a workspace subfolder may name a file there,
//! but a same-named root file makes the declaration ambiguous rather than
//! silently substituting one artifact for another.

use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

use hermes_core::{HermesError, HermesResult};

/// Maximum local files one handoff may declare.
pub const MAX_KANBAN_ARTIFACTS: usize = 64;

/// Files ready for delivery and declarations that could not be delivered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KanbanArtifactHandoff {
    /// Existing workspace-confined files, deduplicated by resolved identity.
    pub artifacts: Vec<PathBuf>,
    /// Missing, non-file, or workspace-escaping declarations, named explicitly.
    pub missing_artifacts: Vec<PathBuf>,
}

/// Resolve declared artifact paths against a task workspace and optional caller cwd.
///
/// Errors are reserved for malformed input and an ambiguous declaration that
/// names two different existing files. Missing or escaping paths stay in
/// [`KanbanArtifactHandoff::missing_artifacts`] so the caller can name them in
/// its handoff without pretending they were delivered.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] for more than 64 entries, an empty
/// workspace, or a relative name that resolves to two different files.
pub fn resolve_kanban_artifacts(
    workspace: &Path,
    caller_cwd: Option<&Path>,
    declared: &[String],
) -> HermesResult<KanbanArtifactHandoff> {
    if workspace.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "kanban artifact workspace must not be empty".to_owned(),
        ));
    }
    if declared.len() > MAX_KANBAN_ARTIFACTS {
        return Err(HermesError::Validation(format!(
            "kanban handoff exceeds the {MAX_KANBAN_ARTIFACTS}-artifact limit"
        )));
    }
    let root = canonical_or_owned(workspace);
    let caller = caller_cwd.map(canonical_or_owned);
    let caller_inside = caller.as_deref().filter(|path| path.starts_with(&root));
    let mut handoff = KanbanArtifactHandoff::default();
    let mut delivered = BTreeSet::new();
    let mut missing = BTreeSet::new();

    for raw in declared {
        let path = Path::new(raw.trim());
        if raw.trim().is_empty() {
            continue;
        }
        let relative_escape = path
            .components()
            .any(|component| matches!(component, Component::ParentDir));
        if relative_escape {
            if missing.insert(path.to_path_buf()) {
                handoff.missing_artifacts.push(path.to_path_buf());
            }
            continue;
        }

        let mut candidates = Vec::new();
        if path.is_absolute() {
            candidates.push(path.to_path_buf());
        } else {
            candidates.push(root.join(path));
            if let Some(caller) = caller_inside.filter(|cwd| *cwd != root.as_path()) {
                candidates.push(caller.join(path));
            }
        }
        let existing = candidates
            .iter()
            .filter_map(|candidate| confined_file(candidate, &root))
            .collect::<Vec<_>>();
        if existing.len() > 1 {
            let paths = candidates
                .iter()
                .map(|candidate| candidate.display().to_string())
                .collect::<Vec<_>>()
                .join(" or ");
            return Err(HermesError::Validation(format!(
                "kanban artifact '{}' could be either of two files: {paths}. List the full path of the one you mean",
                path.display()
            )));
        }

        if let Some(file) = existing.first() {
            if delivered.insert(file.clone()) {
                handoff.artifacts.push(file.clone());
            }
        } else {
            let unresolved = candidates
                .first()
                .cloned()
                .unwrap_or_else(|| path.to_path_buf());
            if missing.insert(unresolved.clone()) {
                handoff.missing_artifacts.push(unresolved);
            }
        }
    }
    Ok(handoff)
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn confined_file(candidate: &Path, root: &Path) -> Option<PathBuf> {
    if !candidate.starts_with(root) || !candidate.is_file() {
        return None;
    }
    let resolved = candidate.canonicalize().ok()?;
    resolved.starts_with(root).then_some(resolved)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn strings(paths: &[String]) -> Vec<String> {
        paths.to_vec()
    }

    #[test]
    fn relative_files_come_from_the_workspace_not_the_process_cwd() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("task");
        let elsewhere = directory.path().join("elsewhere");
        std::fs::create_dir_all(workspace.join("out")).unwrap();
        std::fs::create_dir_all(elsewhere.join("out")).unwrap();
        std::fs::write(workspace.join("out/report.md"), "real").unwrap();
        std::fs::write(elsewhere.join("out/report.md"), "decoy").unwrap();

        let handoff = resolve_kanban_artifacts(
            &workspace,
            Some(&elsewhere),
            &strings(&["out/report.md".to_owned(), "./out/report.md".to_owned()]),
        )
        .unwrap();

        let canonical_ws = workspace.canonicalize().unwrap();
        assert_eq!(
            handoff.artifacts,
            [canonical_ws.join("out").join("report.md")]
        );
        assert_eq!(handoff.missing_artifacts, Vec::<PathBuf>::new());
        assert_eq!(
            std::fs::read_to_string(&handoff.artifacts[0]).unwrap(),
            "real"
        );
    }

    #[test]
    fn subfolder_result_is_never_swapped_for_the_root_file() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("task");
        std::fs::create_dir_all(workspace.join("out")).unwrap();
        std::fs::write(workspace.join("report.md"), "old").unwrap();
        std::fs::write(workspace.join("out/report.md"), "real").unwrap();

        let error = resolve_kanban_artifacts(
            &workspace,
            Some(&workspace.join("out")),
            &strings(&["report.md".to_owned()]),
        )
        .unwrap_err();
        let error_text = error.to_string().replace('\\', "/");
        assert!(error_text.contains("report.md or "));
        assert!(error_text.contains("out/report.md"));

        std::fs::remove_file(workspace.join("report.md")).unwrap();
        let handoff = resolve_kanban_artifacts(
            &workspace,
            Some(&workspace.join("out")),
            &strings(&["report.md".to_owned()]),
        )
        .unwrap();
        let canonical_ws = workspace.canonicalize().unwrap();
        assert_eq!(
            handoff.artifacts,
            [canonical_ws.join("out").join("report.md")]
        );
    }

    #[test]
    fn missing_and_escaping_declarations_are_named() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("task");
        std::fs::create_dir_all(&workspace).unwrap();
        let outside = directory.path().join("outside.md");
        std::fs::write(&outside, "private").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, workspace.join("link.md")).unwrap();

        let mut declared = strings(&["out/missing.md".to_owned(), "../outside.md".to_owned()]);
        #[cfg(unix)]
        declared.push("link.md".to_owned());
        let handoff = resolve_kanban_artifacts(&workspace, None, &declared).unwrap();

        let canonical_ws = workspace.canonicalize().unwrap();
        assert_eq!(handoff.artifacts, Vec::<PathBuf>::new());
        assert!(
            handoff
                .missing_artifacts
                .contains(&canonical_ws.join("out/missing.md"))
        );
        assert!(
            handoff
                .missing_artifacts
                .contains(&PathBuf::from("../outside.md"))
        );
        #[cfg(unix)]
        assert!(
            handoff
                .missing_artifacts
                .contains(&canonical_ws.join("link.md"))
        );
    }
}
