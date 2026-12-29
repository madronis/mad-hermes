//! Loadability checks for directory-based plugins.
#![forbid(unsafe_code)]

use std::path::Path;

/// Relative paths that make a directory plugin loadable.
pub const LOADABLE_ENTRYPOINTS: [&str; 4] = [
    "__init__.py",
    "desktop/plugin.js",
    "plugin.json",
    "dashboard/manifest.json",
];

const LOCALES_ENTRY: &str = "locales/ (language pack)";
const NOTHING_TO_LOAD_DETAIL: &str = concat!(
    "nothing to load: no __init__.py, desktop/plugin.js, plugin.json, dashboard/manifest.json or ",
    "provides_locales + locales/ beside plugin.yaml (pip-layout packages need a directory-plugin ",
    "wrapper with a pyproject.toml declaring the deps)"
);

/// Result of checking whether a plugin directory contains a loadable entrypoint.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginLoadableCheck {
    /// Whether at least one supported entrypoint is present.
    pub ok: bool,
    /// Supported entrypoints found in the plugin directory, in check order.
    pub entries: Vec<&'static str>,
    /// Human-readable summary matching the plugin validator diagnostic.
    pub detail: String,
}

impl PluginLoadableCheck {
    #[must_use]
    fn from_entries(entries: Vec<&'static str>) -> Self {
        let detail = if entries.is_empty() {
            NOTHING_TO_LOAD_DETAIL.to_owned()
        } else {
            format!("entry: {}", entries.join(", "))
        };
        Self {
            ok: !entries.is_empty(),
            entries,
            detail,
        }
    }
}

/// Check the supported file entrypoints and optional non-empty locale directory.
#[must_use]
pub fn check_plugin_loadable(plugin_dir: &Path, provides_locales: bool) -> PluginLoadableCheck {
    let Ok(root) = plugin_dir.canonicalize() else {
        return PluginLoadableCheck::from_entries(Vec::new());
    };
    let mut entries = LOADABLE_ENTRYPOINTS
        .into_iter()
        .filter(|entry| is_safe_regular_file(&root, entry))
        .collect::<Vec<_>>();
    if provides_locales && is_non_empty_confined_directory(&root, "locales") {
        entries.push(LOCALES_ENTRY);
    }
    PluginLoadableCheck::from_entries(entries)
}

fn is_safe_regular_file(root: &Path, relative: &str) -> bool {
    let Ok(candidate) = root.join(relative).canonicalize() else {
        return false;
    };
    candidate.starts_with(root) && candidate.is_file()
}

fn is_non_empty_confined_directory(root: &Path, relative: &str) -> bool {
    let Ok(candidate) = root.join(relative).canonicalize() else {
        return false;
    };
    if !candidate.starts_with(root) || !candidate.is_dir() {
        return false;
    }
    match std::fs::read_dir(candidate) {
        Ok(mut entries) => matches!(entries.next(), Some(Ok(_))),
        Err(_) => false,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::{TempDir, tempdir};

    use super::{LOCALES_ENTRY, check_plugin_loadable};

    fn temp_dir() -> TempDir {
        match tempdir() {
            Ok(dir) => dir,
            Err(error) => panic!("failed to create temporary directory: {error}"),
        }
    }

    fn create_dir_all(path: &Path) {
        if let Err(error) = fs::create_dir_all(path) {
            panic!("failed to create {}: {error}", path.display());
        }
    }

    fn write(path: &Path, contents: &str) {
        if let Some(parent) = path.parent() {
            create_dir_all(parent);
        }
        if let Err(error) = fs::write(path, contents) {
            panic!("failed to write {}: {error}", path.display());
        }
    }

    #[test]
    fn test_dashboard_only_plugin_is_loadable() {
        let temp = temp_dir();
        let plugin = temp.path().join("dash-only");
        write(&plugin.join("plugin.yaml"), "name: dash-only\n");
        write(
            &plugin.join("dashboard/manifest.json"),
            r#"{"id":"dash-only","label":"Dash"}"#,
        );

        let check = check_plugin_loadable(&plugin, false);

        assert!(check.ok);
        assert_eq!(check.entries, ["dashboard/manifest.json"]);
        assert_eq!(check.detail, "entry: dashboard/manifest.json");
    }

    #[test]
    fn original_file_entrypoints_are_loadable() {
        for entry in ["__init__.py", "desktop/plugin.js", "plugin.json"] {
            let temp = temp_dir();
            let plugin = temp.path().join("plugin");
            write(&plugin.join("plugin.yaml"), "name: plugin\n");
            write(&plugin.join(entry), "entrypoint\n");

            let check = check_plugin_loadable(&plugin, false);

            assert!(check.ok, "expected {entry} to be loadable");
            assert_eq!(check.entries, [entry]);
            assert_eq!(check.detail, format!("entry: {entry}"));
        }
    }

    #[test]
    fn provided_non_empty_locales_are_loadable() {
        let temp = temp_dir();
        let plugin = temp.path().join("locales-only");
        write(&plugin.join("plugin.yaml"), "provides_locales: true\n");
        create_dir_all(&plugin.join("locales"));
        assert!(!check_plugin_loadable(&plugin, true).ok);
        write(&plugin.join("locales/en.json"), "{}\n");

        let check = check_plugin_loadable(&plugin, true);

        assert!(check.ok);
        assert_eq!(check.entries, [LOCALES_ENTRY]);
        assert_eq!(check.detail, format!("entry: {LOCALES_ENTRY}"));
    }

    #[test]
    fn hollow_plugin_has_exact_diagnostic() {
        let temp = temp_dir();
        let plugin = temp.path().join("hollow");
        write(&plugin.join("plugin.yaml"), "name: hollow\n");

        let check = check_plugin_loadable(&plugin, false);

        assert!(!check.ok);
        assert_eq!(check.entries, Vec::<&str>::new());
        assert_eq!(
            check.detail,
            "nothing to load: no __init__.py, desktop/plugin.js, plugin.json, dashboard/manifest.json or provides_locales + locales/ beside plugin.yaml (pip-layout packages need a directory-plugin wrapper with a pyproject.toml declaring the deps)"
        );
    }

    #[test]
    fn dashboard_directory_is_not_a_file_entrypoint() {
        let temp = temp_dir();
        let plugin = temp.path().join("directory-entry");
        write(&plugin.join("plugin.yaml"), "name: directory-entry\n");
        create_dir_all(&plugin.join("dashboard/manifest.json"));

        let check = check_plugin_loadable(&plugin, false);

        assert!(!check.ok);
        assert_eq!(check.entries, Vec::<&str>::new());
    }

    #[cfg(unix)]
    #[test]
    fn dashboard_symlink_escape_is_refused() {
        use std::os::unix::fs::symlink;

        let temp = temp_dir();
        let plugin = temp.path().join("symlink-entry");
        let outside = temp.path().join("outside.json");
        write(&plugin.join("plugin.yaml"), "name: symlink-entry\n");
        write(&outside, "{}\n");
        create_dir_all(&plugin.join("dashboard"));
        let manifest = plugin.join("dashboard/manifest.json");
        if let Err(error) = symlink(&outside, &manifest) {
            panic!("failed to create {}: {error}", manifest.display());
        }

        let check = check_plugin_loadable(&plugin, false);

        assert!(!check.ok);
        assert_eq!(check.entries, Vec::<&str>::new());
    }
}
