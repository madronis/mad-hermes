//! Change-watch signatures and zero-telemetry WS surface classification.
//!
//! An installed plugin's own page is copied into an app, so replacing or
//! removing the original must broadcast `plugins.changed`. The signature reads
//! only the page and manifest digests under each served home, skips a package
//! without a page, and sorts by package path so a directory scan order never
//! produces a false change.

use serde_json::{Value, json};

/// Event naming an installed plugin page change.
pub const PLUGINS_CHANGED: &str = "plugins.changed";

/// Probe interval for `plugins.changed`, in milliseconds.
pub const PLUGINS_CHANGED_PROBE_INTERVAL_MS: u64 = 2_000;

/// Idle backoff ceiling for `plugins.changed`, in milliseconds.
pub const PLUGINS_CHANGED_IDLE_BACKOFF_MAX_MS: u64 = 10_000;

/// Surfaces a live WS dispatcher must never expose.
pub const EXCLUDED_WS_SURFACES: &[&str] = &["shared_metrics", "billing", "free_tier", "shell.exec"];

/// One installed plugin's files under a served home.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginPageFiles {
    /// Absolute package directory, used as the signature identity.
    pub package_path: String,
    /// Digest of `desktop/plugin.js`, when present.
    pub desktop_page: Option<String>,
    /// Digest of a root `plugin.js`, when present.
    pub root_page: Option<String>,
    /// Digest of `plugin.yaml`, when present.
    pub manifest: Option<String>,
}

/// Stable signature of one plugin that brings its own page.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginPageSignature {
    /// Absolute package directory.
    pub package_path: String,
    /// Digest of the desktop half, when present.
    pub desktop_page: Option<String>,
    /// Digest of the root half, when present.
    pub root_page: Option<String>,
    /// Digest of the manifest, when present.
    pub manifest: Option<String>,
}

/// Build the sorted page signature for every installed plugin with a page.
///
/// A package without a desktop or root page contributes nothing: watching its
/// manifest alone would broadcast changes no app can use.
#[must_use]
pub fn plugin_page_signature(
    plugins: impl IntoIterator<Item = PluginPageFiles>,
) -> Vec<PluginPageSignature> {
    let mut signature: Vec<PluginPageSignature> = plugins
        .into_iter()
        .filter(|plugin| plugin.desktop_page.is_some() || plugin.root_page.is_some())
        .map(|plugin| PluginPageSignature {
            package_path: plugin.package_path,
            desktop_page: plugin.desktop_page,
            root_page: plugin.root_page,
            manifest: plugin.manifest,
        })
        .collect();
    signature.sort_by(|left, right| left.package_path.cmp(&right.package_path));
    signature
}

/// Build the `plugins.changed` notification when the signature moved.
///
/// `epoch` identifies the replay epoch and `sequence` is monotonic within it,
/// so clients can discard a duplicate broadcast after reconnecting.
#[must_use]
pub fn plugins_changed_notification(
    previous: &[PluginPageSignature],
    next: &[PluginPageSignature],
    epoch: u64,
    sequence: u64,
) -> Option<Value> {
    (previous != next).then(|| {
        json!({
            "jsonrpc": "2.0",
            "method": PLUGINS_CHANGED,
            "params": {"broadcast_id": format!("{epoch}:{sequence}")}
        })
    })
}

/// Whether a method belongs to a surface the live dispatcher excludes.
///
/// A prefix entry excludes its whole namespace (`billing.*`); an exact entry
/// excludes one method (`shell.exec`).
#[must_use]
pub fn is_excluded_ws_surface(method: &str) -> bool {
    EXCLUDED_WS_SURFACES.iter().any(|surface| {
        method == *surface
            || method
                .strip_prefix(*surface)
                .is_some_and(|rest| rest.starts_with('.'))
    })
}

/// Watch cost declaration for one change signal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChangeWatchCost {
    /// Probe interval in milliseconds.
    pub interval_ms: u64,
    /// Idle backoff ceiling in milliseconds.
    pub idle_backoff_max_ms: u64,
}

/// Cost of the `plugins.changed` watch.
pub const PLUGINS_CHANGED_COST: ChangeWatchCost = ChangeWatchCost {
    interval_ms: PLUGINS_CHANGED_PROBE_INTERVAL_MS,
    idle_backoff_max_ms: PLUGINS_CHANGED_IDLE_BACKOFF_MAX_MS,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn plugin(path: &str, desktop_page: Option<&str>, root_page: Option<&str>) -> PluginPageFiles {
        PluginPageFiles {
            package_path: path.to_owned(),
            desktop_page: desktop_page.map(str::to_owned),
            root_page: root_page.map(str::to_owned),
            manifest: Some("manifest-1".to_owned()),
        }
    }

    #[test]
    fn signature_keeps_only_page_plugins_in_path_order() {
        let signature = plugin_page_signature([
            plugin("/z/plugin", Some("desktop"), None),
            plugin("/a/plugin", None, Some("root")),
            plugin("/no-page/plugin", None, None),
        ]);
        assert_eq!(signature.len(), 2);
        assert_eq!(signature[0].package_path, "/a/plugin");
        assert_eq!(signature[0].root_page.as_deref(), Some("root"));
        assert_eq!(signature[1].package_path, "/z/plugin");
        assert_eq!(signature[1].desktop_page.as_deref(), Some("desktop"));
    }

    #[test]
    fn notification_only_fires_when_a_page_really_changed() {
        let first = plugin_page_signature([plugin("/a/plugin", Some("desktop-1"), None)]);
        assert!(plugins_changed_notification(&first, &first, 4, 1).is_none());

        let replaced = plugin_page_signature([plugin("/a/plugin", Some("desktop-2"), None)]);
        let Some(notification) = plugins_changed_notification(&first, &replaced, 4, 2) else {
            panic!("a replaced page must broadcast");
        };
        assert_eq!(notification["method"], json!(PLUGINS_CHANGED));
        assert_eq!(notification["params"]["broadcast_id"], json!("4:2"));
    }

    #[test]
    fn zero_telemetry_surfaces_stay_excluded() {
        for method in [
            "billing.portal",
            "free_tier.status",
            "shared_metrics.report",
            "shell.exec",
        ] {
            assert!(is_excluded_ws_surface(method), "{method}");
        }
        for method in [
            "connection.respond",
            "config.set",
            "session.info",
            "plugins.changed",
            "shell_usage",
        ] {
            assert!(!is_excluded_ws_surface(method), "{method}");
        }
        assert_eq!(PLUGINS_CHANGED_COST.interval_ms, 2_000);
        assert_eq!(PLUGINS_CHANGED_COST.idle_backoff_max_ms, 10_000);
    }
}
