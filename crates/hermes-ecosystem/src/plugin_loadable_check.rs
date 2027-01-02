//! Loadability checks for directory-based plugins.
#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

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

/// Specifiers the desktop loader maps (upstream
/// `apps/desktop/src/sdk/runtime.ts::sdkImportMap`). It refuses every other
/// specifier - a file beside the entry included - and the plugin never loads.
pub const LOADABLE_IMPORTS: [&str; 5] = [
    "@hermes/plugin-sdk",
    "@hermes/plugin-sdk/status",
    "react",
    "react/jsx-runtime",
    "react/jsx-dev-runtime",
];

/// Node arguments that compile the entry as an ES module without executing
/// it. The module is fed through stdin, which avoids package.json module
/// inference.
const PARSE_ONLY_ARGS: [&str; 2] = ["--input-type=module", "--check"];

/// Node arguments that compile the entry with `vm.SourceTextModule` (which
/// links and runs nothing) and print the JSON array of its import
/// specifiers.
const LIST_IMPORTS_ARGS: [&str; 5] = [
    "--experimental-vm-modules",
    "--no-warnings",
    "--input-type=module",
    "--eval",
    "import { readFileSync } from 'node:fs'; import vm from 'node:vm';const parsed = new vm.SourceTextModule(readFileSync(0, 'utf8'));console.log(JSON.stringify(parsed.moduleRequests.map(request => request.specifier)))",
];

/// How long one Node run gets before it is killed.
const NODE_TIMEOUT: Duration = Duration::from_secs(10);

/// What the desktop entry syntax check found for a plugin directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DesktopEntrySyntax {
    /// No desktop entry file exists: nothing to check.
    Absent,
    /// The entry exists but Node was unavailable or did not run. `warning`
    /// mirrors the upstream skip notice: surface it and let the install
    /// proceed.
    Skipped {
        /// Relative entry path the check targeted.
        entry: String,
        /// Warning message to surface.
        warning: String,
    },
    /// The entry was checked and refused: either it is not valid JavaScript
    /// or it imports something the desktop loader refuses.
    Refused {
        /// Relative entry path that was checked.
        entry: String,
        /// Failure message for the validator report or the install error.
        reason: String,
    },
    /// A spawned Node check timed out or exceeded bounded output, so the entry
    /// must fail closed instead of being skipped.
    Invalid {
        /// Relative entry path that was checked.
        entry: String,
        /// Failure message for the validator report or the install error.
        reason: String,
    },
    /// The entry parses as an ES module and imports nothing refused.
    Parsed {
        /// Relative entry path that was checked.
        entry: String,
    },
}

/// Check that a plugin's desktop entry parses as an ES module and imports
/// only specifiers the desktop loader maps.
///
/// Neither the plugin nor its imports run: Node only compiles the module
/// (`--check`) and lists its import specifiers with `vm.SourceTextModule`. A
/// missing or unrunnable Node skips the check instead of failing it.
#[must_use]
pub fn check_desktop_entry_syntax(plugin_dir: &Path) -> DesktopEntrySyntax {
    let Ok(root) = plugin_dir.canonicalize() else {
        return DesktopEntrySyntax::Absent;
    };
    let entry = if is_safe_regular_file(&root, "plugin.js") {
        "plugin.js"
    } else if is_safe_regular_file(&root, "desktop/plugin.js") {
        "desktop/plugin.js"
    } else {
        return DesktopEntrySyntax::Absent;
    };
    let Some(node) = find_hermes_node() else {
        return node_unavailable(entry);
    };
    check_desktop_entry_with_node(&root, entry, &node)
}

/// Check one canonical plugin root with an explicit Node executable.
fn check_desktop_entry_with_node(root: &Path, entry: &str, node: &Path) -> DesktopEntrySyntax {
    let entry_path = root.join(entry);
    let parsed = match run_node(node, &PARSE_ONLY_ARGS, &entry_path) {
        Ok(run) => run,
        Err(NodeRunFailure::Unavailable) => return node_unavailable(entry),
        Err(NodeRunFailure::Invalid(reason)) => return invalid_entry(entry, &reason),
    };
    if let Some(reason) = output_problem(entry, &parsed) {
        return invalid_entry(entry, &reason);
    }
    // Node's own syntax error decides the failure; any other non-zero exit
    // (a crash, an unsupported flag) is a skipped check, not a refusal.
    if let Some(reason) = syntax_error(&parsed.stderr, entry) {
        return DesktopEntrySyntax::Refused {
            entry: entry.to_owned(),
            reason,
        };
    }
    let listed = match run_node(node, &LIST_IMPORTS_ARGS, &entry_path) {
        Ok(run) => run,
        Err(NodeRunFailure::Unavailable) => return node_unavailable(entry),
        Err(NodeRunFailure::Invalid(reason)) => return invalid_entry(entry, &reason),
    };
    if let Some(reason) = output_problem(entry, &listed) {
        return invalid_entry(entry, &reason);
    }
    let Ok(imports) = serde_json::from_slice::<Vec<String>>(&listed.stdout) else {
        return node_run_failed(entry);
    };
    let refused = imports
        .iter()
        .filter(|import| !LOADABLE_IMPORTS.contains(&import.as_str()))
        .map(String::as_str)
        .collect::<BTreeSet<_>>();
    if !refused.is_empty() {
        return DesktopEntrySyntax::Refused {
            entry: entry.to_owned(),
            reason: refused_imports_message(entry, &refused),
        };
    }
    DesktopEntrySyntax::Parsed {
        entry: entry.to_owned(),
    }
}

/// The skip notice for a genuine absence of the Node executable.
fn node_unavailable(entry: &str) -> DesktopEntrySyntax {
    DesktopEntrySyntax::Skipped {
        entry: entry.to_owned(),
        warning: format!("desktop syntax skipped for {entry}: Hermes Node is not installed"),
    }
}

/// A fail-closed invalid result for a spawned Node check that could not finish
/// cleanly.
fn invalid_entry(entry: &str, reason: &str) -> DesktopEntrySyntax {
    DesktopEntrySyntax::Invalid {
        entry: entry.to_owned(),
        reason: format!("desktop syntax check for {entry} failed: {reason}"),
    }
}

/// Why bounded Node output makes the check fail closed.
fn output_problem(entry: &str, run: &NodeRun) -> Option<String> {
    if run.stdout_exceeded || run.stderr_exceeded {
        return Some(format!(
            "Node output exceeded the {NODE_OUTPUT_CAP_BYTES}-byte limit for {entry}"
        ));
    }
    if run.stdout_failed || run.stderr_failed {
        return Some(format!("could not drain Node output for {entry}"));
    }
    None
}

/// The skip notice for a Node run that never produced output (missing
/// executable, spawn failure, timeout, or unreadable listing).
fn node_run_failed(entry: &str) -> DesktopEntrySyntax {
    DesktopEntrySyntax::Skipped {
        entry: entry.to_owned(),
        warning: format!("desktop syntax skipped for {entry}: could not run Node's syntax check"),
    }
}

/// Locate the Node executable the desktop syntax check runs.
///
/// The `HERMES_NODE` environment variable overrides the lookup; otherwise
/// `node` (or `node.exe` on Windows) is resolved from `PATH`. Upstream
/// resolves a managed "Hermes Node" install here; this port has no managed
/// runtime, so `PATH` is the only fallback.
#[must_use]
pub fn find_hermes_node() -> Option<PathBuf> {
    if let Some(override_path) = std::env::var_os("HERMES_NODE") {
        let override_path = PathBuf::from(override_path);
        if !override_path.as_os_str().is_empty() {
            return Some(override_path);
        }
    }
    let name = format!("node{}", std::env::consts::EXE_SUFFIX);
    let path = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path) {
        let candidate = dir.join(&name);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

/// Bound on bytes retained from either Node output pipe.
const NODE_OUTPUT_CAP_BYTES: usize = 64 * 1024;

/// One completed Node run: its captured output. The exit status is not part
/// of the result: only a `SyntaxError` line in stderr is a refusal, and a
/// run that never completed is an error.
#[allow(clippy::struct_excessive_bools)]
struct NodeRun {
    stdout: Vec<u8>,
    stderr: Vec<u8>,
    stdout_exceeded: bool,
    stderr_exceeded: bool,
    stdout_failed: bool,
    stderr_failed: bool,
}

/// Why a Node run could not produce a usable result.
enum NodeRunFailure {
    /// The executable could not be found or executed.
    Unavailable,
    /// Node was spawned but timed out or could not be driven safely.
    Invalid(String),
}

/// Bytes retained from one drained pipe plus whether the cap was exceeded.
struct BoundedPipe {
    bytes: Vec<u8>,
    exceeded: bool,
    failed: bool,
}

/// Drain one pipe to EOF while retaining at most `cap` bytes.
fn read_bounded_pipe(mut pipe: impl Read, cap: usize) -> BoundedPipe {
    let mut bytes = Vec::new();
    let mut buffer = [0_u8; 8192];
    let mut exceeded = false;
    let mut failed = false;
    loop {
        match pipe.read(&mut buffer) {
            Ok(0) => break,
            Ok(read) => {
                let remaining = cap.saturating_sub(bytes.len());
                if remaining == 0 {
                    exceeded = true;
                    continue;
                }
                let keep = read.min(remaining);
                bytes.extend_from_slice(&buffer[..keep]);
                if keep < read {
                    exceeded = true;
                }
            }
            Err(_) => {
                failed = true;
                break;
            }
        }
    }
    BoundedPipe {
        bytes,
        exceeded,
        failed,
    }
}

fn join_bounded_pipe(handle: std::thread::JoinHandle<BoundedPipe>) -> BoundedPipe {
    handle.join().unwrap_or(BoundedPipe {
        bytes: Vec::new(),
        exceeded: false,
        failed: true,
    })
}

/// Run `node args` with the entry file on stdin, killing it after
/// [`NODE_TIMEOUT`]. Returns [`NodeRunFailure::Unavailable`] only when the
/// executable cannot be spawned (`NotFound`/`PermissionDenied`); timeouts and
/// other spawn or output failures fail closed.
///
/// The entry is fed through stdin so Node never infers a module type from a
/// package.json, and the environment is cleared except for `SYSTEMROOT`
/// (which Node needs to find its DLLs on Windows), so inherited
/// `NODE_OPTIONS` preloads cannot run. Concurrent reader threads drain both
/// output pipes before the wait loop so a large syntax error or listing
/// cannot deadlock the child on a full pipe.
fn run_node(node: &Path, args: &[&str], entry: &Path) -> Result<NodeRun, NodeRunFailure> {
    let source = std::fs::read(entry).map_err(|error| {
        NodeRunFailure::Invalid(format!("could not read desktop entry: {error}"))
    })?;
    let mut command = Command::new(node);
    command
        .args(args)
        .env_clear()
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    #[cfg(windows)]
    if let Some(system_root) = std::env::var_os("SYSTEMROOT") {
        command.env("SYSTEMROOT", system_root);
    }
    let mut child = match command.spawn() {
        Ok(child) => child,
        Err(error)
            if matches!(
                error.kind(),
                std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
            ) =>
        {
            return Err(NodeRunFailure::Unavailable);
        }
        Err(error) => {
            return Err(NodeRunFailure::Invalid(format!(
                "could not start Node: {error}"
            )));
        }
    };
    let stdout_pipe = child
        .stdout
        .take()
        .ok_or_else(|| NodeRunFailure::Invalid("Node stdout was not piped".to_owned()))?;
    let stderr_pipe = child
        .stderr
        .take()
        .ok_or_else(|| NodeRunFailure::Invalid("Node stderr was not piped".to_owned()))?;
    let stdout_reader =
        std::thread::spawn(move || read_bounded_pipe(stdout_pipe, NODE_OUTPUT_CAP_BYTES));
    let stderr_reader =
        std::thread::spawn(move || read_bounded_pipe(stderr_pipe, NODE_OUTPUT_CAP_BYTES));
    let mut stdin = child
        .stdin
        .take()
        .ok_or_else(|| NodeRunFailure::Invalid("Node stdin was not piped".to_owned()))?;
    let writer = std::thread::spawn(move || {
        let result = stdin.write_all(&source);
        let _ = stdin.flush();
        drop(stdin);
        let _ = result;
    });
    let deadline = Instant::now() + NODE_TIMEOUT;
    let mut timed_out = false;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => break,
            Ok(None) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(20));
            }
            _ => {
                let _ = child.kill();
                let _ = child.wait();
                timed_out = true;
                break;
            }
        }
    }
    let stdout = join_bounded_pipe(stdout_reader);
    let stderr = join_bounded_pipe(stderr_reader);
    let _ = writer.join();
    if timed_out {
        return Err(NodeRunFailure::Invalid(format!(
            "Node timed out after {}s",
            NODE_TIMEOUT.as_secs()
        )));
    }
    Ok(NodeRun {
        stdout: stdout.bytes,
        stderr: stderr.bytes,
        stdout_exceeded: stdout.exceeded,
        stderr_exceeded: stderr.exceeded,
        stdout_failed: stdout.failed,
        stderr_failed: stderr.failed,
    })
}

/// Where and why Node refused the module. Not the source line it echoes:
/// that can be a whole bundle. `None` when stderr carries no `SyntaxError`.
fn syntax_error(stderr: &[u8], entry: &str) -> Option<String> {
    let text = String::from_utf8_lossy(stderr);
    // Node anchors its `[stdin]:<line>` marker at the very start of stderr.
    let mut line: Option<&str> = None;
    if let Some(first) = text.lines().next()
        && let Some(digits) = first.strip_prefix("[stdin]:")
        && !digits.is_empty()
        && digits.bytes().all(|byte| byte.is_ascii_digit())
    {
        line = Some(digits);
    }
    // The last `SyntaxError:` line is the one that decided the exit.
    let mut reason: Option<&str> = None;
    for raw in text.lines() {
        if let Some(rest) = raw.strip_prefix("SyntaxError: ") {
            let trimmed = rest.trim();
            if !trimmed.is_empty() {
                reason = Some(trimmed);
            }
        }
    }
    let reason = reason?;
    let reason: String = reason.chars().take(160).collect();
    let location = line.map_or_else(String::new, |line| format!(":{line}"));
    Some(format!(
        "{entry}{location} is not valid JavaScript, so the app cannot load it: {reason}"
    ))
}

/// The refusal message for imports outside the loader's map.
fn refused_imports_message(entry: &str, refused: &BTreeSet<&str>) -> String {
    format!(
        "{entry} imports {}, which the app refuses to load: bundle it into the file (only {} can be imported)",
        refused.iter().copied().collect::<Vec<_>>().join(", "),
        LOADABLE_IMPORTS.join(", ")
    )
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::Path;

    use tempfile::{TempDir, tempdir};

    use super::{
        DesktopEntrySyntax, LOADABLE_IMPORTS, LOCALES_ENTRY, check_desktop_entry_syntax,
        check_desktop_entry_with_node, check_plugin_loadable, find_hermes_node,
        refused_imports_message, syntax_error,
    };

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

    #[test]
    fn desktop_entry_without_a_file_is_silently_absent() {
        let temp = temp_dir();
        let plugin = temp.path().join("no-entry");
        write(&plugin.join("plugin.yaml"), "name: no-entry\n");
        create_dir_all(&plugin.join("desktop"));

        assert_eq!(
            check_desktop_entry_syntax(&plugin),
            DesktopEntrySyntax::Absent
        );
    }

    #[test]
    fn desktop_entry_must_parse_as_a_module() {
        // Requires Node to parse a Desktop module; the check itself skips
        // without one, so this test simply does not run.
        if find_hermes_node().is_none() {
            return;
        }
        let temp = temp_dir();
        let plugin = temp.path().join("desktop-plugin");
        write(&plugin.join("plugin.yaml"), "name: desktop-plugin\n");
        create_dir_all(&plugin.join("desktop"));
        let source = "import { definePlugin } from '@hermes/plugin-sdk'\nexport default definePlugin({ id: 'desk' })";
        let entry = plugin.join("desktop/plugin.js");

        // A truncated module is refused with the line and reason Node
        // reports; neither the SDK import nor the module itself runs.
        write(&entry, &source[..source.len() - 1]);
        match check_desktop_entry_syntax(&plugin) {
            DesktopEntrySyntax::Refused { entry: rel, reason } => {
                assert_eq!(rel, "desktop/plugin.js");
                assert!(reason.contains("desktop/plugin.js:2"), "{reason}");
                assert!(reason.contains("is not valid JavaScript"), "{reason}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }

        // Parsing neither resolves the SDK import nor executes the module.
        write(
            &entry,
            &format!("{source}\nthrow new Error('must not run')"),
        );
        assert_eq!(
            check_desktop_entry_syntax(&plugin),
            DesktopEntrySyntax::Parsed {
                entry: "desktop/plugin.js".to_owned()
            }
        );

        // The five modules the loader maps are all importable.
        write(
            &entry,
            "import 'react'\nimport 'react/jsx-runtime'\nimport 'react/jsx-dev-runtime'\nimport '@hermes/plugin-sdk/status'\nimport '@hermes/plugin-sdk'\nexport default {}\n",
        );
        assert_eq!(
            check_desktop_entry_syntax(&plugin),
            DesktopEntrySyntax::Parsed {
                entry: "desktop/plugin.js".to_owned()
            }
        );

        // Text that only looks like an import is not an import.
        write(
            &entry,
            &format!("{source}\nconst copy = \"import x from './text.js'\""),
        );
        assert!(matches!(
            check_desktop_entry_syntax(&plugin),
            DesktopEntrySyntax::Parsed { .. }
        ));

        // Every import outside the map is refused, named in the message.
        write(
            &entry,
            &format!("import x from './helper.js'\nimport 'lodash'\n{source}"),
        );
        match check_desktop_entry_syntax(&plugin) {
            DesktopEntrySyntax::Refused { reason, .. } => {
                assert!(reason.contains("./helper.js, lodash"), "{reason}");
                assert!(reason.contains("which the app refuses to load"), "{reason}");
                assert!(
                    reason.contains(&format!(
                        "(only {} can be imported)",
                        LOADABLE_IMPORTS.join(", ")
                    )),
                    "{reason}"
                );
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn a_root_entry_takes_precedence_over_the_desktop_entry() {
        if find_hermes_node().is_none() {
            return;
        }
        let temp = temp_dir();
        let plugin = temp.path().join("root-entry");
        write(&plugin.join("plugin.yaml"), "name: root-entry\n");
        create_dir_all(&plugin.join("desktop"));
        // A valid desktop entry beside a broken root entry: the root is the
        // one the loader reads, so the report names it.
        write(
            &plugin.join("desktop/plugin.js"),
            "import { definePlugin } from '@hermes/plugin-sdk'\nexport default definePlugin({ id: 'desk' })\n",
        );
        write(&plugin.join("plugin.js"), "export default {");
        match check_desktop_entry_syntax(&plugin) {
            DesktopEntrySyntax::Refused { entry, reason } => {
                assert_eq!(entry, "plugin.js");
                assert!(reason.starts_with("plugin.js"), "{reason}");
            }
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn syntax_error_extracts_the_line_and_the_reason() {
        let stderr = b"[stdin]:2\nexport default definePlugin({ id: 'desk' }\nSyntaxError: missing ) after argument list\n";
        assert_eq!(
            syntax_error(stderr, "desktop/plugin.js").as_deref(),
            Some(
                "desktop/plugin.js:2 is not valid JavaScript, so the app cannot load it: missing ) after argument list"
            )
        );
        // Without the `[stdin]:` anchor the location is dropped.
        assert_eq!(
            syntax_error(b"SyntaxError: Unexpected token", "plugin.js").as_deref(),
            Some("plugin.js is not valid JavaScript, so the app cannot load it: Unexpected token")
        );
        // The last SyntaxError line wins.
        assert_eq!(
            syntax_error(b"SyntaxError: first\nSyntaxError: second", "plugin.js").as_deref(),
            Some("plugin.js is not valid JavaScript, so the app cannot load it: second")
        );
        // No SyntaxError line: nothing to report.
        assert_eq!(syntax_error(b"Warning: noisy", "plugin.js"), None);
        // The reason is capped at 160 characters.
        let long = "x".repeat(200);
        let reason = syntax_error(format!("SyntaxError: {long}").as_bytes(), "plugin.js")
            .unwrap_or_default();
        assert!(reason.contains(&"x".repeat(160)), "{reason}");
        assert!(!reason.contains(&"x".repeat(161)), "{reason}");
    }

    #[cfg(unix)]
    #[test]
    #[allow(clippy::unwrap_used)]
    fn oversized_node_output_does_not_deadlock_and_fails_closed() {
        use std::os::unix::fs::PermissionsExt;

        let temp = temp_dir();
        let plugin = temp.path().join("noisy");
        write(&plugin.join("plugin.yaml"), "name: noisy\n");
        create_dir_all(&plugin.join("desktop"));
        write(&plugin.join("desktop/plugin.js"), "export default {}\n");
        let node = temp.path().join("fake-node");
        write(
            &node,
            "#!/bin/sh\nyes x | head -c 200000\nyes y | head -c 200000 >&2\nexit 0\n",
        );
        fs::set_permissions(&node, fs::Permissions::from_mode(0o755)).unwrap();
        let root = plugin.canonicalize().unwrap();
        match check_desktop_entry_with_node(&root, "desktop/plugin.js", &node) {
            DesktopEntrySyntax::Invalid { entry, reason } => {
                assert_eq!(entry, "desktop/plugin.js");
                assert!(reason.contains("exceeded"), "{reason}");
            }
            other => panic!("expected fail-closed invalid result, got {other:?}"),
        }
    }

    #[test]
    #[allow(clippy::unwrap_used)]
    fn missing_node_executable_is_skipped_not_invalid() {
        let temp = temp_dir();
        let plugin = temp.path().join("missing-node");
        write(&plugin.join("plugin.yaml"), "name: missing-node\n");
        create_dir_all(&plugin.join("desktop"));
        write(&plugin.join("desktop/plugin.js"), "export default {}\n");
        let root = plugin.canonicalize().unwrap();
        let missing = temp.path().join("no-such-node-executable");
        match check_desktop_entry_with_node(&root, "desktop/plugin.js", &missing) {
            DesktopEntrySyntax::Skipped { entry, .. } => {
                assert_eq!(entry, "desktop/plugin.js");
            }
            other => panic!("expected skipped result, got {other:?}"),
        }
    }

    #[test]
    fn refused_imports_message_lists_them_sorted() {
        let refused = std::collections::BTreeSet::from(["lodash", "./helper.js"]);
        let message = refused_imports_message("plugin.js", &refused);
        assert_eq!(
            message,
            "plugin.js imports ./helper.js, lodash, which the app refuses to load: \
             bundle it into the file (only @hermes/plugin-sdk, @hermes/plugin-sdk/status, \
             react, react/jsx-runtime, react/jsx-dev-runtime can be imported)"
        );
    }
}
