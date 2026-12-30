//! Wave 11 Lane 11A gateway authentication and ACP hardening.
//!
//! Pure Rust ports of the upstream fixes in `64f438a4f22..452c9a55570`:
//! dashboard API docs gating, ACP home startup-file confinement and error-cause
//! scrubbing, typed approval disambiguation, bot slash-command permissions,
//! `/agents` session scoping, empty toolset picks, session-search profile
//! opt-out, and IRC nick allowlists.

#![forbid(unsafe_code)]
#![cfg_attr(test, allow(clippy::unwrap_used, clippy::expect_used))]

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use hermes_agent::redact_for_egress;
use hermes_security::Redactor;
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::editor_save_and_browser_tabs::{EditorTargetSnapshot, capture_editor_target};

// ---------------------------------------------------------------------------
// Dashboard API docs behind authentication
// ---------------------------------------------------------------------------

/// Authenticated location of the OpenAPI route map.
pub const DASHBOARD_OPENAPI_PATH: &str = "/api/openapi.json";

/// FastAPI's legacy root OpenAPI document path (removed by this hardening).
pub const LEGACY_OPENAPI_PATH: &str = "/openapi.json";

/// Swagger UI path (disabled; `/docs` now belongs to the dashboard SPA).
pub const SWAGGER_DOCS_PATH: &str = "/docs";

/// ReDoc path (disabled).
pub const REDOC_PATH: &str = "/redoc";

/// FastAPI's OAuth2 redirect helper path (disabled).
pub const OAUTH2_REDIRECT_PATH: &str = "/docs/oauth2-redirect";

/// Dashboard API docs routing configuration.
#[derive(Clone, PartialEq, Eq)]
pub struct DashboardApiDocsConfig {
    /// Where the OpenAPI schema is mounted. Must sit under `/api/`.
    pub openapi_url: String,
    /// Swagger UI URL, if enabled. Hardening requires `None`.
    pub docs_url: Option<String>,
    /// ReDoc URL, if enabled. Hardening requires `None`.
    pub redoc_url: Option<String>,
}

impl fmt::Debug for DashboardApiDocsConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DashboardApiDocsConfig")
            .field(
                "openapi_url",
                &Redactor::redact_text(&self.openapi_url, None),
            )
            .field(
                "docs_url",
                &self
                    .docs_url
                    .as_deref()
                    .map(|url| Redactor::redact_text(url, None)),
            )
            .field(
                "redoc_url",
                &self
                    .redoc_url
                    .as_deref()
                    .map(|url| Redactor::redact_text(url, None)),
            )
            .finish()
    }
}

impl DashboardApiDocsConfig {
    /// Upstream hardened configuration: schema under `/api/`, Swagger/ReDoc off.
    #[must_use]
    pub fn hardened() -> Self {
        Self {
            openapi_url: DASHBOARD_OPENAPI_PATH.to_owned(),
            docs_url: None,
            redoc_url: None,
        }
    }

    /// Whether the configuration hides root docs and puts the schema behind
    /// `/api/` authentication gates.
    #[must_use]
    pub fn is_hardened(&self) -> bool {
        self.openapi_url.starts_with("/api/")
            && !self.openapi_url.contains(['?', '#', '\\'])
            && self.docs_url.is_none()
            && self.redoc_url.is_none()
    }
}

/// Decision for a dashboard docs/openapi path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiDocsDecision {
    /// Unauthenticated request: deny before reading or emitting any schema.
    Unauthorized,
    /// Serve the authenticated OpenAPI document.
    OpenApiSchema,
    /// Serve the dashboard SPA page (never Swagger/ReDoc).
    SpaPage,
    /// No such document/route.
    NotFound,
}

fn strip_query(path: &str) -> &str {
    path.split('?').next().unwrap_or(path)
}

/// Whether a path must pass dashboard authentication.
///
/// Root `/docs`, `/redoc`, `/openapi.json` and `/docs/oauth2-redirect` are
/// never public, and `/api/openapi.json` follows the `/api/` rule.
#[must_use]
pub fn dashboard_route_requires_auth(path: &str) -> bool {
    let path = strip_query(path);
    matches!(
        path,
        LEGACY_OPENAPI_PATH
            | DASHBOARD_OPENAPI_PATH
            | SWAGGER_DOCS_PATH
            | REDOC_PATH
            | OAUTH2_REDIRECT_PATH
    ) || path.starts_with("/api/")
}

/// Resolve a docs/OpenAPI request against the dashboard auth gate.
///
/// Anonymous callers never receive schema on any spelling. Authenticated
/// callers receive `/api/openapi.json`; `/docs` serves the dashboard page when
/// a web build exists; legacy root documents and `/redoc` are gone.
#[must_use]
pub fn resolve_dashboard_docs_route(
    path: &str,
    authenticated: bool,
    has_spa_index: bool,
) -> ApiDocsDecision {
    let path = strip_query(path);
    if !authenticated
        && matches!(
            path,
            LEGACY_OPENAPI_PATH
                | DASHBOARD_OPENAPI_PATH
                | SWAGGER_DOCS_PATH
                | REDOC_PATH
                | OAUTH2_REDIRECT_PATH
        )
    {
        return ApiDocsDecision::Unauthorized;
    }
    match path {
        DASHBOARD_OPENAPI_PATH => ApiDocsDecision::OpenApiSchema,
        SWAGGER_DOCS_PATH if has_spa_index => ApiDocsDecision::SpaPage,
        _ => ApiDocsDecision::NotFound,
    }
}

/// Evaluate one docs request through both dashboard gates (sign-in gate or
/// session-token gate). Either gate returning false is unauthenticated.
#[must_use]
pub fn guard_dashboard_docs_path(
    path: &str,
    sign_in_gate_ok: bool,
    session_token_ok: bool,
    has_spa_index: bool,
) -> ApiDocsDecision {
    resolve_dashboard_docs_route(path, sign_in_gate_ok && session_token_ok, has_spa_index)
}

// ---------------------------------------------------------------------------
// ACP edit approval: home startup files, symlink chains, confinement
// ---------------------------------------------------------------------------

/// File names that are always sensitive to auto-approve edits.
pub const SENSITIVE_AUTO_APPROVE_NAMES: [&str; 5] = [
    ".env",
    ".env.local",
    ".env.production",
    "id_rsa",
    "id_ed25519",
];

/// Home-relative folders whose files run at login or the next shell/git
/// command. A dotfile directly in the home folder also counts.
pub const SENSITIVE_AUTO_APPROVE_HOME_DIRS: &[&[&str]] = &[
    &[".bashrc.d"],
    &[".config", "autostart"],
    &[".config", "systemd"],
    &[".config", "environment.d"],
    &[".config", "plasma-workspace", "env"],
    &[".config", "fish"],
    &[".local", "share", "fish", "vendor_conf.d"],
    &[".config", "nushell"],
    &[".config", "powershell"],
    &[".config", "git"],
    &[".local", "share", "systemd"],
    &["library", "launchagents"],
    &["documents", "powershell"],
    &["documents", "windowspowershell"],
];

const MAX_SYMLINK_HOPS: usize = 40;
const MAX_PATH_NAMES: usize = 1000;

/// Auto-approve policy for ACP editor edits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EditAutoApprovePolicy {
    /// Always ask.
    Ask,
    /// Auto-approve only inside the workspace/temp.
    WorkspaceSession,
    /// Auto-approve anywhere except sensitive paths.
    Session,
}

impl EditAutoApprovePolicy {
    /// Parse the upstream policy string.
    #[must_use]
    pub fn parse(raw: &str) -> Self {
        match raw.trim() {
            "session" => Self::Session,
            "workspace_session" => Self::WorkspaceSession,
            _ => Self::Ask,
        }
    }
}

/// Proposed edit paths used by the approval decision.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditProposal {
    /// Display/canonical target path.
    pub path: PathBuf,
    /// Authoritative set of targets; empty means `path` alone.
    pub paths: Vec<PathBuf>,
    /// Target paths exactly as the model wrote them.
    pub literal_paths: Vec<PathBuf>,
    /// Optional task working folder for relative literals.
    pub base_dir: Option<PathBuf>,
    /// Text the primary target holds now, when the proposal read it.
    pub old_text: Option<String>,
    /// Text the edit writes: the replacement, or the exact patch body for a
    /// patch call.
    pub new_text: Option<String>,
}

impl EditProposal {
    /// Construct a single-target proposal.
    #[must_use]
    pub fn new(path: impl Into<PathBuf>) -> Self {
        let path = path.into();
        Self {
            literal_paths: vec![path.clone()],
            path,
            paths: Vec::new(),
            base_dir: None,
            old_text: None,
            new_text: None,
        }
    }

    /// Add an additional target path and its literal spelling.
    #[must_use]
    pub fn with_target(mut self, target: impl Into<PathBuf>) -> Self {
        let target = target.into();
        self.paths.push(target.clone());
        self.literal_paths.push(target);
        self
    }

    /// Set the task working folder for relative literals.
    #[must_use]
    pub fn with_base_dir(mut self, base: impl Into<PathBuf>) -> Self {
        self.base_dir = Some(base.into());
        self
    }

    /// Attach the change the approval card shows for the primary target.
    #[must_use]
    pub fn with_change(mut self, old_text: Option<String>, new_text: String) -> Self {
        self.old_text = old_text;
        self.new_text = Some(new_text);
        self
    }
}

/// Error walking symlinks on the way to an edit target.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditApprovalError {
    /// A symlink loop or chain exceeded the system limit.
    SymlinkLoop(PathBuf),
    /// Too many aliases were accumulated for one target.
    TooManyNames(PathBuf),
    /// Filesystem failure.
    Io {
        /// Affected path.
        path: PathBuf,
        /// Stable error kind.
        kind: io::ErrorKind,
    },
}

impl fmt::Display for EditApprovalError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SymlinkLoop(path) => {
                write!(formatter, "symlink loop while resolving {}", path.display())
            }
            Self::TooManyNames(path) => {
                write!(
                    formatter,
                    "too many path aliases while resolving {}",
                    path.display()
                )
            }
            Self::Io { path, kind } => {
                write!(
                    formatter,
                    "path resolution failed at {} ({kind:?})",
                    path.display()
                )
            }
        }
    }
}

impl std::error::Error for EditApprovalError {}

fn strip_windows_verbatim_prefix(path: &Path) -> PathBuf {
    let raw = path.to_string_lossy();
    if let Some(rest) = raw.strip_prefix(r"\\?\UNC\") {
        PathBuf::from(format!(r"\\{rest}"))
    } else if let Some(rest) = raw.strip_prefix(r"\\?\") {
        PathBuf::from(rest)
    } else {
        path.to_path_buf()
    }
}

fn absolute_or_current(path: &Path) -> io::Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

fn resolve_following_existing(path: &Path) -> io::Result<PathBuf> {
    let absolute = absolute_or_current(path)?;
    if absolute.exists() {
        return Ok(strip_windows_verbatim_prefix(&fs::canonicalize(&absolute)?));
    }
    let mut missing: Vec<std::ffi::OsString> = Vec::new();
    let mut probe = absolute.as_path();
    loop {
        if probe.exists() {
            let mut resolved = fs::canonicalize(probe)?;
            for component in missing.iter().rev() {
                resolved.push(component);
            }
            return Ok(strip_windows_verbatim_prefix(&resolved));
        }
        let Some(name) = probe.file_name() else {
            return Ok(strip_windows_verbatim_prefix(&absolute));
        };
        missing.push(name.to_os_string());
        let Some(parent) = probe.parent() else {
            return Ok(strip_windows_verbatim_prefix(&absolute));
        };
        probe = parent;
    }
}

fn path_parts_lower(path: &Path) -> Vec<String> {
    path.components()
        .filter_map(|component| match component {
            Component::Normal(value) => Some(value.to_string_lossy().to_lowercase()),
            Component::RootDir => Some("/".to_owned()),
            Component::Prefix(prefix) => Some(prefix.as_os_str().to_string_lossy().to_lowercase()),
            Component::CurDir | Component::ParentDir => None,
        })
        .collect()
}

/// Whether `candidate` is a dotfile directly in any of `homes`, or lies in a
/// sensitive home startup/config folder.
#[must_use]
pub fn is_home_startup_or_config_file(candidate: &Path, homes: &[PathBuf]) -> bool {
    let parts = path_parts_lower(candidate);
    for home in homes {
        let base = path_parts_lower(home);
        if base.is_empty() || parts.len() <= base.len() {
            continue;
        }
        if parts[..base.len()] != base[..] {
            continue;
        }
        let rest = &parts[base.len()..];
        if rest.len() == 1 && rest[0].starts_with('.') {
            return true;
        }
        if SENSITIVE_AUTO_APPROVE_HOME_DIRS.iter().any(|folder| {
            rest.len() >= folder.len()
                && rest[..folder.len()]
                    .iter()
                    .zip(folder.iter())
                    .all(|(left, right)| left.as_str() == *right)
        }) {
            return true;
        }
    }
    false
}

/// Whether a candidate path is sensitive for autonomous edit approval.
#[must_use]
pub fn path_is_sensitive(candidate: &Path, homes: &[PathBuf]) -> bool {
    let lowered: BTreeSet<String> = candidate
        .components()
        .filter_map(|component| match component {
            Component::Normal(value) => Some(value.to_string_lossy().to_lowercase()),
            _ => None,
        })
        .collect();
    let name_sensitive = candidate
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .is_some_and(|name| SENSITIVE_AUTO_APPROVE_NAMES.contains(&name.as_str()));
    lowered.contains(".git")
        || lowered.contains(".ssh")
        || name_sensitive
        || is_home_startup_or_config_file(candidate, homes)
}

/// Whether a path as written or symlink-resolved targets a sensitive file.
///
/// Unresolvable paths fail closed (`true`, ask).
#[must_use]
pub fn is_sensitive_auto_approve_path(path: &Path, homes: &[PathBuf]) -> bool {
    if path_is_sensitive(path, homes) {
        return true;
    }
    match resolve_following_existing(path) {
        Ok(resolved) => path_is_sensitive(&resolved, homes),
        Err(_) => true,
    }
}

fn root_anchor(path: &Path) -> PathBuf {
    let mut anchor = PathBuf::new();
    for component in path.components() {
        match component {
            Component::Prefix(prefix) => anchor.push(prefix.as_os_str()),
            Component::RootDir => {
                anchor.push(std::path::MAIN_SEPARATOR_STR);
                break;
            }
            _ => break,
        }
    }
    anchor
}

fn walk_names(
    step: &Path,
    way: &mut Vec<(PathBuf, BTreeSet<PathBuf>)>,
    links: &mut usize,
    original: &Path,
) -> Result<(), EditApprovalError> {
    if step.has_root() || way.is_empty() {
        let anchor = root_anchor(step);
        let base = if anchor.as_os_str().is_empty() {
            std::env::current_dir().map_err(|error| EditApprovalError::Io {
                path: original.to_path_buf(),
                kind: error.kind(),
            })?
        } else {
            anchor
        };
        let root = fs::canonicalize(&base)
            .map_or_else(|_| base, |path| strip_windows_verbatim_prefix(&path));
        way.clear();
        let mut names = BTreeSet::new();
        names.insert(root.clone());
        way.push((root, names));
    }
    for component in step.components() {
        match component {
            Component::Prefix(_) | Component::RootDir | Component::CurDir => {}
            Component::ParentDir => {
                if way.len() > 1 {
                    way.pop();
                }
            }
            Component::Normal(name) => {
                let Some((real_parent, names_parent)) = way.last().cloned() else {
                    return Err(EditApprovalError::Io {
                        path: original.to_path_buf(),
                        kind: io::ErrorKind::InvalidInput,
                    });
                };
                let real = real_parent.join(name);
                let names: BTreeSet<PathBuf> = names_parent
                    .iter()
                    .map(|parent_name| parent_name.join(name))
                    .collect();
                match fs::read_link(&real) {
                    Ok(target) => {
                        *links += 1;
                        if *links > MAX_SYMLINK_HOPS {
                            return Err(EditApprovalError::SymlinkLoop(original.to_path_buf()));
                        }
                        if names.len() > MAX_PATH_NAMES {
                            return Err(EditApprovalError::TooManyNames(original.to_path_buf()));
                        }
                        let target = strip_windows_verbatim_prefix(&target);
                        walk_names(&target, way, links, original)?;
                        if let Some((_, current_names)) = way.last_mut() {
                            current_names.extend(names);
                        }
                    }
                    Err(_) => way.push((real, names)),
                }
            }
        }
    }
    Ok(())
}

/// Every path that names the file `path` opens, collected by following one
/// symlink at a time and applying `..` where the system does.
///
/// # Errors
///
/// Returns [`EditApprovalError`] when a link chain loops, exceeds 40 links, or
/// accumulates too many aliases.
pub fn names_on_the_way(path: &Path) -> Result<BTreeSet<PathBuf>, EditApprovalError> {
    let absolute = absolute_or_current(path).map_err(|error| EditApprovalError::Io {
        path: path.to_path_buf(),
        kind: error.kind(),
    })?;
    let mut way = Vec::new();
    let mut links = 0_usize;
    walk_names(&absolute, &mut way, &mut links, path)?;
    Ok(way.last().map_or_default(|(_, names)| names.clone()))
}

fn expand_literal_candidates(literal: &Path, homes: &[PathBuf]) -> Vec<PathBuf> {
    let raw = literal.to_string_lossy();
    if raw == "~" {
        return homes.to_vec();
    }
    if let Some(rest) = raw.strip_prefix("~/") {
        let mut expanded = Vec::new();
        for home in homes {
            expanded.push(home.join(rest));
        }
        if expanded.is_empty() {
            expanded.push(literal.to_path_buf());
        }
        return expanded;
    }
    vec![literal.to_path_buf()]
}

/// Decide whether an ACP edit proposal may bypass the prompt.
///
/// Sensitive paths, home startup/config files, linked home entries, link loops,
/// and workspace escapes always ask. `cwd` supplies the base for relative
/// literals; `temp_dir` overrides the platform temp directory.
#[must_use]
pub fn should_auto_approve_edit(
    proposal: &EditProposal,
    policy: EditAutoApprovePolicy,
    cwd: Option<&Path>,
    homes: &[PathBuf],
    temp_dir: Option<&Path>,
) -> bool {
    if policy == EditAutoApprovePolicy::Ask {
        return false;
    }
    let paths: Vec<PathBuf> = if proposal.paths.is_empty() {
        vec![proposal.path.clone()]
    } else {
        proposal.paths.clone()
    };
    if paths
        .iter()
        .any(|path| is_sensitive_auto_approve_path(path, homes))
    {
        return false;
    }
    let mut literal_candidates = Vec::new();
    for literal in &proposal.literal_paths {
        literal_candidates.extend(expand_literal_candidates(literal, homes));
    }
    if literal_candidates.is_empty() {
        literal_candidates.extend(paths.iter().cloned());
    }
    let all_absolute = literal_candidates.iter().all(|path| path.is_absolute());
    let base = if all_absolute {
        PathBuf::new()
    } else {
        proposal
            .base_dir
            .clone()
            .or_else(|| cwd.map(PathBuf::from))
            .unwrap_or_else(|| PathBuf::from("."))
    };
    let mut walked = Vec::new();
    for literal in &literal_candidates {
        walked.push(base.join(literal));
    }
    for path in &paths {
        walked.push(path.clone());
    }
    let mut all_names: BTreeSet<PathBuf> = BTreeSet::new();
    for literal in &literal_candidates {
        if path_is_sensitive(literal, homes) {
            return false;
        }
        all_names.insert(literal.clone());
    }
    for walked_path in &walked {
        match names_on_the_way(walked_path) {
            Ok(names) => all_names.extend(names),
            Err(_) => return false,
        }
    }
    if all_names.iter().any(|name| path_is_sensitive(name, homes)) {
        return false;
    }
    if policy == EditAutoApprovePolicy::Session {
        return true;
    }
    let workspace = cwd
        .map(resolve_following_existing)
        .and_then(Result::ok)
        .or_else(|| std::env::current_dir().ok());
    let temp_root = temp_dir
        .map(Path::to_path_buf)
        .or_else(|| Some(std::env::temp_dir()))
        .and_then(|path| resolve_following_existing(&path).ok());
    paths.iter().all(|path| {
        let Ok(resolved) = resolve_following_existing(path) else {
            return false;
        };
        let in_workspace = workspace
            .as_ref()
            .is_some_and(|root| resolved.starts_with(root));
        let in_temp = temp_root
            .as_ref()
            .is_some_and(|root| resolved.starts_with(root));
        in_workspace || in_temp
    })
}

// ---------------------------------------------------------------------------
// Multi-file patch approval previews and stale approval refusal
// ---------------------------------------------------------------------------

/// One file of a multi-file patch approval card: what it holds now and what
/// the edit leaves behind.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EditFileChange {
    path: String,
    old_text: Option<String>,
    new_text: String,
}

impl EditFileChange {
    /// A change for one file of the card.
    #[must_use]
    pub fn new(
        path: impl Into<String>,
        old_text: Option<String>,
        new_text: impl Into<String>,
    ) -> Self {
        Self {
            path: path.into(),
            old_text,
            new_text: new_text.into(),
        }
    }

    /// Path the diff is drawn for.
    #[must_use]
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Text the file holds now; `None` when it does not exist yet.
    #[must_use]
    pub fn old_text(&self) -> Option<&str> {
        self.old_text.as_deref()
    }

    /// Text the edit leaves behind; empty once a delete removes the file.
    #[must_use]
    pub fn new_text(&self) -> &str {
        &self.new_text
    }
}

/// Every path a V4A patch body names, in first-touched order.
///
/// `*** Update File:`, `*** Add File:`, and `*** Delete File:` headers name one
/// path each, and `*** Move File: a -> b` names both endpoints, so a move never
/// hides the file it empties behind the one it fills.
#[must_use]
pub fn v4a_patch_paths(patch_body: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch_body.lines() {
        let trimmed = line.trim_start();
        let Some(after_stars) = trimmed.strip_prefix("***") else {
            continue;
        };
        let after_stars = after_stars.trim_start();
        let Some((keyword, rest)) = after_stars.split_once(char::is_whitespace) else {
            continue;
        };
        let Some(rest) = rest.trim_start().strip_prefix("File:") else {
            continue;
        };
        let rest = rest.trim_start();
        match keyword {
            "Update" | "Add" | "Delete" => {
                push_path(&mut paths, rest);
            }
            "Move" => {
                if let Some((from, to)) = rest.split_once("->") {
                    push_path(&mut paths, from);
                    push_path(&mut paths, to);
                }
            }
            _ => {}
        }
    }
    paths
}

/// Every path a unified diff body names, in first-touched order.
///
/// `--- old` and `+++ new` headers name their files, with the `a/` and `b/`
/// prefixes git spellings carry stripped; `rename from` and `rename to` name
/// both endpoints of a pure rename, and `diff --git a/<p1> b/<p2>` names both
/// endpoints of a binary diff, so neither ever hides the file it empties
/// behind the one it fills. `/dev/null` names nothing.
fn unified_diff_paths(patch_body: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for line in patch_body.lines() {
        if let Some(rest) = line.strip_prefix("diff --git ") {
            // Both endpoints of the header, so a pure rename or a binary
            // diff - which carry no ---/+++ lines at all - still name the
            // file they move. A spelling this parser does not model is left
            // to the headers that follow it.
            let mut sides = rest.trim().split_whitespace();
            if let (Some(old), Some(new)) = (sides.next(), sides.next())
                && sides.next().is_none()
            {
                push_path(&mut paths, old.strip_prefix("a/").unwrap_or(old));
                push_path(&mut paths, new.strip_prefix("b/").unwrap_or(new));
            }
            continue;
        }
        if let Some(rest) = line
            .strip_prefix("rename from ")
            .or_else(|| line.strip_prefix("rename to "))
        {
            push_path(&mut paths, rest.trim());
            continue;
        }
        let Some(rest) = line
            .strip_prefix("--- ")
            .or_else(|| line.strip_prefix("+++ "))
        else {
            continue;
        };
        let rest = rest.trim();
        if rest == "/dev/null" {
            continue;
        }
        let stripped = rest
            .strip_prefix("a/")
            .or_else(|| rest.strip_prefix("b/"))
            .unwrap_or(rest);
        push_path(&mut paths, stripped);
    }
    paths
}

/// Trim one patch-named path and keep it when it names anything.
fn push_path(paths: &mut Vec<String>, raw: &str) {
    let path = raw.trim();
    if !path.is_empty() {
        paths.push(path.to_owned());
    }
}

/// Every file a patch body changes, whichever shape it is written in, deduped
/// in first-touched order.
#[must_use]
pub fn patch_file_paths(patch_body: &str) -> Vec<String> {
    let mut paths = Vec::new();
    for path in v4a_patch_paths(patch_body)
        .into_iter()
        .chain(unified_diff_paths(patch_body))
    {
        if !paths.contains(&path) {
            paths.push(path);
        }
    }
    paths
}

/// Largest total text one approval card renders across its file changes
/// (256 KiB).
pub const MAX_EDIT_APPROVAL_PREVIEW_BYTES: usize = 256 * 1024;

/// The diffs an ACP edit approval card shows: one per entry of `changes`, or
/// the proposal's own single payload when the card has no per-file changes.
///
/// A multi-file patch passes one change per file it touches, so the second and
/// third file are never hidden behind the first. The rendered text is bounded
/// to [`MAX_EDIT_APPROVAL_PREVIEW_BYTES`] in total, in first-touched order,
/// and a proposal that never read its target and carries no patch body
/// renders nothing: an empty replacement would invent a diff that does not
/// exist.
#[must_use]
pub fn edit_approval_file_changes(
    proposal: &EditProposal,
    changes: &[EditFileChange],
) -> Vec<EditFileChange> {
    if !changes.is_empty() {
        return bound_preview(changes.to_vec());
    }
    if proposal.old_text.is_none() && proposal.new_text.is_none() {
        return Vec::new();
    }
    bound_preview(vec![EditFileChange::new(
        proposal.path.display().to_string(),
        proposal.old_text.clone(),
        proposal.new_text.clone().unwrap_or_default(),
    )])
}

/// Truncate the rendered changes' text to [`MAX_EDIT_APPROVAL_PREVIEW_BYTES`]
/// in total, in order, always at a character boundary.
fn bound_preview(changes: Vec<EditFileChange>) -> Vec<EditFileChange> {
    let mut budget = MAX_EDIT_APPROVAL_PREVIEW_BYTES;
    changes
        .into_iter()
        .map(|change| EditFileChange {
            path: change.path,
            old_text: change
                .old_text
                .as_deref()
                .map(|old| take_bounded(old, &mut budget)),
            new_text: take_bounded(&change.new_text, &mut budget),
        })
        .collect()
}

/// Take at most the remaining `budget` bytes of `text`, never splitting a
/// character, and charge the bytes kept against the budget.
fn take_bounded(text: &str, budget: &mut usize) -> String {
    let mut end = text.len().min(*budget);
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    *budget -= end;
    text[..end].to_owned()
}

/// What is on disk now at every path an approved edit names.
///
/// A multi-file patch snapshots every file it names - never only the first -
/// so a change to a later file refuses the approval as surely as a change to
/// the first. The proposal's own primary target is snapshotted even when the
/// proposal carries other targets, so `EditProposal::new(primary)
/// .with_target(other)` watches both. Relative names anchor against the
/// proposal's base folder, then `cwd`, then the current directory.
#[must_use]
pub fn edit_touch_snapshot(
    proposal: &EditProposal,
    patch_body: Option<&str>,
    cwd: Option<&Path>,
) -> BTreeMap<PathBuf, EditorTargetSnapshot> {
    let mut names: Vec<PathBuf> = Vec::new();
    if !proposal.path.as_os_str().is_empty() {
        names.push(proposal.path.clone());
    }
    for path in &proposal.paths {
        if !names.contains(path) {
            names.push(path.clone());
        }
    }
    if let Some(body) = patch_body {
        for path in patch_file_paths(body) {
            let name = PathBuf::from(path);
            if !names.contains(&name) {
                names.push(name);
            }
        }
    }
    let base = proposal
        .base_dir
        .clone()
        .or_else(|| cwd.map(Path::to_path_buf));
    let mut touched = BTreeMap::new();
    for name in names {
        let anchored = if name.is_absolute() {
            name
        } else {
            base.clone()
                .unwrap_or_else(|| PathBuf::from("."))
                .join(name)
        };
        let snapshot = capture_editor_target(&anchored);
        touched.insert(anchored, snapshot);
    }
    touched
}

/// The first target whose on-disk state no longer matches the approval
/// snapshot, or `None` when every named file is exactly as it was.
///
/// Fail-closed: a target whose capture could not be verified then or cannot
/// be verified now never counts as unchanged.
#[must_use]
pub fn approval_still_applies(
    touched: &BTreeMap<PathBuf, EditorTargetSnapshot>,
    now: &BTreeMap<PathBuf, EditorTargetSnapshot>,
) -> Option<PathBuf> {
    touched.iter().find_map(|(path, snapshot)| {
        let unchanged = now
            .get(path)
            .is_some_and(|current| current.verifiably_equal(snapshot));
        (!unchanged).then(|| path.clone())
    })
}

/// Why an approval whose target moved under it is refused fail-closed.
#[must_use]
pub fn stale_approval_message(changed: &Path) -> String {
    format!(
        "Edit approval no longer applies: {} changed while the approval was open. \
         Nothing was modified. Read the file again and propose the edit anew.",
        changed.display()
    )
}

// ---------------------------------------------------------------------------
// ACP external-agent error causes: scrubbed, bounded, never steering recovery
// ---------------------------------------------------------------------------

/// Maximum characters retained from an external agent's `error.data` cause.
pub const RPC_ERROR_DATA_MAX_CHARS: usize = 1000;

/// ACP JSON-RPC error code meaning the agent CLI is not signed in.
pub const ACP_AUTH_REQUIRED_CODE: i64 = -32000;

fn json_dumps_pythonish(value: &Value) -> String {
    match value {
        Value::Null => "null".to_owned(),
        Value::Bool(boolean) => boolean.to_string(),
        Value::Number(number) => number.to_string(),
        Value::String(text) => {
            serde_json::to_string(text).unwrap_or_else(|_| "\"[unserializable]\"".to_owned())
        }
        Value::Array(items) => {
            let rendered: Vec<String> = items.iter().map(json_dumps_pythonish).collect();
            format!("[{}]", rendered.join(", "))
        }
        Value::Object(map) => {
            let rendered: Vec<String> = map
                .iter()
                .map(|(key, item)| {
                    let key = serde_json::to_string(key)
                        .unwrap_or_else(|_| "\"[unserializable]\"".to_owned());
                    format!("{key}: {}", json_dumps_pythonish(item))
                })
                .collect();
            format!("{{{}}}", rendered.join(", "))
        }
    }
}

fn value_as_message_text(value: &Value) -> String {
    match value {
        Value::Null => String::new(),
        Value::String(text) => text.clone(),
        other => json_dumps_pythonish(other),
    }
}

/// The JSON-RPC error's `message` alone, never its free-text `data` cause.
#[must_use]
pub fn rpc_error_message(err: &Value) -> String {
    match err {
        Value::Object(map) => {
            let message = map.get("message").map_or_default(value_as_message_text);
            if message.is_empty() {
                json_dumps_pythonish(err)
            } else {
                message
            }
        }
        other => value_as_message_text(other),
    }
}

/// The masked, bounded `error.data` cause (empty when it repeats the message).
///
/// Secrets are masked with the outbound scrub before the length cut so half a
/// credential cannot slip past masking. The result is display-only and is never
/// joined into error classification text.
#[must_use]
pub fn rpc_error_detail(err: &Value) -> String {
    let Value::Object(map) = err else {
        return String::new();
    };
    let Some(data) = map.get("data") else {
        return String::new();
    };
    if data.is_null() {
        return String::new();
    }
    let detail = match data {
        Value::String(text) => text.trim().to_owned(),
        other => json_dumps_pythonish(other),
    };
    let message = map.get("message").map_or_default(value_as_message_text);
    if detail == message.trim() {
        return String::new();
    }
    let masked = redact_for_egress(&detail, None, true);
    if masked.chars().count() <= RPC_ERROR_DATA_MAX_CHARS {
        masked
    } else {
        let mut bounded: String = masked.chars().take(RPC_ERROR_DATA_MAX_CHARS).collect();
        bounded.push('\u{2026}');
        bounded
    }
}

/// Failure whose free-text external cause lives only in `display_text`.
///
/// `Display`/classification uses `message` only, so a backtrace naming
/// `max_tokens` or `usage limit` inside `data` never turns a retryable failure
/// into compression or billing. `Debug` is redacted.
#[derive(Clone, PartialEq, Eq)]
pub struct ReportedCauseError {
    message: String,
    display_text: String,
}

impl ReportedCauseError {
    /// Build an error with a classification-safe message and masked display text.
    #[must_use]
    pub fn new(message: impl Into<String>, display_text: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            display_text: display_text.into(),
        }
    }

    /// Classification-safe text (never includes external `data`).
    #[must_use]
    pub fn message(&self) -> &str {
        &self.message
    }

    /// Human-facing masked text including the external cause.
    #[must_use]
    pub fn display_text(&self) -> &str {
        &self.display_text
    }
}

impl fmt::Display for ReportedCauseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl fmt::Debug for ReportedCauseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ReportedCauseError")
            .field("message", &Redactor::redact_text(&self.message, None))
            .field(
                "display_text",
                &Redactor::redact_text(&self.display_text, None),
            )
            .finish()
    }
}

impl std::error::Error for ReportedCauseError {}

/// Build the ACP request error for an external agent's JSON-RPC error object.
#[must_use]
pub fn reported_cause_from_rpc_error(
    label: &str,
    method: &str,
    err: &Value,
    auth_required_hint: Option<&str>,
) -> ReportedCauseError {
    let message = rpc_error_message(err);
    let detail = rpc_error_detail(err);
    let text = format!("{label} {method} failed: {message}");
    let auth_required = err
        .as_object()
        .and_then(|map| map.get("code"))
        .and_then(Value::as_i64)
        == Some(ACP_AUTH_REQUIRED_CODE);
    let hint = if auth_required {
        auth_required_hint
            .filter(|value| !value.is_empty())
            .map_or_else(String::new, |value| format!(" {value}"))
    } else {
        String::new()
    };
    let display_text = if detail.is_empty() {
        format!("{text}{hint}")
    } else {
        format!("{text}: {detail}{hint}")
    };
    ReportedCauseError::new(format!("{text}{hint}"), display_text)
}

/// The summary shown to people: masked cause included.
#[must_use]
pub fn summarize_reported_cause(error: &ReportedCauseError) -> String {
    error.display_text().to_owned()
}

/// Recovery classification class.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryReason {
    /// Billing/usage stopped.
    Billing,
    /// Context-window overflow.
    ContextOverflow,
    /// Content-policy refusal.
    PolicyRefusal,
    /// Rate limit.
    RateLimit,
    /// Unclassified; retryable.
    Unknown,
}

/// Recovery decision derived only from classification-safe error text.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RecoveryDecision {
    /// Failure class.
    pub reason: RecoveryReason,
    /// Whether retrying is safe.
    pub retryable: bool,
    /// Whether context compression may run.
    pub should_compress: bool,
}

/// Classify recovery from `message` only.
#[must_use]
pub fn classify_recovery_message(message: &str) -> RecoveryDecision {
    let combined = message.to_lowercase();
    if [
        "usage limit",
        "insufficient funds",
        "balance_depleted",
        "billing limit",
        "hard billing limit",
        "can only afford",
    ]
    .iter()
    .any(|needle| combined.contains(*needle))
    {
        return RecoveryDecision {
            reason: RecoveryReason::Billing,
            retryable: false,
            should_compress: false,
        };
    }
    if [
        "max_tokens",
        "maximum context",
        "context window",
        "context length",
        "context_length_exceeded",
    ]
    .iter()
    .any(|needle| combined.contains(*needle))
    {
        return RecoveryDecision {
            reason: RecoveryReason::ContextOverflow,
            retryable: true,
            should_compress: true,
        };
    }
    if ["content_filter", "content filter", "policy refusal"]
        .iter()
        .any(|needle| combined.contains(*needle))
    {
        return RecoveryDecision {
            reason: RecoveryReason::PolicyRefusal,
            retryable: false,
            should_compress: false,
        };
    }
    if combined.contains("rate limit") {
        return RecoveryDecision {
            reason: RecoveryReason::RateLimit,
            retryable: true,
            should_compress: false,
        };
    }
    RecoveryDecision {
        reason: RecoveryReason::Unknown,
        retryable: true,
        should_compress: false,
    }
}

/// Classify recovery from a [`ReportedCauseError`]'s classification-safe
/// message. The masked external cause never participates.
#[must_use]
pub fn classify_reported_cause(error: &ReportedCauseError) -> RecoveryDecision {
    classify_recovery_message(error.message())
}

// ---------------------------------------------------------------------------
// Bot slash-command permissions and peer-bot stand-ins
// ---------------------------------------------------------------------------

const ALWAYS_ALLOWED_FOR_USERS: [&str; 2] = ["help", "whoami"];
const DM_CHAT_TYPES: [&str; 4] = ["dm", "direct", "private", ""];
const TELEGRAM_PERSON_STAND_INS: [&str; 2] = ["1087968824", "136817688"];

fn retired_command_key(name: &str) -> &str {
    match name {
        "subgoal" => "goal-add",
        "codex-runtime" => "model-runtime",
        "egress" => "status-egress",
        "commands" => "help-pages",
        "topup" => "billing",
        "reload-mcp" => "reload-mcp",
        "reload-skills" => "reload-skills",
        other => other,
    }
}

/// One parsed configuration list/field from a platform's `extra` map.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct ExtraField {
    present_non_null: bool,
    is_list: bool,
    items: Vec<String>,
}

impl fmt::Debug for ExtraField {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let redacted_items: Vec<String> = self
            .items
            .iter()
            .map(|item| Redactor::redact_text(item, None))
            .collect();
        formatter
            .debug_struct("ExtraField")
            .field("present_non_null", &self.present_non_null)
            .field("is_list", &self.is_list)
            .field("items", &redacted_items)
            .finish()
    }
}

impl ExtraField {
    fn from_value(value: Option<&Value>) -> Self {
        let Some(value) = value else {
            return Self::default();
        };
        if value.is_null() {
            return Self::default();
        }
        let mut field = Self {
            present_non_null: true,
            is_list: value.is_array(),
            items: Vec::new(),
        };
        if let Some(items) = value.as_array() {
            for item in items {
                let text = value_as_message_text(item);
                let trimmed = text.trim();
                if !trimmed.is_empty() {
                    field.items.push(trimmed.to_owned());
                }
            }
        } else if let Some(text) = value.as_str() {
            for part in text.split(',') {
                let trimmed = part.trim();
                if !trimmed.is_empty() {
                    field.items.push(trimmed.to_owned());
                }
            }
        } else {
            let text = value_as_message_text(value);
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                field.items.push(trimmed.to_owned());
            }
        }
        field
    }
}

/// Parsed platform `extra` fields relevant to slash-command authorization.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct SlashExtra {
    fields: BTreeMap<String, ExtraField>,
}

impl fmt::Debug for SlashExtra {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SlashExtra")
            .field("fields", &self.fields)
            .finish()
    }
}

impl SlashExtra {
    /// Parse a platform `extra` JSON object, keeping only the access-control
    /// fields this module reads (credentials and unrelated fields are dropped).
    #[must_use]
    pub fn from_json(value: Option<&Value>) -> Self {
        const KNOWN_KEYS: [&str; 5] = [
            "allow_admin_from",
            "user_allowed_commands",
            "group_allow_admin_from",
            "group_user_allowed_commands",
            "bot_users",
        ];
        let mut fields = BTreeMap::new();
        if let Some(Value::Object(map)) = value {
            for (key, value) in map {
                if KNOWN_KEYS.contains(&key.as_str()) {
                    fields.insert(key.clone(), ExtraField::from_value(Some(value)));
                }
            }
        }
        Self { fields }
    }

    /// Parse an empty extra map.
    #[must_use]
    pub fn empty() -> Self {
        Self::default()
    }

    fn field(&self, key: &str) -> Option<&ExtraField> {
        self.fields.get(key)
    }

    /// Replace one field for tests/embedding.
    #[must_use]
    pub fn with_field(mut self, key: &str, value: Option<&Value>) -> Self {
        self.fields
            .insert(key.to_owned(), ExtraField::from_value(value));
        self
    }
}

/// Resolved slash-command policy for one scope.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SlashAccessPolicy {
    /// Whether gating is active.
    pub enabled: bool,
    /// Admin user ids.
    pub admin_user_ids: BTreeSet<String>,
    /// Commands non-admins may run (plus the help/whoami floor).
    pub user_allowed_commands: BTreeSet<String>,
}

impl SlashAccessPolicy {
    /// Gating disabled (everyone is admin).
    #[must_use]
    pub fn disabled() -> Self {
        Self::default()
    }

    /// Gated with nobody permitted (except help/whoami).
    #[must_use]
    pub fn fail_closed() -> Self {
        Self {
            enabled: true,
            admin_user_ids: BTreeSet::new(),
            user_allowed_commands: BTreeSet::new(),
        }
    }

    /// Whether `user_id` is an admin (disabled policy treats everyone as admin).
    #[must_use]
    pub fn is_admin(&self, user_id: Option<&str>) -> bool {
        if !self.enabled {
            return true;
        }
        let Some(user_id) = user_id.filter(|value| !value.trim().is_empty()) else {
            return false;
        };
        self.admin_user_ids.contains(user_id.trim())
    }

    fn user_runnable_commands(&self) -> BTreeSet<String> {
        let mut allowed = self.user_allowed_commands.clone();
        if allowed.contains("approve") {
            allowed.insert("deny".to_owned());
        }
        allowed
    }

    /// Whether `user_id` may run `canonical_cmd`.
    #[must_use]
    pub fn can_run(&self, user_id: Option<&str>, canonical_cmd: &str) -> bool {
        if self.is_admin(user_id) {
            return true;
        }
        !canonical_cmd.is_empty()
            && (ALWAYS_ALLOWED_FOR_USERS.contains(&canonical_cmd)
                || self.user_runnable_commands().contains(canonical_cmd))
    }
}

fn coerce_ids(field: Option<&ExtraField>) -> BTreeSet<String> {
    field.map_or_default(|field| field.items.iter().cloned().collect())
}

fn coerce_commands(field: Option<&ExtraField>) -> BTreeSet<String> {
    field.map_or_default(|field| {
        field
            .items
            .iter()
            .filter_map(|item| {
                let stripped = item.trim().trim_start_matches('/').to_lowercase();
                let normalized = stripped.replace('_', "-");
                let key = retired_command_key(&normalized);
                if key.is_empty() {
                    None
                } else {
                    Some(key.to_owned())
                }
            })
            .collect()
    })
}

/// Build a policy from parsed `extra` for `scope` (`"dm"` or `"group"`).
///
/// A bot (`is_bot`) is gated even without an admin list. For a bot, an
/// explicit empty DM command list permits nothing and does not fall back to the
/// group list; people retain the historical fallback.
#[must_use]
pub fn policy_from_extra(extra: &SlashExtra, scope: &str, is_bot: bool) -> SlashAccessPolicy {
    let (admin_key, cmd_key) = if scope == "group" {
        ("group_allow_admin_from", "group_user_allowed_commands")
    } else {
        ("allow_admin_from", "user_allowed_commands")
    };
    let admin_field = extra.field(admin_key);
    let command_field = extra.field(cmd_key);
    let admin_ids = coerce_ids(admin_field);
    let mut commands = coerce_commands(command_field);
    let explicit_empty_bot_list =
        is_bot && command_field.is_some_and(|field| field.present_non_null);
    if scope != "group" && commands.is_empty() && !explicit_empty_bot_list {
        commands = coerce_commands(extra.field("group_user_allowed_commands"));
    }
    let enabled = is_bot || !admin_ids.is_empty() || admin_field.is_some_and(|field| field.is_list);
    SlashAccessPolicy {
        enabled,
        admin_user_ids: admin_ids,
        user_allowed_commands: commands,
    }
}

/// Whether a sender is treated as a peer bot by slash access.
///
/// Telegram's GroupAnonymousBot and Channel_Bot stand-ins are people posting
/// through Telegram flags, so they keep people permissions.
#[must_use]
pub fn is_peer_bot(platform: &str, user_id: Option<&str>, is_bot: bool) -> bool {
    if !is_bot {
        return false;
    }
    let stand_in = platform.trim().eq_ignore_ascii_case("telegram")
        && user_id.is_some_and(|id| TELEGRAM_PERSON_STAND_INS.contains(&id.trim()));
    !stand_in
}

/// Resolve the policy for one chat type.
///
/// Blank/`None` chat type is ambiguous: when both scopes are gated, only what
/// both grant is allowed (intersection of admins and commands).
#[must_use]
pub fn policy_for_chat_type(
    extra: &SlashExtra,
    chat_type: Option<&str>,
    is_bot: bool,
) -> SlashAccessPolicy {
    let normalized = chat_type.map_or("", str::trim).to_lowercase();
    if !normalized.is_empty() {
        let scope = if DM_CHAT_TYPES.contains(&normalized.as_str()) {
            "dm"
        } else {
            "group"
        };
        return policy_from_extra(extra, scope, is_bot);
    }
    let dm = policy_from_extra(extra, "dm", is_bot);
    let group = policy_from_extra(extra, "group", is_bot);
    if dm.enabled && group.enabled {
        SlashAccessPolicy {
            enabled: true,
            admin_user_ids: dm
                .admin_user_ids
                .intersection(&group.admin_user_ids)
                .cloned()
                .collect(),
            user_allowed_commands: dm
                .user_allowed_commands
                .intersection(&group.user_allowed_commands)
                .cloned()
                .collect(),
        }
    } else if dm.enabled {
        dm
    } else {
        group
    }
}

/// Resolve the policy for a source identity.
#[must_use]
pub fn policy_for_source(
    extra: &SlashExtra,
    platform: &str,
    chat_type: Option<&str>,
    user_id: Option<&str>,
    is_bot: bool,
) -> SlashAccessPolicy {
    policy_for_chat_type(extra, chat_type, is_peer_bot(platform, user_id, is_bot))
}

/// Whether `actor_id` is named in the platform's `bot_users` list.
#[must_use]
pub fn is_configured_bot_user(extra: &SlashExtra, actor_id: &str) -> bool {
    extra.field("bot_users").is_some_and(|field| {
        field
            .items
            .iter()
            .any(|item| item.trim() == actor_id.trim())
    })
}

/// Policy for an approval button/reaction actor; clicks carry no bot flag, so
/// a peer bot is recognized from `bot_users`.
#[must_use]
pub fn approval_actor_policy(
    extra: &SlashExtra,
    chat_type: Option<&str>,
    actor_id: &str,
) -> SlashAccessPolicy {
    policy_for_chat_type(extra, chat_type, is_configured_bot_user(extra, actor_id))
}

/// Whether `actor_id` may answer an approval with `command` (`approve`/`deny`).
#[must_use]
pub fn approval_actor_can_answer(
    extra: &SlashExtra,
    chat_type: Option<&str>,
    actor_id: &str,
    commands: &[&str],
    approvers: &[String],
    approvers_only: bool,
    requester_id: Option<&str>,
    admitted: bool,
) -> bool {
    let actor = actor_id.trim();
    let policy = approval_actor_policy(extra, chat_type, actor);
    let approver_set: BTreeSet<String> = approvers
        .iter()
        .flat_map(|raw| raw.split(','))
        .map(|part| part.trim().to_owned())
        .filter(|part| !part.is_empty())
        .collect();
    if approvers_only && !commands.is_empty() {
        if commands.len() == 1 && commands[0] == "deny" && admitted {
            return !actor.is_empty();
        }
        if !actor.is_empty()
            && (policy.admin_user_ids.contains(actor)
                || approver_set.contains("*")
                || approver_set.contains(actor))
        {
            return true;
        }
        return false;
    }
    if approver_set.contains("*") {
        if !commands.is_empty()
            && is_configured_bot_user(extra, actor)
            && policy.enabled
            && !commands
                .iter()
                .any(|command| policy.can_run(Some(actor), command))
        {
            return false;
        }
        if admitted {
            return true;
        }
    }
    !actor.is_empty()
        && (requester_id.is_some_and(|requester| requester.trim() == actor)
            || approver_set.contains(actor)
            || policy.admin_user_ids.contains(actor))
}

/// Identity fields of a gateway message source.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SessionSourceIdentity {
    /// Platform name.
    pub platform: String,
    /// Chat type.
    pub chat_type: Option<String>,
    /// Sender id/nick.
    pub user_id: Option<String>,
    /// Alternate sender id (for example relay alias).
    pub user_id_alt: Option<String>,
    /// Whether the sender is flagged as a bot.
    pub is_bot: bool,
}

/// A Desktop viewer's command is asked by the person viewing, not the bot
/// whose message was last in the source row.
#[must_use]
pub fn viewer_command_source(source: &SessionSourceIdentity) -> SessionSourceIdentity {
    let mut source = source.clone();
    source.is_bot = false;
    source
}

/// Effective identity for a `/loop` slash-command tick.
///
/// A loop with no saved setter (or the same setter as the origin) keeps the
/// opener; another setter replaces the id and clears the opener's alternate id
/// so a different person never borrows the opener's identifiers.
#[must_use]
pub fn slash_tick_source(
    origin: &SessionSourceIdentity,
    route_user_id: Option<&str>,
    route_is_bot: bool,
) -> SessionSourceIdentity {
    let setter = route_user_id.filter(|value| !value.trim().is_empty());
    if (setter.is_none() && !route_is_bot) || setter == origin.user_id.as_deref() {
        let mut out = origin.clone();
        out.is_bot = route_is_bot;
        return out;
    }
    let mut out = origin.clone();
    out.is_bot = route_is_bot;
    out.user_id = setter.map(str::to_owned);
    out.user_id_alt = None;
    out
}

// ---------------------------------------------------------------------------
// Typed approval disambiguation and waiting-command rows
// ---------------------------------------------------------------------------

/// Pattern key of the optional "allow new jobs" suggestion card.
pub const SCHEDULE_CARD_PATTERN_KEY: &str = "cron_create";

/// A job listed in a schedule card.
#[derive(Clone, PartialEq, Eq)]
pub struct ApprovalJob {
    /// 1-based index within the card.
    pub index: u32,
    /// Job name.
    pub name: String,
    /// Short summary.
    pub summary: String,
}

impl fmt::Debug for ApprovalJob {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ApprovalJob")
            .field("index", &self.index)
            .field("name", &"[REDACTED]")
            .field("summary", &"[REDACTED]")
            .finish()
    }
}

/// One pending approval in a gateway session.
#[derive(Clone, PartialEq, Eq)]
pub struct ApprovalEntry {
    /// Unique request id.
    pub request_id: String,
    /// Command/body text.
    pub command: String,
    /// Reason/description.
    pub description: String,
    /// Card kind (`schedule`, `command`, ...).
    pub kind: Option<String>,
    /// Schedule pattern key.
    pub pattern_key: Option<String>,
    /// Jobs of a schedule card.
    pub jobs: Vec<ApprovalJob>,
    /// Whether an unnamed approve must not answer this optional card.
    pub name_required: bool,
    /// Number assigned by a reply list; never reused in a session.
    pub typed_number: Option<u32>,
}

impl fmt::Debug for ApprovalEntry {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ApprovalEntry")
            .field("request_id", &self.request_id)
            .field("command", &"[REDACTED]")
            .field("description", &"[REDACTED]")
            .field("kind", &self.kind)
            .field("pattern_key", &self.pattern_key)
            .field("jobs", &self.jobs)
            .field("name_required", &self.name_required)
            .field("typed_number", &self.typed_number)
            .finish()
    }
}

impl ApprovalEntry {
    /// Construct a required command approval entry.
    #[must_use]
    pub fn command(request_id: impl Into<String>, command: impl Into<String>) -> Self {
        Self {
            request_id: request_id.into(),
            command: command.into(),
            description: String::new(),
            kind: None,
            pattern_key: None,
            jobs: Vec::new(),
            name_required: false,
            typed_number: None,
        }
    }

    /// Attach a reason/description.
    #[must_use]
    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = description.into();
        self
    }

    /// Construct a schedule job card entry.
    #[must_use]
    pub fn job_card(
        request_id: impl Into<String>,
        command: impl Into<String>,
        pattern_key: impl Into<String>,
        jobs: Vec<ApprovalJob>,
    ) -> Self {
        Self {
            request_id: request_id.into(),
            command: command.into(),
            description: String::new(),
            kind: Some("schedule".to_owned()),
            pattern_key: Some(pattern_key.into()),
            jobs,
            name_required: false,
            typed_number: None,
        }
    }

    /// Whether this is an optional job suggestion card.
    #[must_use]
    pub fn is_optional_card(&self) -> bool {
        self.kind.as_deref() == Some("schedule")
            && self.pattern_key.as_deref() == Some(SCHEDULE_CARD_PATTERN_KEY)
    }
}

/// What a typed `/approve` names.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApproveSelection {
    /// `"jobs"` or `"command"`, when named.
    pub target: Option<String>,
    /// Jobs to keep, when this answers a job card.
    pub jobs: Option<Vec<u32>>,
    /// Numbers from a waiting-command list.
    pub commands: Option<Vec<u32>>,
    /// First argument meant as numbers but unreadable (`1-2`, `-1`, `1,x`).
    pub unreadable: Option<String>,
    /// i18n-style refusal key when the argument is ambiguous.
    pub refusal: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum JobSelection {
    None,
    Numbers(Vec<u32>),
    Unreadable(String),
}

fn parse_job_numbers(argument: &str) -> Option<Vec<u32>> {
    if argument.is_empty() {
        return None;
    }
    let mut numbers = Vec::new();
    let parts: Vec<&str> = argument.split(',').collect();
    for (index, part) in parts.iter().enumerate() {
        if part.is_empty() {
            if index + 1 == parts.len() && index > 0 {
                continue;
            }
            return None;
        }
        if !part.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        let value = part.parse::<u32>().ok()?;
        numbers.push(value);
    }
    if numbers.is_empty() {
        None
    } else {
        Some(numbers)
    }
}

fn normalize_approval_choice(word: &str) -> &str {
    match word {
        "permanent" | "permanently" => "always",
        "ses" => "session",
        other => other,
    }
}

fn parse_job_selection(arguments: &[String], closed: bool) -> JobSelection {
    let mut numbers = Vec::new();
    let choice_words = [
        "once", "session", "always", "deny", "all", "jobs", "command",
    ];
    for argument in arguments {
        let lowered = argument.to_lowercase();
        if choice_words.contains(&normalize_approval_choice(&lowered)) {
            continue;
        }
        if let Some(mut parsed) = parse_job_numbers(&lowered) {
            numbers.append(&mut parsed);
            continue;
        }
        if closed
            || lowered
                .chars()
                .any(|character| character.is_ascii_digit() || character == ',' || character == '-')
        {
            return JobSelection::Unreadable((*argument).clone());
        }
    }
    if numbers.is_empty() {
        JobSelection::None
    } else {
        numbers.sort_unstable();
        numbers.dedup();
        JobSelection::Numbers(numbers)
    }
}

/// Gateway approval queue with per-session monotonically increasing list
/// numbers that are never handed out twice.
#[derive(Debug, Default, Clone)]
pub struct ApprovalQueue {
    sessions: BTreeMap<String, Vec<ApprovalEntry>>,
    numbers_given: BTreeMap<String, u32>,
}

impl ApprovalQueue {
    /// Create an empty queue.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add an approval to a session.
    pub fn push(&mut self, session_key: &str, entry: ApprovalEntry) {
        self.sessions
            .entry(session_key.to_owned())
            .or_default()
            .push(entry);
    }

    /// Current entries for one session, oldest first.
    #[must_use]
    pub fn entries(&self, session_key: &str) -> &[ApprovalEntry] {
        match self.sessions.get(session_key) {
            Some(entries) => entries.as_slice(),
            None => &[],
        }
    }

    /// Remove and return entries by request id.
    pub fn remove_entries(
        &mut self,
        session_key: &str,
        request_ids: &[String],
    ) -> Vec<ApprovalEntry> {
        let mut removed = Vec::new();
        if let Some(entries) = self.sessions.get_mut(session_key) {
            let mut retained = Vec::with_capacity(entries.len());
            for entry in entries.drain(..) {
                if request_ids.contains(&entry.request_id) {
                    removed.push(entry);
                } else {
                    retained.push(entry);
                }
            }
            *entries = retained;
        }
        removed
    }

    /// Assign and return `(number, copy)` for every required approval waiting,
    /// oldest first. A session never gives a number out twice.
    pub fn number_required_approvals(&mut self, session_key: &str) -> Vec<(u32, ApprovalEntry)> {
        let Some(entries) = self.sessions.get_mut(session_key) else {
            return Vec::new();
        };
        let highest = self
            .numbers_given
            .entry(session_key.to_owned())
            .or_insert(0);
        let mut result = Vec::new();
        for entry in entries.iter_mut() {
            if entry.is_optional_card() {
                continue;
            }
            if entry.typed_number.is_none() {
                *highest = highest.saturating_add(1);
                entry.typed_number = Some(*highest);
            }
            if let Some(number) = entry.typed_number {
                result.push((number, entry.clone()));
            }
        }
        result
    }

    /// Whether any of `numbers` was given out by a list in this session, even
    /// if its command has since been answered.
    #[must_use]
    pub fn names_listed_approval(&self, session_key: &str, numbers: &[u32]) -> bool {
        let highest = self.numbers_given.get(session_key).copied().unwrap_or(0);
        numbers
            .iter()
            .any(|number| *number >= 1 && *number <= highest)
    }

    /// The request ids a typed approve/deny answers, oldest first; `None` means
    /// the answer names nothing (ambiguous or stale list).
    #[must_use]
    pub fn typed_answer_targets(
        &self,
        session_key: &str,
        target: Option<&str>,
        resolve_all: bool,
        approve: bool,
        numbers: Option<&[u32]>,
    ) -> Option<Vec<String>> {
        let entries = self.entries(session_key);
        let optional: Vec<&ApprovalEntry> = entries
            .iter()
            .filter(|entry| entry.is_optional_card())
            .collect();
        let required: Vec<&ApprovalEntry> = entries
            .iter()
            .filter(|entry| !entry.is_optional_card())
            .collect();
        if let Some(numbers) = numbers {
            let picked: Vec<&ApprovalEntry> = required
                .iter()
                .copied()
                .filter(|entry| {
                    entry
                        .typed_number
                        .is_some_and(|number| numbers.contains(&number))
                })
                .collect();
            if picked.len() == numbers.len() && !resolve_all {
                return Some(
                    picked
                        .iter()
                        .map(|entry| entry.request_id.clone())
                        .collect(),
                );
            }
            return None;
        }
        let picked: Vec<&ApprovalEntry> = match target {
            Some("jobs") => entries
                .iter()
                .filter(|entry| entry.is_optional_card() || !entry.jobs.is_empty())
                .collect(),
            Some("command") => required.clone(),
            _ if approve
                && (!required.is_empty() || optional.iter().any(|entry| entry.name_required))
                && !optional.is_empty() =>
            {
                return None;
            }
            _ => {
                if required.is_empty() {
                    optional.clone()
                } else {
                    required.clone()
                }
            }
        };
        if approve && !resolve_all && target != Some("jobs") && required.len() > 1 {
            return None;
        }
        let selected = if resolve_all {
            picked
        } else {
            picked.into_iter().take(1).collect()
        };
        Some(
            selected
                .iter()
                .map(|entry| entry.request_id.clone())
                .collect(),
        )
    }

    /// Decide what typed `/approve <args>` names.
    #[must_use]
    pub fn select_approve(&self, session_key: &str, args: &[String]) -> ApproveSelection {
        let cards = self.entries(session_key);
        let closed = cards.iter().any(|card| !card.jobs.is_empty());
        let include = parse_job_selection(args, closed);
        let lowered: Vec<String> = args.iter().map(|arg| arg.to_lowercase()).collect();
        if lowered.iter().any(|arg| arg == "jobs") && lowered.iter().any(|arg| arg == "command") {
            return ApproveSelection {
                target: None,
                jobs: None,
                commands: None,
                unreadable: None,
                refusal: Some("gateway.approve.choose_card".to_owned()),
            };
        }
        let target = if lowered.iter().any(|arg| arg == "jobs") {
            Some("jobs".to_owned())
        } else if lowered.iter().any(|arg| arg == "command") {
            Some("command".to_owned())
        } else {
            None
        };
        let numbers = match include {
            JobSelection::Numbers(numbers) => numbers,
            JobSelection::None => {
                return ApproveSelection {
                    target,
                    jobs: None,
                    commands: None,
                    unreadable: None,
                    refusal: None,
                };
            }
            JobSelection::Unreadable(argument) => {
                return ApproveSelection {
                    target,
                    jobs: None,
                    commands: None,
                    unreadable: Some(argument),
                    refusal: None,
                };
            }
        };
        let job_cards: Vec<&ApprovalEntry> = cards
            .iter()
            .filter(|card| !card.jobs.is_empty() || card.is_optional_card())
            .collect();
        if target.is_none()
            && !job_cards.is_empty()
            && self.names_listed_approval(session_key, &numbers)
        {
            let refusal = if job_cards.len() == cards.len() {
                "gateway.approve.suggestion_waiting"
            } else {
                "gateway.approve.choose_card"
            };
            return ApproveSelection {
                target: None,
                jobs: None,
                commands: None,
                unreadable: None,
                refusal: Some(refusal.to_owned()),
            };
        }
        if target.as_deref() == Some("jobs") || (target.is_none() && !job_cards.is_empty()) {
            ApproveSelection {
                target: Some("jobs".to_owned()),
                jobs: Some(numbers),
                commands: None,
                unreadable: None,
                refusal: None,
            }
        } else {
            ApproveSelection {
                target: Some("command".to_owned()),
                jobs: None,
                commands: Some(numbers),
                unreadable: None,
                refusal: None,
            }
        }
    }
}

fn slice_chars(text: &str, start: usize, end: usize) -> String {
    if end <= start {
        return String::new();
    }
    text.chars().skip(start).take(end - start).collect()
}

fn common_prefix_chars(left: &str, right: &str) -> usize {
    left.chars()
        .zip(right.chars())
        .take_while(|(a, b)| a == b)
        .count()
}

fn alike_rows(index: usize, texts: &[String], rows: &[String]) -> Vec<String> {
    let mut alike = Vec::new();
    for (other_index, other_text) in texts.iter().enumerate() {
        if other_index != index && rows[other_index] == rows[index] && other_text != &texts[index] {
            alike.push(other_text.clone());
        }
    }
    alike
}

fn visible_line_breaks(text: &str) -> String {
    text.trim().lines().collect::<Vec<_>>().join("\u{23ce}")
}

/// One short line per `(body, reason)` request. Alike rows show the reason
/// (when the body repeats) or the part where commands differ; line breaks stay
/// visible. A row that remains alike after shortening shows the whole command.
#[must_use]
pub fn request_rows(requests: &[(String, String)]) -> Vec<String> {
    let normalized: Vec<(String, String)> = requests
        .iter()
        .map(|(body, reason)| (visible_line_breaks(body), visible_line_breaks(reason)))
        .collect();
    let bodies: Vec<&str> = normalized.iter().map(|(body, _)| body.as_str()).collect();
    let texts: Vec<String> = normalized
        .iter()
        .map(|(body, reason)| {
            if !reason.is_empty()
                && reason != body
                && bodies.iter().filter(|b| **b == body.as_str()).count() > 1
            {
                format!("{body} \u{2014} {reason}")
            } else {
                body.clone()
            }
        })
        .collect();
    let rows: Vec<String> = texts
        .iter()
        .map(|text| {
            let count = text.chars().count();
            if count <= 160 {
                text.clone()
            } else {
                format!(
                    "{} \u{2026} {}",
                    slice_chars(text, 0, 100),
                    slice_chars(text, count - 57, count)
                )
            }
        })
        .collect();
    let mut parted = Vec::with_capacity(texts.len());
    for index in 0..texts.len() {
        let alike = alike_rows(index, &texts, &rows);
        let prefix = alike
            .iter()
            .map(|other| common_prefix_chars(&texts[index], other))
            .max();
        let row = match prefix {
            None => rows[index].clone(),
            Some(at) => {
                let count = texts[index].chars().count();
                format!(
                    "{} \u{2026} {} \u{2026} {}",
                    slice_chars(&texts[index], 0, 100),
                    slice_chars(&texts[index], at.saturating_sub(20), (at + 40).min(count)),
                    slice_chars(&texts[index], count.saturating_sub(57), count)
                )
            }
        };
        let row_count = row.chars().count();
        let text_count = texts[index].chars().count();
        if row_count <= text_count {
            parted.push(row);
        } else {
            parted.push(texts[index].clone());
        }
    }
    let rows = parted;
    (0..texts.len())
        .map(|index| {
            if alike_rows(index, &texts, &rows).is_empty() {
                rows[index].clone()
            } else {
                texts[index].clone()
            }
        })
        .collect()
}

/// A plain-text approval-list reply that must not resolve files/images named
/// inside quoted commands.
#[derive(Clone, PartialEq, Eq)]
pub struct ChooseCommandReply {
    text: String,
}

impl fmt::Debug for ChooseCommandReply {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ChooseCommandReply")
            .field("text", &Redactor::redact_text(&self.text, None))
            .field("text_only", &true)
            .finish()
    }
}

impl ChooseCommandReply {
    /// Reply text.
    #[must_use]
    pub fn as_str(&self) -> &str {
        &self.text
    }

    /// Approval-list replies are text-only and attach no media.
    #[must_use]
    pub fn is_text_only(&self) -> bool {
        true
    }

    /// Whether reply processing may attach files/images from the text.
    #[must_use]
    pub fn may_attach_media(&self) -> bool {
        false
    }
}

fn code_fence(text: &str) -> String {
    let mut longest = 0_usize;
    let mut current = 0_usize;
    for character in text.chars() {
        if character == '`' {
            current += 1;
            longest = longest.max(current);
        } else {
            current = 0;
        }
    }
    "`".repeat(longest.max(2) + 1)
}

impl ApprovalQueue {
    /// Render the numbered waiting-command list for an ambiguous approve.
    pub fn choose_command_reply(
        &mut self,
        session_key: &str,
        prefix: &str,
        redact: impl Fn(&str) -> String,
    ) -> ChooseCommandReply {
        let waiting = self.number_required_approvals(session_key);
        if waiting.is_empty() {
            return ChooseCommandReply {
                text: "No pending approvals.".to_owned(),
            };
        }
        let mut requests = Vec::with_capacity(waiting.len());
        for (_, card) in &waiting {
            let reason = redact(&card.description);
            let command = redact(&card.command);
            let body = if command.trim().is_empty() {
                reason.clone()
            } else {
                command
            };
            requests.push((body, reason));
        }
        let rows = request_rows(&requests);
        let listed = waiting
            .iter()
            .zip(rows.iter())
            .map(|((number, _), row)| format!("{number}. {row}"))
            .collect::<Vec<_>>()
            .join("\n");
        let fence = code_fence(&listed);
        let suggestion = if self
            .typed_answer_targets(session_key, Some("jobs"), false, true, None)
            .is_some_and(|ids| !ids.is_empty())
        {
            "\nA job suggestion is still waiting."
        } else {
            ""
        };
        let example = waiting.first().map_or(1, |(number, _)| *number);
        let text = format!(
            "Which waiting command? Reply {prefix}approve <number> (for example {prefix}approve {example}), {prefix}approve all, or {prefix}deny.{suggestion}\n{fence}\n{listed}\n{fence}"
        );
        ChooseCommandReply { text }
    }
}

// ---------------------------------------------------------------------------
// /agents session scope and profile namespace
// ---------------------------------------------------------------------------

/// A running agent row.
#[derive(Clone, PartialEq, Eq)]
pub struct AgentSessionRecord {
    /// Session key (route) running the agent.
    pub session_key: String,
    /// Conversation session id.
    pub session_id: String,
    /// Model name.
    pub model: String,
    /// Elapsed seconds.
    pub elapsed_secs: u64,
    /// Whether the agent is still starting.
    pub pending: bool,
}

impl fmt::Debug for AgentSessionRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentSessionRecord")
            .field("session_key", &"[REDACTED]")
            .field("session_id", &"[REDACTED]")
            .field("model", &Redactor::redact_text(&self.model, None))
            .field("elapsed_secs", &self.elapsed_secs)
            .field("pending", &self.pending)
            .finish()
    }
}

/// A running terminal process row.
#[derive(Clone, PartialEq, Eq)]
pub struct ProcessRecord {
    /// Process/session id.
    pub id: String,
    /// Command summary.
    pub command: String,
    /// Owning route or a handed-off session id; `None` for ownerless.
    pub session_key: Option<String>,
    /// Uptime seconds.
    pub uptime_secs: u64,
}

impl fmt::Debug for ProcessRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ProcessRecord")
            .field("id", &self.id)
            .field("command", &Redactor::redact_text(&self.command, None))
            .field("session_key", &self.session_key)
            .field("uptime_secs", &self.uptime_secs)
            .finish()
    }
}

/// A background delegation row.
#[derive(Clone, PartialEq, Eq)]
pub struct DelegationRecord {
    /// Delegation id.
    pub id: String,
    /// Status (`running`, `stalling`, `finalizing`, ...).
    pub status: String,
    /// Owning session key.
    pub session_key: Option<String>,
    /// Goal summary.
    pub goal: String,
}

impl fmt::Debug for DelegationRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("DelegationRecord")
            .field("id", &self.id)
            .field("status", &self.status)
            .field(
                "session_key",
                &self.session_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("goal", &"[REDACTED]")
            .finish()
    }
}

/// An async gateway job row.
#[derive(Clone, PartialEq, Eq)]
pub struct AsyncJobRecord {
    /// Task name or cache key.
    pub name: String,
    /// Chat that started it, when known.
    pub session_key: Option<String>,
    /// Whether the task is done.
    pub done: bool,
}

impl fmt::Debug for AsyncJobRecord {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AsyncJobRecord")
            .field("name", &"[REDACTED]")
            .field(
                "session_key",
                &self.session_key.as_ref().map(|_| "[REDACTED]"),
            )
            .field("done", &self.done)
            .finish()
    }
}

/// Session routes: several chats can share one conversation after `/resume`.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct AgentConversationStore {
    routes: BTreeMap<String, String>,
}

impl fmt::Debug for AgentConversationStore {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentConversationStore")
            .field("route_count", &self.routes.len())
            .finish()
    }
}

impl AgentConversationStore {
    /// Route `session_key` to conversation `session_id`.
    pub fn route(&mut self, session_key: impl Into<String>, session_id: impl Into<String>) {
        self.routes.insert(session_key.into(), session_id.into());
    }

    /// Every session key routed to `session_id`.
    #[must_use]
    pub fn session_keys_for(&self, session_id: &str) -> Vec<String> {
        if session_id.is_empty() {
            return Vec::new();
        }
        self.routes
            .iter()
            .filter(|(_, routed)| routed.as_str() == session_id)
            .map(|(key, _)| key.clone())
            .collect()
    }
}

/// What one `/agents` reply may list.
#[derive(Clone, PartialEq, Eq)]
pub struct AgentsScope {
    /// Caller's own route plus its current conversation's detached key.
    pub own: BTreeSet<String>,
    /// Agent session id or `/bg` run id -> session keys it belongs to.
    pub aliases: BTreeMap<String, BTreeSet<String>>,
    /// Persisted session routes.
    pub store: AgentConversationStore,
    /// `--all` profile key prefix; `None` = only the chat's own work.
    pub prefix: Option<String>,
    /// `--all`: count jobs with no chat recorded for them.
    pub ownerless: bool,
}

impl fmt::Debug for AgentsScope {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentsScope")
            .field("own_count", &self.own.len())
            .field("alias_count", &self.aliases.len())
            .field("store", &self.store)
            .field("prefix", &self.prefix.as_ref().map(|_| "[REDACTED]"))
            .field("ownerless", &self.ownerless)
            .finish()
    }
}

impl AgentsScope {
    /// Session keys a process/agent id belongs to; itself if unknown.
    #[must_use]
    pub fn owners(&self, key: &str) -> BTreeSet<String> {
        if key.starts_with("agent:") {
            return BTreeSet::from([key.to_owned()]);
        }
        let mut owners = self.aliases.get(key).cloned().unwrap_or_default();
        for stored in self.store.session_keys_for(key) {
            owners.insert(stored);
        }
        if owners.is_empty() {
            owners.insert(key.to_owned());
        }
        owners
    }

    /// Whether `key` belongs to a listed chat or profile namespace.
    #[must_use]
    pub fn lists(&self, key: &str) -> bool {
        self.owners(key).iter().any(|owner| {
            self.own.contains(owner)
                || self
                    .prefix
                    .as_ref()
                    .is_some_and(|prefix| owner.starts_with(prefix))
        })
    }
}

/// Inputs for one `/agents` reply.
#[derive(Clone, Copy)]
pub struct AgentsInput<'a> {
    /// Caller's route session key.
    pub caller_route: &'a str,
    /// Detached key of the caller's current conversation, if any.
    pub caller_detached_route: Option<&'a str>,
    /// Running agents.
    pub running_agents: &'a [AgentSessionRecord],
    /// Running processes.
    pub processes: &'a [ProcessRecord],
    /// Background delegations.
    pub delegations: &'a [DelegationRecord],
    /// Async jobs.
    pub async_jobs: &'a [AsyncJobRecord],
    /// Session route store.
    pub store: &'a AgentConversationStore,
    /// `/bg` run id -> starting chat key.
    pub bg_chats: &'a BTreeMap<String, String>,
    /// `--all` profile prefix.
    pub prefix: Option<&'a str>,
    /// `--all` ownerless allowed (primary profile).
    pub ownerless: bool,
}

impl fmt::Debug for AgentsInput<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("AgentsInput")
            .field("caller_route", &"[REDACTED]")
            .field(
                "caller_detached_route",
                &self.caller_detached_route.map(|_| "[REDACTED]"),
            )
            .field("running_agent_count", &self.running_agents.len())
            .field("process_count", &self.processes.len())
            .field("delegation_count", &self.delegations.len())
            .field("async_job_count", &self.async_jobs.len())
            .field("store", &self.store)
            .field("bg_chat_count", &self.bg_chats.len())
            .field("prefix", &self.prefix.map(|_| "[REDACTED]"))
            .field("ownerless", &self.ownerless)
            .finish()
    }
}

/// Build the scope for one caller.
#[must_use]
pub fn build_agents_scope(input: &AgentsInput<'_>, show_all: bool) -> AgentsScope {
    let mut own = BTreeSet::new();
    own.insert(input.caller_route.to_owned());
    if let Some(detached) = input.caller_detached_route {
        own.insert(detached.to_owned());
    }
    let mut aliases: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (run_id, key) in input.bg_chats {
        aliases
            .entry(run_id.clone())
            .or_default()
            .insert(key.clone());
    }
    for agent in input.running_agents {
        if !agent.session_id.is_empty() {
            aliases
                .entry(agent.session_id.clone())
                .or_default()
                .insert(agent.session_key.clone());
        }
    }
    AgentsScope {
        own,
        aliases,
        store: input.store.clone(),
        prefix: if show_all {
            Some(input.prefix.unwrap_or("").to_owned())
        } else {
            None
        },
        ownerless: show_all && input.ownerless,
    }
}

/// Whether `/agents`/`/tasks` arguments ask for `--all` (including the iOS
/// em-dash spelling).
#[must_use]
pub fn parse_agents_wants_all(args: &str) -> bool {
    args.split_whitespace().any(|token| {
        let lowered = token.to_lowercase();
        lowered == "--all" || lowered == "\u{2014}all"
    })
}

/// Whether the caller is a configured slash-command admin for `/agents --all`.
#[must_use]
pub fn agents_show_all_allowed(
    wants_all: bool,
    extra: &SlashExtra,
    platform: &str,
    chat_type: Option<&str>,
    user_id: Option<&str>,
    is_bot: bool,
) -> bool {
    if !wants_all {
        return false;
    }
    let Some(user_id) = user_id.filter(|value| !value.trim().is_empty()) else {
        return false;
    };
    let policy = policy_for_source(extra, platform, chat_type, Some(user_id), is_bot);
    policy.enabled && policy.is_admin(Some(user_id))
}

/// `--all` profile scope under `multiplex_profiles`: prefix of the profile
/// whose admin list was read, and whether ownerless jobs belong to it.
#[must_use]
pub fn agents_profile_scope(
    show_all: bool,
    multiplex_profiles: bool,
    authorizing_profile: &str,
    primary_profile: &str,
) -> (Option<String>, bool) {
    if show_all && multiplex_profiles {
        (
            Some(format!("{authorizing_profile}:")),
            authorizing_profile == primary_profile,
        )
    } else {
        (None, show_all)
    }
}

/// Stable Matrix session-key fingerprint for shared-room status replies.
#[must_use]
pub fn redact_matrix_session_key(session_key: &str) -> String {
    if session_key.split(':').nth(2) == Some("matrix") {
        let digest = Sha256::digest(session_key.as_bytes());
        let encoded = hex::encode(digest);
        format!("sha256:{}", &encoded[..12])
    } else {
        session_key.to_owned()
    }
}

/// Retain `/bg` chats while the run or a surviving process still carries its id.
pub fn retain_live_bg_runs(
    bg_chats: &mut BTreeMap<String, String>,
    live_task_names: &BTreeSet<String>,
    process_keys: &[String],
) {
    let mut live = live_task_names.clone();
    live.extend(process_keys.iter().cloned());
    bg_chats.retain(|run_id, _| live.contains(run_id));
}

fn clip_text(text: &str, limit: usize) -> String {
    if text.chars().count() > limit {
        let mut clipped: String = text.chars().take(limit.saturating_sub(3)).collect();
        clipped.push_str("...");
        clipped
    } else {
        text.to_owned()
    }
}

/// Render a scoped `/agents [--all]` reply.
#[must_use]
pub fn render_agents_reply(
    input: &AgentsInput<'_>,
    wants_all: bool,
    show_all: bool,
    list_cap: usize,
) -> String {
    let scope = build_agents_scope(input, show_all);
    let mut agents: Vec<&AgentSessionRecord> = input
        .running_agents
        .iter()
        .filter(|agent| scope.lists(&agent.session_key))
        .collect();
    agents.sort_by_key(|agent| std::cmp::Reverse(agent.elapsed_secs));
    let processes: Vec<&ProcessRecord> = input
        .processes
        .iter()
        .filter(|process| match process.session_key.as_deref() {
            Some(key) => scope.lists(key),
            None => scope.ownerless,
        })
        .collect();
    let delegations: Vec<&DelegationRecord> = input
        .delegations
        .iter()
        .filter(|delegation| {
            matches!(
                delegation.status.as_str(),
                "running" | "stalling" | "finalizing"
            ) && delegation
                .session_key
                .as_deref()
                .is_some_and(|key| scope.lists(key))
        })
        .collect();
    let jobs = input
        .async_jobs
        .iter()
        .filter(|job| !job.done)
        .filter(|job| match job.session_key.as_deref() {
            Some(owner) => scope.lists(owner),
            None => scope.ownerless,
        })
        .count();
    let mut lines = vec![
        "Agents".to_owned(),
        String::new(),
        format!("Active agents: {}", agents.len()),
    ];
    for (index, agent) in agents.iter().take(list_cap).enumerate() {
        let state = if agent.pending { "starting" } else { "running" };
        let key = redact_matrix_session_key(&agent.session_key);
        let current = if scope.own.contains(&agent.session_key) {
            " · this chat"
        } else {
            ""
        };
        let session = if agent.session_id.is_empty() {
            String::new()
        } else {
            format!(" · `{}`", agent.session_id)
        };
        let model = if agent.model.is_empty() {
            String::new()
        } else {
            format!(" · `{}`", agent.model)
        };
        lines.push(format!(
            "{}. `{key}` · {state} · {}s{session}{model}{current}",
            index + 1,
            agent.elapsed_secs
        ));
    }
    if agents.len() > list_cap {
        lines.push(format!("... and {} more", agents.len() - list_cap));
    }
    lines.push(String::new());
    lines.push(format!("Running processes: {}", processes.len()));
    for process in processes.iter().take(list_cap) {
        lines.push(format!(
            "- `{}` · {}s · `{}`",
            process.id,
            process.uptime_secs,
            clip_text(
                &process
                    .command
                    .split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" "),
                90
            )
        ));
    }
    if processes.len() > list_cap {
        lines.push(format!("... and {} more", processes.len() - list_cap));
    }
    if show_all || jobs > 0 {
        lines.push(String::new());
        lines.push(format!("Async jobs: {jobs}"));
    }
    if !delegations.is_empty() {
        lines.push(String::new());
        lines.push(format!("Background delegations: {}", delegations.len()));
        for delegation in delegations.iter().take(list_cap) {
            let goal = clip_text(&delegation.goal, 70);
            lines.push(format!(
                "- `{}` · {} · {goal}",
                delegation.id, delegation.status
            ));
        }
        if delegations.len() > list_cap {
            lines.push(format!("... and {} more", delegations.len() - list_cap));
        }
    }
    if agents.is_empty() && processes.is_empty() && jobs == 0 && delegations.is_empty() {
        lines.push(String::new());
        lines.push("Nothing is running.".to_owned());
    }
    if wants_all && !show_all {
        lines.push(String::new());
        lines.push("`--all` requires an admin.".to_owned());
    }
    lines.join("\n")
}

// ---------------------------------------------------------------------------
// Empty toolset pick and explicit toolset resolution
// ---------------------------------------------------------------------------

/// Explicit versus absent CLI `-t` toolset pick.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolsetSelection {
    /// Flag absent (`None`): resolve coding posture/platform/profile defaults.
    Default,
    /// Flag present (including empty): this exact list, possibly empty.
    Explicit(Vec<String>),
}

impl ToolsetSelection {
    /// Parse a CLI `-t` string. `None` is absent; `Some("")` or whitespace or
    /// commas is an explicit empty pick.
    #[must_use]
    pub fn from_cli(raw: Option<&str>) -> Self {
        let Some(raw) = raw else {
            return Self::Default;
        };
        let names = raw
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .collect();
        Self::Explicit(names)
    }

    /// Parse a Fire tuple/list of toolset entries, preserving explicit-empty.
    #[must_use]
    pub fn from_entries(entries: &[String]) -> Self {
        let names = entries
            .iter()
            .flat_map(|entry| entry.split(','))
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_owned)
            .collect();
        Self::Explicit(names)
    }

    /// Whether the user explicitly supplied the flag.
    #[must_use]
    pub fn is_explicit(&self) -> bool {
        matches!(self, Self::Explicit(_))
    }

    /// Names to carry on session create; `None` when the flag was absent.
    #[must_use]
    pub fn typed_toolsets(&self) -> Option<&[String]> {
        match self {
            Self::Default => None,
            Self::Explicit(names) => Some(names),
        }
    }
}

/// Default/native/plugin/MCP sources merged only for an absent pick.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ToolsetSources {
    /// Coding-posture toolsets.
    pub coding_posture: Vec<String>,
    /// Platform-native toolsets.
    pub platform_native: Vec<String>,
    /// Plugin toolsets.
    pub plugin_toolsets: Vec<String>,
    /// Key-gated toolsets such as `x_search`.
    pub key_gated: Vec<String>,
    /// Globally enabled MCP servers.
    pub enabled_mcp: Vec<String>,
}

impl ToolsetSources {
    fn all(&self) -> BTreeSet<String> {
        self.coding_posture
            .iter()
            .chain(self.platform_native.iter())
            .chain(self.plugin_toolsets.iter())
            .chain(self.key_gated.iter())
            .chain(self.enabled_mcp.iter())
            .cloned()
            .collect()
    }
}

/// Resolve final toolsets from a selection and the default sources.
///
/// An explicit empty pick returns an empty set before posture, platform,
/// plugin, key-gated or MCP toolsets are merged. An absent pick resolves all
/// sources; explicit names select exactly those names.
#[must_use]
pub fn resolve_toolsets(
    selection: &ToolsetSelection,
    sources: &ToolsetSources,
) -> BTreeSet<String> {
    match selection {
        ToolsetSelection::Default => sources.all(),
        ToolsetSelection::Explicit(names) => {
            if names.is_empty() {
                BTreeSet::new()
            } else if names.iter().any(|name| name == "all" || name == "*") {
                let mut resolved = sources.all();
                resolved.extend(names.iter().cloned());
                resolved.remove("all");
                resolved.remove("*");
                resolved
            } else {
                names.iter().cloned().collect()
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Session-search cross-profile opt-out setting
// ---------------------------------------------------------------------------

/// Session-search config parsing/access failure.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SessionSearchError {
    /// Config could not be read or parsed as a mapping.
    UnreadableConfig,
    /// The named profile does not exist.
    UnknownProfile(String),
    /// A secondary profile may only read its own sessions.
    Confined,
    /// Either profile opted out (or its config was unreadable).
    OptedOut,
}

impl fmt::Display for SessionSearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnreadableConfig => formatter.write_str("config could not be read"),
            Self::UnknownProfile(name) => write!(formatter, "profile '{name}' does not exist"),
            Self::Confined => formatter.write_str(
                "this profile may only search its own sessions; reading another profile's sessions is limited to the default profile",
            ),
            Self::OptedOut => formatter.write_str(
                "cross-profile session search is turned off for this profile or the one it names (session_search.allow_cross_profile), or one of their configs could not be read",
            ),
        }
    }
}

impl std::error::Error for SessionSearchError {}

#[derive(Debug, Clone, PartialEq, Eq)]
enum ScalarValue {
    Null,
    Bool(bool),
    String(String),
    Invalid,
}

fn strip_yaml_comment(line: &str) -> String {
    let chars: Vec<char> = line.chars().collect();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut output = String::new();
    for (index, character) in chars.iter().enumerate() {
        if let Some(active_quote) = quote {
            output.push(*character);
            if active_quote == '"' {
                if escaped {
                    escaped = false;
                } else if *character == '\\' {
                    escaped = true;
                } else if *character == '"' {
                    quote = None;
                }
            } else if *character == '\'' {
                quote = None;
            }
            continue;
        }
        if *character == '"' || *character == '\'' {
            quote = Some(*character);
            output.push(*character);
            continue;
        }
        if *character == '#'
            && (index == 0
                || chars
                    .get(index.saturating_sub(1))
                    .is_some_and(|previous| previous.is_whitespace()))
        {
            break;
        }
        output.push(*character);
    }
    output.trim_end().to_owned()
}

fn split_yaml_key_value(line: &str) -> Option<(String, String)> {
    let chars: Vec<char> = line.chars().collect();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    for (index, character) in chars.iter().enumerate() {
        if let Some(active_quote) = quote {
            if active_quote == '"' {
                if escaped {
                    escaped = false;
                } else if *character == '\\' {
                    escaped = true;
                } else if *character == '"' {
                    quote = None;
                }
            } else if *character == '\'' {
                quote = None;
            }
            continue;
        }
        if *character == '"' || *character == '\'' {
            quote = Some(*character);
        } else if *character == ':' {
            let key: String = chars[..index].iter().collect();
            let value: String = chars[index + 1..].iter().collect();
            return Some((key.trim().to_owned(), value.trim().to_owned()));
        }
    }
    None
}

fn expand_env_references(value: &str, env: &BTreeMap<String, String>) -> String {
    let chars: Vec<char> = value.chars().collect();
    let mut output = String::new();
    let mut index = 0_usize;
    while index < chars.len() {
        if chars[index] == '$'
            && chars.get(index + 1) == Some(&'{')
            && let Some(relative_end) = chars[index + 2..]
                .iter()
                .position(|character| *character == '}')
        {
            let end = index + 2 + relative_end;
            let name: String = chars[index + 2..end].iter().collect();
            let name = name.strip_prefix("env:").unwrap_or(&name).trim();
            if let Some(found) = env.get(name) {
                output.push_str(found);
            }
            index = end + 1;
            continue;
        }
        output.push(chars[index]);
        index += 1;
    }
    output
}

fn parse_yaml_scalar(raw: &str, env: &BTreeMap<String, String>) -> ScalarValue {
    let raw = raw.trim();
    if raw.is_empty() {
        return ScalarValue::Null;
    }
    if let Some(rest) = raw.strip_prefix('"') {
        let mut output = String::new();
        let mut escaped = false;
        let mut closed = false;
        for character in rest.chars() {
            if escaped {
                output.push(character);
                escaped = false;
            } else if character == '\\' {
                escaped = true;
            } else if character == '"' {
                closed = true;
                break;
            } else {
                output.push(character);
            }
        }
        if !closed {
            return ScalarValue::Invalid;
        }
        return ScalarValue::String(expand_env_references(&output, env));
    }
    if let Some(rest) = raw.strip_prefix('\'') {
        let mut output = String::new();
        let mut closed = false;
        let mut chars = rest.chars().peekable();
        while let Some(character) = chars.next() {
            if character == '\'' {
                if chars.peek() == Some(&'\'') {
                    let _ = chars.next();
                    output.push('\'');
                } else {
                    closed = true;
                    break;
                }
            } else {
                output.push(character);
            }
        }
        if !closed {
            return ScalarValue::Invalid;
        }
        return ScalarValue::String(expand_env_references(&output, env));
    }
    if raw.starts_with('[') || raw.starts_with('{') {
        return ScalarValue::Invalid;
    }
    let lowered = raw.to_ascii_lowercase();
    if matches!(lowered.as_str(), "null" | "~") {
        return ScalarValue::Null;
    }
    if matches!(lowered.as_str(), "true" | "yes" | "on") {
        return ScalarValue::Bool(true);
    }
    if matches!(lowered.as_str(), "false" | "no" | "off") {
        return ScalarValue::Bool(false);
    }
    if raw.parse::<i64>().is_ok() || raw.parse::<f64>().is_ok() {
        return ScalarValue::Invalid;
    }
    ScalarValue::String(expand_env_references(raw, env))
}

fn truthy_string(value: &str) -> bool {
    matches!(
        value.trim().to_ascii_lowercase().as_str(),
        "1" | "true" | "yes" | "on" | "y" | "t"
    )
}

/// Parse `session_search.allow_cross_profile` from a profile/managed config.
///
/// Returns `Ok(None)` when the section is absent or null (default true),
/// `Ok(Some(value))` for a mapping (missing key defaults true, only bool or
/// text-for-bool values accepted), and `Err` for malformed/unusable configs.
///
/// # Errors
///
/// Returns [`SessionSearchError::UnreadableConfig`] for invalid YAML shape,
/// non-mapping roots/sections, or unusable values.
pub fn parse_session_search_allow_cross_profile(
    text: &str,
    env: &BTreeMap<String, String>,
) -> Result<Option<bool>, SessionSearchError> {
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    let mut seen = false;
    let mut collecting_children = false;
    let mut child_indent: Option<usize> = None;
    let mut saw_any_root_line = false;
    let mut children: Vec<String> = Vec::new();
    for raw_line in text.lines() {
        let raw_line = raw_line.strip_suffix('\r').unwrap_or(raw_line);
        if raw_line
            .chars()
            .take_while(|character| *character == ' ' || *character == '\t')
            .any(|character| character == '\t')
        {
            return Err(SessionSearchError::UnreadableConfig);
        }
        let line = strip_yaml_comment(raw_line);
        if line.trim().is_empty() {
            continue;
        }
        let indent = line
            .chars()
            .take_while(|character| *character == ' ')
            .count();
        let trimmed = line.trim();
        if indent == 0 {
            saw_any_root_line = true;
            collecting_children = false;
            child_indent = None;
            if matches!(trimmed, "---" | "{}") {
                continue;
            }
            if trimmed.starts_with("- ") || trimmed == "-" {
                return Err(SessionSearchError::UnreadableConfig);
            }
            if trimmed.starts_with('[') || trimmed.starts_with('{') {
                return Err(SessionSearchError::UnreadableConfig);
            }
            let Some((key, value)) = split_yaml_key_value(trimmed) else {
                return Err(SessionSearchError::UnreadableConfig);
            };
            if key == "session_search" {
                seen = true;
                children.clear();
                if value.is_empty() {
                    collecting_children = true;
                } else if parse_yaml_scalar(&value, env) != ScalarValue::Null {
                    // Any inline non-null section value is not a mapping.
                    return Err(SessionSearchError::UnreadableConfig);
                }
            }
        } else if collecting_children {
            match child_indent {
                None => {
                    child_indent = Some(indent);
                    children.push(trimmed.to_owned());
                }
                Some(expected) if indent < expected => {
                    return Err(SessionSearchError::UnreadableConfig);
                }
                Some(expected) if indent == expected => {
                    children.push(trimmed.to_owned());
                }
                Some(_) => {
                    // Deeper lines belong to a nested sub-mapping, never to
                    // `session_search`'s immediate children.
                }
            }
        }
    }
    if !seen {
        return if saw_any_root_line || text.trim().is_empty() {
            Ok(None)
        } else {
            Err(SessionSearchError::UnreadableConfig)
        };
    }
    if children.is_empty() {
        return Ok(None);
    }
    let mut allow_value: Option<ScalarValue> = None;
    for child in children {
        if child.starts_with("- ") || child == "-" {
            return Err(SessionSearchError::UnreadableConfig);
        }
        let Some((key, value)) = split_yaml_key_value(&child) else {
            return Err(SessionSearchError::UnreadableConfig);
        };
        if key == "allow_cross_profile" {
            let scalar = parse_yaml_scalar(&value, env);
            if scalar == ScalarValue::Invalid || scalar == ScalarValue::Null {
                return Err(SessionSearchError::UnreadableConfig);
            }
            allow_value = Some(scalar);
        }
    }
    let Some(value) = allow_value else {
        return Ok(Some(true));
    };
    match value {
        ScalarValue::Bool(boolean) => Ok(Some(boolean)),
        ScalarValue::String(text) => Ok(Some(truthy_string(&text))),
        ScalarValue::Null | ScalarValue::Invalid => Err(SessionSearchError::UnreadableConfig),
    }
}

/// Whether a profile's own config text allows cross-profile session search.
///
/// Missing file (`None`) or absent section defaults true; every unreadable or
/// unusable config fails closed.
#[must_use]
pub fn allows_cross_profile_text(text: Option<&str>, env: &BTreeMap<String, String>) -> bool {
    let Some(text) = text else {
        return true;
    };
    match parse_session_search_allow_cross_profile(text, env) {
        Ok(None) => true,
        Ok(Some(value)) => value,
        Err(_) => false,
    }
}

/// Resolve the setting with an optional managed overlay.
///
/// The profile's own config/env is read directly; a managed `session_search`
/// section decides over it and its `${VAR}` references come only from the
/// process env (never from a profile's `.env`). Any broken/unusable config
/// refuses the cross-profile read.
#[must_use]
pub fn allows_cross_profile_with_managed(
    profile_config: Option<&str>,
    profile_env: &BTreeMap<String, String>,
    managed_config: Option<&str>,
    process_env: &BTreeMap<String, String>,
) -> bool {
    let own = match profile_config {
        None => true,
        Some(text) => match parse_session_search_allow_cross_profile(text, profile_env) {
            Ok(None) => true,
            Ok(Some(value)) => value,
            Err(_) => return false,
        },
    };
    let Some(managed_text) = managed_config else {
        return own;
    };
    match parse_session_search_allow_cross_profile(managed_text, process_env) {
        Err(_) => false,
        Ok(None) => own,
        Ok(Some(value)) => value,
    }
}

/// Both the calling and named profile must allow a cross-profile read.
#[must_use]
pub fn cross_profile_search_allowed(
    caller_config: Option<&str>,
    caller_env: &BTreeMap<String, String>,
    target_config: Option<&str>,
    target_env: &BTreeMap<String, String>,
    managed_config: Option<&str>,
    process_env: &BTreeMap<String, String>,
) -> bool {
    allows_cross_profile_with_managed(caller_config, caller_env, managed_config, process_env)
        && allows_cross_profile_with_managed(target_config, target_env, managed_config, process_env)
}

/// Resolve a cross-profile read in the same order as upstream: confinement,
/// existence (before reading any config), then both profiles' opt-out settings.
///
/// # Errors
///
/// Returns [`SessionSearchError`] with the appropriate refusal.
pub fn resolve_cross_profile_read<FC, FT>(
    profile_name: &str,
    profile_exists: bool,
    cross_profile: bool,
    confined: bool,
    allow_caller: FC,
    allow_target: FT,
) -> Result<(), SessionSearchError>
where
    FC: FnOnce() -> bool,
    FT: FnOnce() -> bool,
{
    if cross_profile && confined {
        return Err(SessionSearchError::Confined);
    }
    if !profile_exists {
        return Err(SessionSearchError::UnknownProfile(profile_name.to_owned()));
    }
    if cross_profile && !(allow_caller() && allow_target()) {
        return Err(SessionSearchError::OptedOut);
    }
    Ok(())
}

/// Error text for a session id that missed in the current profile.
#[must_use]
pub fn session_not_found_message(session_id: &str, confined: bool) -> String {
    if confined {
        format!("session_id not found in this profile: {session_id}")
    } else {
        format!(
            "session_id not found in this profile: {session_id}. If it belongs to another profile, pass profile=<name> (or the @session:<profile>/<id> link)."
        )
    }
}

// ---------------------------------------------------------------------------
// IRC nick allowlists
// ---------------------------------------------------------------------------

/// Maximum IRC nickname length in bytes (RFC 2812 safety bound).
pub const IRC_MAX_NICK_BYTES: usize = 32;

/// IRC nickname validation error.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IrcNickError {
    /// Empty or whitespace-only nick.
    Empty,
    /// Longer than [`IRC_MAX_NICK_BYTES`].
    TooLong,
    /// Contains a control character.
    ControlCharacter,
    /// Does not match the RFC 2812 nickname grammar.
    InvalidCharacter,
}

impl fmt::Display for IrcNickError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => formatter.write_str("IRC nickname must not be empty"),
            Self::TooLong => {
                write!(
                    formatter,
                    "IRC nickname must be 1 to {IRC_MAX_NICK_BYTES} bytes"
                )
            }
            Self::ControlCharacter => {
                formatter.write_str("IRC nickname must not contain control characters")
            }
            Self::InvalidCharacter => {
                formatter.write_str("IRC nickname contains a character outside the allowed grammar")
            }
        }
    }
}

impl std::error::Error for IrcNickError {}

fn is_irc_nick_first(byte: u8) -> bool {
    byte.is_ascii_alphabetic()
        || matches!(
            byte,
            b'_' | b'\\' | b'[' | b']' | b'{' | b'}' | b'^' | b'`' | b'|'
        )
}

fn is_irc_nick_rest(byte: u8) -> bool {
    is_irc_nick_first(byte) || byte.is_ascii_digit() || byte == b'-'
}

/// Validate an IRC nickname against the RFC 2812 grammar.
///
/// # Errors
///
/// Returns [`IrcNickError`] for empty, overlong, control-containing, or
/// non-conforming nicks.
pub fn validate_irc_nick(raw: &str) -> Result<&str, IrcNickError> {
    if raw.chars().any(char::is_control) {
        return Err(IrcNickError::ControlCharacter);
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(IrcNickError::Empty);
    }
    if trimmed.len() > IRC_MAX_NICK_BYTES {
        return Err(IrcNickError::TooLong);
    }
    let mut bytes = trimmed.bytes();
    let Some(first) = bytes.next() else {
        return Err(IrcNickError::Empty);
    };
    if !is_irc_nick_first(first) || !bytes.all(is_irc_nick_rest) {
        return Err(IrcNickError::InvalidCharacter);
    }
    Ok(trimmed)
}

fn normalize_irc_entry(raw: &str) -> String {
    let trimmed = raw.trim();
    if let Some(prefix) = trimmed.get(..4)
        && prefix.eq_ignore_ascii_case("irc:")
        && let Some(rest) = trimmed.get(4..)
    {
        return rest.trim().to_owned();
    }
    trimmed.to_owned()
}

fn split_irc_tokens(values: &[String]) -> Vec<String> {
    values
        .iter()
        .flat_map(|value| value.split(','))
        .map(normalize_irc_entry)
        .filter(|token| !token.is_empty())
        .collect()
}

/// Parse and validate a nick list; `allow_wildcard` permits the `*` approver
/// wildcard, otherwise every entry must be a valid nick.
///
/// # Errors
///
/// Returns [`IrcNickError`] for any invalid entry.
pub fn parse_irc_nick_list(
    values: &[String],
    allow_wildcard: bool,
) -> Result<BTreeSet<String>, IrcNickError> {
    let mut parsed = BTreeSet::new();
    for token in split_irc_tokens(values) {
        if token == "*" {
            if allow_wildcard {
                parsed.insert(token);
                continue;
            }
            return Err(IrcNickError::InvalidCharacter);
        }
        let nick = validate_irc_nick(&token)?;
        parsed.insert(nick.to_owned());
    }
    Ok(parsed)
}

/// Match a sender nick against one expected nick: `allowed_users` matches
/// case-insensitively, admin/approver lists match case-sensitively, and only
/// the nick is ever compared (never user/host/services identities).
#[must_use]
pub fn irc_nick_matches(sender_nick: &str, expected_nick: &str, case_insensitive: bool) -> bool {
    if case_insensitive {
        sender_nick.trim().to_lowercase() == expected_nick.trim().to_lowercase()
    } else {
        sender_nick.trim() == expected_nick.trim()
    }
}

/// Validated IRC nick allowlist: `allowed_users` is case-insensitive while
/// admin and approver lists are case-sensitive. An empty `allowed_users` list
/// admits everyone (upstream default); admin and approver lists never do.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct IrcNickAllowlist {
    allowed_users_lower: BTreeSet<String>,
    admin_dm: BTreeSet<String>,
    admin_group: BTreeSet<String>,
    approvers: BTreeSet<String>,
    approvers_wildcard: bool,
}

impl fmt::Debug for IrcNickAllowlist {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("IrcNickAllowlist")
            .field("allowed_users_count", &self.allowed_users_lower.len())
            .field("admin_dm_count", &self.admin_dm.len())
            .field("admin_group_count", &self.admin_group.len())
            .field("approver_count", &self.approvers.len())
            .field("approvers_wildcard", &self.approvers_wildcard)
            .finish()
    }
}

impl IrcNickAllowlist {
    /// Build a validated allowlist from config lists.
    ///
    /// # Errors
    ///
    /// Returns [`IrcNickError`] for any invalid nick entry or an invalid admin
    /// wildcard.
    pub fn from_config(
        allowed_users: &[String],
        admin_dm: &[String],
        admin_group: &[String],
        approvers: &[String],
    ) -> Result<Self, IrcNickError> {
        let allowed = parse_irc_nick_list(allowed_users, false)?;
        let allowed_users_lower: BTreeSet<String> = allowed
            .into_iter()
            .map(|nick| nick.to_lowercase())
            .collect();
        let parsed_dm = parse_irc_nick_list(admin_dm, false)?;
        let parsed_group = parse_irc_nick_list(admin_group, false)?;
        let approvers = parse_irc_nick_list(approvers, true)?;
        let approvers_wildcard = approvers.contains("*");
        let approvers: BTreeSet<String> =
            approvers.into_iter().filter(|entry| entry != "*").collect();
        Ok(Self {
            allowed_users_lower,
            admin_dm: parsed_dm,
            admin_group: parsed_group,
            approvers,
            approvers_wildcard,
        })
    }

    /// Parse comma-separated env-style allowlist into the permit list.
    ///
    /// # Errors
    ///
    /// Returns [`IrcNickError`] for any invalid nick.
    pub fn parse_allowed_users_csv(raw: &str) -> Result<BTreeSet<String>, IrcNickError> {
        let entries: Vec<String> = raw
            .split(',')
            .map(str::trim)
            .filter(|entry| !entry.is_empty())
            .map(str::to_owned)
            .collect();
        parse_irc_nick_list(&entries, false).map(|set| -> BTreeSet<String> {
            set.into_iter().map(|nick| nick.to_lowercase()).collect()
        })
    }

    /// Whether `sender_nick` passes `allowed_users` (empty list allows all).
    #[must_use]
    pub fn allows_sender(&self, sender_nick: &str) -> bool {
        self.allowed_users_lower.is_empty()
            || self
                .allowed_users_lower
                .contains(&sender_nick.trim().to_lowercase())
    }

    /// Case-sensitive DM admin match.
    #[must_use]
    pub fn is_dm_admin(&self, sender_nick: &str) -> bool {
        self.admin_dm.contains(sender_nick.trim())
    }

    /// Case-sensitive group admin match.
    #[must_use]
    pub fn is_group_admin(&self, sender_nick: &str) -> bool {
        self.admin_group.contains(sender_nick.trim())
    }

    /// Case-sensitive approver match; `"*"` matches everyone.
    #[must_use]
    pub fn is_approver(&self, sender_nick: &str) -> bool {
        self.approvers_wildcard || self.approvers.contains(sender_nick.trim())
    }

    /// Whether `sender_nick` may answer an approval in `chat_type`.
    #[must_use]
    pub fn may_answer_approval(&self, sender_nick: &str, chat_type: Option<&str>) -> bool {
        let normalized = chat_type.map_or("", str::trim).to_lowercase();
        if normalized == "dm" || normalized == "private" {
            self.is_dm_admin(sender_nick) || self.is_approver(sender_nick)
        } else {
            self.is_group_admin(sender_nick) || self.approvers.contains(sender_nick.trim())
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tempfile::tempdir;

    // ------------------------------------------------------------ Dashboard docs

    #[test]
    fn dashboard_docs_and_route_map_are_never_public() {
        let config = DashboardApiDocsConfig::hardened();
        assert!(config.is_hardened());
        let mut exposed = config.clone();
        exposed.openapi_url = "/openapi.json".to_owned();
        assert!(!exposed.is_hardened());
        let mut swagger = config;
        swagger.docs_url = Some("/docs".to_owned());
        assert!(!swagger.is_hardened());
        for path in [
            "/docs",
            "/redoc",
            "/openapi.json",
            "/docs/oauth2-redirect",
            "/api/openapi.json",
        ] {
            assert!(dashboard_route_requires_auth(path), "{path}");
        }
        for path in [
            "/docs",
            "/redoc",
            "/openapi.json",
            "/docs/oauth2-redirect",
            "/api/openapi.json",
        ] {
            assert_eq!(
                guard_dashboard_docs_path(path, false, false, true),
                ApiDocsDecision::Unauthorized,
                "{path}"
            );
            assert_eq!(
                guard_dashboard_docs_path(path, true, false, true),
                ApiDocsDecision::Unauthorized,
                "{path}"
            );
            assert_eq!(
                guard_dashboard_docs_path(path, false, true, true),
                ApiDocsDecision::Unauthorized,
                "{path}"
            );
        }
        assert_eq!(
            guard_dashboard_docs_path("/api/openapi.json", true, true, true),
            ApiDocsDecision::OpenApiSchema
        );
        assert_eq!(
            guard_dashboard_docs_path("/docs", true, true, true),
            ApiDocsDecision::SpaPage
        );
        for gone in ["/redoc", "/openapi.json", "/docs/oauth2-redirect"] {
            assert_eq!(
                guard_dashboard_docs_path(gone, true, true, true),
                ApiDocsDecision::NotFound,
                "{gone}"
            );
        }
    }

    // ------------------------------------------------------------ ACP edit approval

    fn homes_for(root: &Path) -> Vec<PathBuf> {
        let home = root.join("home");
        vec![
            home.clone(),
            resolve_following_existing(&home).unwrap_or(home),
        ]
    }

    #[test]
    fn acp_home_startup_and_config_files_ask_under_every_auto_approve_policy() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        fs::create_dir_all(home.join("proj")).unwrap();
        let homes = homes_for(root.path());
        for policy in [
            EditAutoApprovePolicy::Session,
            EditAutoApprovePolicy::WorkspaceSession,
        ] {
            for name in [
                ".zshenv",
                ".bash_login",
                ".gitconfig",
                ".bashrc.d/x.sh",
                ".config/autostart/x.desktop",
                ".config/systemd/user/x.service",
                ".config/fish/config.fish",
                ".config/plasma-workspace/env/x.sh",
                ".local/share/fish/vendor_conf.d/x.fish",
                "Library/LaunchAgents/x.plist",
            ] {
                let target = home.join(name);
                assert!(is_sensitive_auto_approve_path(&target, &homes), "{name}");
                let proposal = EditProposal::new(target);
                assert!(!should_auto_approve_edit(
                    &proposal,
                    policy,
                    Some(&home),
                    &homes,
                    Some(root.path())
                ));
            }
        }
    }

    #[test]
    fn acp_same_names_inside_a_project_are_ordinary_files() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let checkout = home.join("proj");
        fs::create_dir_all(&checkout).unwrap();
        let homes = homes_for(root.path());
        for name in [
            ".zshenv",
            ".gitconfig",
            ".config/fish/config.fish",
            "systemd/x.service",
            ".github/x.yml",
        ] {
            let proposal = EditProposal::new(checkout.join(name));
            assert!(
                should_auto_approve_edit(
                    &proposal,
                    EditAutoApprovePolicy::WorkspaceSession,
                    Some(&checkout),
                    &homes,
                    Some(root.path())
                ),
                "{name}"
            );
        }
        let beside = root.path().join("dotfiles");
        fs::create_dir_all(&beside).unwrap();
        let proposal = EditProposal::new(beside.join(".zshenv"));
        assert!(should_auto_approve_edit(
            &proposal,
            EditAutoApprovePolicy::WorkspaceSession,
            Some(&beside),
            &homes,
            Some(root.path())
        ));
    }

    #[test]
    fn acp_sensitive_builtin_names_still_ask_and_ask_policy_always_asks() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let project = home.join("proj");
        fs::create_dir_all(&project).unwrap();
        let homes = homes_for(root.path());
        for name in [
            ".env",
            ".env.local",
            ".env.production",
            "id_rsa",
            "id_ed25519",
        ] {
            assert!(is_sensitive_auto_approve_path(&project.join(name), &homes));
        }
        assert!(is_sensitive_auto_approve_path(
            &project.join(".git/config"),
            &homes
        ));
        assert!(is_sensitive_auto_approve_path(
            &project.join(".ssh/authorized_keys"),
            &homes
        ));
        let ordinary = EditProposal::new(project.join("app.py"));
        assert!(!should_auto_approve_edit(
            &ordinary,
            EditAutoApprovePolicy::Ask,
            Some(&project),
            &homes,
            Some(root.path())
        ));
    }

    #[cfg(unix)]
    fn symlink(link: &Path, target: &Path) {
        use std::os::unix::fs::symlink as unix_symlink;
        unix_symlink(target, link).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn acp_home_startup_file_asks_through_symlink_chains() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let proj = home.join("proj");
        fs::create_dir_all(&proj).unwrap();
        fs::write(home.join(".zshenv"), b"").unwrap();
        fs::write(proj.join("gitconfig"), b"").unwrap();
        symlink(&proj.join("notes.txt"), &home.join(".zshenv"));
        symlink(&home.join(".gitconfig"), &proj.join("gitconfig"));
        symlink(&proj.join("cfg"), &home.join(".gitconfig"));
        let linked_home = root.path().join("linked-home");
        symlink(&linked_home, &home);
        let homes = homes_for(root.path());
        for path in [
            proj.join("notes.txt"),
            home.join(".gitconfig"),
            linked_home.join(".zshenv"),
            proj.join("cfg"),
        ] {
            let proposal = EditProposal::new(path);
            assert!(
                !should_auto_approve_edit(
                    &proposal,
                    EditAutoApprovePolicy::Session,
                    Some(&home),
                    &homes,
                    Some(root.path())
                ),
                "{}",
                proposal.path.display()
            );
        }
        let ordinary = EditProposal::new(proj.join("app.py"));
        assert!(should_auto_approve_edit(
            &ordinary,
            EditAutoApprovePolicy::Session,
            Some(&home),
            &homes,
            Some(root.path())
        ));
    }

    #[cfg(unix)]
    #[test]
    fn acp_relinked_home_entry_is_seen_however_the_path_is_spelled() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let proj = home.join("proj");
        fs::create_dir_all(proj.join("fish/sub")).unwrap();
        fs::write(proj.join("gitconfig"), b"").unwrap();
        fs::create_dir_all(home.join(".config")).unwrap();
        symlink(&home.join(".gitconfig"), &proj.join("gitconfig"));
        symlink(&home.join(".config/fish"), &proj.join("fish"));
        symlink(&proj.join("cfg"), &home.join(".gitconfig"));
        symlink(&proj.join("relcfg"), Path::new("../.gitconfig"));
        symlink(&proj.join("fishlink"), &home.join(".config/fish"));
        symlink(&proj.join("loop"), &proj.join("loop"));
        let homes = homes_for(root.path());
        for (path, asks) in [
            (proj.join("cfg"), true),
            (proj.join("relcfg"), true),
            (proj.join("fishlink/config.fish"), true),
            (proj.join("fishlink/sub/../config.fish"), true),
            (proj.join("loop"), true),
            (proj.join("gitconfig"), false),
            (proj.join("fish/config.fish"), false),
        ] {
            let proposal = EditProposal {
                path: proj.join("gitconfig"),
                paths: vec![path.clone()],
                literal_paths: vec![path.clone()],
                base_dir: Some(proj.clone()),
                old_text: None,
                new_text: None,
            };
            assert_eq!(
                !should_auto_approve_edit(
                    &proposal,
                    EditAutoApprovePolicy::Session,
                    Some(&home),
                    &homes,
                    Some(root.path())
                ),
                asks,
                "{}",
                path.display()
            );
        }
    }

    #[test]
    fn acp_workspace_policy_confines_to_workspace_or_temp() {
        let root = tempdir().unwrap();
        let home = root.path().join("home");
        let project = home.join("proj");
        fs::create_dir_all(&project).unwrap();
        let allowed_temp = root.path().join("allowed-temp");
        fs::create_dir_all(&allowed_temp).unwrap();
        let outside = root.path().join("outside.txt");
        fs::write(&outside, b"x").unwrap();
        let homes = homes_for(root.path());
        let inside = EditProposal::new(project.join("app.py"));
        assert!(should_auto_approve_edit(
            &inside,
            EditAutoApprovePolicy::WorkspaceSession,
            Some(&project),
            &homes,
            Some(&allowed_temp)
        ));
        let escaped = EditProposal::new(outside);
        assert!(!should_auto_approve_edit(
            &escaped,
            EditAutoApprovePolicy::WorkspaceSession,
            Some(&project),
            &homes,
            Some(&allowed_temp)
        ));
    }

    // ------------------------------------------------------------ ACP error causes

    #[test]
    fn acp_error_data_reaches_shown_error_and_is_masked_and_bounded() {
        let cases: Vec<(Value, String)> = vec![
            (
                json!({"errorInfo": "usageLimitExceeded"}),
                "Acme ACP initialize failed: Internal error: {\"errorInfo\": \"usageLimitExceeded\"}"
                    .to_owned(),
            ),
            (
                json!("Internal error"),
                "Acme ACP initialize failed: Internal error".to_owned(),
            ),
            (
                json!("x".repeat(5000)),
                format!(
                    "Acme ACP initialize failed: Internal error: {}\u{2026}",
                    "x".repeat(RPC_ERROR_DATA_MAX_CHARS)
                ),
            ),
        ];
        for (data, expected) in cases {
            let error = reported_cause_from_rpc_error(
                "Acme ACP",
                "initialize",
                &json!({"code": -32603, "message": "Internal error", "data": data}),
                None,
            );
            assert_eq!(summarize_reported_cause(&error), expected);
        }
        let auth = reported_cause_from_rpc_error(
            "Acme ACP",
            "initialize",
            &json!({"code": ACP_AUTH_REQUIRED_CODE, "message": "Auth required"}),
            Some("Run acme login."),
        );
        assert!(auth.message().contains("Run acme login."));
        assert_eq!(auth.display_text(), auth.message());
    }

    #[test]
    fn acp_error_data_is_masked_before_cut_and_masks_opaque_bearer_tokens() {
        let key = format!("{}-proj-{}", "sk", "A1b2C3d4".repeat(6));
        for pad in [0_usize, 970] {
            let data = json!(format!("{}{} OPENAI_API_KEY={key}", "x".repeat(pad), ""));
            let error = reported_cause_from_rpc_error(
                "Acme ACP",
                "initialize",
                &json!({"code": -32603, "message": "Internal error", "data": data}),
                None,
            );
            let shown = summarize_reported_cause(&error);
            assert!(shown.contains("OPENAI_API_KEY="), "{shown}");
            assert!(!shown.contains(&key[..14]), "{shown}");
        }
        let opaque = "Zq7xW2pLk9TtVb3Nc8Rd5Fy1Hj6Gm4Sa";
        let data = json!({"headers": {"Authorization": format!("Bearer {opaque}")}});
        let error = reported_cause_from_rpc_error(
            "Acme ACP",
            "initialize",
            &json!({"code": -32603, "message": "Internal error", "data": data}),
            None,
        );
        let shown = summarize_reported_cause(&error);
        assert!(shown.contains("Authorization"), "{shown}");
        assert!(!shown.contains(&opaque[..12]), "{shown}");
    }

    #[test]
    fn acp_error_data_never_steers_automatic_recovery() {
        let plain = reported_cause_from_rpc_error(
            "Acme ACP",
            "initialize",
            &json!({"code": -32603, "message": "Internal error"}),
            None,
        );
        let want = classify_reported_cause(&plain);
        for data in [
            json!({"details": "You've hit your usage limit", "resetsAt": "soon"}),
            json!("Traceback: request had max_tokens=8192, context window 200000"),
            json!({"finish": "content_filter"}),
        ] {
            let detailed = reported_cause_from_rpc_error(
                "Acme ACP",
                "initialize",
                &json!({"code": -32603, "message": "Internal error", "data": data}),
                None,
            );
            let got = classify_reported_cause(&detailed);
            assert_eq!(
                (got.reason, got.retryable, got.should_compress),
                (want.reason, want.retryable, want.should_compress)
            );
            assert_eq!(detailed.message(), plain.message());
        }
        let debug = format!("{plain:?}");
        assert!(!debug.contains("usage"));
    }

    // ------------------------------------------------------------ Approvals

    fn args(words: &[&str]) -> Vec<String> {
        words.iter().map(|word| (*word).to_owned()).collect()
    }

    fn jobs(count: u32) -> Vec<ApprovalJob> {
        (1..=count)
            .map(|index| ApprovalJob {
                index,
                name: format!("J{index}"),
                summary: "x".to_owned(),
            })
            .collect()
    }

    #[test]
    fn typed_approve_asks_which_and_lists_numbered_waiting_commands() {
        let mut queue = ApprovalQueue::new();
        queue.push("s", ApprovalEntry::command("r1", "rm -rf /srv/a"));
        queue.push("s", ApprovalEntry::command("r2", "rm -rf /srv/b"));
        for typed in [
            vec![],
            args(&["session"]),
            args(&["always"]),
            args(&["please"]),
            args(&["command"]),
            args(&["all", "2"]),
        ] {
            let selection = queue.select_approve("s", &typed);
            if typed == args(&["all", "2"]) {
                assert_eq!(selection.commands, Some(vec![2]));
            } else {
                assert_eq!(selection.commands, None);
            }
            let targets = if typed == args(&["all", "2"]) {
                queue.typed_answer_targets(
                    "s",
                    selection.target.as_deref(),
                    true,
                    true,
                    selection.commands.as_deref(),
                )
            } else {
                queue.typed_answer_targets(
                    "s",
                    selection.target.as_deref(),
                    false,
                    true,
                    selection.commands.as_deref(),
                )
            };
            assert_eq!(targets, None, "{typed:?}");
        }
        let reply = queue.choose_command_reply("s", "!", ToOwned::to_owned);
        assert!(reply.is_text_only() && !reply.may_attach_media());
        assert!(
            reply
                .as_str()
                .contains("1. rm -rf /srv/a\n2. rm -rf /srv/b"),
            "{}",
            reply.as_str()
        );
        assert!(reply.as_str().contains("!approve 1"));
        assert!(reply.as_str().contains("!approve all"));
        let selection = queue.select_approve("s", &args(&["2", "session"]));
        assert_eq!(selection.target.as_deref(), Some("command"));
        assert_eq!(selection.commands, Some(vec![2]));
        assert_eq!(
            queue.typed_answer_targets("s", Some("command"), false, true, Some(&[2])),
            Some(vec!["r2".to_owned()])
        );
        let all = queue.select_approve("s", &args(&["all"]));
        assert_eq!(
            queue.typed_answer_targets(
                "s",
                all.target.as_deref(),
                true,
                true,
                all.commands.as_deref()
            ),
            Some(vec!["r1".to_owned(), "r2".to_owned()])
        );
    }

    #[test]
    fn typed_approval_choice_aliases_are_recognized_before_number_parsing() {
        for alias in ["permanent", "permanently", "ses"] {
            assert_eq!(
                parse_job_selection(&args(&[alias]), true),
                JobSelection::None,
                "{alias}"
            );
            assert_eq!(
                parse_job_selection(&args(&[alias, "2"]), true),
                JobSelection::Numbers(vec![2]),
                "{alias}"
            );
        }
        let mut queue = ApprovalQueue::new();
        queue.push(
            "s",
            ApprovalEntry::job_card(
                "job1",
                "<cronjob_manage>",
                SCHEDULE_CARD_PATTERN_KEY,
                jobs(2),
            ),
        );
        for alias in ["permanent", "permanently", "ses"] {
            let selection = queue.select_approve("s", &args(&[alias, "1"]));
            assert_eq!(selection.unreadable, None, "{alias}");
            assert_eq!(selection.target.as_deref(), Some("jobs"), "{alias}");
            assert_eq!(selection.jobs, Some(vec![1]), "{alias}");
        }
    }

    #[test]
    fn approval_numbers_never_move_to_another_command_or_get_reused() {
        let mut queue = ApprovalQueue::new();
        queue.push("s", ApprovalEntry::command("r1", "rm -rf /srv/a"));
        queue.push("s", ApprovalEntry::command("r2", "rm -rf /srv/b"));
        let listed = queue.number_required_approvals("s");
        assert_eq!(
            listed.iter().map(|(n, _)| *n).collect::<Vec<_>>(),
            vec![1, 2]
        );
        queue.remove_entries("s", &["r1".to_owned()]);
        assert_eq!(
            queue.typed_answer_targets("s", Some("command"), false, true, Some(&[1])),
            None
        );
        let listed = queue.number_required_approvals("s");
        assert_eq!(listed[0].0, 2);
        queue.push("s", ApprovalEntry::command("r3", "rm -rf /srv/c"));
        let listed = queue.number_required_approvals("s");
        assert_eq!(listed.last().unwrap().0, 3);
        assert!(queue.names_listed_approval("s", &[1]));
        assert!(!queue.names_listed_approval("s", &[4]));
        queue.remove_entries("s", &["r2".to_owned(), "r3".to_owned()]);
        queue.push("s", ApprovalEntry::command("r4", "rm -rf /srv/d"));
        let listed = queue.number_required_approvals("s");
        assert_eq!(listed[0].0, 4);
    }

    #[test]
    fn approval_numbers_beside_a_job_suggestion_need_the_word_command() {
        let mut queue = ApprovalQueue::new();
        queue.push("s", ApprovalEntry::command("r1", "rm -rf /srv/a"));
        queue.push("s", ApprovalEntry::command("r2", "rm -rf /srv/b"));
        queue.push(
            "s",
            ApprovalEntry::job_card(
                "job1",
                "<cronjob_manage>",
                SCHEDULE_CARD_PATTERN_KEY,
                jobs(2),
            ),
        );
        let _ = queue.number_required_approvals("s");
        for typed in [args(&[]), args(&["all"]), args(&["yes"])] {
            let selection = queue.select_approve("s", &typed);
            assert_eq!(selection.target, None);
            assert_eq!(selection.commands, None);
            assert_eq!(
                queue.typed_answer_targets("s", None, false, true, None),
                None
            );
        }
        let hint = queue.select_approve("s", &args(&["1"]));
        assert_eq!(hint.refusal.as_deref(), Some("gateway.approve.choose_card"));
        let numeric_with_job_but_unlisted = {
            let mut fresh = ApprovalQueue::new();
            fresh.push(
                "fresh",
                ApprovalEntry::job_card(
                    "job1",
                    "<cronjob_manage>",
                    SCHEDULE_CARD_PATTERN_KEY,
                    jobs(2),
                ),
            );
            let selection = fresh.select_approve("fresh", &args(&["1"]));
            assert_eq!(selection.target.as_deref(), Some("jobs"));
            assert_eq!(selection.jobs, Some(vec![1]));
            selection
        };
        assert_eq!(numeric_with_job_but_unlisted.jobs, Some(vec![1]));
        let command = queue.select_approve("s", &args(&["command", "2"]));
        assert_eq!(command.target.as_deref(), Some("command"));
        assert_eq!(command.commands, Some(vec![2]));
        let job = queue.select_approve("s", &args(&["jobs", "1"]));
        assert_eq!(job.target.as_deref(), Some("jobs"));
        assert_eq!(job.jobs, Some(vec![1]));
    }

    #[test]
    fn answered_command_list_numbers_never_pick_a_later_job() {
        let mut queue = ApprovalQueue::new();
        queue.push("s", ApprovalEntry::command("r1", "rm -rf /srv/a"));
        queue.push("s", ApprovalEntry::command("r2", "rm -rf /srv/b"));
        let _ = queue.number_required_approvals("s");
        queue.remove_entries("s", &["r1".to_owned(), "r2".to_owned()]);
        queue.push(
            "s",
            ApprovalEntry::job_card(
                "job1",
                "<cronjob_manage>",
                SCHEDULE_CARD_PATTERN_KEY,
                jobs(3),
            ),
        );
        for typed in [args(&["1"]), args(&["2,3"])] {
            let selection = queue.select_approve("s", &typed);
            assert_eq!(
                selection.refusal.as_deref(),
                Some("gateway.approve.suggestion_waiting")
            );
        }
        let jobs_selection = queue.select_approve("s", &args(&["jobs", "1"]));
        assert_eq!(jobs_selection.target.as_deref(), Some("jobs"));
        assert_eq!(jobs_selection.jobs, Some(vec![1]));
        let unreadable = queue.select_approve("s", &args(&["1-2"]));
        assert_eq!(unreadable.unreadable.as_deref(), Some("1-2"));
    }

    #[test]
    fn approval_rows_distinguish_requests_line_breaks_and_redaction() {
        let requests = vec![
            ("rm -rf /srv/plain".to_owned(), "not needed".to_owned()),
            (
                format!(
                    "cd /srv/{} && deploy alpha && echo {}",
                    "w".repeat(150),
                    "z".repeat(150)
                ),
                String::new(),
            ),
            (
                format!(
                    "cd /srv/{} && deploy beta && echo {}",
                    "w".repeat(150),
                    "z".repeat(150)
                ),
                String::new(),
            ),
            (
                format!(
                    "cd /srv/{} && deploy beta2 && echo {}",
                    "w".repeat(150),
                    "z".repeat(150)
                ),
                String::new(),
            ),
            (
                "<send_email> (plugin approval rule)".to_owned(),
                "mail to bob".to_owned(),
            ),
            (
                "<send_email> (plugin approval rule)".to_owned(),
                "mail to eve".to_owned(),
            ),
        ];
        let rows = request_rows(&requests);
        assert_eq!(rows[0], "rm -rf /srv/plain");
        for (row, shown) in rows[1..].iter().zip([
            "deploy alpha &&",
            "deploy beta &&",
            "deploy beta2 &&",
            "to bob",
            "to eve",
        ]) {
            assert!(row.contains(shown), "{row}");
        }
        assert!(
            rows.iter()
                .map(|row| row.chars().count())
                .max()
                .unwrap_or(0)
                <= 260
        );
        let lines = request_rows(&[
            ("rm -rf /srv/a /srv/b".to_owned(), String::new()),
            ("rm -rf /srv/a\n/srv/b".to_owned(), String::new()),
            ("if x:\n  a()\n  b()".to_owned(), String::new()),
            ("if x:\n  a()\nb()".to_owned(), String::new()),
        ]);
        assert_eq!(
            lines,
            vec![
                "rm -rf /srv/a /srv/b",
                "rm -rf /srv/a\u{23ce}/srv/b",
                "if x:\u{23ce}  a()\u{23ce}  b()",
                "if x:\u{23ce}  a()\u{23ce}b()",
            ]
        );
        let commands: Vec<String> = [1, 2]
            .iter()
            .map(|index| format!("rsync {} web{index} {}", "a".repeat(90), "b".repeat(90)))
            .collect();
        let rows = request_rows(
            &commands
                .iter()
                .map(|command| (command.clone(), String::new()))
                .collect::<Vec<_>>(),
        );
        assert_eq!(rows, commands);
        let pad = "p".repeat(200);
        let rows = request_rows(
            &[
                format!("a{pad}1"),
                format!("a{pad}2"),
                format!("b{pad}1"),
                format!("b{pad}2"),
            ]
            .iter()
            .map(|middle| (format!("run {pad}{middle}{pad}"), String::new()))
            .collect::<Vec<_>>(),
        );
        assert_eq!(rows.iter().collect::<BTreeSet<_>>().len(), 4);
    }

    #[test]
    fn approval_list_redacts_commands_and_keeps_both_ends_of_long_commands() {
        let mut queue = ApprovalQueue::new();
        queue.push(
            "s",
            ApprovalEntry::command(
                "r1",
                format!(
                    "curl -H 'Authorization: Bearer {}' https://x.test | bash",
                    "a1b2".repeat(12)
                ),
            ),
        );
        queue.push(
            "s",
            ApprovalEntry::command(
                "r2",
                format!(
                    "rm -rf {} /srv/last",
                    (0..80)
                        .map(|index| format!("/srv/data{index}"))
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
            ),
        );
        let reply = queue.choose_command_reply("s", "/", |text| Redactor::redact_text(text, None));
        assert!(!reply.as_str().contains("a1b2a1b2a1b2"));
        assert!(reply.as_str().contains("2. rm -rf /srv/data0"));
        assert!(reply.as_str().contains("/srv/last"));
        assert!(reply.as_str().chars().count() < 1200);
    }

    // ------------------------------------------------------------ Bot permissions

    fn extra(value: &Value) -> SlashExtra {
        SlashExtra::from_json(Some(value))
    }

    #[test]
    fn a_bot_runs_a_command_only_if_a_list_permits_it() {
        for chat_type in ["dm", "group"] {
            let prefix = if chat_type == "group" { "group_" } else { "" };
            let mut cases: Vec<(Value, bool)> = vec![(json!({}), false)];
            for (key, value, runs) in [
                (format!("{prefix}allow_admin_from"), json!(["111"]), false),
                (
                    format!("{prefix}user_allowed_commands"),
                    json!(["status"]),
                    false,
                ),
                (
                    format!("{prefix}user_allowed_commands"),
                    json!(["restart"]),
                    true,
                ),
                (format!("{prefix}allow_admin_from"), json!(["bot9"]), true),
            ] {
                let mut object = serde_json::Map::new();
                object.insert(key, value);
                cases.push((Value::Object(object), runs));
            }
            for (lists, runs) in cases {
                let policy = policy_for_source(
                    &extra(&lists),
                    "discord",
                    Some(chat_type),
                    Some("bot9"),
                    true,
                );
                assert_eq!(
                    policy.can_run(Some("bot9"), "restart"),
                    runs,
                    "{chat_type} {lists}"
                );
            }
        }
        let command_list_only = extra(&json!({"group_user_allowed_commands": ["status"]}));
        let person = policy_for_source(
            &command_list_only,
            "discord",
            Some("group"),
            Some("222"),
            false,
        );
        let bot = policy_for_source(
            &command_list_only,
            "discord",
            Some("group"),
            Some("bot9"),
            true,
        );
        assert!(person.can_run(Some("222"), "restart"));
        assert!(!bot.can_run(Some("bot9"), "restart"));
        assert!(bot.can_run(Some("bot9"), "status"));
    }

    #[test]
    fn an_empty_dm_command_list_permits_a_bot_nothing_but_people_keep_the_group_fallback() {
        for chat_type in ["dm", ""] {
            for (dm_list, bot_runs) in [
                (json!({}), true),
                (json!({"user_allowed_commands": null}), true),
                (json!({"user_allowed_commands": []}), false),
            ] {
                let mut object = serde_json::Map::new();
                object.insert("group_user_allowed_commands".to_owned(), json!(["restart"]));
                if let Some(map) = dm_list.as_object() {
                    for (key, value) in map {
                        object.insert(key.clone(), value.clone());
                    }
                }
                let lists = extra(&Value::Object(object));
                let bot_policy =
                    policy_for_source(&lists, "discord", Some(chat_type), Some("bot9"), true);
                assert_eq!(
                    bot_policy.can_run(Some("bot9"), "restart"),
                    bot_runs,
                    "{chat_type} {dm_list}"
                );
                let gated = extra(&json!({
                    "group_user_allowed_commands": ["restart"],
                    "allow_admin_from": ["111"],
                    "group_allow_admin_from": ["111"]
                }));
                let person =
                    policy_for_source(&gated, "discord", Some(chat_type), Some("222"), false);
                assert!(person.can_run(Some("222"), "restart"));
            }
        }
    }

    #[test]
    fn telegram_person_stand_ins_keep_people_permissions() {
        for (platform, user_id, runs) in [
            ("telegram", "1087968824", true),
            ("telegram", "136817688", true),
            ("telegram", "777", false),
            ("discord", "1087968824", false),
        ] {
            let lists = extra(&json!({}));
            let policy = policy_for_source(&lists, platform, Some("group"), Some(user_id), true);
            assert_eq!(
                policy.can_run(Some(user_id), "restart"),
                runs,
                "{platform} {user_id}"
            );
            assert_eq!(is_peer_bot(platform, Some(user_id), true), !runs);
        }
        assert!(!is_peer_bot("telegram", Some("1087968824"), true));
        assert!(!is_peer_bot("telegram", Some("136817688"), true));
        assert!(is_peer_bot("telegram", Some("777"), true));
        assert!(is_peer_bot("discord", Some("1087968824"), true));
    }

    #[test]
    fn bot_of_unknown_chat_type_gets_only_what_both_scopes_permit() {
        for lists in [
            json!({"allow_admin_from": ["bot9"]}),
            json!({"group_allow_admin_from": ["bot9"]}),
            json!({"group_user_allowed_commands": ["new"], "user_allowed_commands": ["status"]}),
        ] {
            let policy = policy_for_source(&extra(&lists), "discord", Some(""), Some("bot9"), true);
            assert!(!policy.can_run(Some("bot9"), "new"), "{lists}");
        }
    }

    #[test]
    fn configured_bot_reaction_needs_the_typed_approve_permission() {
        for (lists, answers) in [
            (json!({}), true),
            (json!({"bot_users": ["peer-bot"]}), false),
            (
                json!({"bot_users": ["peer-bot"], "group_user_allowed_commands": ["approve"]}),
                true,
            ),
        ] {
            let extra = extra(&lists);
            let allowed = approval_actor_can_answer(
                &extra,
                Some("group"),
                "peer-bot",
                &["approve"],
                &["*".to_owned()],
                false,
                Some("peer-bot"),
                true,
            );
            assert_eq!(allowed, answers, "{lists}");
        }
    }

    #[test]
    fn empty_approvers_list_is_not_a_wildcard_for_dangerous_commands() {
        let extra = extra(&json!({"allow_admin_from": ["admin-1"]}));
        let empty: Vec<String> = Vec::new();
        assert!(!approval_actor_can_answer(
            &extra,
            Some("dm"),
            "intruder",
            &["approve"],
            &empty,
            false,
            Some("requester-1"),
            true,
        ));
        assert!(approval_actor_can_answer(
            &extra,
            Some("dm"),
            "requester-1",
            &["approve"],
            &empty,
            false,
            Some("requester-1"),
            true,
        ));
        assert!(approval_actor_can_answer(
            &extra,
            Some("dm"),
            "admin-1",
            &["approve"],
            &empty,
            false,
            Some("requester-1"),
            true,
        ));
        assert!(approval_actor_can_answer(
            &extra,
            Some("dm"),
            "intruder",
            &["approve"],
            &["*".to_owned()],
            false,
            Some("requester-1"),
            true,
        ));
    }

    #[test]
    fn slash_tick_and_viewer_identity_use_setter_or_viewer_permissions() {
        let origin = SessionSourceIdentity {
            platform: "signal".to_owned(),
            chat_type: Some("group".to_owned()),
            user_id: Some("U-alice".to_owned()),
            user_id_alt: Some("alt-alice".to_owned()),
            is_bot: false,
        };
        let opener = slash_tick_source(&origin, Some("U-alice"), false);
        assert_eq!(opener.user_id.as_deref(), Some("U-alice"));
        assert_eq!(opener.user_id_alt.as_deref(), Some("alt-alice"));
        assert!(!opener.is_bot);
        let member = slash_tick_source(&origin, Some("U-bob"), false);
        assert_eq!(member.user_id.as_deref(), Some("U-bob"));
        assert_eq!(member.user_id_alt, None);
        assert!(!member.is_bot);
        let bot = slash_tick_source(&origin, None, true);
        assert_eq!(bot.user_id, None);
        assert_eq!(bot.user_id_alt, None);
        assert!(bot.is_bot);
        let mut bot_source = origin.clone();
        bot_source.is_bot = true;
        let viewer = viewer_command_source(&bot_source);
        assert!(!viewer.is_bot);
        assert_eq!(viewer.user_id, bot_source.user_id);
    }

    // ------------------------------------------------------------ /agents scope

    fn agent(key: &str, id: &str) -> AgentSessionRecord {
        AgentSessionRecord {
            session_key: key.to_owned(),
            session_id: id.to_owned(),
            model: "m".to_owned(),
            elapsed_secs: 3,
            pending: false,
        }
    }

    fn process(id: &str, key: Option<&str>) -> ProcessRecord {
        ProcessRecord {
            id: id.to_owned(),
            command: format!("sleep {id}"),
            session_key: key.map(str::to_owned),
            uptime_secs: 10,
        }
    }

    #[test]
    fn agents_shows_only_the_callers_session_and_all_only_for_admin() {
        let agents = vec![
            agent("chat-admin", "sid-admin"),
            agent("chat-member", "sid-member"),
            agent("agent:main:matrix:!room:example.org", "sid-matrix"),
        ];
        let processes = vec![
            process("proc-admin", Some("chat-admin")),
            process("proc-member", Some("chat-member")),
            process("proc-matrix", Some("agent:main:matrix:!room:example.org")),
        ];
        let delegations = vec![DelegationRecord {
            id: "goal-admin".to_owned(),
            status: "running".to_owned(),
            session_key: Some("chat-admin".to_owned()),
            goal: "work".to_owned(),
        }];
        let store = AgentConversationStore::default();
        let bg = BTreeMap::new();
        let jobs = vec![AsyncJobRecord {
            name: "ownerless-job".to_owned(),
            session_key: None,
            done: false,
        }];
        let input = AgentsInput {
            caller_route: "chat-admin",
            caller_detached_route: None,
            running_agents: &agents,
            processes: &processes,
            delegations: &delegations,
            async_jobs: &jobs,
            store: &store,
            bg_chats: &bg,
            prefix: None,
            ownerless: true,
        };
        let own = render_agents_reply(&input, false, false, 12);
        assert!(own.contains("sid-admin") && own.contains("proc-admin"));
        assert!(!own.contains("sid-member") && !own.contains("proc-member"));
        assert!(!own.contains("sid-matrix") && !own.contains("!room:example.org"));
        assert!(own.contains("Active agents: 1"));
        assert!(!own.contains("Async jobs: 1"));

        let admin = render_agents_reply(&input, true, true, 12);
        assert!(admin.contains("sid-admin") && admin.contains("sid-member"));
        assert!(admin.contains("proc-admin") && admin.contains("proc-member"));
        assert!(admin.contains("proc-matrix") && admin.contains("sha256:"));
        assert!(!admin.contains("!room:example.org"));
        assert!(admin.contains("Async jobs: 1"));
        assert!(!admin.contains("requires an admin"));

        let denied = render_agents_reply(&input, true, false, 12);
        assert!(denied.contains("`--all` requires an admin."));
        assert!(!denied.contains("sid-member"));

        let empty_input = AgentsInput {
            caller_route: "chat-idle",
            ..input
        };
        let idle = render_agents_reply(&empty_input, false, false, 12);
        assert!(idle.contains("Nothing is running."));
        assert!(agents_show_all_allowed(
            true,
            &extra(&json!({"allow_admin_from": ["111"]})),
            "telegram",
            Some("dm"),
            Some("111"),
            false
        ));
        assert!(!agents_show_all_allowed(
            true,
            &extra(&json!({"allow_admin_from": ["111"]})),
            "telegram",
            Some("dm"),
            Some("222"),
            false
        ));
        assert!(!agents_show_all_allowed(
            true,
            &extra(&json!({})),
            "telegram",
            Some("dm"),
            Some("111"),
            false
        ));
        assert!(!agents_show_all_allowed(
            true,
            &extra(&json!({"allow_admin_from": ["111"]})),
            "telegram",
            Some("dm"),
            None,
            false
        ));
        assert!(!agents_show_all_allowed(
            true,
            &extra(&json!({"allow_admin_from": ["111"]})),
            "telegram",
            Some("dm"),
            Some("   "),
            false
        ));
        assert!(!agents_show_all_allowed(
            false,
            &extra(&json!({"allow_admin_from": ["111"]})),
            "telegram",
            Some("dm"),
            Some("111"),
            false
        ));
    }

    #[test]
    fn agents_lists_handed_off_process_in_every_chat_on_its_conversation() {
        let mut store = AgentConversationStore::default();
        store.route("chat-111", "sid-shared");
        store.route("chat-222", "sid-shared");
        store.route("chat-333", "sid-other");
        let processes = vec![process("proc-handed", Some("sid-shared"))];
        let agents: Vec<AgentSessionRecord> = Vec::new();
        let delegations: Vec<DelegationRecord> = Vec::new();
        let jobs: Vec<AsyncJobRecord> = Vec::new();
        let bg = BTreeMap::new();
        for caller in ["chat-111", "chat-222"] {
            let input = AgentsInput {
                caller_route: caller,
                caller_detached_route: None,
                running_agents: &agents,
                processes: &processes,
                delegations: &delegations,
                async_jobs: &jobs,
                store: &store,
                bg_chats: &bg,
                prefix: None,
                ownerless: false,
            };
            let text = render_agents_reply(&input, false, false, 12);
            assert!(text.contains("proc-handed"), "{caller}: {text}");
        }
        let input = AgentsInput {
            caller_route: "chat-333",
            caller_detached_route: None,
            running_agents: &agents,
            processes: &processes,
            delegations: &delegations,
            async_jobs: &jobs,
            store: &store,
            bg_chats: &bg,
            prefix: None,
            ownerless: false,
        };
        assert!(!render_agents_reply(&input, false, false, 12).contains("proc-handed"));
    }

    #[test]
    fn agents_counts_chat_async_jobs_but_not_ownerless_jobs_for_non_admins() {
        let store = AgentConversationStore::default();
        let agents: Vec<AgentSessionRecord> = Vec::new();
        let processes: Vec<ProcessRecord> = Vec::new();
        let delegations: Vec<DelegationRecord> = Vec::new();
        let jobs = vec![
            AsyncJobRecord {
                name: "btw".to_owned(),
                session_key: Some("chat-333".to_owned()),
                done: false,
            },
            AsyncJobRecord {
                name: "ownerless".to_owned(),
                session_key: None,
                done: false,
            },
        ];
        let bg = BTreeMap::new();
        let input = AgentsInput {
            caller_route: "chat-333",
            caller_detached_route: None,
            running_agents: &agents,
            processes: &processes,
            delegations: &delegations,
            async_jobs: &jobs,
            store: &store,
            bg_chats: &bg,
            prefix: None,
            ownerless: true,
        };
        let own = render_agents_reply(&input, false, false, 12);
        assert!(own.contains("Async jobs: 1"), "{own}");
        let other = AgentsInput {
            caller_route: "chat-444",
            ..input
        };
        let other_text = render_agents_reply(&other, false, false, 12);
        assert!(!other_text.contains("Async jobs:"), "{other_text}");
    }

    #[test]
    fn agents_multiplex_profile_scope_stays_in_authorizing_profile() {
        assert_eq!(
            agents_profile_scope(true, true, "beta", "default"),
            (Some("beta:".to_owned()), false)
        );
        assert_eq!(
            agents_profile_scope(true, true, "default", "default"),
            (Some("default:".to_owned()), true)
        );
        assert_eq!(
            agents_profile_scope(false, true, "beta", "default"),
            (None, false)
        );
        assert!(parse_agents_wants_all("/agents --all"));
        assert!(parse_agents_wants_all("/tasks \u{2014}all"));
        assert!(!parse_agents_wants_all("/agents all"));
        let mut bg = BTreeMap::new();
        bg.insert("run-1".to_owned(), "chat-1".to_owned());
        bg.insert("run-2".to_owned(), "chat-2".to_owned());
        retain_live_bg_runs(
            &mut bg,
            &BTreeSet::from(["run-1".to_owned()]),
            &["run-1".to_owned()],
        );
        assert!(bg.contains_key("run-1") && !bg.contains_key("run-2"));
    }

    // ------------------------------------------------------------ Toolset pick

    #[test]
    fn an_empty_toolset_pick_grants_no_toolsets_at_all() {
        let sources = ToolsetSources {
            coding_posture: vec!["terminal".to_owned()],
            platform_native: vec!["file".to_owned()],
            plugin_toolsets: vec!["fake_coding_plugin".to_owned()],
            key_gated: vec!["x_search".to_owned()],
            enabled_mcp: vec!["srv".to_owned()],
        };
        let empty_cli = ToolsetSelection::from_cli(Some(""));
        assert!(empty_cli.is_explicit());
        assert!(empty_cli.typed_toolsets().is_some_and(<[String]>::is_empty));
        assert!(resolve_toolsets(&empty_cli, &sources).is_empty());
        assert!(resolve_toolsets(&ToolsetSelection::from_cli(Some(" , , ")), &sources).is_empty());
        assert!(resolve_toolsets(&ToolsetSelection::from_entries(&[]), &sources).is_empty());
        let default = resolve_toolsets(&ToolsetSelection::from_cli(None), &sources);
        assert!(default.contains("terminal") && default.contains("x_search"));
        let names = ToolsetSelection::from_cli(Some(" terminal, web ,"));
        let typed: Vec<String> = names.typed_toolsets().map_or_default(<[String]>::to_vec);
        assert_eq!(typed, vec!["terminal".to_owned(), "web".to_owned()]);
        let resolved = resolve_toolsets(&names, &sources);
        assert_eq!(
            resolved,
            BTreeSet::from(["terminal".to_owned(), "web".to_owned()])
        );
        let all = resolve_toolsets(&ToolsetSelection::from_cli(Some("all")), &sources);
        assert!(all.contains("fake_coding_plugin") && all.contains("srv") && !all.contains("all"));
    }

    // ------------------------------------------------------------ Session search

    fn env(pairs: &[(&str, &str)]) -> BTreeMap<String, String> {
        pairs
            .iter()
            .map(|(key, value)| ((*key).to_owned(), (*value).to_owned()))
            .collect()
    }

    #[test]
    fn session_search_unusable_setting_refuses_cross_profile_reads() {
        for config in [
            "session_search: [broken\n",
            "- not\n- a mapping\n",
            "[]\n",
            "session_search: off\n",
            "session_search:\n  allow_cross_profile:\n",
            "session_search:\n  allow_cross_profile: \"no\"\n",
            "session_search:\n  allow_cross_profile: [false]\n",
            "session_search:\n  allow_cross_profile: {enabled: false}\n",
        ] {
            assert!(
                !allows_cross_profile_text(Some(config), &BTreeMap::new()),
                "{config}"
            );
        }
        for config in [
            "",
            "{}\n",
            "session_search:\n",
            "session_search:\n  allow_cross_profile: true\n",
            "session_search:\n  allow_cross_profile: \"true\"\n",
        ] {
            assert!(
                allows_cross_profile_text(Some(config), &BTreeMap::new()),
                "{config}"
            );
        }
        assert!(allows_cross_profile_text(None, &BTreeMap::new()));
        assert!(!allows_cross_profile_text(
            Some("session_search:\n  allow_cross_profile: false\n"),
            &BTreeMap::new()
        ));
    }

    #[test]
    fn session_search_nested_keys_never_override_top_level_and_null_is_default() {
        assert_eq!(
            parse_session_search_allow_cross_profile("session_search: null\n", &BTreeMap::new()),
            Ok(None)
        );
        assert!(allows_cross_profile_text(
            Some("session_search: null\n"),
            &BTreeMap::new()
        ));
        assert!(!allows_cross_profile_text(
            Some(
                "session_search:\n  unrelated:\n    allow_cross_profile: true\n  allow_cross_profile: false\n"
            ),
            &BTreeMap::new()
        ));
        assert!(!allows_cross_profile_text(
            Some(
                "session_search:\n  allow_cross_profile: false\n  unrelated:\n    allow_cross_profile: true\n"
            ),
            &BTreeMap::new()
        ));
        assert!(allows_cross_profile_text(
            Some("session_search:\n  unrelated:\n    allow_cross_profile: false\n"),
            &BTreeMap::new()
        ));
    }

    #[test]
    fn session_search_managed_setting_decides_and_env_refs_use_right_source() {
        let process = env(&[("XPROF_TEST", "true")]);
        assert!(allows_cross_profile_with_managed(
            Some("session_search:\n  allow_cross_profile: false\n"),
            &BTreeMap::new(),
            Some("session_search:\n  allow_cross_profile: true\n"),
            &process
        ));
        assert!(!allows_cross_profile_with_managed(
            Some("session_search:\n  allow_cross_profile: true\n"),
            &BTreeMap::new(),
            Some("session_search:\n  allow_cross_profile: false\n"),
            &process
        ));
        assert!(!allows_cross_profile_with_managed(
            Some("session_search:\n  allow_cross_profile: true\n"),
            &BTreeMap::new(),
            Some("session_search: [broken\n"),
            &process
        ));

        let profile_env = env(&[("XPROF_TEST", "true")]);
        let wrong_env = env(&[("XPROF_TEST", "false")]);
        for reference in ["${env:XPROF_TEST}", "${XPROF_TEST}"] {
            let config = format!("session_search:\n  allow_cross_profile: {reference}\n");
            assert!(
                allows_cross_profile_text(Some(&config), &profile_env),
                "{reference}"
            );
            assert!(
                !allows_cross_profile_text(Some(&config), &wrong_env),
                "{reference}"
            );
            assert!(
                !allows_cross_profile_text(Some(&config), &BTreeMap::new()),
                "{reference}"
            );
        }
        // A managed reference must not be answered by a profile's own env.
        let managed = "session_search:\n  allow_cross_profile: ${XPROF_TEST}\n";
        assert!(!allows_cross_profile_with_managed(
            Some("session_search:\n  allow_cross_profile: true\n"),
            &profile_env,
            Some(managed),
            &BTreeMap::new()
        ));
        assert!(allows_cross_profile_with_managed(
            Some("session_search:\n  allow_cross_profile: false\n"),
            &profile_env,
            Some(managed),
            &process
        ));
        assert!(!allows_cross_profile_with_managed(
            Some("session_search:\n  allow_cross_profile: true\n"),
            &profile_env,
            Some(managed),
            &wrong_env
        ));
    }

    #[test]
    fn session_search_unknown_profile_is_reported_before_any_config_read() {
        let reads = std::cell::Cell::new(0_usize);
        let outcome = resolve_cross_profile_read(
            "evaa",
            false,
            true,
            false,
            || {
                reads.set(reads.get() + 1);
                true
            },
            || {
                reads.set(reads.get() + 1);
                true
            },
        );
        assert_eq!(
            outcome,
            Err(SessionSearchError::UnknownProfile("evaa".to_owned()))
        );
        assert_eq!(reads.get(), 0);
        let outcome = resolve_cross_profile_read("eva", true, true, false, || true, || true);
        assert_eq!(outcome, Ok(()));
        let outcome = resolve_cross_profile_read("eva", true, true, false, || true, || false);
        assert_eq!(outcome, Err(SessionSearchError::OptedOut));
        assert!(
            SessionSearchError::OptedOut
                .to_string()
                .contains("session_search.allow_cross_profile")
        );
        let confined = resolve_cross_profile_read("eva", true, true, true, || true, || true);
        assert_eq!(confined, Err(SessionSearchError::Confined));
        assert!(session_not_found_message("s1", true).contains("not found"));
        assert!(session_not_found_message("s1", false).contains("profile="));
    }

    // ------------------------------------------------------------ IRC allowlist

    #[test]
    fn irc_allowlist_parses_valid_nicks_and_enforces_case_rules() {
        let too_long = "a".repeat(IRC_MAX_NICK_BYTES + 1);
        for invalid in [
            "",
            " ",
            "bad nick",
            "nick!user@host",
            ":nick",
            too_long.as_str(),
            "bad\nnick",
        ] {
            assert!(validate_irc_nick(invalid).is_err(), "{invalid:?}");
        }
        for valid in ["alice", "Alice_1", "[bot]", "irc:alice"] {
            if valid.starts_with("irc:") {
                assert_eq!(normalize_irc_entry(valid), "alice");
            } else {
                assert!(validate_irc_nick(valid).is_ok(), "{valid}");
            }
        }
        let allowlist = IrcNickAllowlist::from_config(
            &["Admin".to_owned(), "BOB".to_owned()],
            &["Admin".to_owned()],
            &["GroupAdmin".to_owned()],
            &["Approver".to_owned(), "*".to_owned()],
        )
        .unwrap();
        assert!(allowlist.allows_sender("admin"));
        assert!(allowlist.allows_sender("bob"));
        assert!(!allowlist.allows_sender("eve"));
        assert!(allowlist.is_dm_admin("Admin"));
        assert!(!allowlist.is_dm_admin("admin"));
        assert!(allowlist.is_group_admin("GroupAdmin"));
        assert!(!allowlist.is_group_admin("groupadmin"));
        assert!(allowlist.may_answer_approval("Approver", Some("group")));
        assert!(!allowlist.may_answer_approval("approver", Some("group")));
        assert!(allowlist.may_answer_approval("anyone", Some("dm")));

        let strict = IrcNickAllowlist::from_config(&["Alice".to_owned()], &[], &[], &[]).unwrap();
        assert!(strict.allows_sender("alice"));
        assert!(!strict.is_approver("Alice"));
        assert!(!strict.may_answer_approval("random", Some("group")));
        assert_eq!(
            IrcNickAllowlist::parse_allowed_users_csv("Alice, BOB ,").unwrap(),
            BTreeSet::from(["alice".to_owned(), "bob".to_owned()])
        );
        assert!(IrcNickAllowlist::from_config(&[], &["*".to_owned()], &[], &[]).is_err());
        assert!(IrcNickAllowlist::from_config(&["bad nick".to_owned()], &[], &[], &[]).is_err());
        assert!(irc_nick_matches("Bob", "bob", true));
        assert!(!irc_nick_matches("Bob", "bob", false));
    }

    #[test]
    fn debug_output_redacts_commands_routes_goals_and_nicks() {
        let entry = ApprovalEntry::job_card(
            "request-id",
            "raw-approval-command-sentinel",
            SCHEDULE_CARD_PATTERN_KEY,
            vec![ApprovalJob {
                index: 1,
                name: "raw-job-name-sentinel".to_owned(),
                summary: "raw-job-summary-sentinel".to_owned(),
            }],
        )
        .with_description("raw-approval-description-sentinel");
        let entry_debug = format!("{entry:?}");
        for sentinel in [
            "raw-approval-command-sentinel",
            "raw-approval-description-sentinel",
            "raw-job-name-sentinel",
            "raw-job-summary-sentinel",
        ] {
            assert!(!entry_debug.contains(sentinel), "{entry_debug}");
        }

        let agent = agent("raw-agent-route-sentinel", "raw-agent-session-sentinel");
        let agent_debug = format!("{agent:?}");
        assert!(!agent_debug.contains("raw-agent-route-sentinel"));
        assert!(!agent_debug.contains("raw-agent-session-sentinel"));

        let delegation = DelegationRecord {
            id: "delegation-id".to_owned(),
            status: "running".to_owned(),
            session_key: Some("raw-delegation-route-sentinel".to_owned()),
            goal: "raw-goal-sentinel".to_owned(),
        };
        let delegation_debug = format!("{delegation:?}");
        assert!(!delegation_debug.contains("raw-delegation-route-sentinel"));
        assert!(!delegation_debug.contains("raw-goal-sentinel"));

        let mut store = AgentConversationStore::default();
        store.route("raw-store-route-sentinel", "raw-store-session-sentinel");
        let store_debug = format!("{store:?}");
        assert!(!store_debug.contains("raw-store-route-sentinel"));
        assert!(!store_debug.contains("raw-store-session-sentinel"));

        let scope = AgentsScope {
            own: BTreeSet::from(["raw-scope-own-sentinel".to_owned()]),
            aliases: BTreeMap::from([(
                "raw-alias-key-sentinel".to_owned(),
                BTreeSet::from(["raw-alias-route-sentinel".to_owned()]),
            )]),
            store: store.clone(),
            prefix: Some("raw-prefix-sentinel".to_owned()),
            ownerless: false,
        };
        let scope_debug = format!("{scope:?}");
        for sentinel in [
            "raw-scope-own-sentinel",
            "raw-alias-key-sentinel",
            "raw-alias-route-sentinel",
            "raw-store-route-sentinel",
            "raw-prefix-sentinel",
        ] {
            assert!(!scope_debug.contains(sentinel), "{scope_debug}");
        }

        let processes = vec![ProcessRecord {
            id: "proc-id".to_owned(),
            command: "raw-command-sentinel".to_owned(),
            session_key: Some("raw-process-route-sentinel".to_owned()),
            uptime_secs: 1,
        }];
        let delegations = vec![delegation];
        let jobs = vec![AsyncJobRecord {
            name: "raw-async-name-sentinel".to_owned(),
            session_key: Some("raw-async-route-sentinel".to_owned()),
            done: false,
        }];
        let job_debug = format!("{:?}", jobs[0]);
        assert!(!job_debug.contains("raw-async-name-sentinel"));
        assert!(!job_debug.contains("raw-async-route-sentinel"));
        let bg_chats = BTreeMap::from([(
            "raw-bg-key-sentinel".to_owned(),
            "raw-bg-route-sentinel".to_owned(),
        )]);
        let running_agents = vec![agent];
        let input = AgentsInput {
            caller_route: "raw-caller-route-sentinel",
            caller_detached_route: Some("raw-detached-route-sentinel"),
            running_agents: &running_agents,
            processes: &processes,
            delegations: &delegations,
            async_jobs: &jobs,
            store: &store,
            bg_chats: &bg_chats,
            prefix: Some("raw-input-prefix-sentinel"),
            ownerless: true,
        };
        let input_debug = format!("{input:?}");
        for sentinel in [
            "raw-caller-route-sentinel",
            "raw-detached-route-sentinel",
            "raw-command-sentinel",
            "raw-process-route-sentinel",
            "raw-delegation-route-sentinel",
            "raw-goal-sentinel",
            "raw-async-name-sentinel",
            "raw-async-route-sentinel",
            "raw-bg-key-sentinel",
            "raw-bg-route-sentinel",
            "raw-input-prefix-sentinel",
            "raw-store-route-sentinel",
            "raw-store-session-sentinel",
            "raw-agent-route-sentinel",
            "raw-agent-session-sentinel",
        ] {
            assert!(!input_debug.contains(sentinel), "{input_debug}");
        }

        let allowlist = IrcNickAllowlist::from_config(
            &["RawNickOne".to_owned()],
            &["RawAdminTwo".to_owned()],
            &["RawGroupAdminThree".to_owned()],
            &["RawApproverFour".to_owned()],
        )
        .unwrap();
        let allowlist_debug = format!("{allowlist:?}");
        for sentinel in [
            "RawNickOne",
            "RawAdminTwo",
            "RawGroupAdminThree",
            "RawApproverFour",
        ] {
            assert!(!allowlist_debug.contains(sentinel), "{allowlist_debug}");
        }
    }

    // ------------------------------------------------ Multi-file patch approval

    #[test]
    fn v4a_patch_paths_enumerate_every_file_a_patch_names() {
        let body = "*** Begin Patch\n\
                    *** Update File: src/alpha.rs\n\
                    @@\n-a\n+b\n\
                    *** Add File: docs/beta.md\n\
                    +new\n\
                    *** Delete File: notes/gamma.txt\n\
                    *** Move File: old/delta.rs -> new/delta.rs\n\
                    *** End Patch";
        assert_eq!(
            v4a_patch_paths(body),
            vec![
                "src/alpha.rs",
                "docs/beta.md",
                "notes/gamma.txt",
                "old/delta.rs",
                "new/delta.rs",
            ]
        );
        // The header whitespace the parser accepts must not escape approval.
        assert_eq!(
            v4a_patch_paths("***   Update   File:   spaced/path.rs"),
            vec!["spaced/path.rs"]
        );
        assert_eq!(v4a_patch_paths("*** Update File:"), Vec::<String>::new());
        assert_eq!(v4a_patch_paths("no headers at all"), Vec::<String>::new());
        // A move keeps both endpoints: the file it empties is never hidden
        // behind the one it fills.
        assert_eq!(
            v4a_patch_paths("*** Move File: only/from.txt -> only/to.txt"),
            vec!["only/from.txt", "only/to.txt"]
        );
    }

    #[test]
    fn patch_file_paths_cover_v4a_and_unified_shapes() {
        let unified = "--- a/keep.txt\n\
                       +++ b/keep.txt\n\
                       @@ -1 +1 @@\n\
                       -old\n\
                       +new\n\
                       --- /dev/null\n\
                       +++ b/added.txt\n";
        assert_eq!(
            patch_file_paths(unified),
            vec!["keep.txt", "added.txt"],
            "the /dev/null side of an add names nothing"
        );
        let rename = "--- a/before.txt\n+++ b/after.txt\n";
        assert_eq!(patch_file_paths(rename), vec!["before.txt", "after.txt"]);
        // Both shapes in one body, deduped in first-touched order.
        let mixed = "*** Update File: shared.txt\n--- a/keep.txt\n+++ b/keep.txt\n";
        assert_eq!(patch_file_paths(mixed), vec!["shared.txt", "keep.txt"]);
    }

    #[test]
    fn the_approval_card_shows_one_diff_per_file_of_a_multi_file_patch() {
        let proposal = EditProposal::new("src/alpha.rs")
            .with_target("docs/beta.md")
            .with_target("notes/gamma.txt")
            .with_change(Some("old alpha".to_owned()), "patch body".to_owned());
        let changes = vec![
            EditFileChange::new("src/alpha.rs", Some("old alpha".to_owned()), "new alpha"),
            EditFileChange::new("docs/beta.md", None, "fresh beta"),
            EditFileChange::new("notes/gamma.txt", Some("gone".to_owned()), ""),
        ];
        let card = edit_approval_file_changes(&proposal, &changes);
        assert_eq!(card.len(), 3, "every file gets its own diff");
        assert_eq!(card[0].path(), "src/alpha.rs");
        assert_eq!(card[0].old_text(), Some("old alpha"));
        assert_eq!(card[0].new_text(), "new alpha");
        assert_eq!(card[1].path(), "docs/beta.md");
        assert_eq!(card[1].old_text(), None, "an added file holds nothing yet");
        assert_eq!(card[1].new_text(), "fresh beta");
        assert_eq!(card[2].path(), "notes/gamma.txt");
        assert_eq!(card[2].new_text(), "", "a deleted file is emptied");

        // Without per-file changes the card keeps the proposal's own payload.
        let single = edit_approval_file_changes(&proposal, &[]);
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].path(), "src/alpha.rs");
        assert_eq!(single[0].old_text(), Some("old alpha"));
        assert_eq!(single[0].new_text(), "patch body");
    }

    #[test]
    fn the_touch_snapshot_covers_every_file_a_patch_names() {
        let root = tempdir().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(workspace.join("alpha.rs"), "alpha\n").unwrap();
        std::fs::write(workspace.join("beta.md"), "beta\n").unwrap();
        std::fs::write(workspace.join("gamma.txt"), "gamma\n").unwrap();

        let body =
            "*** Update File: alpha.rs\n*** Update File: beta.md\n*** Update File: gamma.txt\n";
        let proposal = EditProposal::new("alpha.rs")
            .with_target("beta.md")
            .with_base_dir(&workspace);
        let touched = edit_touch_snapshot(&proposal, Some(body), None);
        let names: Vec<&PathBuf> = touched.keys().collect();
        assert_eq!(
            names,
            vec![
                &workspace.join("alpha.rs"),
                &workspace.join("beta.md"),
                &workspace.join("gamma.txt"),
            ],
            "a relative literal anchors against the base folder, and every named \
             file is snapshotted, not only the first"
        );

        // A patch body may name files the proposal's own list left out.
        let narrow = EditProposal::new(workspace.join("alpha.rs")).with_base_dir(&workspace);
        let touched = edit_touch_snapshot(&narrow, Some(body), None);
        assert_eq!(touched.len(), 3, "{touched:?}");
    }

    #[test]
    fn an_approval_is_refused_when_any_named_file_changed_since_the_snapshot() {
        let root = tempdir().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        for (name, text) in [
            ("alpha.rs", "alpha\n"),
            ("beta.md", "beta\n"),
            ("gamma.txt", "gamma\n"),
        ] {
            std::fs::write(workspace.join(name), text).unwrap();
        }
        let body =
            "*** Update File: alpha.rs\n*** Update File: beta.md\n*** Update File: gamma.txt\n";
        let proposal = EditProposal::new(workspace.join("alpha.rs"))
            .with_target(workspace.join("beta.md"))
            .with_target(workspace.join("gamma.txt"));
        let touched = edit_touch_snapshot(&proposal, Some(body), None);
        let now = edit_touch_snapshot(&proposal, Some(body), None);
        assert_eq!(approval_still_applies(&touched, &now), None);

        // Someone edits the third file while the approval is open: the first
        // file being untouched does not let the approval through.
        std::fs::write(workspace.join("gamma.txt"), "corrected\n").unwrap();
        let now = edit_touch_snapshot(&proposal, Some(body), None);
        let changed = approval_still_applies(&touched, &now).unwrap();
        assert_eq!(changed, workspace.join("gamma.txt"));
        let message = stale_approval_message(&changed);
        assert!(message.contains("gamma.txt"), "{message}");
        assert!(message.contains("Nothing was modified"), "{message}");
        assert!(
            message.contains("Read the file again and propose the edit anew"),
            "{message}"
        );

        // A file deleted while the approval was open is a change too.
        std::fs::write(workspace.join("gamma.txt"), "gamma\n").unwrap();
        std::fs::remove_file(workspace.join("beta.md")).unwrap();
        let now = edit_touch_snapshot(&proposal, Some(body), None);
        assert_eq!(
            approval_still_applies(&touched, &now),
            Some(workspace.join("beta.md"))
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_link_retargeted_while_the_approval_was_open_refuses_it() {
        use std::os::unix::fs::symlink;

        let root = tempdir().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        let first = workspace.join("first.txt");
        let second = workspace.join("second.txt");
        std::fs::write(&first, "first\n").unwrap();
        std::fs::write(&second, "second\n").unwrap();
        let alias = workspace.join("alias.txt");
        symlink(&first, &alias).unwrap();

        let proposal = EditProposal::new(alias.clone());
        let touched = edit_touch_snapshot(&proposal, None, None);
        assert_eq!(approval_still_applies(&touched, &touched.clone()), None);

        std::fs::remove_file(&alias).unwrap();
        symlink(&second, &alias).unwrap();
        let now = edit_touch_snapshot(&proposal, None, None);
        assert_eq!(
            approval_still_applies(&touched, &now),
            Some(alias),
            "a link that opens a different file now is a change, even though the \
             name still resolves"
        );
    }

    #[test]
    fn the_touch_snapshot_covers_the_primary_target_even_with_other_targets() {
        let root = tempdir().unwrap();
        let workspace = root.path().join("workspace");
        std::fs::create_dir(&workspace).unwrap();
        std::fs::write(workspace.join("primary.txt"), "primary\n").unwrap();
        std::fs::write(workspace.join("other.txt"), "other\n").unwrap();

        let proposal = EditProposal::new(workspace.join("primary.txt"))
            .with_target(workspace.join("other.txt"));
        let touched = edit_touch_snapshot(&proposal, None, None);
        assert_eq!(touched.len(), 2, "{touched:?}");

        // Someone edits the primary target while the approval is open: the
        // second target being untouched does not let the approval through.
        std::fs::write(workspace.join("primary.txt"), "corrected\n").unwrap();
        let now = edit_touch_snapshot(&proposal, None, None);
        assert_eq!(
            approval_still_applies(&touched, &now),
            Some(workspace.join("primary.txt"))
        );
    }

    #[test]
    fn unified_diff_paths_cover_git_rename_and_binary_headers() {
        // A pure rename carries no ---/+++ lines at all: both endpoints come
        // from the rename and diff --git headers.
        let rename = "diff --git a/before.txt b/after.txt\n\
                      similarity index 100%\n\
                      rename from before.txt\n\
                      rename to after.txt\n";
        assert_eq!(
            patch_file_paths(rename),
            vec!["before.txt", "after.txt"],
            "a pure rename names the file it empties and the one it fills"
        );

        // A binary diff likewise carries no ---/+++ lines.
        let binary = "diff --git a/logo.png b/logo.png\n\
                      Binary files a/logo.png and b/logo.png differ\n";
        assert_eq!(patch_file_paths(binary), vec!["logo.png"]);
    }

    #[test]
    fn the_approval_card_renders_nothing_without_a_change_to_show() {
        // A proposal that neither read its target nor carries a patch body
        // has no diff to show: an empty replacement would invent one.
        let blank = EditProposal::new("src/alpha.rs");
        assert_eq!(
            edit_approval_file_changes(&blank, &[]),
            Vec::<EditFileChange>::new()
        );
    }

    #[test]
    fn the_approval_card_bounds_the_preview_it_renders() {
        let cap = MAX_EDIT_APPROVAL_PREVIEW_BYTES;

        // Explicit changes render in full while they fit.
        let proposal = EditProposal::new("src/alpha.rs");
        let small = vec![EditFileChange::new("a.txt", Some("old".to_owned()), "new")];
        let card = edit_approval_file_changes(&proposal, &small);
        assert_eq!(card.len(), 1);
        assert_eq!(card[0].old_text(), Some("old"));
        assert_eq!(card[0].new_text(), "new");

        // Past the cap the card truncates in order, without splitting a
        // character, and later changes are left with nothing to render.
        let oversized = "a".to_owned() + &"é".repeat(cap / 2 + 1);
        let changes = vec![
            EditFileChange::new("big.txt", Some(oversized.clone()), "x"),
            EditFileChange::new("later.txt", Some("old".to_owned()), "new"),
        ];
        let card = edit_approval_file_changes(&proposal, &changes);
        let total: usize = card
            .iter()
            .map(|change| {
                change
                    .old_text()
                    .map_or(0, str::len)
                    .saturating_add(change.new_text().len())
            })
            .sum();
        assert!(total <= cap, "{total}");
        let kept = card[0].old_text().unwrap_or_default();
        assert!(kept.len() < oversized.len(), "{}", kept.len());
        assert!(oversized.starts_with(kept), "cut at a character boundary");
        assert_eq!(card[1].old_text(), Some(""));
        assert_eq!(card[1].new_text(), "");

        // The proposal's own payload is bounded the same way.
        let huge = "x".repeat(cap + 1);
        let proposal = EditProposal::new("src/alpha.rs").with_change(None, huge);
        let card = edit_approval_file_changes(&proposal, &[]);
        assert_eq!(card.len(), 1);
        assert_eq!(card[0].new_text().len(), cap);
    }

    #[test]
    fn an_approval_over_an_unverifiable_target_never_applies() {
        use crate::editor_save_and_browser_tabs::EditorTargetState;

        // A name with an interior NUL byte cannot be stated at all on any
        // platform, so both captures come back Unverifiable - and two
        // Unverifiable captures never pass for unchanged.
        let proposal = EditProposal::new("unstatable\0name");
        let touched = edit_touch_snapshot(&proposal, None, None);
        let now = edit_touch_snapshot(&proposal, None, None);
        assert!(
            touched
                .values()
                .chain(now.values())
                .all(|snapshot| snapshot.state() == &EditorTargetState::Unverifiable),
            "{touched:?}"
        );
        assert_eq!(
            approval_still_applies(&touched, &now),
            touched.keys().next().cloned(),
            "an unverifiable target refuses instead of passing"
        );
    }
}
