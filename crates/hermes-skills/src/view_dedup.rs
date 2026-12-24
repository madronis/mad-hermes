//! `skill_view` repeat-view dedup: a per-task cache of skill bodies and
//! resolved linked files.
//!
//! A repeat view whose content and metadata (except the echoed linked-file
//! arguments) are identical to one already served returns a short stub - the
//! earlier tool result already carries the content verbatim. Comparison uses
//! content digests, never file timestamps, so a same-size rewrite inside one
//! coarse mtime tick (or on a host whose clock disagrees with the
//! filesystem's) is never mistaken for "unchanged".
//!
//! Linked-file views are keyed by their resolved source (the owning skill
//! root, the canonical file path, and the plugin namespace), so alternate
//! spellings of the same reference - `references/guide.md`,
//! `./references/guide.md`, and `references//guide.md` - share the latest
//! delivered revision. Once a symlink changes destinations, the former full
//! view is no longer a reliable reference even if the link later points
//! back, so views whose lexical link path (or requested spelling) matches the
//! retargeted request are invalidated.
//!
//! Each recorded view also keeps the tool call that served it, so a view the
//! model received as anything but that whole result (a spill preview, a
//! guardrail reference stub) is released by that call
//! ([`SkillViewDedup::release_replaced_skill_view`]); a notice appended after
//! the whole result keeps it.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{
    Arc, LazyLock, Mutex, MutexGuard, PoisonError,
    atomic::{AtomicU64, Ordering},
};

use hermes_core::{HermesError, HermesResult};
use hermes_security::{PathPolicy, Redactor, strip_windows_verbatim_drive};
use serde_json::{Map, Value, json};

/// Maximum linked-file bytes served in one view, matching skill documents.
const MAX_LINKED_FILE_BYTES: usize = 256 * 1024;

/// Maximum recorded views kept per task; the oldest entry is evicted first.
pub const SKILL_VIEW_DEDUP_CAP: usize = 200;

/// Maximum sessions kept in one registry; the least recently used session is
/// evicted first, bounding memory across every session the process serves.
pub const SKILL_VIEW_DEDUP_SESSION_CAP: usize = 256;

/// Message carried by the "unchanged" stub.
pub const SKILL_VIEW_DEDUP_MESSAGE: &str = "Skill content unchanged since it was loaded earlier in \
     this conversation - refer to the earlier skill_view result; it is still current and \
     complete. (Re-issued after context compression, this returns the full content again.)";

/// The resolved source of a linked-file view, scoping the cache entry to its
/// owning skill: the skill root the request was resolved against, the
/// canonical file path the spelling resolved to, and the plugin namespace for
/// plugin-provided skills.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LinkedFileSource {
    /// Skill root the file path was resolved within.
    pub skill_root: PathBuf,
    /// Canonical path of the served file (symlinks followed).
    pub source: PathBuf,
    /// Plugin namespace when the skill is plugin-provided.
    pub plugin: Option<String>,
}

/// A served `skill_view` result ready for the repeat-view check: the
/// serialized JSON wire document, plus the linked-file source for
/// linked-file views.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillViewOutcome {
    /// The complete serialized JSON result (the wire bytes the model received).
    pub result: String,
    /// Linked-file views: the resolved source that scopes the cache entry.
    /// `None` for whole-`SKILL.md` views.
    pub linked: Option<LinkedFileSource>,
}

impl SkillViewOutcome {
    /// Wrap a whole-skill (or failure) JSON result with no linked-file source.
    #[must_use]
    pub fn document(result: String) -> Self {
        Self {
            result,
            linked: None,
        }
    }
}

/// One tool-result row of a turn-budget replacement batch: the tool call that
/// produced the row, the content actually delivered after the budget cut, and
/// whether the row's content was replaced at all.
#[derive(Debug, Clone, Copy)]
pub struct ReplacedSkillViewRow<'a> {
    /// Tool call id that served the original result.
    pub tool_call_id: Option<&'a str>,
    /// Content the model received after the replacement (non-string content
    /// is reported as [`None`]).
    pub delivered: Option<&'a str>,
    /// Whether the row's content was replaced; unreplaced rows are skipped.
    pub replaced: bool,
}

/// Cache key: whole-document views are keyed by the resolved name and file
/// path; linked-file views by their resolved source.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ViewKey {
    /// Whole-`SKILL.md` view: `(resolved name, file path or empty)`.
    Document {
        /// Resolved skill name.
        name: String,
        /// Requested file path, empty for the main document.
        file: String,
    },
    /// Linked-file view: the resolved source triple.
    Linked(LinkedFileSource),
}

/// One recorded view.
#[derive(Debug, Clone)]
struct View {
    /// Digest of the comparison payload (the result minus echoed request
    /// arguments for linked files).
    comparison: String,
    /// Tool call id that served the full result.
    call_id: Option<String>,
    /// Byte length of the full delivered result.
    length: usize,
    /// Digest of the exact wire result, so replacement detection still sees
    /// previews of the recorded content.
    delivered: String,
    /// The `(resolved name, file path)` spelling the entry was served under.
    requested: (String, String),
    /// Lexical link path (`skill_root` joined with the requested file path)
    /// for linked-file views; `None` for whole documents.
    link: Option<PathBuf>,
}

/// One session's recorded views with its last-use tick, so the
/// process-wide session cap can evict the least recently used session.
#[derive(Debug, Default)]
struct TaskViews {
    /// Recorded views, oldest first.
    views: Vec<(ViewKey, View)>,
    /// Last-use tick; higher means more recently served.
    last_used: u64,
}

/// Per-task repeat-view dedup registry.
///
/// The registry is a plain value with interior mutability, so each task (or
/// tool host) owns one and clears it on context compression via
/// [`SkillViewDedup::reset`]. Beyond [`SKILL_VIEW_DEDUP_CAP`] views per
/// session, one registry keeps at most [`SKILL_VIEW_DEDUP_SESSION_CAP`]
/// sessions, evicting the least recently used first so a long-lived
/// process cannot grow the map without bound.
#[derive(Debug, Default)]
pub struct SkillViewDedup {
    tasks: Mutex<BTreeMap<String, TaskViews>>,
    ticks: AtomicU64,
}

/// The process-wide registry every `skill_view` tool host records through
/// and the agent engine's context compression invalidates, so a compacted
/// session's next view is served in full again.
static SHARED_REGISTRY: LazyLock<Arc<SkillViewDedup>> =
    LazyLock::new(|| Arc::new(SkillViewDedup::new()));

impl SkillViewDedup {
    /// Construct an empty registry.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The process-wide shared registry: one handle for every `skill_view`
    /// tool host and the engine's compaction invalidation path.
    #[must_use]
    pub fn shared() -> Arc<Self> {
        Arc::clone(&SHARED_REGISTRY)
    }

    /// Monotonic last-use tick for the session-cap eviction.
    fn tick(&self) -> u64 {
        self.ticks.fetch_add(1, Ordering::Relaxed).saturating_add(1)
    }

    /// The "unchanged" stub when this task was already served this revision of
    /// the skill file; otherwise record the view's digest and return [`None`]
    /// (serve the full result).
    ///
    /// `payload` is the parsed JSON of `outcome.result`; only successful
    /// payloads reach this check, and setup-needed views are never deduped
    /// because their readiness depends on config and environment state that
    /// changes without the file changing.
    pub fn dedup_skill_view(
        &self,
        task_id: Option<&str>,
        name: &str,
        file_path: Option<&str>,
        call_id: Option<&str>,
        payload: &Value,
        outcome: &SkillViewOutcome,
    ) -> Option<String> {
        let task_id = task_id.filter(|task| !task.is_empty())?;
        if json_truthy(payload.get("setup_needed"))
            || payload.get("readiness_status").and_then(Value::as_str) == Some("setup_needed")
        {
            return None;
        }
        let resolved = payload
            .get("name")
            .and_then(Value::as_str)
            .filter(|value| !value.is_empty())
            .unwrap_or(name)
            .to_owned();
        let file = file_path.unwrap_or_default();
        let requested = (resolved.clone(), file.to_owned());
        let digest = Redactor::sha256_hex(outcome.result.as_bytes());
        let (key, comparison, link) = match outcome.linked.as_ref() {
            // Name and file echo the request, not the revision. Retain the
            // exact wire digest separately so replacement detection still
            // sees previews.
            Some(linked) => {
                let revision = revision_payload(payload);
                let comparison =
                    Redactor::sha256_hex(serde_json::to_string(&revision).ok()?.as_bytes());
                // Lexical path: normalize `./` and `//` without following the link.
                let link = Some(linked.skill_root.join(file));
                (ViewKey::Linked(linked.clone()), comparison, link)
            }
            None => (
                ViewKey::Document {
                    name: resolved.clone(),
                    file: file.to_owned(),
                },
                digest.clone(),
                None,
            ),
        };
        let mut tasks = self.lock();
        let cache = tasks.entry(task_id.to_owned()).or_default();
        cache.last_used = self.tick();
        if outcome.linked.is_some() {
            // Once a link changes destinations its former full view is no
            // longer a reliable reference, even if the link later points back.
            let lexical_link = link.as_deref();
            cache.views.retain(|(previous, view)| {
                previous == &key
                    || !(view.link.as_deref() == lexical_link || view.requested == requested)
            });
        }
        if let Some(entry) = cache
            .views
            .iter()
            .find(|(previous, _)| *previous == key)
            .map(|(_, entry)| entry)
            && entry.comparison == comparison
            && let Some(stub) = unchanged_stub(entry, &requested, file)
            && (entry.requested == requested || stub.len() < outcome.result.len())
        {
            return Some(stub);
        }
        // Re-insert at the end: FIFO eviction keeps the recently served.
        cache.views.retain(|(previous, _)| *previous != key);
        cache.views.push((
            key,
            View {
                comparison,
                call_id: call_id.filter(|id| !id.is_empty()).map(str::to_owned),
                length: outcome.result.len(),
                delivered: digest,
                requested,
                link,
            },
        ));
        while cache.views.len() > SKILL_VIEW_DEDUP_CAP {
            cache.views.remove(0);
        }
        // Process-wide session cap: evict the least recently used session
        // beyond the cap, bounding memory across every session served.
        while tasks.len() > SKILL_VIEW_DEDUP_SESSION_CAP {
            let evicted = tasks
                .iter()
                .min_by_key(|(_, cache)| cache.last_used)
                .map(|(task, _)| task.clone());
            match evicted {
                Some(task) => {
                    tasks.remove(&task);
                }
                None => break,
            }
        }
        None
    }

    /// Forget the view `tool_call_id` recorded unless `delivered` starts with
    /// that whole result: a spill preview or a reference stub in its place
    /// leaves the model without the content a later stub would point at,
    /// while a guardrail notice appended after it does not.
    pub fn release_replaced_skill_view(
        &self,
        task_id: &str,
        tool_call_id: Option<&str>,
        delivered: Option<&str>,
    ) {
        let Some(tool_call_id) = tool_call_id.filter(|id| !id.is_empty()) else {
            return;
        };
        let mut tasks = self.lock();
        let Some(cache) = tasks.get_mut(task_id) else {
            return;
        };
        cache.last_used = self.tick();
        let Some(index) = cache
            .views
            .iter()
            .position(|(_, entry)| entry.call_id.as_deref() == Some(tool_call_id))
        else {
            return;
        };
        let length = cache.views[index].1.length;
        let released = delivered.is_none_or(|content| {
            let prefix = &content.as_bytes()[..content.len().min(length)];
            Redactor::sha256_hex(prefix) != cache.views[index].1.delivered
        });
        if released {
            cache.views.remove(index);
        }
    }

    /// [`SkillViewDedup::release_replaced_skill_view`] for each row of a
    /// batch whose content the turn budget replaced.
    pub fn release_replaced_skill_views(&self, task_id: &str, rows: &[ReplacedSkillViewRow<'_>]) {
        for row in rows.iter().filter(|row| row.replaced) {
            self.release_replaced_skill_view(task_id, row.tool_call_id, row.delivered);
        }
    }

    /// Clear the dedup cache (all tasks when `task_id` is [`None`]); called on
    /// context compression, which replaces the original content with a
    /// one-line marker.
    pub fn reset(&self, task_id: Option<&str>) {
        let mut tasks = self.lock();
        match task_id {
            Some(task) => {
                tasks.remove(task);
            }
            None => tasks.clear(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, BTreeMap<String, TaskViews>> {
        self.tasks.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

/// The "unchanged" stub for a recorded entry, carrying the earlier view's
/// spelling when the request reached the same revision through another one.
fn unchanged_stub(entry: &View, requested: &(String, String), file_path: &str) -> Option<String> {
    let mut message = SKILL_VIEW_DEDUP_MESSAGE.to_owned();
    if entry.requested != *requested {
        message.push_str(" Earlier view: ");
        message.push_str(&entry.requested.0);
        message.push_str(" / ");
        message.push_str(&entry.requested.1);
    }
    let file = if file_path.is_empty() {
        "SKILL.md"
    } else {
        file_path
    };
    let stub = serde_json::to_string(&json!({
        "success": true,
        "status": "unchanged",
        "name": requested.0,
        "file": file,
        "dedup": true,
        "content_returned": false,
        "message": message,
    }))
    .ok()?;
    Some(stub)
}

/// The payload with the echoed request arguments (`name`, `file`,
/// `file_type`) removed: what remains identifies the served revision.
fn revision_payload(payload: &Value) -> Value {
    let Value::Object(object) = payload else {
        return Value::Object(Map::new());
    };
    let mut revision = Map::new();
    for (key, value) in object {
        if !matches!(key.as_str(), "name" | "file" | "file_type") {
            revision.insert(key.clone(), value.clone());
        }
    }
    Value::Object(revision)
}

/// Python-style truthiness of one optional JSON value.
fn json_truthy(value: Option<&Value>) -> bool {
    match value {
        None | Some(Value::Null) => false,
        Some(Value::Bool(flag)) => *flag,
        Some(Value::Number(number)) => number.as_f64().is_some_and(|n| n != 0.0),
        Some(Value::String(text)) => !text.is_empty(),
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::Object(map)) => !map.is_empty(),
    }
}

/// Serve one linked file from a skill directory as a `skill_view` JSON result.
///
/// `file_path` is resolved within `skill_root` (symlinks are followed, but
/// the resolved file must stay confined to the skill's directory tree), the
/// resolved file is then opened symlink-free with an identity-checked
/// `O_NOFOLLOW` open and read at most one byte past the 256 KiB cap, and the
/// result carries the resolved source so the repeat-view check can key
/// the entry by it. `plugin` scopes plugin-provided skills to their owning
/// namespace. Containment failures, missing files, oversized files, and
/// non-UTF-8 payloads all return a failure or binary-marker result instead of
/// an error; only a serialization failure of the success payload errors.
pub fn serve_skill_file(
    skill_root: &Path,
    file_path: &str,
    label: &str,
    plugin: Option<&str>,
) -> HermesResult<SkillViewOutcome> {
    if Path::new(file_path)
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Ok(failed_skill_file(
            "Path traversal ('..') is not allowed.",
            label,
            file_path,
        ));
    }
    let Ok(policy) = PathPolicy::new(skill_root) else {
        return Ok(failed_skill_file(
            "Path escapes allowed directory: the skill directory cannot be resolved",
            label,
            file_path,
        ));
    };
    let target = policy.root().join(file_path);
    // Resolve without failing on a missing file (a missing path is a
    // not-found, not an escape), then confine: symlinks (or symlink chains)
    // that escape the skill's directory tree are refused. `PathPolicy` already
    // stores its root without the exact local-drive `\\?\` prefix Rust adds on
    // Windows, so strip that prefix from a copy of the resolved source before
    // the component-wise containment comparison. The canonical spelling is
    // still the one opened, so the file is read through the exact resolved
    // path rather than a normalized spelling.
    let canonical_source = match std::fs::canonicalize(&target) {
        Ok(source) => source,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(failed_skill_file(
                &format!("File '{file_path}' not found in skill '{label}'."),
                label,
                file_path,
            ));
        }
        Err(error) => {
            return Ok(failed_skill_file(
                &format!("Path escapes allowed directory: {error}"),
                label,
                file_path,
            ));
        }
    };
    let source = strip_windows_verbatim_drive(&canonical_source);
    if !source.starts_with(policy.root()) {
        return Ok(failed_skill_file(
            &format!(
                "Path escapes allowed directory: refusing '{}'",
                target.display()
            ),
            label,
            file_path,
        ));
    }
    // Open the resolved file symlink-free with an identity-checked
    // `O_NOFOLLOW` open (regular-file `fstat` on the opened handle), so the
    // bytes are read from the same file the containment check approved, and
    // read at most one byte past the cap so an oversized file is never read
    // whole into memory.
    let (file, size) =
        match hermes_core::open_regular_nofollow(&canonical_source, "skill linked file", true) {
            Ok(Some((file, meta))) => (file, meta.len()),
            Ok(None) => {
                return Ok(failed_skill_file(
                    &format!("File '{file_path}' not found in skill '{label}'."),
                    label,
                    file_path,
                ));
            }
            Err(error) => {
                return Ok(failed_skill_file(
                    &format!("Failed to read '{file_path}': {error}"),
                    label,
                    file_path,
                ));
            }
        };
    let mut bytes = Vec::new();
    if file
        .take(MAX_LINKED_FILE_BYTES.saturating_add(1) as u64)
        .read_to_end(&mut bytes)
        .is_err()
    {
        return Ok(failed_skill_file(
            &format!("Failed to read '{file_path}'."),
            label,
            file_path,
        ));
    }
    if bytes.len() > MAX_LINKED_FILE_BYTES {
        return Ok(failed_skill_file(
            &format!("File '{file_path}' exceeds the {MAX_LINKED_FILE_BYTES}-byte limit"),
            label,
            file_path,
        ));
    }
    let file_name = target.file_name().map_or_else(
        || file_path.to_owned(),
        |name| name.to_string_lossy().into_owned(),
    );
    let linked = LinkedFileSource {
        skill_root: policy.root().to_path_buf(),
        source,
        plugin: plugin
            .filter(|namespace| !namespace.is_empty())
            .map(str::to_owned),
    };
    let payload = match String::from_utf8(bytes) {
        Ok(content) => {
            let file_type = target.extension().map_or_else(String::new, |extension| {
                format!(".{}", extension.to_string_lossy())
            });
            json!({
                "success": true,
                "name": label,
                "file": file_path,
                "content": content,
                "file_type": file_type,
            })
        }
        Err(_) => json!({
            "success": true,
            "name": label,
            "file": file_path,
            "is_binary": true,
            "content": format!("[Binary file: {file_name}, size: {size} bytes]"),
        }),
    };
    let result = serde_json::to_string(&payload)
        .map_err(|error| HermesError::Tool(format!("skill view serialization failed: {error}")))?;
    Ok(SkillViewOutcome {
        result,
        linked: Some(linked),
    })
}

/// Build a failed linked-file JSON result with no dedup scope.
fn failed_skill_file(message: &str, label: &str, file_path: &str) -> SkillViewOutcome {
    let payload = json!({
        "success": false,
        "name": label,
        "file": file_path,
        "error": message,
    });
    SkillViewOutcome {
        result: serde_json::to_string(&payload).unwrap_or_default(),
        linked: None,
    }
}
