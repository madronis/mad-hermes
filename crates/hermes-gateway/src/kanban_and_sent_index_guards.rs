//! Guards for chat-facing `/kanban` handoffs, worker log reads, and the sent-message index mode.
//!
//! Rust port of upstream PRs #176196 (`gateway/slash_commands.py`,
//! `gateway/kanban_watchers_notifier.py`, `hermes_cli/kanban.py`,
//! `hermes_cli/kanban_db.py`, `hermes_cli/kanban_db_notify.py`,
//! `hermes_cli/kanban_db_workspace.py`) and #176254
//! (`gateway/rich_sent_store.py`, `hermes_cli/backup.py`,
//! `hermes_cli/backup_restore.py`).
//!
//! A chat member who holds `/kanban` but is no configured admin works on the board
//! in text: host-file forms, dispatcher/worker control, and board deletion require an
//! admin in a gated chat, `--metadata` cannot inject the board's own attachment
//! bookkeeping, a handoff registers only the copies it actually made, `log` reads
//! only a regular worker log strictly inside the board's logs directory, and the
//! notifier reads a card's result and the event that wrote it from one snapshot.
//!
//! The sent-message index holds message text: it is owner-only (`0600`) by default
//! but readable to every account that can write its directory (`0640`/`0644`) so a
//! shared `HERMES_HOME` account never starts from an empty index and overwrites the
//! others. Restore gives the index the same mode the gateway writes it with.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read as _, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{Map, Value};
use thiserror::Error;

use hermes_core::paths::current_effective_uid;

/// Maximum size of one staged completion attachment.
pub const KANBAN_ATTACHMENT_MAX_BYTES: u64 = 25 * 1024 * 1024;

/// Maximum number of scratch artifacts one completion preserves.
pub const MAX_ARTIFACTS_PER_COMPLETION: usize = 32;

/// Maximum total size of the scratch artifacts one completion preserves.
pub const MAX_TOTAL_ARTIFACT_BYTES: u64 = 50 * 1024 * 1024;

/// Maximum bytes of the sent-message index read into memory.
pub const MAX_RICH_SENT_INDEX_BYTES: u64 = 16 * 1024 * 1024;

/// Metadata key owned by the board while it stages completion copies.
pub const STAGED_ARTIFACTS_KEY: &str = "_staged_artifacts";

/// Filename of the sent-message index inside `<HERMES_HOME>/state/`.
pub const RICH_SENT_INDEX_FILENAME: &str = "rich_sent_index.json";

/// Maximum number of entries the sent-message index keeps.
pub const RICH_SENT_INDEX_MAX_ENTRIES: usize = 1000;

/// Maximum characters stored for one sent message preview.
pub const RICH_SENT_INDEX_MAX_TEXT_CHARS: usize = 2000;

/// Maximum worker log size read into memory.
pub const MAX_WORKER_LOG_BYTES: u64 = 64 * 1024 * 1024;

/// Secret files restored owner-only, except the sent-message index which keeps its
/// gateway-readable mode.
pub const SECRET_BACKUP_FILE_NAMES: [&str; 6] = [
    ".env",
    "auth.json",
    "state.db",
    "vault.key",
    "vault.json.enc",
    RICH_SENT_INDEX_FILENAME,
];

/// Apply the platform's open flag that never follows a planted link.
///
/// Unix opens with `O_NOFOLLOW | O_NONBLOCK`, so a symbolic link in the final
/// position fails with `ELOOP` and a FIFO never blocks the open. Windows opens the
/// reparse point itself instead of its target.
fn apply_nofollow(options: &mut OpenOptions) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt as _;
        options.custom_flags(crate::telegram_poller::unix_nofollow_nonblock_flags());
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt as _;
        const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
        options.custom_flags(FILE_FLAG_OPEN_REPARSE_POINT);
    }
    #[cfg(not(any(unix, windows)))]
    let _ = options;
}

/// Open `path` for reading without following a link in the final position.
fn open_read_nofollow(path: &Path) -> io::Result<File> {
    let mut options = OpenOptions::new();
    options.read(true);
    apply_nofollow(&mut options);
    options.open(path)
}

/// Whether a resolved path names a file strictly inside `workspace_root`.
#[cfg(unix)]
fn resolved_path_is_confined(workspace_root: &Path, resolved: &Path) -> bool {
    if !resolved.is_absolute()
        || resolved == workspace_root
        || !resolved.starts_with(workspace_root)
    {
        return false;
    }
    let Ok(relative) = resolved.strip_prefix(workspace_root) else {
        return false;
    };
    !relative.as_os_str().is_empty()
        && relative
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

/// Refuse any symbolic link along the path from `workspace_root` to `target`.
///
/// Every component is inspected with `symlink_metadata`, so a link swapped into
/// an ancestor directory or the final position is seen as a link rather than
/// followed. Missing entries return `NotFound` so callers can keep treating an
/// absent artifact as skipped.
fn reject_symlink_components(workspace_root: &Path, target: &Path) -> io::Result<()> {
    let relative = target.strip_prefix(workspace_root).map_err(|_| {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "artifact path escapes the workspace",
        )
    })?;
    if relative.as_os_str().is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "artifact path names the workspace root",
        ));
    }
    let mut current = workspace_root.to_path_buf();
    for component in relative.components() {
        match component {
            std::path::Component::Normal(part) => {
                current.push(part);
                let metadata = fs::symlink_metadata(&current)?;
                if metadata.file_type().is_symlink() {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "artifact path contains a symbolic link",
                    ));
                }
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if current == workspace_root {
                    return Err(io::Error::new(
                        io::ErrorKind::PermissionDenied,
                        "artifact path escapes the workspace",
                    ));
                }
                current.pop();
            }
            _ => {
                return Err(io::Error::new(
                    io::ErrorKind::PermissionDenied,
                    "artifact path contains unsupported components",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn opened_fd_stays_confined(
    workspace_root: &Path,
    file: &File,
    opened_metadata: &fs::Metadata,
) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    use std::os::unix::io::AsRawFd as _;
    let Ok(resolved) = fs::read_link(format!("/proc/self/fd/{}", file.as_raw_fd())) else {
        return false;
    };
    if !resolved_path_is_confined(workspace_root, &resolved) {
        return false;
    }
    let Ok(path_metadata) = fs::symlink_metadata(&resolved) else {
        return false;
    };
    path_metadata.dev() == opened_metadata.dev() && path_metadata.ino() == opened_metadata.ino()
}

#[cfg(all(unix, not(target_os = "linux")))]
fn opened_path_stays_confined(
    workspace_root: &Path,
    canonical_parent: &Path,
    parent_identity: Option<(u64, u64)>,
    candidate_path: &Path,
    opened_metadata: &fs::Metadata,
) -> bool {
    use std::os::unix::fs::MetadataExt as _;
    let Some((expected_dev, expected_ino)) = parent_identity else {
        return false;
    };
    let Ok(current_parent) = fs::symlink_metadata(canonical_parent) else {
        return false;
    };
    if !current_parent.is_dir()
        || current_parent.file_type().is_symlink()
        || current_parent.dev() != expected_dev
        || current_parent.ino() != expected_ino
    {
        return false;
    }
    let Ok(resolved) = fs::canonicalize(candidate_path) else {
        return false;
    };
    if !resolved_path_is_confined(workspace_root, &resolved) {
        return false;
    }
    let Ok(resolved_metadata) = fs::symlink_metadata(&resolved) else {
        return false;
    };
    resolved_metadata.dev() == opened_metadata.dev()
        && resolved_metadata.ino() == opened_metadata.ino()
}

/// Whether an opened handle is a plain regular file.
///
/// Judged from the handle itself, so a link or reparse point swapped into the path
/// after the open cannot make another file's bytes pass this check.
fn opened_is_regular(metadata: &fs::Metadata) -> bool {
    metadata.is_file() && !metadata.file_type().is_symlink()
}

/// Resolved slash-gating policy for the chat that received `/kanban`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KanbanSlashPolicy {
    /// Whether an admin list gates this chat scope.
    pub gating_enabled: bool,
    /// Configured admin user IDs.
    pub admin_user_ids: BTreeSet<String>,
}

impl KanbanSlashPolicy {
    /// Gating disabled: every allowed caller is treated as an admin.
    #[must_use]
    pub fn ungated() -> Self {
        Self::default()
    }

    /// Gating enabled with an admin list, which may be empty (nobody is admin).
    #[must_use]
    pub fn gated<I, S>(admin_ids: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        Self {
            gating_enabled: true,
            admin_user_ids: admin_ids.into_iter().map(Into::into).collect(),
        }
    }

    /// Whether `user_id` is an admin under this policy.
    ///
    /// Gating disabled means everyone is an admin, matching the central slash gate.
    #[must_use]
    pub fn is_admin(&self, user_id: Option<&str>) -> bool {
        if !self.gating_enabled {
            return true;
        }
        user_id
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .is_some_and(|value| self.admin_user_ids.contains(value))
    }

    /// Whether `/kanban` may use host-file and host-process forms for this sender.
    #[must_use]
    pub fn host_paths_for(&self, user_id: Option<&str>) -> bool {
        self.is_admin(user_id)
    }
}

/// Parsed options of one `/kanban` invocation that matter to the host-path guard.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KanbanInvocation {
    /// Top-level action (`create`, `boards`, `dispatch`, ...).
    pub action: Option<String>,
    /// `boards` sub-action (`export`, `import`, `set-default-workdir`, `delete`, ...).
    pub boards_action: Option<String>,
    /// Positional board path supplied to `boards set-default-workdir`.
    pub path: Option<String>,
    /// Whether `--delete` was supplied to a board maintenance form.
    pub delete_flag: bool,
    /// Value supplied to `--default-workdir`.
    pub default_workdir: Option<String>,
    /// Whether `reassign --reclaim` was requested.
    pub reclaim_flag: bool,
    /// Value of `--body-file`, including `-`.
    pub body_file: Option<String>,
    /// Value of `--workspace`.
    pub workspace: Option<String>,
    /// Whether the sender passed the slash-policy admin check.
    pub host_paths: bool,
}

/// Full spelled form of a `/kanban` invocation that acts on the host, or `None`.
///
/// Read from parsed arguments so an abbreviated option (`--body-f`) maps to the same
/// form. Covers forms naming a host path, controlling the dispatcher or its workers,
/// or deleting files as maintenance.
#[must_use]
pub fn host_path_form(args: &KanbanInvocation) -> Option<String> {
    let action = args.action.as_deref()?;
    if action == "boards" {
        let sub = args.boards_action.as_deref().unwrap_or("");
        if matches!(sub, "export" | "import") {
            return Some(format!("boards {sub}"));
        }
        if sub == "set-default-workdir" && args.path.as_deref().is_some_and(|path| !path.is_empty())
        {
            return Some("boards set-default-workdir <path>".to_owned());
        }
        if sub == "delete" || args.delete_flag {
            return Some("boards rm --delete".to_owned());
        }
        if args
            .default_workdir
            .as_deref()
            .is_some_and(|path| !path.is_empty())
        {
            return Some(format!("boards {sub} --default-workdir"));
        }
        return None;
    }
    if matches!(action, "daemon" | "attach" | "dispatch" | "reclaim" | "gc") {
        return Some(action.to_owned());
    }
    if action == "reassign" && args.reclaim_flag {
        return Some("reassign --reclaim".to_owned());
    }
    if action == "create" {
        if args.body_file.is_some() {
            return Some("create --body-file".to_owned());
        }
        if args
            .workspace
            .as_deref()
            .map(str::trim)
            .is_some_and(|value| value.starts_with("dir:") || value.starts_with("worktree:"))
        {
            return Some("create --workspace <path>".to_owned());
        }
    }
    None
}

/// The admin-only refusal note covering every refused `/kanban` form.
#[must_use]
pub fn kanban_admin_only_refusal(form: &str) -> String {
    format!(
        "⛔ /kanban {form} is admin-only here: it uses files or processes on the machine running Hermes."
    )
}

/// Result of planning one `/kanban` slash invocation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KanbanSlashPlan {
    /// Parsed invocation, with `host_paths` filled in.
    pub invocation: KanbanInvocation,
    /// Refusal note when a host-path form is used without admin authority.
    pub refusal: Option<String>,
}

fn next_value(tokens: &[String], index: &mut usize) -> Option<String> {
    *index = index.saturating_add(1);
    tokens.get(*index).cloned()
}

fn has_option_prefix(token: &str, full: &str, minimum: usize) -> bool {
    token.starts_with("--") && full.starts_with(token) && token.len() >= minimum
}

/// Split an attached `--option=value` token into the option and its value.
///
/// Every other spelling is returned unchanged with no attached value, so
/// `--body-file=/host/x` and `--body-file /host/x` are recognized alike.
fn split_attached_value(token: &str) -> (&str, Option<&str>) {
    match token.split_once('=') {
        Some((name, value)) if name.starts_with("--") && name.len() > 2 => (name, Some(value)),
        _ => (token, None),
    }
}

/// Value of a value-taking option: the attached text, else the next token.
///
/// A separated option with no following token reads as an empty value, so the
/// host-path forms treat a dangling `--body-file` like any other supplied value.
fn option_value(attached: Option<&str>, tokens: &[String], index: &mut usize) -> String {
    attached.map_or_else(
        || next_value(tokens, index).unwrap_or_default(),
        str::to_owned,
    )
}

fn parse_kanban_tokens(tokens: &[String]) -> KanbanInvocation {
    let mut invocation = KanbanInvocation {
        host_paths: true,
        ..KanbanInvocation::default()
    };
    let Some(action) = tokens
        .first()
        .map(|token| token.trim().to_ascii_lowercase())
    else {
        return invocation;
    };
    if matches!(action.as_str(), "help" | "--help" | "-h" | "?") {
        return invocation;
    }
    invocation.action = Some(action.clone());
    let rest = &tokens[1..];
    if action == "boards" {
        let sub = rest.first().map_or_else(
            || "list".to_owned(),
            |token| token.trim().to_ascii_lowercase(),
        );
        invocation.boards_action = Some(sub.clone());
        let mut positionals = Vec::new();
        let mut index = 1_usize;
        while index < rest.len() {
            let token = &rest[index];
            let (name, attached) = split_attached_value(token);
            if name == "--"
                || has_option_prefix(name, "--delete", 4)
                || name == "--del"
                || name == "--dele"
            {
                if name.starts_with("--del") {
                    invocation.delete_flag = true;
                }
            } else if name.starts_with('-') {
                if name.starts_with("--default-workdir")
                    || (name.starts_with("--default") && name.len() >= 9)
                {
                    invocation.default_workdir = Some(option_value(attached, rest, &mut index));
                }
            } else {
                positionals.push(token.clone());
            }
            index = index.saturating_add(1);
        }
        if sub == "set-default-workdir" && positionals.len() >= 2 {
            invocation.path = positionals.get(1).cloned();
        }
        return invocation;
    }
    let mut index = 0_usize;
    while index < rest.len() {
        let token = &rest[index];
        let (name, attached) = split_attached_value(token);
        match action.as_str() {
            "create" => {
                if has_option_prefix(name, "--body-file", 8) || name == "--body-f" {
                    invocation.body_file = Some(option_value(attached, rest, &mut index));
                } else if name == "--workspace" || has_option_prefix(name, "--workspace", 4) {
                    invocation.workspace = Some(option_value(attached, rest, &mut index));
                }
            }
            "reassign" if (name == "--reclaim" || has_option_prefix(name, "--reclaim", 4)) => {
                invocation.reclaim_flag = true;
            }
            _ => {}
        }
        if action != "create" && action != "reassign" {
            break;
        }
        index = index.saturating_add(1);
    }
    invocation
}

/// Plan a `/kanban` invocation, applying the admin-only host-form guard.
///
/// `host_paths` is true for an ungated chat or a configured admin. A refused form
/// returns the admin-only note before anything executes.
#[must_use]
pub fn plan_kanban_slash(tokens: &[String], host_paths: bool) -> KanbanSlashPlan {
    let mut invocation = parse_kanban_tokens(tokens);
    invocation.host_paths = host_paths;
    let refusal = if host_paths {
        None
    } else {
        host_path_form(&invocation).map(|form| kanban_admin_only_refusal(&form))
    };
    KanbanSlashPlan {
        invocation,
        refusal,
    }
}

/// Reply kind for `/kanban` output: non-admins receive text-only replies so a path
/// in the board text is never auto-attached as a host file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum KanbanReply {
    /// A reply that may carry host-file attachment directives.
    HostCapable(String),
    /// A text-only reply that cannot attach host files.
    TextOnly(String),
}

impl KanbanReply {
    /// The reply text.
    #[must_use]
    pub fn text(&self) -> &str {
        match self {
            Self::HostCapable(text) | Self::TextOnly(text) => text,
        }
    }
}

/// Build the reply kind for `/kanban` output.
#[must_use]
pub fn kanban_output_reply(output: impl Into<String>, host_paths: bool) -> KanbanReply {
    if host_paths {
        KanbanReply::HostCapable(output.into())
    } else {
        KanbanReply::TextOnly(output.into())
    }
}

/// Build the reply kind for a `/kanban` execution error.
#[must_use]
pub fn kanban_error_reply(error: &str, host_paths: bool) -> KanbanReply {
    let text = format!("⚠ kanban error: {error}");
    kanban_output_reply(text, host_paths)
}

/// Handoff verb that may carry the `deliver_files` argument.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffVerb {
    /// `complete --result/--summary/--metadata`.
    Complete,
    /// `edit --result/--summary/--metadata`.
    Edit,
    /// `request-review --summary/--metadata`.
    RequestReview,
}

/// Version of the board module loaded by this gateway process.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HandoffBoardApi {
    /// Current board module accepting `deliver_files`.
    Current,
    /// Board module loaded before an update, without `deliver_files`.
    LegacyWithoutDeliverFiles,
}

/// Why a handoff cannot be written safely.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum HandoffError {
    /// A member's handoff on an older board module cannot be marked unmarked.
    #[error("got an unexpected keyword argument 'deliver_files'")]
    LegacyRejectsDeliverFiles,
    /// The board module rejected the handoff for another reason.
    #[error("{0}")]
    CallFailed(String),
}

/// Arguments passed to one handoff verb, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandoffArguments {
    /// `deliver_files` keyword, omitted for legacy compatibility.
    pub deliver_files: Option<bool>,
}

/// Compute the `deliver_files` argument for a handoff verb.
///
/// Admins and ungated chats pass no argument at all, so a board module loaded before
/// an update keeps working. A member passes `deliver_files=False`; an older module
/// that rejects the keyword fails rather than writing an unmarked handoff.
pub fn handoff_arguments(
    host_paths: bool,
    board: HandoffBoardApi,
) -> Result<HandoffArguments, HandoffError> {
    if host_paths {
        return Ok(HandoffArguments {
            deliver_files: None,
        });
    }
    if board == HandoffBoardApi::LegacyWithoutDeliverFiles {
        return Err(HandoffError::LegacyRejectsDeliverFiles);
    }
    Ok(HandoffArguments {
        deliver_files: Some(false),
    })
}

/// Invoke one handoff verb with legacy-aware arguments.
pub fn invoke_handoff<T, F>(
    host_paths: bool,
    board: HandoffBoardApi,
    call: F,
) -> Result<T, HandoffError>
where
    F: FnOnce(Option<bool>) -> Result<T, String>,
{
    let arguments = handoff_arguments(host_paths, board)?;
    call(arguments.deliver_files).map_err(HandoffError::CallFailed)
}

fn strip_staged_artifacts(metadata: &mut Map<String, Value>) {
    metadata.remove(STAGED_ARTIFACTS_KEY);
}

/// Parse `--metadata` JSON, returning `None` when absent.
///
/// `_staged_artifacts` is set by the board while it stages files; taken from
/// user-supplied metadata it would register any file as its attachment, so it is
/// always removed here.
pub fn parse_metadata_flag(raw: Option<&str>) -> Result<Option<Map<String, Value>>, String> {
    let Some(raw) = raw.filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let value: Value =
        serde_json::from_str(raw).map_err(|error| format!("kanban: --metadata: {error}"))?;
    let Value::Object(mut object) = value else {
        return Err("kanban: --metadata: must be a JSON object".to_owned());
    };
    strip_staged_artifacts(&mut object);
    Ok(Some(object))
}

fn value_array(items: Vec<String>) -> Value {
    Value::Array(items.into_iter().map(Value::String).collect())
}

fn cleaned_artifact_paths(artifacts: Option<&Value>) -> Vec<String> {
    let Some(raw) = artifacts.and_then(Value::as_array) else {
        return Vec::new();
    };
    raw.iter()
        .filter_map(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .collect()
}

fn expand_user_path(raw: &str) -> PathBuf {
    if let Some(rest) = raw.strip_prefix("~/")
        && let Some(home) = std::env::var_os("HOME")
    {
        return PathBuf::from(home).join(rest);
    }
    PathBuf::from(raw)
}

/// Handoff event fields for declared artifacts.
///
/// `deliver_files=False` declares no files and marks the event so the notifier
/// attaches nothing its text names. Otherwise declared paths are split into
/// deliverable paths and `missing_artifacts` (non-URL absolute paths that do not
/// exist on disk).
#[must_use]
pub fn artifact_event_fields(metadata: Option<&Value>, deliver_files: bool) -> Map<String, Value> {
    let mut fields = Map::new();
    if !deliver_files {
        fields.insert("deliver_files".to_owned(), Value::Bool(false));
        return fields;
    }
    let declared = cleaned_artifact_paths(metadata.and_then(|value| value.get("artifacts")));
    let missing: Vec<String> = declared
        .iter()
        .filter(|item| {
            if item.contains("://") {
                return false;
            }
            let expanded = expand_user_path(item);
            !(expanded.is_absolute() && expanded.is_file())
        })
        .cloned()
        .collect();
    if !declared.is_empty() {
        fields.insert("artifacts".to_owned(), value_array(declared));
    }
    if !missing.is_empty() {
        fields.insert("missing_artifacts".to_owned(), value_array(missing));
    }
    fields
}

/// Error preserving a declared scratch artifact into the attachment directory.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ArtifactError {
    /// The declared file is unavailable or not a regular file.
    #[error("declared scratch artifact is unavailable or not a regular file: {0}")]
    Unavailable(String),
    /// The declared file exceeds the attachment cap.
    #[error("declared scratch artifact exceeds the {KANBAN_ATTACHMENT_MAX_BYTES}-byte limit: {0}")]
    TooLarge(String),
    /// The file grew past the cap while copying.
    #[error("declared scratch artifact grew beyond the size limit: {0}")]
    GrewTooLarge(String),
    /// The completion declares more artifacts than one completion preserves.
    #[error(
        "a completion may preserve at most {MAX_ARTIFACTS_PER_COMPLETION} declared scratch artifacts"
    )]
    TooMany,
    /// The declared artifacts exceed the total byte budget of one completion.
    #[error(
        "declared scratch artifacts exceed the {MAX_TOTAL_ARTIFACT_BYTES}-byte total limit: {0}"
    )]
    BudgetExhausted(String),
    /// Copying failed.
    #[error("could not preserve declared scratch artifact {artifact}: {detail}")]
    CopyFailed {
        /// Declared artifact spelling.
        artifact: String,
        /// Underlying failure detail.
        detail: String,
    },
}

/// One attachment copied into the board's durable attachments directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttachmentRecord {
    /// Sanitized filename.
    pub filename: String,
    /// Stored absolute path inside the per-task attachment directory.
    pub stored_path: PathBuf,
    /// Byte size of the stored copy.
    pub size: u64,
}

fn discard_staged_copies(copies: &[PathBuf], attachment_dir: &Path) {
    for copied in copies {
        let _ = fs::remove_file(copied);
    }
    let _ = fs::remove_dir(attachment_dir);
}

/// Largest number of spellings tried for one artifact name.
const MAX_ATTACHMENT_NAME_ATTEMPTS: u64 = 1 << 16;

/// Destination names handed out during one completion.
///
/// The next numeric suffix is remembered per stem, so the k-th copy of a name is
/// chosen in one step instead of probing every smaller suffix again.
#[derive(Debug, Default)]
struct DestinationNames {
    /// Number of spellings already handed out for each `stem` + `suffix`.
    handed_out: HashMap<String, u64>,
    /// Paths already handed out in this completion.
    used: BTreeSet<PathBuf>,
}

impl DestinationNames {
    /// A free path in `directory` for a file called `filename`.
    fn next_free(&mut self, directory: &Path, filename: &str) -> Option<PathBuf> {
        let safe_name = Path::new(filename)
            .file_name()
            .and_then(|name| name.to_str())
            .filter(|name| !name.is_empty() && *name != "." && *name != "..")
            .unwrap_or("artifact");
        let path = Path::new(safe_name);
        let stem = path
            .file_stem()
            .and_then(|stem| stem.to_str())
            .filter(|stem| !stem.is_empty())
            .unwrap_or("artifact")
            .to_owned();
        let suffix = path
            .extension()
            .and_then(|ext| ext.to_str())
            .map_or_default(|ext| format!(".{ext}"));
        let counter = self
            .handed_out
            .entry(format!("{stem}{suffix}"))
            .or_insert(0);
        for _ in 0..MAX_ATTACHMENT_NAME_ATTEMPTS {
            let candidate = if *counter == 0 {
                directory.join(safe_name)
            } else {
                directory.join(format!("{stem}_{counter}{suffix}"))
            };
            *counter = counter.saturating_add(1);
            if !self.used.contains(&candidate) && !candidate.exists() {
                self.used.insert(candidate.clone());
                return Some(candidate);
            }
        }
        None
    }
}

/// Copy at most `budget` bytes from the opened source into a new `destination`.
///
/// Every byte comes from `input`, the handle whose metadata was checked, and the
/// copy stops as soon as the file has grown past either cap.
fn copy_capped(
    mut input: File,
    destination: &Path,
    artifact: &str,
    budget: u64,
) -> Result<u64, ArtifactError> {
    let copy_failed = |error: io::Error| ArtifactError::CopyFailed {
        artifact: artifact.to_owned(),
        detail: error.to_string(),
    };
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(copy_failed)?;
    let mut copied = 0_u64;
    let mut buffer = vec![0_u8; 64 * 1024];
    let mut limited = (&mut input).take(budget.saturating_add(1));
    loop {
        let read = limited.read(&mut buffer).map_err(copy_failed)?;
        if read == 0 {
            break;
        }
        copied = copied.saturating_add(read as u64);
        if copied > KANBAN_ATTACHMENT_MAX_BYTES {
            return Err(ArtifactError::GrewTooLarge(artifact.to_owned()));
        }
        if copied > budget {
            return Err(ArtifactError::BudgetExhausted(artifact.to_owned()));
        }
        output.write_all(&buffer[..read]).map_err(copy_failed)?;
    }
    Ok(copied)
}

/// Copy scratch-workspace completion artifacts before cleanup removes them.
///
/// Only regular files whose resolved parent directory lies strictly inside
/// `workspace_root` are copied, each declared path once. A declared path is never
/// resolved or reopened by path: it is opened once without following a link, and
/// the size checks and the copy all read that same handle. After a successful copy
/// `metadata["artifacts"]` names the persisted copies for copied entries, and
/// `metadata["_staged_artifacts"]` names only the copies actually made here, never
/// a path the caller declared.
///
/// `_staged_artifacts` is dropped before anything else, so a caller-supplied value
/// names no attachment even when no artifact is copied.
pub fn persist_scratch_completion_artifacts(
    workspace_root: &Path,
    attachment_dir: &Path,
    metadata: &mut Map<String, Value>,
) -> Result<(), ArtifactError> {
    persist_artifacts_within(
        workspace_root,
        attachment_dir,
        metadata,
        MAX_TOTAL_ARTIFACT_BYTES,
    )
}

fn persist_artifacts_within(
    workspace_root: &Path,
    attachment_dir: &Path,
    metadata: &mut Map<String, Value>,
    total_budget: u64,
) -> Result<(), ArtifactError> {
    metadata.remove(STAGED_ARTIFACTS_KEY);
    let declared = cleaned_artifact_paths(metadata.get("artifacts"));
    if declared.is_empty() {
        return Ok(());
    }
    let Ok(workspace_root) = workspace_root.canonicalize() else {
        return Ok(());
    };
    let mut persisted = Vec::new();
    let mut staged: Vec<PathBuf> = Vec::new();
    let mut staged_strings = Vec::new();
    let mut names = DestinationNames::default();
    let mut seen_sources = BTreeSet::new();
    let mut budget = total_budget;

    'artifact: for artifact in &declared {
        let source = expand_user_path(artifact);
        let entry_name = source.file_name().unwrap_or_default().to_os_string();
        let filename = entry_name.to_str().unwrap_or("artifact").to_owned();
        // Confinement is judged on the resolved parent directory; the entry itself
        // is never resolved, so a link swapped into its place is refused at open.
        let Ok(parent) = source
            .parent()
            .unwrap_or_else(|| Path::new(""))
            .canonicalize()
        else {
            persisted.push(artifact.clone());
            continue;
        };
        if !parent.starts_with(&workspace_root) {
            persisted.push(artifact.clone());
            continue;
        }
        let candidate_path = parent.join(&entry_name);
        if !seen_sources.insert(candidate_path.clone()) {
            continue;
        }
        if seen_sources.len() > MAX_ARTIFACTS_PER_COMPLETION {
            discard_staged_copies(&staged, attachment_dir);
            return Err(ArtifactError::TooMany);
        }
        let refuse = |error: ArtifactError| {
            discard_staged_copies(&staged, attachment_dir);
            error
        };
        #[cfg(all(unix, not(target_os = "linux")))]
        let parent_identity = {
            use std::os::unix::fs::MetadataExt as _;
            fs::symlink_metadata(&parent).ok().and_then(|metadata| {
                (metadata.is_dir() && !metadata.file_type().is_symlink())
                    .then_some((metadata.dev(), metadata.ino()))
            })
        };
        for checked_path in [source.as_path(), candidate_path.as_path()] {
            if !checked_path.starts_with(&workspace_root) {
                continue;
            }
            match reject_symlink_components(&workspace_root, checked_path) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::NotFound => {
                    persisted.push(artifact.clone());
                    continue 'artifact;
                }
                Err(_) => return Err(refuse(ArtifactError::Unavailable(artifact.clone()))),
            }
        }
        let input = match open_read_nofollow(&candidate_path) {
            Ok(file) => file,
            Err(error) if error.kind() == io::ErrorKind::NotFound => {
                persisted.push(artifact.clone());
                continue;
            }
            Err(_) => return Err(refuse(ArtifactError::Unavailable(artifact.clone()))),
        };
        let source_metadata = match input.metadata() {
            Ok(metadata) if opened_is_regular(&metadata) => metadata,
            _ => return Err(refuse(ArtifactError::Unavailable(artifact.clone()))),
        };
        #[cfg(target_os = "linux")]
        if !opened_fd_stays_confined(&workspace_root, &input, &source_metadata) {
            return Err(refuse(ArtifactError::Unavailable(artifact.clone())));
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        if !opened_path_stays_confined(
            &workspace_root,
            &parent,
            parent_identity,
            &candidate_path,
            &source_metadata,
        ) {
            return Err(refuse(ArtifactError::Unavailable(artifact.clone())));
        }
        if source_metadata.len() > KANBAN_ATTACHMENT_MAX_BYTES {
            return Err(refuse(ArtifactError::TooLarge(artifact.clone())));
        }
        if source_metadata.len() > budget {
            return Err(refuse(ArtifactError::BudgetExhausted(artifact.clone())));
        }
        if let Err(error) = fs::create_dir_all(attachment_dir) {
            return Err(refuse(ArtifactError::CopyFailed {
                artifact: artifact.clone(),
                detail: error.to_string(),
            }));
        }
        let Some(destination) = names.next_free(attachment_dir, &filename) else {
            return Err(refuse(ArtifactError::CopyFailed {
                artifact: artifact.clone(),
                detail: "no free attachment name".to_owned(),
            }));
        };
        let copied = match copy_capped(input, &destination, artifact, budget) {
            Ok(copied) => copied,
            Err(error) => {
                let _ = fs::remove_file(&destination);
                return Err(refuse(error));
            }
        };
        budget = budget.saturating_sub(copied);
        let resolved_destination = destination
            .canonicalize()
            .unwrap_or_else(|_| destination.clone());
        let staged_text = resolved_destination.to_string_lossy().into_owned();
        staged_strings.push(staged_text.clone());
        persisted.push(staged_text);
        staged.push(resolved_destination);
    }

    if !staged_strings.is_empty() {
        metadata.insert("artifacts".to_owned(), value_array(persisted));
        metadata.insert(STAGED_ARTIFACTS_KEY.to_owned(), value_array(staged_strings));
    }
    Ok(())
}

/// Stage completion artifacts and return the attachment rows the board should insert.
///
/// `_staged_artifacts` is consumed here, leaving only the durable attachment records.
pub fn stage_completion_attachments(
    workspace_root: &Path,
    attachment_dir: &Path,
    metadata: &mut Map<String, Value>,
) -> Result<Vec<AttachmentRecord>, ArtifactError> {
    persist_scratch_completion_artifacts(workspace_root, attachment_dir, metadata)?;
    let staged = match metadata.remove(STAGED_ARTIFACTS_KEY) {
        Some(Value::Array(items)) => items,
        _ => Vec::new(),
    };
    let mut attachments = Vec::new();
    for item in staged {
        let Some(stored_path) = item.as_str().map(PathBuf::from) else {
            continue;
        };
        let size = fs::metadata(&stored_path).map_or(0, |meta| meta.len());
        let filename = stored_path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("artifact")
            .to_owned();
        attachments.push(AttachmentRecord {
            filename,
            stored_path,
            size,
        });
    }
    Ok(attachments)
}

/// Delete one stored attachment blob only when it is inside `attachment_dir`.
///
/// Used by `attach-rm`; a path outside the per-task attachment directory is refused.
#[must_use]
pub fn remove_attachment_file(attachment: &AttachmentRecord, attachment_dir: &Path) -> bool {
    let Ok(root) = attachment_dir.canonicalize() else {
        return false;
    };
    let Ok(path) = attachment.stored_path.canonicalize() else {
        return false;
    };
    if path == root || !path.starts_with(&root) || !path.is_file() {
        return false;
    }
    fs::remove_file(&path).is_ok()
}

fn worker_log_filename(task_id: &str) -> Option<String> {
    if task_id.contains('\0') {
        return None;
    }
    let base = task_id.rsplit(['/', '\\']).next()?;
    if base.is_empty() || base == "." || base == ".." {
        return None;
    }
    Some(format!("{base}.log"))
}

/// Worker log path inside `logs_dir`.
///
/// Only the last path component of `task_id` names the file, so a path supplied in
/// its place cannot select a file outside the board's logs directory.
#[must_use]
pub fn worker_log_path(logs_dir: &Path, task_id: &str) -> Option<PathBuf> {
    worker_log_filename(task_id).map(|name| logs_dir.join(name))
}

/// Read a worker log strictly inside `logs_dir`.
///
/// Missing files, non-regular files, symbolic links, and traversal attempts return
/// `None`. `tail_bytes` returns only the final bytes of the log when set.
///
/// The log is opened once without following a link, and the type check, the size
/// check, and the read all use that handle, so a file swapped into the path after
/// the open is never read.
#[must_use]
pub fn read_worker_log(
    logs_dir: &Path,
    task_id: &str,
    tail_bytes: Option<usize>,
) -> Option<String> {
    let filename = worker_log_filename(task_id)?;
    let logs_root = logs_dir.canonicalize().ok()?;
    if !logs_root.is_dir() {
        return None;
    }
    let candidate = logs_root.join(&filename);
    if !candidate.starts_with(&logs_root) || candidate.parent() != Some(logs_root.as_path()) {
        return None;
    }
    let file = open_read_nofollow(&candidate).ok()?;
    let metadata = file.metadata().ok()?;
    if !opened_is_regular(&metadata) || metadata.len() > MAX_WORKER_LOG_BYTES {
        return None;
    }
    let mut bytes = Vec::new();
    file.take(MAX_WORKER_LOG_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    if bytes.len() as u64 > MAX_WORKER_LOG_BYTES {
        return None;
    }
    let slice = match tail_bytes {
        Some(limit) if bytes.len() > limit => &bytes[bytes.len() - limit..],
        _ => &bytes[..],
    };
    let text = String::from_utf8_lossy(slice);
    Some(text.trim_start_matches('\u{feff}').to_owned())
}

/// One persisted Kanban task event read by the notifier.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KanbanTaskEvent {
    /// Monotonic event row identifier.
    pub id: i64,
    /// Event kind (`completed`, `edited`, ...).
    pub kind: String,
    /// JSON event payload.
    pub payload: Value,
}

/// Minimal task view read by the notifier.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct KanbanTaskRecord {
    /// Task identifier.
    pub id: String,
    /// Card result text.
    pub result: Option<String>,
    /// Card title.
    pub title: Option<String>,
}

impl KanbanTaskRecord {
    /// Construct a task record.
    #[must_use]
    pub fn new(id: impl Into<String>, result: Option<String>) -> Self {
        Self {
            id: id.into(),
            result,
            title: None,
        }
    }
}

/// Whether the card's current result names deliverable files.
///
/// False when the latest completed/edited event that wrote the result carried
/// `deliver_files=False`, and false when no event says who wrote it. A title-only
/// edit leaves the result and its writer alone.
#[must_use]
pub fn result_names_deliverables(events: &[KanbanTaskEvent]) -> bool {
    let mut relevant: Vec<&KanbanTaskEvent> = events
        .iter()
        .filter(|event| matches!(event.kind.as_str(), "completed" | "edited"))
        .collect();
    relevant.sort_by_key(|event| std::cmp::Reverse(event.id));
    for event in relevant {
        let payload = event.payload.as_object();
        let wrote_result = event.kind == "completed"
            || payload.is_some_and(|object| object.contains_key("result_len"));
        if !wrote_result {
            continue;
        }
        let deliver_files = payload
            .and_then(|object| object.get("deliver_files"))
            .and_then(Value::as_bool);
        return deliver_files != Some(false);
    }
    false
}

/// Result of reading one card and its result-writer flag together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TaskAndResultFiles {
    /// Card snapshot, when the task exists.
    pub task: Option<KanbanTaskRecord>,
    /// Whether files named by the card's result may be sent.
    pub result_files: bool,
}

/// Build the notifier's card snapshot read from one consistent state.
///
/// Reading the card and the event that wrote its result from one snapshot prevents
/// an admin correction landing between the two reads from vouching for older text
/// the notifier already holds.
#[must_use]
pub fn snapshot_task_and_result_files(
    task: Option<&KanbanTaskRecord>,
    events: &[KanbanTaskEvent],
) -> TaskAndResultFiles {
    let result_files = task
        .and_then(|task| task.result.as_deref())
        .is_some_and(|result| !result.is_empty())
        && result_names_deliverables(events);
    TaskAndResultFiles {
        task: task.cloned(),
        result_files,
    }
}

/// Artifact inputs the notifier passes to delivery for one pending notice.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct NotifierArtifactDelivery {
    /// Event payload to inspect, omitted when text typed by a member wrote it.
    pub event_payload: Option<Value>,
    /// Card result to inspect, omitted when the writer did not declare deliverables.
    pub task_result: Option<String>,
}

/// Decide what artifact inputs one notifier delivery may inspect.
///
/// Text a chat member typed names no deliverable: neither this handoff's payload nor
/// the card's result (which someone else may have written since).
#[must_use]
pub fn notifier_artifact_delivery(
    event_payload: Option<&Value>,
    result_files: bool,
    task: Option<&KanbanTaskRecord>,
) -> NotifierArtifactDelivery {
    let typed = event_payload
        .and_then(Value::as_object)
        .and_then(|object| object.get("deliver_files"))
        .and_then(Value::as_bool)
        == Some(false);
    NotifierArtifactDelivery {
        event_payload: if typed { None } else { event_payload.cloned() },
        task_result: if result_files {
            task.and_then(|task| task.result.clone())
        } else {
            None
        },
    }
}

/// Directory mode to file mode rule for the sent-message index.
///
/// Owner-only because the index holds message text, but readable to every account
/// that can write to the directory: they all merge into one index, and an account
/// that cannot read it starts from empty and drops earlier entries on its next write.
#[must_use]
pub const fn directory_index_mode(directory_mode: u32) -> u32 {
    const OTHER_WRITE_EXEC: u32 = 0o003;
    const GROUP_WRITE_EXEC: u32 = 0o030;
    if (directory_mode & OTHER_WRITE_EXEC) == OTHER_WRITE_EXEC {
        0o644
    } else if (directory_mode & GROUP_WRITE_EXEC) == GROUP_WRITE_EXEC {
        0o640
    } else {
        0o600
    }
}

/// Metadata of one filesystem entry used by the index mode decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FileStat {
    /// Permission and type bits.
    pub mode: u32,
    /// Owning user ID.
    pub uid: u32,
    /// Owning group ID.
    pub gid: u32,
    /// Hard link count.
    pub nlink: u64,
    /// Whether this entry is a directory.
    pub is_dir: bool,
    /// Whether this entry itself is a symbolic link.
    pub is_symlink: bool,
}

/// Filesystem operations needed to claim the sent-message index mode.
///
/// A test double can model root ownership and `CAP_CHOWN` failures; the production
/// implementation uses the current process's filesystem.
pub trait IndexFileSystem {
    /// Open file handle type.
    type Fd;
    /// Filesystem error type.
    type Error: std::fmt::Debug;

    /// Directory holding the resolved destination path.
    fn real_parent(&self, path: &Path) -> Result<PathBuf, Self::Error>;
    /// Stat a path, following symbolic links.
    fn stat(&self, path: &Path) -> Result<FileStat, Self::Error>;
    /// Stat a path without following a final symbolic link.
    fn lstat(&self, path: &Path) -> Result<FileStat, Self::Error>;
    /// Whether a path exists, following symbolic links.
    fn exists(&self, path: &Path) -> bool;
    /// Whether a path is a symbolic link.
    fn is_symlink(&self, path: &Path) -> bool;
    /// Effective user ID of this process.
    fn geteuid(&self) -> u32;
    /// Effective group ID of this process.
    fn getegid(&self) -> u32;
    /// Open or create a file without following a final symbolic link.
    fn open_create_nofollow(&self, path: &Path, mode: u32) -> Result<Self::Fd, Self::Error>;
    /// Open an existing path for reading, following symbolic links.
    fn open_read(&self, path: &Path) -> Result<Self::Fd, Self::Error>;
    /// Stat an open file handle.
    fn fstat(&self, fd: &Self::Fd) -> Result<FileStat, Self::Error>;
    /// Change owner of an open file handle.
    fn fchown(&self, fd: &Self::Fd, uid: u32, gid: u32) -> Result<(), Self::Error>;
    /// Close a file handle.
    fn close(&self, fd: Self::Fd);
}

fn hand_over_index_with_fs<F>(fs_impl: &F, path: &Path, directory: &FileStat, mode: u32) -> bool
where
    F: IndexFileSystem,
{
    let state_dir = path.parent().unwrap_or_else(|| Path::new(""));
    let Ok(mut gateway) = fs_impl.stat(state_dir) else {
        return false;
    };
    if gateway.uid == 0 && (gateway.gid == 0 || mode == 0o600) {
        let home = state_dir.parent().unwrap_or_else(|| Path::new(""));
        let Ok(parent) = fs_impl.stat(home) else {
            return false;
        };
        gateway = parent;
    }
    if let Ok(fd) = fs_impl.open_create_nofollow(path, 0o666) {
        let _ = hand_over_created_fd(fs_impl, &fd, directory, mode, gateway);
        fs_impl.close(fd);
    }
    let Ok(fd) = fs_impl.open_read(path) else {
        return false;
    };
    let result = verify_handed_over_fd(fs_impl, &fd, path, gateway);
    fs_impl.close(fd);
    result.unwrap_or(false)
}

fn hand_over_created_fd<F>(
    fs_impl: &F,
    fd: &F::Fd,
    directory: &FileStat,
    mode: u32,
    gateway: FileStat,
) -> Result<(), F::Error>
where
    F: IndexFileSystem,
{
    let index = fs_impl.fstat(fd)?;
    if index.uid == 0 && index.nlink == 1 && !index.is_symlink {
        let gid = if mode == 0o640 {
            directory.gid
        } else {
            gateway.gid
        };
        fs_impl.fchown(fd, gateway.uid, gid)?;
    }
    Ok(())
}

fn verify_handed_over_fd<F>(
    fs_impl: &F,
    fd: &F::Fd,
    path: &Path,
    gateway: FileStat,
) -> Result<bool, F::Error>
where
    F: IndexFileSystem,
{
    let index = fs_impl.fstat(fd)?;
    if index.uid == 0 {
        return Ok(gateway.uid == 0 && !fs_impl.is_symlink(path));
    }
    fs_impl.fchown(fd, index.uid, index.gid)?;
    Ok(true)
}

/// Claim the mode for the index at `path`, handing a root-owned index to the
/// gateway account when running as root.
///
/// Falls back to `0644` when the handover fails or the `0640` group does not match
/// the directory's group: a narrowed file of root's would read as empty to the
/// gateway and drop its entries.
pub fn claim_index_mode_with_fs<F>(fs_impl: &F, path: &Path) -> Result<u32, F::Error>
where
    F: IndexFileSystem,
{
    let directory_path = fs_impl.real_parent(path)?;
    let directory = fs_impl.stat(&directory_path)?;
    let mode = directory_index_mode(directory.mode);
    if mode == 0o644 {
        return Ok(mode);
    }
    let root = fs_impl.geteuid() == 0;
    if root && !hand_over_index_with_fs(fs_impl, path, &directory, mode) {
        return Ok(0o644);
    }
    if mode == 0o640 {
        let inherits = root || (directory.mode & 0o2000) != 0 || fs_impl.getegid() == directory.gid;
        if !inherits || (fs_impl.exists(path) && fs_impl.stat(path)?.gid != directory.gid) {
            return Ok(0o644);
        }
    }
    Ok(mode)
}

fn metadata_to_file_stat(metadata: &fs::Metadata) -> FileStat {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt as _;
        FileStat {
            mode: metadata.mode(),
            uid: metadata.uid(),
            gid: metadata.gid(),
            nlink: metadata.nlink(),
            is_dir: metadata.is_dir(),
            is_symlink: metadata.file_type().is_symlink(),
        }
    }
    #[cfg(not(unix))]
    {
        FileStat {
            mode: 0o600,
            uid: 0,
            gid: 0,
            nlink: 1,
            is_dir: metadata.is_dir(),
            is_symlink: metadata.file_type().is_symlink(),
        }
    }
}

fn resolve_real_parent(path: &Path) -> io::Result<PathBuf> {
    let mut current = path.to_path_buf();
    for _ in 0..8 {
        match fs::symlink_metadata(&current) {
            Ok(metadata) if metadata.file_type().is_symlink() => {
                let target = fs::read_link(&current)?;
                current = if target.is_absolute() {
                    target
                } else {
                    current
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(target)
                };
            }
            _ => break,
        }
    }
    let parent = current.parent().unwrap_or_else(|| Path::new("."));
    Ok(fs::canonicalize(parent).unwrap_or_else(|_| parent.to_path_buf()))
}

#[cfg(target_os = "linux")]
fn system_effective_gid() -> u32 {
    let Ok(status) = fs::read_to_string("/proc/self/status") else {
        return current_effective_uid().unwrap_or(1);
    };
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("Gid:") {
            let mut fields = rest.split_whitespace();
            let _real = fields.next();
            if let Some(effective) = fields.next().and_then(|value| value.parse::<u32>().ok()) {
                return effective;
            }
        }
    }
    current_effective_uid().unwrap_or(1)
}

#[cfg(not(target_os = "linux"))]
fn system_effective_gid() -> u32 {
    current_effective_uid().unwrap_or(1)
}

struct SystemIndexFs;

impl IndexFileSystem for SystemIndexFs {
    type Fd = File;
    type Error = io::Error;

    fn real_parent(&self, path: &Path) -> Result<PathBuf, Self::Error> {
        resolve_real_parent(path)
    }

    fn stat(&self, path: &Path) -> Result<FileStat, Self::Error> {
        fs::metadata(path).map(|metadata| metadata_to_file_stat(&metadata))
    }

    fn lstat(&self, path: &Path) -> Result<FileStat, Self::Error> {
        fs::symlink_metadata(path).map(|metadata| metadata_to_file_stat(&metadata))
    }

    fn exists(&self, path: &Path) -> bool {
        path.exists()
    }

    fn is_symlink(&self, path: &Path) -> bool {
        fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_symlink())
    }

    fn geteuid(&self) -> u32 {
        current_effective_uid().unwrap_or(1)
    }

    fn getegid(&self) -> u32 {
        system_effective_gid()
    }

    fn open_create_nofollow(&self, path: &Path, mode: u32) -> Result<Self::Fd, Self::Error> {
        let mut options = OpenOptions::new();
        options.read(true).write(true).create(true);
        apply_nofollow(&mut options);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(mode);
        }
        #[cfg(not(unix))]
        let _ = mode;
        options.open(path)
    }

    fn open_read(&self, path: &Path) -> Result<Self::Fd, Self::Error> {
        open_read_nofollow(path)
    }

    fn fstat(&self, fd: &Self::Fd) -> Result<FileStat, Self::Error> {
        fd.metadata()
            .map(|metadata| metadata_to_file_stat(&metadata))
    }

    /// Change the owner through the open handle.
    ///
    /// The handle is addressed by its descriptor number, never by a path, so a
    /// link swapped into the index path cannot redirect the change onto another
    /// file. Targets that offer no way to address a descriptor refuse the change
    /// and their callers fall back to the world-readable mode.
    fn fchown(&self, fd: &Self::Fd, uid: u32, gid: u32) -> Result<(), Self::Error> {
        #[cfg(target_os = "linux")]
        {
            std::os::unix::fs::chown(descriptor_path(fd), Some(uid), Some(gid))
        }
        #[cfg(all(unix, not(target_os = "linux")))]
        {
            let _ = (fd, uid, gid);
            Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "changing the owner of an open descriptor is unavailable",
            ))
        }
        #[cfg(not(unix))]
        {
            let _ = (fd, uid, gid);
            Ok(())
        }
    }

    fn close(&self, fd: Self::Fd) {
        drop(fd);
    }
}

/// Path that names the open file behind `fd` itself.
///
/// `/proc/self/fd/<n>` resolves to the file the descriptor refers to, whatever its
/// current path, so a path-based operation on it acts on the opened file and on
/// nothing a later lookup of the index path could reach.
#[cfg(target_os = "linux")]
fn descriptor_path(fd: &File) -> PathBuf {
    use std::os::unix::io::AsRawFd as _;
    PathBuf::from(format!("/proc/self/fd/{}", fd.as_raw_fd()))
}

/// Set the mode of the regular file at `path` through its opened handle.
///
/// A symbolic link or other non-regular entry is refused: the mode of whatever a
/// planted link points at is never changed.
fn set_file_mode(path: &Path, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        let file = open_read_nofollow(path)?;
        if !opened_is_regular(&file.metadata()?) {
            return Err(io::Error::other("refusing to change the mode of a link"));
        }
        set_open_file_mode(&file, mode)
    }
    #[cfg(not(unix))]
    {
        let _ = (path, mode);
        Ok(())
    }
}

/// The mode the index at `path` gets on this filesystem.
pub fn claim_index_mode(path: &Path) -> io::Result<u32> {
    claim_index_mode_with_fs(&SystemIndexFs, path)
}

/// Tighten a restored secret file, giving the sent-message index the mode the gateway
/// writes it with.
///
/// A file named `rich_sent_index.json` outside a `state` folder is not the index and
/// keeps its mode.
pub fn secure_restored_file(target: &Path) -> io::Result<()> {
    let name = target.file_name().and_then(|name| name.to_str());
    if name != Some(RICH_SENT_INDEX_FILENAME) {
        return set_file_mode(target, 0o600);
    }
    let parent_is_state = target
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        == Some("state");
    if !parent_is_state {
        return Ok(());
    }
    let mode = claim_index_mode(target)?;
    set_file_mode(target, mode)
}

/// Whether `name` is one of the backup secret file names.
#[must_use]
pub fn is_secret_backup_file_name(name: &str) -> bool {
    SECRET_BACKUP_FILE_NAMES.contains(&name)
}

/// Owner recorded for a filesystem entry, when the platform records one.
#[cfg(unix)]
fn entry_owner(metadata: &fs::Metadata) -> (u32, u32) {
    use std::os::unix::fs::MetadataExt as _;
    (metadata.uid(), metadata.gid())
}

/// Owner recorded for a filesystem entry, when the platform records one.
#[cfg(not(unix))]
fn entry_owner(metadata: &fs::Metadata) -> Option<(u32, u32)> {
    let _ = metadata;
    None
}

/// Change the owner of an open handle, when the platform can address one.
fn set_open_file_owner(file: &File, owner: Option<(u32, u32)>) -> io::Result<()> {
    #[cfg(unix)]
    {
        let Some((uid, gid)) = owner else {
            return Ok(());
        };
        SystemIndexFs.fchown(file, uid, gid)
    }
    #[cfg(not(unix))]
    {
        let _ = (file, owner);
        Ok(())
    }
}

/// Set the mode of an open file.
fn set_open_file_mode(file: &File, mode: u32) -> io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        file.set_permissions(fs::Permissions::from_mode(mode))
    }
    #[cfg(not(unix))]
    {
        let _ = (file, mode);
        Ok(())
    }
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Owner of the entry about to be replaced, refusing a symbolic link there.
///
/// A link at the index path would send every later change to whatever it points
/// at, so the write is refused instead of following it.
fn replaced_entry_owner(target: &Path) -> io::Result<Option<(u32, u32)>> {
    match fs::symlink_metadata(target) {
        Ok(metadata) if metadata.file_type().is_symlink() => Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "refusing to write the sent-message index through a symbolic link",
        )),
        #[cfg(unix)]
        Ok(metadata) => Ok(Some(entry_owner(&metadata))),
        #[cfg(not(unix))]
        Ok(metadata) => Ok(entry_owner(&metadata)),
        Err(_) => Ok(None),
    }
}

fn write_index_json_atomic(path: &Path, data: &Value) -> io::Result<()> {
    let payload = serde_json::to_vec(data)
        .map_err(|error| io::Error::other(format!("serialize index: {error}")))?;
    let directory = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(directory)?;
    let file_name = path
        .file_name()
        .ok_or_else(|| io::Error::other("the index path names no file"))?;
    // Links in the directory part resolve here; the entry itself never does.
    let parent = fs::canonicalize(directory)?;
    let target = parent.join(file_name);
    let original_owner = replaced_entry_owner(&target)?;
    let mode = claim_index_mode(path)?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let mut attempt = 0_u64;
    let (temp_path, temp_file) = loop {
        let suffix = format!(
            ".{}.{}.{}.tmp",
            file_name.to_string_lossy(),
            std::process::id(),
            counter.saturating_add(attempt)
        );
        let candidate = parent.join(format!(".{}{}", payload.len(), suffix));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt as _;
            options.mode(0o600);
        }
        match options.open(&candidate) {
            Ok(file) => break (candidate, file),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists && attempt < 64 => {
                attempt = attempt.saturating_add(1);
            }
            Err(error) => return Err(error),
        }
    };
    let result = finish_index_write(
        &temp_path,
        temp_file,
        &payload,
        mode,
        &target,
        original_owner,
    );
    if result.is_err() {
        let _ = fs::remove_file(&temp_path);
    }
    result
}

fn finish_index_write(
    temp_path: &Path,
    mut temp_file: File,
    payload: &[u8],
    mode: u32,
    target: &Path,
    original_owner: Option<(u32, u32)>,
) -> io::Result<()> {
    temp_file.write_all(payload)?;
    temp_file.sync_all()?;
    // Ownership and mode are set on the open handle before the entry takes its
    // place, so the change can never land on a file a planted link names.
    let _ = set_open_file_owner(&temp_file, original_owner);
    set_open_file_mode(&temp_file, mode)?;
    drop(temp_file);
    // `rename` replaces the directory entry itself: a link raced into the target
    // position is replaced, never followed.
    fs::rename(temp_path, target)
}

/// Small sent-message index store preserving entries while applying the claimed mode.
#[derive(Debug)]
pub struct RichSentIndex {
    path: PathBuf,
    lock: Mutex<()>,
}

impl RichSentIndex {
    /// Construct a store for `<hermes_home>/state/rich_sent_index.json`.
    #[must_use]
    pub fn for_home(hermes_home: &Path) -> Self {
        Self::at(hermes_home.join("state").join(RICH_SENT_INDEX_FILENAME))
    }

    /// Construct a store at an explicit index path.
    #[must_use]
    pub fn at(path: impl Into<PathBuf>) -> Self {
        Self {
            path: path.into(),
            lock: Mutex::new(()),
        }
    }

    /// Index path.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn read_map(&self) -> Map<String, Value> {
        // The index is opened without following a link and read through that
        // handle only, bounded so a replaced entry cannot grow the read without end.
        let Ok(file) = open_read_nofollow(&self.path) else {
            return Map::new();
        };
        let mut text = String::new();
        if file
            .take(MAX_RICH_SENT_INDEX_BYTES)
            .read_to_string(&mut text)
            .is_err()
        {
            return Map::new();
        }
        serde_json::from_str::<Value>(&text)
            .ok()
            .and_then(|value| value.as_object().cloned())
            .unwrap_or_default()
    }

    /// Record text for `(chat_id, message_id)`; false when the write failed.
    pub fn record(&self, chat_id: &str, message_id: u64, text: &str) -> bool {
        if text.is_empty() {
            return true;
        }
        let Ok(_guard) = self.lock.lock() else {
            return false;
        };
        let mut data = self.read_map();
        let key = format!("{chat_id}:{message_id}");
        let mut entry = data
            .get(&key)
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        let truncated: String = text.chars().take(RICH_SENT_INDEX_MAX_TEXT_CHARS).collect();
        entry.insert("t".to_owned(), Value::String(truncated));
        entry.insert("ts".to_owned(), Value::from(0_u64));
        data.insert(key, Value::Object(entry));
        if data.len() > RICH_SENT_INDEX_MAX_ENTRIES {
            let mut entries: Vec<(String, i64)> = data
                .iter()
                .map(|(key, value)| {
                    let ts = value.get("ts").and_then(Value::as_i64).unwrap_or(0);
                    (key.clone(), ts)
                })
                .collect();
            entries.sort_by_key(|(_, ts)| *ts);
            let remove_count = data.len().saturating_sub(RICH_SENT_INDEX_MAX_ENTRIES);
            for (key, _) in entries.into_iter().take(remove_count) {
                data.remove(&key);
            }
        }
        write_index_json_atomic(&self.path, &Value::Object(data)).is_ok()
    }

    /// Look up stored text for `(chat_id, message_id)`.
    #[must_use]
    pub fn lookup(&self, chat_id: &str, message_id: u64) -> Option<String> {
        let data = self.read_map();
        let key = format!("{chat_id}:{message_id}");
        data.get(&key)
            .and_then(|entry| entry.get("t"))
            .and_then(Value::as_str)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
    }
}

/// One card's workspace-relevant state for the claim guard.
///
/// A snapshot of the fields the guard reads, so the dispatcher can consult it
/// without holding the board lock while it resolves directories.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KanbanWorkspaceCard {
    /// Card identifier.
    pub id: String,
    /// The workspace kind: `dir`, `worktree`, or `scratch`.
    pub kind: String,
    /// Whether the card is running (a worker is in its directory).
    pub running: bool,
    /// The stored workspace path, when the card has one.
    pub workspace_path: Option<String>,
    /// The branch the worktree checkout is on, when known.
    pub branch_name: Option<String>,
    /// Whether the card's claim is still live (not expired).
    pub claim_live: bool,
}

impl KanbanWorkspaceCard {
    /// A card that is not running and has no stored path.
    #[must_use]
    pub fn idle(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: "scratch".to_owned(),
            running: false,
            workspace_path: None,
            branch_name: None,
            claim_live: false,
        }
    }

    /// A running `dir` card at *path* with a live claim.
    #[must_use]
    pub fn running_dir(id: impl Into<String>, path: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            kind: "dir".to_owned(),
            running: true,
            workspace_path: Some(path.into()),
            branch_name: None,
            claim_live: true,
        }
    }
}

/// The comparable identity of a stored directory, or `None` when unusable.
///
/// A path that cannot be resolved (`~nobody/x`) is left to the spawn step: it
/// fails that card alone instead of the whole tick.
#[must_use]
pub fn workspace_dir_key(raw: &str) -> Option<PathBuf> {
    if raw.is_empty() {
        return None;
    }
    let expanded = expand_user(raw)?;
    let absolute = if expanded.is_absolute() {
        expanded
    } else {
        std::env::current_dir().ok()?.join(expanded)
    };
    Some(resolve_directory(&absolute))
}

/// Resolve a directory the way a non-strict resolve does: canonicalize the
/// path when it exists (following links, as a retry would), and fall back to
/// lexical `.`/`..` normalization when it does not.
fn resolve_directory(path: &Path) -> PathBuf {
    std::fs::canonicalize(path).unwrap_or_else(|_| normalize_lexically(path))
}

/// Expand a leading `~` to the current user's home directory.
fn expand_user(raw: &str) -> Option<PathBuf> {
    let Some(rest) = raw.strip_prefix('~') else {
        return Some(PathBuf::from(raw));
    };
    if rest.is_empty() || rest.starts_with(['/', '\\']) {
        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"))?;
        return Some(PathBuf::from(home).join(rest.trim_start_matches(['/', '\\'])));
    }
    // `~otheruser/...`: only the current user's home is known, so the path is
    // unusable and the claim leaves it to the spawn step.
    None
}

/// Resolve `.` and `..` components without touching the filesystem.
fn normalize_lexically(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(component);
                }
            }
            other => normalized.push(other),
        }
    }
    normalized
}

/// The comparable identity of the directory stored on `task_id`'s card.
#[must_use]
pub fn stored_dir(cards: &[KanbanWorkspaceCard], task_id: &str) -> Option<PathBuf> {
    cards
        .iter()
        .find(|card| card.id == task_id)?
        .workspace_path
        .as_deref()
        .and_then(workspace_dir_key)
}

/// The id of the card whose worker is in `task_id`'s directory, else `None`.
///
/// A running card holds its directory until the board releases it. A card
/// without a stored path gets a per-id directory and never collides. Only a
/// card whose own worker runs in the stored path holds it: a worktree card
/// runs in its own checkout, so siblings sharing a repository do not
/// collide. The first running card in the directory is its holder; when that
/// is `task_id` itself, the card is already in its directory and no sibling
/// holds it.
#[must_use]
pub fn workspace_holder(cards: &[KanbanWorkspaceCard], task_id: &str) -> Option<String> {
    let own = cards.iter().find(|card| card.id == task_id)?;
    let key = own.workspace_path.as_deref().and_then(workspace_dir_key)?;
    // Only the card being claimed decides whether its worker runs in the
    // stored path: a worktree card stored at a repository root runs in
    // `<root>/.worktrees/<task_id>` instead, so a sibling working in the
    // root itself does not starve it.
    if !runs_in_stored_path(own, task_id) {
        return None;
    }
    cards
        .iter()
        .find(|card| {
            card.running
                && card.claim_live
                && card
                    .workspace_path
                    .as_deref()
                    .and_then(workspace_dir_key)
                    .is_some_and(|other| other == key)
        })
        // A card whose own row is the first running one in its directory
        // holds that directory itself, not against itself.
        .filter(|card| card.id != task_id)
        .map(|card| card.id.clone())
}

/// Whether a card's worker runs in its stored path itself.
///
/// A `worktree` card whose stored path is a repository root runs in
/// `<root>/.worktrees/<task_id>` instead, so two worktree cards sharing a
/// repository root do not collide. A `worktree` card whose stored path is its
/// own checkout (a `.git` file) runs there on a retry, and a path outside any
/// repository runs in its stored path. Every other kind runs in its stored
/// path.
fn runs_in_stored_path(card: &KanbanWorkspaceCard, task_id: &str) -> bool {
    if card.kind != "worktree" {
        return true;
    }
    let Some(path) = card.workspace_path.as_deref() else {
        return false;
    };
    let Some(key) = workspace_dir_key(path) else {
        return false;
    };
    // A linked worktree checkout carries a `.git` file and runs in its stored
    // path itself: its own checkout on a retry, `<root>/.worktrees/<task_id>`,
    // or another branch's checkout with no repository root around it to fall
    // back to.
    if key.join(".git").is_file() {
        let own_checkout = repository_root(&key).map(|root| root.join(".worktrees").join(task_id));
        return own_checkout.is_none_or(|checkout| checkout.as_path() == key.as_path());
    }
    // A repository root carries a `.git` directory and anchors
    // `<root>/.worktrees/<task_id>`: a worktree card stored there runs in that
    // checkout instead, so it never runs in the stored path itself and a
    // sibling stored at the same root does not hold it. Any other path runs
    // in its stored path itself.
    !key.join(".git").is_dir()
}

/// The nearest ancestor of *path* (including itself) that carries a `.git`
/// directory, the repository root a worktree checkout belongs to.
fn repository_root(path: &Path) -> Option<PathBuf> {
    path.ancestors()
        .find(|ancestor| !ancestor.as_os_str().is_empty() && ancestor.join(".git").is_dir())
        .map(Path::to_path_buf)
}

/// Whether a claim for `task_id` must be refused because another worker is in
/// its directory, naming the holder.
///
/// The card stays where it is and the next tick retries. One refusal per
/// holder, not one per tick, is the caller's to record.
#[must_use]
pub fn refuse_busy_workspace_claim(cards: &[KanbanWorkspaceCard], task_id: &str) -> Option<String> {
    workspace_holder(cards, task_id)
}

/// [`workspace_holder`] for a dry run, which claims nothing: *taken* carries
/// the directories of the cards it already listed, and gains this one's when
/// the card would start.
#[must_use]
pub fn preview_busy(
    cards: &[KanbanWorkspaceCard],
    task_id: &str,
    taken: &mut BTreeSet<PathBuf>,
) -> bool {
    if workspace_holder(cards, task_id).is_some() {
        return true;
    }
    let Some(key) = stored_dir(cards, task_id) else {
        return false;
    };
    let Some(own) = cards.iter().find(|card| card.id == task_id) else {
        return false;
    };
    if !runs_in_stored_path(own, task_id) {
        return false;
    }
    let busy = taken.contains(&key);
    taken.insert(key);
    busy
}

/// Give each ready card that waits for its directory a `waiting_for` id, so
/// diagnostics do not call it stranded.
///
/// *contexts* maps a card id to its diagnostic context; the holder id is
/// recorded under `waiting_for`.
pub fn add_workspace_waits(
    cards: &[KanbanWorkspaceCard],
    contexts: &mut BTreeMap<String, BTreeMap<String, String>>,
) {
    for card in cards {
        if card.running || !contexts.contains_key(&card.id) {
            continue;
        }
        if let Some(holder) = workspace_holder(cards, &card.id) {
            contexts
                .entry(card.id.clone())
                .or_default()
                .insert("waiting_for".to_owned(), holder);
        }
    }
}

/// The workspace path a decompose child resolves.
///
/// A per-child override wins. A `worktree` or `scratch` child never inherits
/// the root's path: siblings dispatch concurrently, and leaving it unset gives
/// each child its own directory (`<repo>/.worktrees/<child-id>` or
/// `workspaces/<child-id>`). A `dir` child inherits the root's path only when
/// its kind matches the root's, so a `dir` child never points at the root's
/// worktree.
#[must_use]
pub fn scratch_decompose_child_workspace(
    root: &KanbanWorkspaceCard,
    child_override: Option<&str>,
    child_kind: Option<&str>,
) -> Option<String> {
    if let Some(override_path) = child_override.filter(|path| !path.is_empty()) {
        return Some(override_path.to_owned());
    }
    let child_kind = child_kind
        .filter(|kind| !kind.is_empty())
        .unwrap_or(&root.kind);
    if matches!(child_kind, "worktree" | "scratch") {
        return None;
    }
    if child_kind == root.kind {
        return root.workspace_path.clone();
    }
    None
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::pedantic)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    trait PathExt {
        fn mkdir(&self) -> io::Result<()>;
    }

    impl PathExt for Path {
        fn mkdir(&self) -> io::Result<()> {
            fs::create_dir_all(self)
        }
    }

    fn tokens(line: &str) -> Vec<String> {
        line.split_whitespace().map(str::to_owned).collect()
    }

    #[test]
    fn refusal_note_names_every_host_form_with_full_spelling() {
        let forms = [
            ("create t --body-file /host/x", "create --body-file"),
            ("create t --body-f /host/x", "create --body-file"),
            ("create t --body-file -", "create --body-file"),
            (
                "create t --workspace dir:/host/x",
                "create --workspace <path>",
            ),
            (
                "create t --workspace worktree:/host/x",
                "create --workspace <path>",
            ),
            ("attach t1 /host/x", "attach"),
            ("boards export -o /host/x", "boards export"),
            ("boards export", "boards export"),
            ("boards import /host/x", "boards import"),
            (
                "boards create side --default-workdir /host/x",
                "boards create --default-workdir",
            ),
            (
                "boards new side --default-workdir /host/x",
                "boards new --default-workdir",
            ),
            (
                "boards set-default-workdir default /host/x",
                "boards set-default-workdir <path>",
            ),
            ("daemon --force --pidfile /host/x", "daemon"),
            ("dispatch", "dispatch"),
            ("dispatch --dry-run", "dispatch"),
            ("dispatch --max 3", "dispatch"),
            ("reclaim t1", "reclaim"),
            ("reassign t1 other --reclaim", "reassign --reclaim"),
            ("gc --log-retention-days 1", "gc"),
            ("boards rm side --delete", "boards rm --delete"),
            ("boards remove side --del", "boards rm --delete"),
            ("boards delete side", "boards rm --delete"),
        ];
        for (line, expected_form) in forms {
            let plan = plan_kanban_slash(&tokens(line), false);
            let refusal = plan.refusal.unwrap_or_default();
            assert!(
                refusal.contains("admin-only"),
                "form {line} must be refused"
            );
            assert!(
                refusal.contains(expected_form),
                "refusal for {line} should contain {expected_form}: {refusal}"
            );
            assert!(
                format!("/kanban {expected_form}").contains(expected_form),
                "full spelling present"
            );
        }
    }

    #[test]
    fn workspace_with_leading_space_is_still_a_host_path() {
        let plan = plan_kanban_slash(
            &[
                "create".to_owned(),
                "t".to_owned(),
                "--workspace".to_owned(),
                " dir:/host/x".to_owned(),
            ],
            false,
        );
        assert!(plan.refusal.is_some_and(|note| note.contains("admin-only")));
    }

    #[test]
    fn board_verbs_stay_available_to_members() {
        let forms = [
            "create t --body typed",
            "create t --workspace scratch",
            "create t --workspace worktree",
            "boards create side",
            "boards rm spare",
            "reassign t1 other",
            "boards set-default-workdir default",
            "list",
            "show t1",
            "comment t1 hello",
        ];
        for line in forms {
            let plan = plan_kanban_slash(&tokens(line), false);
            assert!(plan.refusal.is_none(), "{line} should stay available");
        }
    }

    #[test]
    fn attached_option_values_gate_like_separated_values() {
        let forms = [
            ("create t --body-file=/host/x", "create --body-file"),
            ("create t --body-f=/host/x", "create --body-file"),
            ("create t --body-file=", "create --body-file"),
            ("create t --body-file", "create --body-file"),
            (
                "create t --workspace=dir:/host/x",
                "create --workspace <path>",
            ),
            (
                "create t --workspace=worktree:/host/x",
                "create --workspace <path>",
            ),
            (
                "boards create side --default-workdir=/host/x",
                "boards create --default-workdir",
            ),
            (
                "boards new side --default-workdir=/host/x",
                "boards new --default-workdir",
            ),
            ("boards rm side --delete=true", "boards rm --delete"),
            ("reassign t1 other --reclaim=1", "reassign --reclaim"),
        ];
        for (line, expected_form) in forms {
            let plan = plan_kanban_slash(&tokens(line), false);
            let refusal = plan.refusal.clone().unwrap_or_default();
            assert!(
                refusal.contains("admin-only"),
                "form {line} must be refused"
            );
            assert!(
                refusal.contains(expected_form),
                "refusal for {line} should contain {expected_form}: {refusal}"
            );
            assert!(
                plan_kanban_slash(&tokens(line), true).refusal.is_none(),
                "{line} stays available to an admin"
            );
        }
        // The attached text is the option's value; a neighbouring token is never
        // swallowed as the value of an attached spelling.
        let plan = plan_kanban_slash(
            &tokens("create t --body-file=/host/x --workspace=dir:/host/y"),
            false,
        );
        assert_eq!(plan.invocation.body_file.as_deref(), Some("/host/x"));
        assert_eq!(plan.invocation.workspace.as_deref(), Some("dir:/host/y"));
        let plan = plan_kanban_slash(
            &tokens("boards create side --default-workdir=/host/x extra"),
            false,
        );
        assert_eq!(plan.invocation.default_workdir.as_deref(), Some("/host/x"));
        let plan = plan_kanban_slash(
            &tokens("boards create side --default-workdir /host/x extra"),
            false,
        );
        assert_eq!(plan.invocation.default_workdir.as_deref(), Some("/host/x"));
        for line in [
            "create t --workspace=scratch",
            "create t --workspace=worktree",
            "create t --body=typed",
            "reassign t1 other",
            "boards rm side --verbose=1",
        ] {
            let plan = plan_kanban_slash(&tokens(line), false);
            assert!(plan.refusal.is_none(), "{line} should stay available");
        }
    }

    #[test]
    fn admin_or_ungated_chat_keeps_host_forms() {
        let gated = KanbanSlashPolicy::gated(["111"]);
        assert!(gated.host_paths_for(Some("111")));
        assert!(!gated.host_paths_for(Some("999")));
        assert!(!gated.host_paths_for(None));
        let ungated = KanbanSlashPolicy::ungated();
        assert!(ungated.host_paths_for(Some("999")));
        let plan = plan_kanban_slash(&tokens("create t --body-file /host/x"), true);
        assert!(plan.refusal.is_none());
        assert!(plan.invocation.host_paths);
    }

    #[test]
    fn non_admin_replies_are_text_only() {
        let reply = kanban_output_reply("Created t_1 MEDIA:/host/x", false);
        assert!(matches!(reply, KanbanReply::TextOnly(_)));
        assert_eq!(reply.text(), "Created t_1 MEDIA:/host/x");
        let admin = kanban_output_reply("Created t_1", true);
        assert!(matches!(admin, KanbanReply::HostCapable(_)));
        let error = kanban_error_reply("bad", false);
        assert!(matches!(error, KanbanReply::TextOnly(_)));
        assert!(error.text().contains("⚠ kanban error: bad"));
    }

    #[test]
    fn metadata_cannot_inject_board_staged_artifacts() {
        let parsed = parse_metadata_flag(Some(r#"{"_staged_artifacts":["/host/x"],"tests":3}"#))
            .expect("valid metadata");
        let parsed = parsed.expect("object");
        assert!(!parsed.contains_key(STAGED_ARTIFACTS_KEY));
        assert_eq!(parsed.get("tests"), Some(&json!(3)));
        assert!(parse_metadata_flag(Some("[1,2]")).is_err());
        assert!(parse_metadata_flag(Some("not-json")).is_err());
        assert_eq!(parse_metadata_flag(None).ok(), Some(None));
    }

    #[test]
    fn handoff_event_fields_mark_member_text_without_files() {
        let metadata = json!({"artifacts": ["/host/report.txt"]});
        let member = artifact_event_fields(Some(&metadata), false);
        assert_eq!(member.len(), 1);
        assert_eq!(member.get("deliver_files"), Some(&json!(false)));
        assert!(!member.contains_key("artifacts"));

        let parsed = parse_metadata_flag(Some(
            r#"{"artifacts":["/host/missing.txt","https://cdn.example/a.png"]}"#,
        ))
        .expect("valid metadata")
        .expect("object");
        let fields = artifact_event_fields(Some(&Value::Object(parsed)), true);
        assert_eq!(
            fields.get("artifacts"),
            Some(&json!(["/host/missing.txt", "https://cdn.example/a.png"]))
        );
        assert_eq!(
            fields.get("missing_artifacts"),
            Some(&json!(["/host/missing.txt"]))
        );
    }

    #[test]
    fn handoff_verbs_keep_legacy_board_compatibility() {
        let called: std::cell::Cell<Option<bool>> = std::cell::Cell::new(None);
        let result = invoke_handoff(
            true,
            HandoffBoardApi::LegacyWithoutDeliverFiles,
            |arg: Option<bool>| {
                called.set(arg);
                Ok::<&str, String>("ok")
            },
        );
        assert_eq!(result.ok(), Some("ok"));
        assert_eq!(called.get(), None);

        let member_legacy = handoff_arguments(false, HandoffBoardApi::LegacyWithoutDeliverFiles);
        assert_eq!(member_legacy, Err(HandoffError::LegacyRejectsDeliverFiles));
        assert!(
            member_legacy
                .err()
                .map(|error| error.to_string())
                .is_some_and(|text| text.contains("unexpected keyword"))
        );
        let member_current = handoff_arguments(false, HandoffBoardApi::Current);
        assert_eq!(
            member_current,
            Ok(HandoffArguments {
                deliver_files: Some(false)
            })
        );
        let verbs = [
            HandoffVerb::Complete,
            HandoffVerb::Edit,
            HandoffVerb::RequestReview,
        ];
        assert_eq!(verbs.len(), 3);
    }

    #[test]
    fn only_copies_a_handoff_made_become_attachments() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        let out = workspace.join("out.txt");
        fs::write(&out, "made here").expect("write out");
        let host_dir = dir.path().join("host");
        host_dir.mkdir().expect("host dir");
        let host = host_dir.join("report.txt");
        fs::write(&host, "HOST-FILE").expect("write host");
        let attachment_dir = dir.path().join("attachments").join("t_1");
        let raw_metadata = json!({
            "artifacts": [out.display().to_string(), host.display().to_string()]
        })
        .to_string();
        let mut metadata = parse_metadata_flag(Some(&raw_metadata))
            .expect("parse")
            .expect("object");
        let attachments = stage_completion_attachments(&workspace, &attachment_dir, &mut metadata)
            .expect("stage");
        assert_eq!(attachments.len(), 1);
        let expected_copy = attachment_dir
            .canonicalize()
            .expect("canonical")
            .join("out.txt");
        assert_eq!(attachments[0].stored_path, expected_copy);
        assert!(
            metadata
                .get("artifacts")
                .and_then(Value::as_array)
                .is_some_and(|items| items.len() == 2)
        );
        assert!(!metadata.contains_key(STAGED_ARTIFACTS_KEY));
        assert!(remove_attachment_file(&attachments[0], &attachment_dir));
        assert_eq!(fs::read_to_string(&host).expect("read host"), "HOST-FILE");
    }

    #[test]
    fn user_staged_artifacts_stay_stripped_and_create_no_attachment() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        let host = dir.path().join("host.txt");
        fs::write(&host, "HOST-FILE").expect("write host");
        let raw_metadata = json!({
            "_staged_artifacts": [host.display().to_string()],
            "tests": 3
        })
        .to_string();
        let mut metadata = parse_metadata_flag(Some(&raw_metadata))
            .expect("parse")
            .expect("object");
        let attachments = stage_completion_attachments(
            &workspace,
            &dir.path().join("attachments").join("t_1"),
            &mut metadata,
        )
        .expect("stage");
        assert!(attachments.is_empty());
        assert_eq!(metadata.get("tests"), Some(&json!(3)));
        assert_eq!(fs::read_to_string(&host).expect("read host"), "HOST-FILE");
    }

    #[test]
    fn staged_artifacts_are_dropped_even_when_nothing_is_copied() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        let outside = dir.path().join("outside.txt");
        fs::write(&outside, "OUTSIDE-FILE").expect("write outside");
        let attachment_dir = dir.path().join("attachments").join("t_1");
        let declared = [
            None,
            Some(Vec::new()),
            Some(vec![outside.display().to_string()]),
            Some(vec!["https://cdn.example/a.png".to_owned()]),
        ];
        for declared in declared {
            let mut metadata = Map::new();
            metadata.insert(
                STAGED_ARTIFACTS_KEY.to_owned(),
                json!([outside.display().to_string()]),
            );
            if let Some(paths) = &declared {
                metadata.insert("artifacts".to_owned(), json!(paths));
            }
            let attachments =
                stage_completion_attachments(&workspace, &attachment_dir, &mut metadata)
                    .expect("stage");
            assert!(attachments.is_empty(), "declared={declared:?}");
            assert!(
                !metadata.contains_key(STAGED_ARTIFACTS_KEY),
                "declared={declared:?}"
            );
            assert!(!attachment_dir.exists(), "declared={declared:?}");
            assert_eq!(
                fs::read_to_string(&outside).expect("read outside"),
                "OUTSIDE-FILE"
            );
        }
        let mut metadata = Map::new();
        metadata.insert(
            STAGED_ARTIFACTS_KEY.to_owned(),
            json!([outside.display().to_string()]),
        );
        let attachments = stage_completion_attachments(
            &dir.path().join("missing-workspace"),
            &attachment_dir,
            &mut metadata,
        )
        .expect("stage");
        assert!(attachments.is_empty());
        assert!(!metadata.contains_key(STAGED_ARTIFACTS_KEY));
    }

    #[cfg(unix)]
    #[test]
    fn symlinked_artifact_is_refused_and_never_copied() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        fs::write(workspace.join("real.txt"), "INSIDE").expect("inside");
        let outside_dir = dir.path().join("elsewhere");
        outside_dir.mkdir().expect("elsewhere");
        let outside = outside_dir.join("secret.txt");
        fs::write(&outside, "OUTSIDE-SECRET").expect("outside");
        std::os::unix::fs::symlink(&outside, workspace.join("link.txt")).expect("outside link");
        std::os::unix::fs::symlink(workspace.join("real.txt"), workspace.join("inside.txt"))
            .expect("inside link");
        std::os::unix::fs::symlink(&outside_dir, workspace.join("linked-dir")).expect("dir link");
        let attachment_dir = dir.path().join("attachments").join("t_1");

        // A link in the artifact's own position is refused, whichever way it points.
        for name in ["link.txt", "inside.txt"] {
            let mut metadata = Map::new();
            metadata.insert(
                "artifacts".to_owned(),
                json!([workspace.join(name).display().to_string()]),
            );
            let error = stage_completion_attachments(&workspace, &attachment_dir, &mut metadata)
                .expect_err("symlink refused");
            assert!(error.to_string().contains("not a regular file"), "{error}");
            assert!(!attachment_dir.exists());
            assert!(!metadata.contains_key(STAGED_ARTIFACTS_KEY));
        }

        // A linked directory inside the workspace does not bring its target inside.
        let mut metadata = Map::new();
        metadata.insert(
            "artifacts".to_owned(),
            json!([workspace
                .join("linked-dir")
                .join("secret.txt")
                .display()
                .to_string()]),
        );
        let attachments = stage_completion_attachments(&workspace, &attachment_dir, &mut metadata)
            .expect("outside workspace");
        assert!(attachments.is_empty());
        assert!(!attachment_dir.exists());
        assert_eq!(
            fs::read_to_string(&outside).expect("read outside"),
            "OUTSIDE-SECRET"
        );
    }

    #[cfg(unix)]
    #[test]
    fn ancestor_confinement_rejects_escaped_and_swapped_fd_paths() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        let nested = workspace.join("sub");
        nested.mkdir().expect("nested");
        let file = nested.join("report.txt");
        fs::write(&file, "inside").expect("write");
        let outside = dir.path().join("outside");
        outside.mkdir().expect("outside");
        let secret = outside.join("secret.txt");
        fs::write(&secret, "outside").expect("write outside");
        let canonical_workspace = workspace.canonicalize().expect("canonical workspace");
        let canonical_file = file.canonicalize().expect("canonical file");
        assert!(resolved_path_is_confined(
            &canonical_workspace,
            &canonical_file
        ));
        for escaped in [
            canonical_workspace.clone(),
            canonical_workspace
                .join("..")
                .join("outside")
                .join("secret.txt"),
            outside.join("secret.txt"),
            PathBuf::from("relative/report.txt"),
        ] {
            assert!(
                !resolved_path_is_confined(&canonical_workspace, &escaped),
                "escaped resolved path must be refused: {}",
                escaped.display()
            );
        }
        let swapped = workspace.join("swapped");
        std::os::unix::fs::symlink(&outside, &swapped).expect("symlink");
        let swapped_target = swapped.join("secret.txt");
        assert!(
            reject_symlink_components(&canonical_workspace, &swapped_target).is_err(),
            "a swapped ancestor link must be refused"
        );
        let resolved_escape = swapped_target.canonicalize().expect("resolved escape");
        assert!(!resolved_path_is_confined(
            &canonical_workspace,
            &resolved_escape
        ));
    }

    #[test]
    fn repeated_artifacts_copy_once_and_names_advance_per_stem() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        fs::write(workspace.join("report.txt"), "same").expect("report");
        let nested = workspace.join("sub");
        nested.mkdir().expect("nested");
        fs::write(nested.join("report.txt"), "other").expect("nested report");
        let attachment_dir = dir.path().join("attachments").join("t_1");
        let first = workspace.join("report.txt").display().to_string();
        let second = nested.join("report.txt").display().to_string();
        let through_parent = nested.join("..").join("report.txt").display().to_string();
        let mut metadata = Map::new();
        metadata.insert(
            "artifacts".to_owned(),
            json!([first, second, first, through_parent, second]),
        );
        let attachments = stage_completion_attachments(&workspace, &attachment_dir, &mut metadata)
            .expect("stage");
        let mut names: Vec<String> = attachments
            .iter()
            .map(|record| record.filename.clone())
            .collect();
        names.sort();
        assert_eq!(names, ["report.txt", "report_1.txt"]);
        let artifacts = metadata
            .get("artifacts")
            .and_then(Value::as_array)
            .expect("artifacts");
        assert_eq!(artifacts.len(), 2, "each declared file is listed once");
        assert_eq!(
            fs::read_to_string(attachment_dir.join("report.txt")).expect("first copy"),
            "same"
        );
        assert_eq!(
            fs::read_to_string(attachment_dir.join("report_1.txt")).expect("second copy"),
            "other"
        );

        let mut names = DestinationNames::default();
        let handed = |names: &mut DestinationNames, name: &str| {
            names
                .next_free(dir.path(), name)
                .expect("name")
                .file_name()
                .and_then(|name| name.to_str())
                .map(str::to_owned)
        };
        assert_eq!(
            handed(&mut names, "report.txt").as_deref(),
            Some("report.txt")
        );
        assert_eq!(
            handed(&mut names, "report.txt").as_deref(),
            Some("report_1.txt")
        );
        assert_eq!(handed(&mut names, "notes.md").as_deref(), Some("notes.md"));
        assert_eq!(
            handed(&mut names, "report.txt").as_deref(),
            Some("report_2.txt")
        );
        assert_eq!(names.handed_out.get("report.txt"), Some(&3));
    }

    #[test]
    fn artifact_count_cap_discards_every_copy() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        for extra in [0_usize, 1] {
            let attachment_dir = dir.path().join("attachments").join(format!("t_{extra}"));
            let mut declared = Vec::new();
            for index in 0..MAX_ARTIFACTS_PER_COMPLETION + extra {
                let path = workspace.join(format!("file{index}.txt"));
                fs::write(&path, "x").expect("write");
                declared.push(path.display().to_string());
            }
            let mut metadata = Map::new();
            metadata.insert("artifacts".to_owned(), json!(declared));
            let staged = stage_completion_attachments(&workspace, &attachment_dir, &mut metadata);
            if extra == 0 {
                assert_eq!(
                    staged.expect("at the cap").len(),
                    MAX_ARTIFACTS_PER_COMPLETION
                );
                assert!(attachment_dir.is_dir());
            } else {
                assert_eq!(staged.expect_err("over the cap"), ArtifactError::TooMany);
                assert!(!attachment_dir.exists(), "copies already made are removed");
                assert!(!metadata.contains_key(STAGED_ARTIFACTS_KEY));
            }
        }
    }

    #[test]
    fn total_byte_budget_stops_copying_and_discards_earlier_copies() {
        let dir = tempdir().expect("tempdir");
        let workspace = dir.path().join("workspace");
        workspace.mkdir().expect("workspace");
        let attachment_dir = dir.path().join("attachments").join("t_1");
        let first = workspace.join("a.txt");
        let second = workspace.join("b.txt");
        fs::write(&first, "0123456789").expect("write a");
        fs::write(&second, "0123456789").expect("write b");
        let mut metadata = Map::new();
        metadata.insert(
            "artifacts".to_owned(),
            json!([first.display().to_string(), second.display().to_string()]),
        );
        let error = persist_artifacts_within(&workspace, &attachment_dir, &mut metadata, 15)
            .expect_err("budget exhausted");
        assert!(error.to_string().contains("total limit"), "{error}");
        assert!(!attachment_dir.exists());
        assert!(!metadata.contains_key(STAGED_ARTIFACTS_KEY));

        let mut metadata = Map::new();
        metadata.insert(
            "artifacts".to_owned(),
            json!([first.display().to_string(), second.display().to_string()]),
        );
        persist_artifacts_within(&workspace, &attachment_dir, &mut metadata, 20).expect("fits");
        assert_eq!(fs::read_dir(&attachment_dir).expect("dir").count(), 2);
        let staged = metadata.get(STAGED_ARTIFACTS_KEY).and_then(Value::as_array);
        assert_eq!(staged.map(Vec::len), Some(2));
    }

    #[test]
    fn log_reads_only_a_worker_log_inside_the_board_logs_dir() {
        let dir = tempdir().expect("tempdir");
        let logs = dir.path().join("logs");
        logs.mkdir().expect("logs");
        let outside = dir.path().join("outside");
        outside.mkdir().expect("outside");
        fs::write(outside.join("app.log"), "OUTSIDE-LOG-CONTENT").expect("outside log");
        let task = "t_abc123";
        let own = worker_log_path(&logs, task).expect("own path");
        fs::write(&own, "WORKER-LOG-CONTENT").expect("own log");
        assert_eq!(
            read_worker_log(&logs, task, None).as_deref(),
            Some("WORKER-LOG-CONTENT")
        );
        for spelling in [
            format!("{}/app", outside.display()),
            "../../../outside/app".to_owned(),
        ] {
            let text = read_worker_log(&logs, &spelling, None).unwrap_or_default();
            assert!(!text.contains("OUTSIDE-LOG-CONTENT"));
        }
        let link = logs.join("linked.log");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(outside.join("app.log"), &link).expect("symlink");
            assert!(read_worker_log(&logs, "linked", None).is_none());
        }
        #[cfg(not(unix))]
        {
            let _ = link;
        }
        assert!(worker_log_path(&logs, "..").is_none());
        assert!(worker_log_path(&logs, "../../../outside/app").is_some());
        assert_eq!(
            worker_log_path(&logs, "../outside/app"),
            Some(logs.join("app.log"))
        );
    }

    #[test]
    fn result_writer_decision_handles_member_admin_and_title_edits() {
        let completed_member = KanbanTaskEvent {
            id: 1,
            kind: "completed".to_owned(),
            payload: json!({"result_len": 12, "deliver_files": false}),
        };
        assert!(!result_names_deliverables(std::slice::from_ref(
            &completed_member
        )));
        assert!(!result_names_deliverables(&[]));
        let admin_edit = KanbanTaskEvent {
            id: 2,
            kind: "edited".to_owned(),
            payload: json!({"result_len": 11}),
        };
        assert!(result_names_deliverables(&[
            completed_member.clone(),
            admin_edit.clone()
        ]));
        let title_edit = KanbanTaskEvent {
            id: 3,
            kind: "edited".to_owned(),
            payload: json!({"fields": ["title"]}),
        };
        assert!(!result_names_deliverables(&[
            completed_member.clone(),
            title_edit.clone()
        ]));
        assert!(result_names_deliverables(&[
            completed_member.clone(),
            admin_edit.clone(),
            title_edit
        ]));
        let worker_complete = KanbanTaskEvent {
            id: 4,
            kind: "completed".to_owned(),
            payload: json!({"result_len": 20}),
        };
        let task = KanbanTaskRecord::new("t_1", Some("See /host/report.txt".to_owned()));
        let snapshot = snapshot_task_and_result_files(
            Some(&task),
            &[completed_member, admin_edit, worker_complete],
        );
        assert!(snapshot.result_files);
        assert_eq!(snapshot.task, Some(task));
    }

    #[test]
    fn notifier_holds_member_text_back_and_uses_writer_snapshot() {
        let task = KanbanTaskRecord::new("t_1", Some("See /host/report.txt".to_owned()));
        let typed_payload = json!({"deliver_files": false});
        let member = notifier_artifact_delivery(Some(&typed_payload), true, Some(&task));
        assert!(member.event_payload.is_none());
        assert_eq!(member.task_result.as_deref(), Some("See /host/report.txt"));
        let held = notifier_artifact_delivery(Some(&json!({})), false, Some(&task));
        assert_eq!(held.event_payload, Some(json!({})));
        assert!(held.task_result.is_none());

        let state = Mutex::new((
            KanbanTaskRecord::new("t_1", Some("See /host/report.txt".to_owned())),
            vec![KanbanTaskEvent {
                id: 1,
                kind: "completed".to_owned(),
                payload: json!({"result_len": 25, "deliver_files": false}),
            }],
        ));
        let snapshot = {
            let guard = state.lock().expect("lock");
            snapshot_task_and_result_files(Some(&guard.0), &guard.1)
        };
        {
            let mut guard = state.lock().expect("lock");
            guard.0.result = Some("corrected".to_owned());
            guard.1.push(KanbanTaskEvent {
                id: 2,
                kind: "edited".to_owned(),
                payload: json!({"result_len": 9}),
            });
        }
        assert!(!snapshot.result_files);
        let latest = state.lock().expect("lock");
        assert!(snapshot_task_and_result_files(Some(&latest.0), &latest.1).result_files);
    }

    #[test]
    fn directory_mode_is_readable_to_every_writer() {
        for (directory_mode, expected) in [
            (0o2770, 0o640),
            (0o770, 0o640),
            (0o2755, 0o600),
            (0o755, 0o600),
            (0o777, 0o644),
            (0o707, 0o644),
            (0o1777, 0o644),
        ] {
            assert_eq!(
                directory_index_mode(0o040000 | directory_mode),
                expected,
                "directory mode {directory_mode:o}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn index_is_owner_only_under_permissive_umask_and_narrows_old_file() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempdir().expect("tempdir");
        let store = RichSentIndex::for_home(dir.path());
        assert!(store.record("chat-1", 41, "older"));
        fs::set_permissions(store.path(), fs::Permissions::from_mode(0o644)).expect("chmod");
        assert!(store.record("chat-1", 42, "preview"));
        let metadata = fs::metadata(store.path()).expect("metadata");
        assert_eq!(metadata.permissions().mode() & 0o777, 0o600);
        assert_eq!(store.lookup("chat-1", 42).as_deref(), Some("preview"));
        assert_eq!(store.lookup("chat-1", 41).as_deref(), Some("older"));
    }

    #[cfg(unix)]
    #[test]
    fn restored_index_gets_gateway_mode_and_other_names_keep_mode() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempdir().expect("tempdir");
        let state = dir.path().join("state");
        let index = state.join(RICH_SENT_INDEX_FILENAME);
        fs::create_dir_all(&state).expect("state");
        fs::write(&index, "{}").expect("write index");
        fs::set_permissions(&index, fs::Permissions::from_mode(0o644)).expect("chmod index");
        secure_restored_file(&index).expect("secure index");
        let mode = fs::metadata(&index).expect("metadata").permissions().mode() & 0o777;
        let state_mode = fs::metadata(&state)
            .expect("state metadata")
            .permissions()
            .mode();
        assert_eq!(mode, directory_index_mode(state_mode));

        let other_dir = dir.path().join("skills").join("demo");
        fs::create_dir_all(&other_dir).expect("other dir");
        let other = other_dir.join(RICH_SENT_INDEX_FILENAME);
        fs::write(&other, "{}").expect("write other");
        fs::set_permissions(&other, fs::Permissions::from_mode(0o644)).expect("chmod other");
        secure_restored_file(&other).expect("secure other");
        assert_eq!(
            fs::metadata(&other)
                .expect("other metadata")
                .permissions()
                .mode()
                & 0o777,
            0o644
        );
        let secret = dir.path().join("auth.json");
        fs::write(&secret, "{}").expect("write secret");
        fs::set_permissions(&secret, fs::Permissions::from_mode(0o644)).expect("chmod secret");
        secure_restored_file(&secret).expect("secure secret");
        assert_eq!(
            fs::metadata(&secret)
                .expect("secret metadata")
                .permissions()
                .mode()
                & 0o777,
            0o600
        );
        assert!(is_secret_backup_file_name(RICH_SENT_INDEX_FILENAME));
    }

    #[cfg(unix)]
    #[test]
    fn index_write_refuses_a_symbolic_link_at_the_index_path() {
        let dir = tempdir().expect("tempdir");
        let state = dir.path().join("state");
        fs::create_dir_all(&state).expect("state");
        let elsewhere = dir.path().join("elsewhere");
        fs::create_dir_all(&elsewhere).expect("elsewhere");
        for target in [
            elsewhere.join("other.json"),
            state.join("neighbour.json"),
            elsewhere.join("missing.json"),
        ] {
            if !target.to_string_lossy().ends_with("missing.json") {
                fs::write(&target, "KEEP").expect("write target");
            }
            let index = state.join(RICH_SENT_INDEX_FILENAME);
            let _ = fs::remove_file(&index);
            std::os::unix::fs::symlink(&target, &index).expect("symlink");
            let store = RichSentIndex::at(&index);
            assert!(!store.record("chat-1", 1, "text"), "{}", target.display());
            assert_eq!(store.lookup("chat-1", 1), None);
            let link = fs::symlink_metadata(&index).expect("lstat index");
            assert!(link.file_type().is_symlink(), "the link stays in place");
            if target.to_string_lossy().ends_with("missing.json") {
                assert!(
                    !target.exists(),
                    "nothing is created through a dangling link"
                );
            } else {
                assert_eq!(
                    fs::read_to_string(&target).expect("read target"),
                    "KEEP",
                    "the link's target is never overwritten"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn restored_index_symlink_is_refused_and_its_target_keeps_its_mode() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempdir().expect("tempdir");
        let state = dir.path().join("state");
        fs::create_dir_all(&state).expect("state");
        let target = dir.path().join("other.json");
        fs::write(&target, "{}").expect("write target");
        fs::set_permissions(&target, fs::Permissions::from_mode(0o664)).expect("chmod target");
        let index = state.join(RICH_SENT_INDEX_FILENAME);
        std::os::unix::fs::symlink(&target, &index).expect("symlink");
        assert!(secure_restored_file(&index).is_err());
        assert_eq!(
            fs::metadata(&target)
                .expect("target metadata")
                .permissions()
                .mode()
                & 0o777,
            0o664
        );
        assert!(
            fs::symlink_metadata(&index)
                .expect("lstat index")
                .file_type()
                .is_symlink()
        );
    }

    #[cfg(unix)]
    #[test]
    fn group_shared_directory_claims_group_readable_mode() {
        use std::os::unix::fs::PermissionsExt as _;
        let dir = tempdir().expect("tempdir");
        let state = dir.path().join("state");
        fs::create_dir_all(&state).expect("state");
        fs::set_permissions(&state, fs::Permissions::from_mode(0o2770)).expect("chmod state");
        let index = state.join(RICH_SENT_INDEX_FILENAME);
        fs::write(&index, "{}").expect("write index");
        let mode = claim_index_mode(&index).expect("claim mode");
        assert_eq!(mode, 0o640);
    }

    #[derive(Debug)]
    struct MockInode {
        uid: u32,
        gid: u32,
        mode: u32,
        nlink: u32,
    }

    #[derive(Debug, Clone)]
    enum MockPath {
        Inode(u64),
        Symlink(PathBuf),
    }

    struct MockFs {
        inodes: BTreeMap<u64, MockInode>,
        paths: BTreeMap<PathBuf, MockPath>,
        next_inode: u64,
        euid: u32,
        egid: u32,
        fchown_fails: bool,
        umask: u32,
    }

    impl MockFs {
        fn new(euid: u32, egid: u32) -> Self {
            let mut paths = BTreeMap::new();
            let mut inodes = BTreeMap::new();
            for (id, path) in [(1_u64, PathBuf::from("/")), (2, PathBuf::from("/root"))] {
                inodes.insert(
                    id,
                    MockInode {
                        uid: 0,
                        gid: 0,
                        mode: 0o040755,
                        nlink: 1,
                    },
                );
                paths.insert(path, MockPath::Inode(id));
            }
            Self {
                inodes,
                paths,
                next_inode: 3,
                euid,
                egid,
                fchown_fails: false,
                umask: 0o022,
            }
        }

        fn normalize(path: &Path) -> PathBuf {
            let mut clean = PathBuf::from("/");
            for component in path.components() {
                match component {
                    std::path::Component::Normal(part) => clean.push(part),
                    std::path::Component::ParentDir => {
                        clean.pop();
                    }
                    _ => {}
                }
            }
            clean
        }

        fn parent_of(path: &Path) -> PathBuf {
            path.parent()
                .map(Self::normalize)
                .unwrap_or_else(|| PathBuf::from("/"))
        }

        fn resolve(&self, path: &Path, depth: u32) -> Option<PathBuf> {
            if depth > 8 {
                return None;
            }
            let path = Self::normalize(path);
            match self.paths.get(&path) {
                Some(MockPath::Symlink(target)) => {
                    let target = if target.is_absolute() {
                        target.clone()
                    } else {
                        Self::parent_of(&path).join(target)
                    };
                    self.resolve(&target, depth + 1)
                }
                _ => Some(path),
            }
        }

        fn inode_of(&self, path: &Path) -> Option<u64> {
            let resolved = self.resolve(path, 0)?;
            match self.paths.get(&resolved)? {
                MockPath::Inode(id) => Some(*id),
                MockPath::Symlink(_) => None,
            }
        }

        fn make_entry(&mut self, path: &Path, uid: u32, gid: u32, mode: u32) -> u64 {
            let id = self.next_inode;
            self.next_inode = self.next_inode.saturating_add(1);
            self.inodes.insert(
                id,
                MockInode {
                    uid,
                    gid,
                    mode,
                    nlink: 1,
                },
            );
            self.paths
                .insert(Self::normalize(path), MockPath::Inode(id));
            id
        }

        fn add_dir(&mut self, path: &str, uid: u32, gid: u32, mode: u32) {
            let path = Path::new(path);
            let parent = Self::parent_of(path);
            if !self.paths.contains_key(&parent) {
                self.add_dir(parent.to_str().unwrap_or("/"), 0, 0, 0o040755);
            }
            self.make_entry(path, uid, gid, 0o040000 | mode);
        }

        fn add_file(&mut self, path: &str, uid: u32, gid: u32, mode: u32) {
            self.make_entry(Path::new(path), uid, gid, 0o100000 | mode);
        }

        fn add_symlink(&mut self, path: &str, target: &str) {
            self.paths.insert(
                Self::normalize(Path::new(path)),
                MockPath::Symlink(PathBuf::from(target)),
            );
        }

        fn add_hardlink(&mut self, path: &str, existing: &str) {
            if let Some(id) = self.inode_of(Path::new(existing)) {
                if let Some(inode) = self.inodes.get_mut(&id) {
                    inode.nlink = inode.nlink.saturating_add(1);
                }
                self.paths
                    .insert(Self::normalize(Path::new(path)), MockPath::Inode(id));
            }
        }

        fn atomic_replace(&mut self, path: &Path, mode: u32) {
            let path = Self::normalize(path);
            let mut remove_id = None;
            if let Some(MockPath::Inode(old_id)) = self.paths.get(&path).cloned()
                && let Some(old) = self.inodes.get_mut(&old_id)
            {
                old.nlink = old.nlink.saturating_sub(1);
                if old.nlink == 0 {
                    remove_id = Some(old_id);
                }
            }
            if let Some(old_id) = remove_id {
                self.inodes.remove(&old_id);
            }
            let gid = self.egid;
            let id = self.next_inode;
            self.next_inode = self.next_inode.saturating_add(1);
            self.inodes.insert(
                id,
                MockInode {
                    uid: self.euid,
                    gid,
                    mode: 0o100000 | mode,
                    nlink: 1,
                },
            );
            self.paths.insert(path, MockPath::Inode(id));
        }

        fn write_target(&self, path: &Path) -> PathBuf {
            let mut current = Self::normalize(path);
            for _ in 0..8 {
                match self.paths.get(&current) {
                    Some(MockPath::Symlink(target)) => {
                        current = if target.is_absolute() {
                            target.clone()
                        } else {
                            Self::parent_of(&current).join(target)
                        };
                        current = Self::normalize(&current);
                    }
                    _ => break,
                }
            }
            current
        }

        fn owner_and_mode(&self, path: &str) -> ((u32, u32), u32) {
            let id = self.inode_of(Path::new(path)).expect("inode");
            let inode = self.inodes.get(&id).expect("inode data");
            ((inode.uid, inode.gid), inode.mode & 0o777)
        }

        fn file_stat(inode: &MockInode) -> FileStat {
            FileStat {
                mode: inode.mode,
                uid: inode.uid,
                gid: inode.gid,
                nlink: u64::from(inode.nlink),
                is_dir: inode.mode & 0o170000 == 0o040000,
                is_symlink: false,
            }
        }

        fn stat(&self, path: &Path) -> Result<FileStat, String> {
            let id = self.inode_of(path).ok_or("missing")?;
            let inode = self.inodes.get(&id).ok_or("missing")?;
            Ok(Self::file_stat(inode))
        }

        fn lstat(&self, path: &Path) -> Result<FileStat, String> {
            match self.paths.get(&Self::normalize(path)) {
                Some(MockPath::Symlink(_)) => Ok(FileStat {
                    mode: 0o120777,
                    uid: 0,
                    gid: 0,
                    nlink: 1,
                    is_dir: false,
                    is_symlink: true,
                }),
                _ => self.stat(path),
            }
        }

        fn exists(&self, path: &Path) -> bool {
            self.resolve(path, 0)
                .is_some_and(|resolved| self.paths.contains_key(&resolved))
        }

        fn is_symlink(&self, path: &Path) -> bool {
            matches!(
                self.paths.get(&Self::normalize(path)),
                Some(MockPath::Symlink(_))
            )
        }
    }

    // A mutable mock FS needs interior mutability so trait methods stay `&self`.
    struct SharedMockFs(Mutex<MockFs>);

    impl IndexFileSystem for SharedMockFs {
        type Fd = (PathBuf, u32, u32, u32, u32);
        type Error = String;

        fn real_parent(&self, path: &Path) -> Result<PathBuf, Self::Error> {
            let guard = self.0.lock().map_err(|_| "poisoned".to_owned())?;
            if let Some(MockPath::Symlink(target)) = guard.paths.get(&MockFs::normalize(path)) {
                let target = if target.is_absolute() {
                    target.clone()
                } else {
                    MockFs::parent_of(path).join(target)
                };
                return Ok(MockFs::parent_of(&MockFs::normalize(&target)));
            }
            Ok(MockFs::parent_of(path))
        }

        fn stat(&self, path: &Path) -> Result<FileStat, Self::Error> {
            self.0.lock().map_err(|_| "poisoned".to_owned())?.stat(path)
        }

        fn lstat(&self, path: &Path) -> Result<FileStat, Self::Error> {
            self.0
                .lock()
                .map_err(|_| "poisoned".to_owned())?
                .lstat(path)
        }

        fn exists(&self, path: &Path) -> bool {
            self.0
                .lock()
                .map(|guard| guard.exists(path))
                .unwrap_or(false)
        }

        fn is_symlink(&self, path: &Path) -> bool {
            self.0
                .lock()
                .map(|guard| guard.is_symlink(path))
                .unwrap_or(false)
        }

        fn geteuid(&self) -> u32 {
            self.0.lock().map(|guard| guard.euid).unwrap_or(1)
        }

        fn getegid(&self) -> u32 {
            self.0.lock().map(|guard| guard.egid).unwrap_or(1)
        }

        fn open_create_nofollow(&self, path: &Path, mode: u32) -> Result<Self::Fd, Self::Error> {
            let mut guard = self.0.lock().map_err(|_| "poisoned".to_owned())?;
            let path = MockFs::normalize(path);
            if guard.is_symlink(&path) {
                return Err("symlink".to_owned());
            }
            if !guard.paths.contains_key(&path) {
                let uid = guard.euid;
                let gid = guard.egid;
                let created_mode = 0o100000 | (mode & !guard.umask);
                guard.make_entry(&path, uid, gid, created_mode);
            }
            let id = guard.inode_of(&path).ok_or_else(|| "missing".to_owned())?;
            let inode = guard.inodes.get(&id).ok_or_else(|| "missing".to_owned())?;
            Ok((path, inode.uid, inode.gid, inode.mode, inode.nlink))
        }

        fn open_read(&self, path: &Path) -> Result<Self::Fd, Self::Error> {
            let guard = self.0.lock().map_err(|_| "poisoned".to_owned())?;
            let resolved = guard.resolve(path, 0).ok_or_else(|| "missing".to_owned())?;
            let id = guard
                .inode_of(&resolved)
                .ok_or_else(|| "missing".to_owned())?;
            let inode = guard.inodes.get(&id).ok_or_else(|| "missing".to_owned())?;
            Ok((resolved, inode.uid, inode.gid, inode.mode, inode.nlink))
        }

        fn fstat(&self, fd: &Self::Fd) -> Result<FileStat, Self::Error> {
            let guard = self.0.lock().map_err(|_| "poisoned".to_owned())?;
            let id = guard.inode_of(&fd.0).ok_or_else(|| "missing".to_owned())?;
            let inode = guard.inodes.get(&id).ok_or_else(|| "missing".to_owned())?;
            Ok(FileStat {
                mode: inode.mode,
                uid: inode.uid,
                gid: inode.gid,
                nlink: u64::from(inode.nlink),
                is_dir: false,
                is_symlink: false,
            })
        }

        fn fchown(&self, fd: &Self::Fd, uid: u32, gid: u32) -> Result<(), Self::Error> {
            let mut guard = self.0.lock().map_err(|_| "poisoned".to_owned())?;
            if guard.fchown_fails {
                return Err("no cap chown".to_owned());
            }
            let id = guard.inode_of(&fd.0).ok_or_else(|| "missing".to_owned())?;
            let inode = guard
                .inodes
                .get_mut(&id)
                .ok_or_else(|| "missing".to_owned())?;
            inode.uid = uid;
            inode.gid = gid;
            Ok(())
        }

        fn close(&self, _fd: Self::Fd) {}
    }

    const HOME: &str = "/host/hermes-test";
    const STATE: &str = "/host/hermes-test/state";
    const INDEX: &str = "/host/hermes-test/state/rich_sent_index.json";

    fn as_root_fs(state_mode: u32, state_owner: (u32, u32)) -> SharedMockFs {
        let mut mock = MockFs::new(0, 0);
        mock.add_dir(HOME, 4321, 4322, 0o755);
        mock.add_dir(STATE, state_owner.0, state_owner.1, state_mode);
        SharedMockFs(Mutex::new(mock))
    }

    /// Simulate a gateway write: claim the mode, then replace the index entry.
    ///
    /// Returns `None` when the index entry is a symbolic link: the write is refused
    /// and neither the link nor the file it points at is created or changed.
    fn record_mock(fs: &SharedMockFs) -> Option<((u32, u32), u32)> {
        let mode = claim_index_mode_with_fs(fs, Path::new(INDEX)).expect("claim");
        let mut guard = fs.0.lock().expect("lock");
        if guard.is_symlink(Path::new(INDEX)) {
            return None;
        }
        let target = guard.write_target(Path::new(INDEX));
        let original = guard
            .inode_of(&target)
            .and_then(|id| guard.inodes.get(&id))
            .map(|inode| (inode.uid, inode.gid));
        guard.atomic_replace(&target, mode);
        if let Some((uid, gid)) = original
            && !guard.fchown_fails
            && let Some(id) = guard.inode_of(&target)
            && let Some(inode) = guard.inodes.get_mut(&id)
        {
            inode.uid = uid;
            inode.gid = gid;
        }
        Some(guard.owner_and_mode(INDEX))
    }

    /// Simulate a backup import of the index, then the restore's mode claim.
    ///
    /// Returns `None` when the index entry is a symbolic link, like [`record_mock`].
    fn import_mock(fs: &SharedMockFs) -> Option<((u32, u32), u32)> {
        let mut guard = fs.0.lock().expect("lock");
        if guard.is_symlink(Path::new(INDEX)) {
            return None;
        }
        let target = guard.write_target(Path::new(INDEX));
        let original = guard
            .inode_of(&target)
            .and_then(|id| guard.inodes.get(&id))
            .map(|inode| (inode.uid, inode.gid));
        guard.atomic_replace(&target, 0o644);
        if let Some((uid, gid)) = original
            && !guard.fchown_fails
            && let Some(id) = guard.inode_of(&target)
            && let Some(inode) = guard.inodes.get_mut(&id)
        {
            inode.uid = uid;
            inode.gid = gid;
        }
        drop(guard);
        if let Ok(mode) = claim_index_mode_with_fs(fs, Path::new(INDEX)) {
            let mut guard = fs.0.lock().expect("lock");
            if let Some(id) = guard.inode_of(Path::new(INDEX))
                && let Some(inode) = guard.inodes.get_mut(&id)
            {
                inode.mode = 0o100000 | mode;
            }
        }
        let guard = fs.0.lock().expect("lock");
        Some(guard.owner_and_mode(INDEX))
    }

    #[test]
    fn root_written_index_stays_readable_to_gateway() {
        let cases = [
            (0o755, (1234, 1235), None, ((1234, 1235), 0o600)),
            (0o755, (1234, 1235), Some((0, 0)), ((1234, 1235), 0o600)),
            (0o755, (0, 0), None, ((4321, 4322), 0o600)),
            (0o755, (0, 1235), None, ((4321, 4322), 0o600)),
            (0o775, (0, 0), None, ((4321, 0), 0o640)),
            (0o770, (0, 1235), None, ((0, 1235), 0o640)),
            (0o770, (0, 1235), Some((77, 1235)), ((77, 1235), 0o640)),
            (0o755, (0, 0), Some((77, 78)), ((77, 78), 0o600)),
            (0o770, (0, 1235), Some((77, 78)), ((77, 78), 0o644)),
        ];
        for (state_mode, state_owner, existing, expected) in cases {
            for import in [false, true] {
                let fs = as_root_fs(state_mode, state_owner);
                {
                    let mut guard = fs.0.lock().expect("lock");
                    if let Some((uid, gid)) = existing {
                        guard.add_file(INDEX, uid, gid, 0o600);
                    }
                }
                let got = if import {
                    import_mock(&fs)
                } else {
                    record_mock(&fs)
                };
                assert_eq!(
                    got.expect("written"),
                    expected,
                    "import={import} state_mode={state_mode:o} state_owner={state_owner:?} existing={existing:?}"
                );
            }
        }
    }

    #[test]
    fn root_never_narrows_index_it_cannot_hand_over() {
        let cases = [
            "symlink",
            "dangling symlink",
            "hard link",
            "no CAP_CHOWN",
            "no CAP_CHOWN, existing",
            "no CAP_CHOWN, shared",
            "no CAP_CHOWN, the gateway's",
            "symlink from a shared directory",
        ];
        for case in cases {
            for import in [false, true] {
                let fs = as_root_fs(0o755, (1234, 1235));
                {
                    let mut guard = fs.0.lock().expect("lock");
                    match case {
                        "symlink" => {
                            guard.add_file("/host/hermes-test/other.json", 0, 0, 0o644);
                            guard.add_symlink(INDEX, "/host/hermes-test/other.json");
                        }
                        "dangling symlink" => {
                            guard.add_symlink(INDEX, "/host/hermes-test/other.json");
                        }
                        "hard link" => {
                            guard.add_file("/host/hermes-test/other.json", 0, 0, 0o644);
                            guard.add_hardlink(INDEX, "/host/hermes-test/other.json");
                        }
                        "no CAP_CHOWN" | "no CAP_CHOWN, shared" | "no CAP_CHOWN, the gateway's" => {
                            if case == "no CAP_CHOWN, shared" {
                                let state = MockFs::normalize(Path::new(STATE));
                                if let Some(id) = guard.inode_of(&state)
                                    && let Some(inode) = guard.inodes.get_mut(&id)
                                {
                                    inode.mode = 0o040770;
                                    inode.uid = 0;
                                    inode.gid = 1235;
                                }
                            }
                            if case == "no CAP_CHOWN, the gateway's" {
                                guard.add_file(INDEX, 1234, 1235, 0o600);
                            }
                            guard.fchown_fails = true;
                        }
                        "no CAP_CHOWN, existing" => {
                            guard.add_file(INDEX, 0, 0, 0o644);
                            guard.fchown_fails = true;
                        }
                        "symlink from a shared directory" => {
                            let state = MockFs::normalize(Path::new(STATE));
                            if let Some(id) = guard.inode_of(&state)
                                && let Some(inode) = guard.inodes.get_mut(&id)
                            {
                                inode.mode = 0o040770;
                                inode.uid = 0;
                                inode.gid = 1235;
                            }
                            guard.add_file("/host/hermes-test/other.json", 0, 0, 0o644);
                            guard.add_symlink(INDEX, "/host/hermes-test/other.json");
                        }
                        _ => {}
                    }
                }
                let got = if import {
                    import_mock(&fs)
                } else {
                    record_mock(&fs)
                };
                if case.contains("symlink") {
                    // A link at the index path is refused: nothing is written
                    // through it, and neither the link nor its target changes.
                    assert_eq!(got, None, "case={case} import={import}");
                    let guard = fs.0.lock().expect("lock");
                    assert!(guard.is_symlink(Path::new(INDEX)));
                    let other = MockFs::normalize(Path::new("/host/hermes-test/other.json"));
                    if case == "dangling symlink" {
                        assert!(!guard.paths.contains_key(&other));
                    } else {
                        let Some(MockPath::Inode(id)) = guard.paths.get(&other) else {
                            panic!("target must stay in place");
                        };
                        let target = guard.inodes.get(id).expect("target");
                        assert_eq!((target.uid, target.gid), (0, 0));
                        assert_eq!(target.mode & 0o777, 0o644);
                    }
                    continue;
                }
                let replaced = case == "hard link" && import;
                let expected = if replaced {
                    ((1234, 1235), 0o600)
                } else {
                    ((0, 0), 0o644)
                };
                assert_eq!(got, Some(expected), "case={case} import={import}");
            }
        }
    }

    #[test]
    fn non_root_mode_depends_on_owner_directory_group_and_setgid() {
        let modes = [
            (0o2770, 0o640),
            (0o770, 0o640),
            (0o2755, 0o600),
            (0o755, 0o600),
            (0o777, 0o644),
            (0o707, 0o644),
            (0o1777, 0o644),
        ];
        for (state_mode, expected) in modes {
            for linked in [false, true] {
                let mut mock = MockFs::new(1000, 123);
                mock.add_dir("/host/hermes-test", 1000, 123, 0o755);
                mock.add_dir(STATE, 1000, 123, 0o700);
                if linked {
                    mock.add_dir("/host/hermes-test/elsewhere", 1000, 123, 0o700);
                    mock.add_file("/host/hermes-test/elsewhere/index.json", 1000, 123, 0o600);
                    mock.add_symlink(INDEX, "/host/hermes-test/elsewhere/index.json");
                }
                {
                    let target = if linked {
                        "/host/hermes-test/elsewhere"
                    } else {
                        STATE
                    };
                    let target_path = MockFs::normalize(Path::new(target));
                    let id = mock.inode_of(&target_path).expect("state");
                    let inode = mock.inodes.get_mut(&id).expect("inode");
                    inode.mode = 0o040000 | state_mode;
                    inode.gid = 123;
                }
                let fs = SharedMockFs(Mutex::new(mock));
                let mode = claim_index_mode_with_fs(&fs, Path::new(INDEX)).expect("claim");
                assert_eq!(mode, expected, "mode={state_mode:o} linked={linked}");
            }
        }
    }

    fn dir_card(id: &str, path: &str) -> KanbanWorkspaceCard {
        KanbanWorkspaceCard::running_dir(id, path)
    }

    #[test]
    fn workspace_dir_key_resolves_dotdot_and_home() {
        let base = tempdir().unwrap();
        let nested = base.path().join("a").join("b");
        fs::create_dir_all(&nested).unwrap();
        let key = workspace_dir_key(&nested.to_string_lossy()).expect("key");
        assert_eq!(key, fs::canonicalize(&nested).unwrap());

        let with_dotdot = format!("{}/a/b/../b", base.path().to_string_lossy());
        assert_eq!(
            workspace_dir_key(&with_dotdot).expect("key"),
            fs::canonicalize(&nested).unwrap()
        );

        let home = std::env::var_os("HOME").or_else(|| std::env::var_os("USERPROFILE"));
        if let Some(home) = home {
            let home_key = workspace_dir_key("~/").expect("home key");
            assert_eq!(home_key, fs::canonicalize(home).unwrap());
        }
    }

    #[test]
    fn workspace_dir_key_refuses_an_unknown_home_user() {
        assert_eq!(workspace_dir_key("~no-such-user-here/x"), None);
        assert_eq!(workspace_dir_key(""), None);
    }

    #[test]
    fn cards_sharing_a_directory_take_turns() {
        let base = tempdir().unwrap();
        let shared = base.path().join("ws");
        let elsewhere = base.path().join("other");
        fs::create_dir_all(&shared).unwrap();
        fs::create_dir_all(&elsewhere).unwrap();
        let first = dir_card("first", &shared.to_string_lossy());
        let second = dir_card("second", &format!("{}/", shared.to_string_lossy()));
        let third = dir_card("third", &elsewhere.to_string_lossy());
        let cards = vec![first.clone(), second, third];

        assert_eq!(
            workspace_holder(&cards, "second").as_deref(),
            Some("first"),
            "the running card holds the directory"
        );
        assert_eq!(
            workspace_holder(&cards, "first"),
            None,
            "a card never holds its own directory"
        );
        assert_eq!(
            workspace_holder(&cards, "third"),
            None,
            "a different directory never collides"
        );
        assert_eq!(
            refuse_busy_workspace_claim(&cards, "second").as_deref(),
            Some("first")
        );
        assert_eq!(refuse_busy_workspace_claim(&cards, "third"), None);
    }

    #[test]
    fn a_path_less_card_never_collides() {
        let base = tempdir().unwrap();
        let shared = base.path().join("ws");
        fs::create_dir_all(&shared).unwrap();
        let running = dir_card("running", &shared.to_string_lossy());
        let path_less = KanbanWorkspaceCard::idle("path-less");
        let cards = vec![running, path_less];

        assert_eq!(workspace_holder(&cards, "path-less"), None);
        assert_eq!(stored_dir(&cards, "path-less"), None);
    }

    #[test]
    fn a_finished_card_stops_holding_its_directory() {
        let base = tempdir().unwrap();
        let shared = base.path().join("ws");
        fs::create_dir_all(&shared).unwrap();
        let mut finished = dir_card("finished", &shared.to_string_lossy());
        finished.running = false;
        let waiting = KanbanWorkspaceCard::idle("waiting");
        let cards = vec![finished, waiting];

        assert_eq!(workspace_holder(&cards, "waiting"), None);
    }

    #[test]
    fn an_expired_claim_stops_holding_the_directory() {
        let base = tempdir().unwrap();
        let shared = base.path().join("ws");
        fs::create_dir_all(&shared).unwrap();
        let mut expired = dir_card("expired", &shared.to_string_lossy());
        expired.claim_live = false;
        let waiting = KanbanWorkspaceCard::idle("waiting");
        let cards = vec![expired, waiting];

        assert_eq!(workspace_holder(&cards, "waiting"), None);
    }

    #[test]
    fn worktree_cards_sharing_a_repository_root_do_not_collide() {
        let base = tempdir().unwrap();
        let repo = base.path().join("repo");
        fs::create_dir_all(repo.join(".git")).unwrap();
        let first = KanbanWorkspaceCard {
            id: "first".to_owned(),
            kind: "worktree".to_owned(),
            running: true,
            workspace_path: Some(repo.to_string_lossy().into_owned()),
            branch_name: Some("wt/first".to_owned()),
            claim_live: true,
        };
        let second = KanbanWorkspaceCard {
            id: "second".to_owned(),
            kind: "worktree".to_owned(),
            running: true,
            workspace_path: Some(repo.to_string_lossy().into_owned()),
            branch_name: Some("wt/second".to_owned()),
            claim_live: true,
        };
        let cards = vec![first, second];

        assert_eq!(
            workspace_holder(&cards, "second"),
            None,
            "each worktree card runs in its own checkout under <repo>/.worktrees/<id>"
        );
    }

    #[test]
    fn a_worktree_card_stored_at_a_repo_root_is_not_starved_by_a_dir_card_there() {
        let base = tempdir().unwrap();
        let repo = base.path().join("repo");
        fs::create_dir_all(repo.join(".git")).unwrap();
        // The claimed card runs in `<repo>/.worktrees/R`, not in the root.
        let requester = KanbanWorkspaceCard {
            id: "R".to_owned(),
            kind: "worktree".to_owned(),
            running: false,
            workspace_path: Some(repo.to_string_lossy().into_owned()),
            branch_name: Some("wt/R".to_owned()),
            claim_live: false,
        };
        // The holder is a `dir` card whose worker really is in the root.
        let holder = KanbanWorkspaceCard {
            id: "H".to_owned(),
            kind: "dir".to_owned(),
            running: true,
            workspace_path: Some(repo.to_string_lossy().into_owned()),
            branch_name: None,
            claim_live: true,
        };
        let cards = vec![requester, holder];

        assert_eq!(
            workspace_holder(&cards, "R"),
            None,
            "the worktree card runs in its own checkout, so the root's holder does not starve it"
        );
        assert_eq!(
            workspace_holder(&cards, "H"),
            None,
            "a card never holds its own directory"
        );
    }

    #[test]
    fn preview_busy_lists_what_the_real_tick_starts() {
        let base = tempdir().unwrap();
        let shared = base.path().join("ws");
        let other = base.path().join("other");
        fs::create_dir_all(&shared).unwrap();
        fs::create_dir_all(&other).unwrap();
        let first = dir_card("first", &shared.to_string_lossy());
        let second = dir_card("second", &shared.to_string_lossy());
        let third = dir_card("third", &other.to_string_lossy());
        let cards = vec![first, second, third];

        let mut taken = BTreeSet::new();
        assert!(!preview_busy(&cards, "first", &mut taken));
        assert!(
            preview_busy(&cards, "second", &mut taken),
            "the second card in the same directory is busy"
        );
        assert!(!preview_busy(&cards, "third", &mut taken));
        assert_eq!(taken.len(), 2, "each directory is recorded once");
    }

    #[test]
    fn add_workspace_waits_names_the_holder_for_diagnostics() {
        let base = tempdir().unwrap();
        let shared = base.path().join("ws");
        fs::create_dir_all(&shared).unwrap();
        let first = dir_card("first", &shared.to_string_lossy());
        let second = KanbanWorkspaceCard::idle("second");
        let mut second = second;
        second.workspace_path = Some(shared.to_string_lossy().into_owned());
        let cards = vec![first, second];
        let mut contexts = BTreeMap::new();
        contexts.insert("second".to_owned(), BTreeMap::new());

        add_workspace_waits(&cards, &mut contexts);

        assert_eq!(
            contexts
                .get("second")
                .and_then(|context| context.get("waiting_for"))
                .map(String::as_str),
            Some("first")
        );
    }

    #[test]
    fn scratch_decompose_children_never_inherit_the_claimed_root_path() {
        let base = tempdir().unwrap();
        let root_path = base.path().join("workspaces").join("root");
        let root = KanbanWorkspaceCard {
            id: "root".to_owned(),
            kind: "scratch".to_owned(),
            running: true,
            workspace_path: Some(root_path.to_string_lossy().into_owned()),
            branch_name: None,
            claim_live: true,
        };

        assert_eq!(
            scratch_decompose_child_workspace(&root, None, None),
            None,
            "a scratch child resolves its own workspaces/<child-id>"
        );
        assert_eq!(
            scratch_decompose_child_workspace(&root, None, Some("scratch")),
            None
        );
        assert_eq!(
            scratch_decompose_child_workspace(&root, None, Some("worktree")),
            None,
            "a worktree child resolves its own .worktrees/<child-id>"
        );
        assert_eq!(
            scratch_decompose_child_workspace(&root, Some("/explicit/child"), None),
            Some("/explicit/child".to_owned()),
            "a per-child override wins"
        );
    }

    #[test]
    fn a_dir_child_inherits_only_when_its_kind_matches_the_root() {
        let base = tempdir().unwrap();
        let root_path = base.path().join("vault");
        let dir_root = KanbanWorkspaceCard {
            id: "root".to_owned(),
            kind: "dir".to_owned(),
            running: true,
            workspace_path: Some(root_path.to_string_lossy().into_owned()),
            branch_name: None,
            claim_live: true,
        };

        assert_eq!(
            scratch_decompose_child_workspace(&dir_root, None, None),
            Some(root_path.to_string_lossy().into_owned()),
            "a dir child inherits the root's directory"
        );
        assert_eq!(
            scratch_decompose_child_workspace(&dir_root, None, Some("dir")),
            Some(root_path.to_string_lossy().into_owned())
        );
        assert_eq!(
            scratch_decompose_child_workspace(&dir_root, None, Some("scratch")),
            None,
            "a scratch child never points at the root's directory"
        );
        assert_eq!(
            scratch_decompose_child_workspace(&dir_root, None, Some("worktree")),
            None,
            "a dir child must not point at the root's worktree"
        );
    }
}
