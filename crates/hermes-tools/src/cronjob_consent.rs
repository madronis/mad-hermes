//! Consent for model-made scheduled jobs: capability tier, exact card wording,
//! and content pinning for the wait between a card and its save.
//!
//! Tiers are computed from the job exactly as it will be saved, never from the
//! model's say-so. A job that can act outside the person's own chat, runs code,
//! or is pinned to a specific model always gets a required card. A notify-only
//! job may save without a card only when the person's own message asked for it
//! and a guardian review approved that ask.

use std::collections::BTreeSet;
use std::fmt::Write as _;
use std::io::Read;
use std::path::{Path, PathBuf};

use hermes_core::{HermesConfig, HermesHome, open_regular_nofollow};
use hermes_security::{SmartVerdict, parse_job_review_verdict_with_quote_check};
use hermes_storage::CronJobRecord;
use sha2::{Digest, Sha256};
use time::{Month, OffsetDateTime, Weekday};

/// Approval key persisted by "Always allow new jobs".
pub const CREATE_KEY: &str = "cron_create";

/// Approval key for a job that acts outward; asked once and never persisted.
pub const OUTWARD_KEY: &str = "cron_create_outward";

/// Approval key for changing an existing scheduled job.
pub const EDIT_KEY: &str = "cron_update";

/// Toolsets a notify-only job may use because each one only reads.
pub const READ_ONLY_TOOLSETS: &[&str] = &["web", "search", "x_search", "vision", "session_search"];

const WEB_TOOLSET: &str = "web";
const SESSION_HISTORY_TOOLSET: &str = "session_search";

/// Marker that keeps the scheduler from adding every enabled MCP server.
pub const NO_MCP: &str = "no_mcp";

/// Largest script file whose content is hashed for a card's content pin.
///
/// A proposed path can point at `/dev/zero`, a FIFO, or an attacker-grown file;
/// the hash stream is bounded so the card never blocks or hashes forever.
pub const MAX_SCRIPT_HASH_BYTES: u64 = 4 * 1024 * 1024;

/// Job marker recording that toolsets were pinned to cron's read-only default.
pub const TOOLSETS_DEFAULTED: &str = "enabled_toolsets_defaulted";

/// Largest repeating-run count whose final run is walked for the card.
///
/// A model-chosen count above this is rendered as a count only; walking it would
/// pin a CPU for an unbounded time.
pub const ENDS_WALK_LIMIT: u64 = 1000;

/// Why a script no longer matches the code its card showed.
pub const SCRIPT_CHANGED: &str = "A script this job runs was changed after its card was shown; nothing was saved. Offer it again so the user sees the code it would run now.";

/// Why a workdir no longer matches the folder its card showed.
pub const WORKDIR_MOVED: &str = "The folder this job would run in was removed or replaced after its card was shown; nothing was saved. Offer it again so the user sees where it would run now.";

/// What kind of schedule a job carries.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum ScheduleKind {
    /// A schedule this build does not classify further.
    #[default]
    Other,
    /// A one-shot at `run_at`.
    Once,
    /// A recurring expression or interval.
    Recurring,
}

/// Typed schedule facts used by consent wording and TOCTOU checks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ScheduleSpec {
    /// One-shot, recurring, or unknown.
    pub kind: ScheduleKind,
    /// Interval minutes for an `every Nm` schedule.
    pub minutes: Option<u64>,
    /// Five-field cron expression, when the job uses one.
    pub expr: Option<String>,
    /// Exact one-shot instant.
    pub run_at: Option<OffsetDateTime>,
    /// Canonical schedule source (cron expression or interval phrase), if known.
    pub source: Option<String>,
}

impl ScheduleSpec {
    fn cron_source(&self) -> Option<String> {
        if let Some(source) = self
            .source
            .as_deref()
            .map(str::trim)
            .filter(|source| !source.is_empty())
        {
            return Some(source.to_owned());
        }
        if let Some(expr) = self
            .expr
            .as_deref()
            .map(str::trim)
            .filter(|expr| !expr.is_empty())
        {
            return Some(expr.to_owned());
        }
        self.minutes
            .filter(|minutes| *minutes > 0)
            .map(|minutes| format!("every {minutes}m"))
    }
}

/// Delivery origin captured when a job is proposed.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DeliveryOrigin {
    /// Platform identifier.
    pub platform: String,
    /// Chat identifier.
    pub chat_id: String,
    /// Thread or topic identifier.
    pub thread_id: Option<String>,
}

/// The consent-relevant view of one scheduled job.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsentJob {
    /// Stable job identifier, when one exists.
    pub id: String,
    /// Human-readable job name.
    pub name: String,
    /// Schedule wording shown to the user.
    pub schedule_display: String,
    /// Typed schedule facts.
    pub schedule: ScheduleSpec,
    /// Next run previewed by the card.
    pub next_run_at: Option<OffsetDateTime>,
    /// Whether the job is enabled; missing means enabled.
    pub enabled: Option<bool>,
    /// Pinned timezone name, when set.
    pub timezone: Option<String>,
    /// Fixed per-run start delay in seconds.
    pub jitter_seconds: i64,
    /// Maximum number of runs; `None` or zero means until stopped.
    pub repeat_times: Option<u64>,
    /// Agent prompt for the run.
    pub prompt: String,
    /// Attached skill names.
    pub skills: Vec<String>,
    /// Whether the job runs only a script.
    pub no_agent: bool,
    /// Script path run before the agent task, or as the whole task.
    pub script: Option<String>,
    /// Monitor script path checked before each run.
    pub monitor_script: Option<String>,
    /// Monitor URL checked before each run.
    pub monitor_url: Option<String>,
    /// Work directory for the run.
    pub workdir: Option<String>,
    /// Job ids whose output this run reads.
    pub context_from: Vec<String>,
    /// Explicit toolsets; `Some(empty)` means no tools at all.
    pub enabled_toolsets: Option<Vec<String>>,
    /// Whether `enabled_toolsets` was pinned to cron's read-only default.
    pub toolsets_defaulted: bool,
    /// Copy the result into the chat's history.
    pub attach_to_session: bool,
    /// Model pinned to the job.
    pub model: Option<String>,
    /// Provider pinned with the model.
    pub provider: Option<String>,
    /// Success delivery target token list.
    pub deliver: Option<String>,
    /// Failure delivery target token list.
    pub failure_deliver: Option<String>,
    /// Origin chat, when captured.
    pub origin: Option<DeliveryOrigin>,
}

impl From<&CronJobRecord> for ConsentJob {
    fn from(record: &CronJobRecord) -> Self {
        let platform = record.platform.trim();
        let target = record
            .target
            .as_deref()
            .map(str::trim)
            .filter(|target| !target.is_empty());
        let deliver = match target {
            Some(target) if !target.contains(':') && !platform.is_empty() => {
                Some(format!("{platform}:{target}"))
            }
            Some(target) => Some(target.to_owned()),
            None => record.target.clone(),
        };
        Self {
            id: record.id.clone(),
            name: record.name.clone(),
            schedule_display: record.schedule.clone(),
            schedule: ScheduleSpec {
                kind: ScheduleKind::Other,
                minutes: None,
                expr: Some(record.schedule.clone()),
                run_at: None,
                source: Some(record.schedule.clone()),
            },
            next_run_at: record.next_run_at,
            enabled: Some(record.enabled),
            prompt: record.prompt.clone(),
            deliver,
            origin: None,
            ..Self::default()
        }
    }
}

/// What a job's agent can use, read once so the card's tools line and its
/// required-card reasons cannot disagree.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolReach {
    /// No toolsets were set: every toolset cron jobs get.
    pub every: bool,
    /// The toolsets set, with `no_mcp` removed.
    pub names: Vec<String>,
    /// Of those names, the ones beyond the read-only set.
    pub acting: Vec<String>,
    /// MCP servers named like a toolset in `names`.
    pub mcp_aliased: Vec<String>,
    /// Configured MCP servers remain reachable because `no_mcp` is absent.
    pub mcp_all: bool,
}

/// Capability tier of a create or edit, before any optional review shortcut.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CapabilityTier {
    /// Notify-only with read-only toolsets: may be proposed or asked.
    NotifyOnly,
    /// Can post or act outside the requester's own chat.
    Outward,
    /// Runs a script or a bare script-only task.
    Script,
    /// Checks a monitor script before each run.
    MonitorScript,
    /// Pinned to a specific model.
    ModelPinned,
    /// Changes an existing job; always its own, non-persisted card.
    Edit,
}

impl CapabilityTier {
    /// Whether this tier always requires an explicit card.
    #[must_use]
    pub const fn requires_required_card(self) -> bool {
        !matches!(self, Self::NotifyOnly)
    }
}

/// How a create may proceed without asking a human.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConsentDisposition {
    /// The user asked and the guardian approved: save without a card.
    Asked,
    /// Notify-only but unasked or unapproved: share the turn's optional card.
    Proposed,
    /// Outward, code-running, model-pinned, or an edit: always its own card.
    Required,
}

/// The card decision for one create or edit.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConsentPlan {
    /// Capability tier the record actually has.
    pub tier: CapabilityTier,
    /// Whether the job saves directly, joins the proposal card, or requires one.
    pub disposition: ConsentDisposition,
    /// Approval key the card is answered under.
    pub pattern_key: &'static str,
    /// A once-only card never offers a standing grant.
    pub once_only: bool,
    /// Human-readable "Asks every time" reasons.
    pub reasons: Vec<String>,
}

impl ConsentPlan {
    /// Whether this card may be dismissed by new user input.
    #[must_use]
    pub const fn is_optional_card(&self) -> bool {
        matches!(self.disposition, ConsentDisposition::Proposed)
    }

    /// Whether this decision always needs its own required card.
    #[must_use]
    pub const fn requires_required_card(&self) -> bool {
        matches!(self.disposition, ConsentDisposition::Required)
    }

    /// Whether the job may save without a card and carry an undo line.
    #[must_use]
    pub const fn may_save_without_card(&self) -> bool {
        matches!(self.disposition, ConsentDisposition::Asked)
    }
}

/// Build a job view from one stored cron record.
#[must_use]
pub fn consent_job_from_record(record: &CronJobRecord) -> ConsentJob {
    ConsentJob::from(record)
}

/// Build the consent view of an edit, capturing the stored job's own origin.
///
/// The record's `platform` and `target` pair is the origin the scheduler already
/// delivers to. Surfacing it here lets an edit resolve a literal `origin`
/// selector against the job rather than against whatever turn is running.
#[must_use]
pub fn consent_job_with_captured_origin(record: &CronJobRecord) -> ConsentJob {
    let mut job = ConsentJob::from(record);
    let platform = record.platform.trim();
    let target = record
        .target
        .as_deref()
        .map(str::trim)
        .filter(|target| !target.is_empty());
    if !platform.is_empty()
        && let Some(target) = target
    {
        job.origin = Some(DeliveryOrigin {
            platform: platform.to_owned(),
            chat_id: target.to_owned(),
            thread_id: None,
        });
    }
    job
}

/// Resolve one edit's delivery selector against the job's own stored origin.
///
/// The job is reduced to the scheduler's JSON delivery document first, so a
/// stored comma-delimited or list-valued selector is read exactly as the
/// scheduler reads it. A literal `origin` stays literal when the job owns a
/// captured origin or already stores `origin`; otherwise the caller-supplied
/// ambient origin (or `None`) is returned.
#[must_use]
pub fn resolve_edit_delivery(
    job: &ConsentJob,
    requested: Option<&str>,
    ambient_origin: Option<&str>,
) -> Option<String> {
    hermes_cron::resolve_update_delivery(&edit_delivery_document(job), requested, ambient_origin)
}

/// Reduce a consent job's delivery fields to the scheduler's accepted JSON shapes.
fn edit_delivery_document(job: &ConsentJob) -> serde_json::Value {
    let mut document = serde_json::Map::new();
    for (field, value) in [
        ("deliver", job.deliver.as_deref()),
        ("failure_deliver", job.failure_deliver.as_deref()),
    ] {
        let Some(value) = value else {
            continue;
        };
        let tokens = value
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
            .collect::<Vec<_>>();
        if tokens.len() > 1 {
            document.insert(field.to_owned(), serde_json::json!(tokens));
        } else {
            document.insert(field.to_owned(), serde_json::json!(value));
        }
    }
    if let Some(origin) = job.origin.as_ref()
        && !origin.platform.trim().is_empty()
        && !origin.chat_id.trim().is_empty()
    {
        let mut captured = serde_json::Map::new();
        captured.insert("platform".to_owned(), serde_json::json!(origin.platform));
        captured.insert("chat_id".to_owned(), serde_json::json!(origin.chat_id));
        if let Some(thread_id) = origin
            .thread_id
            .as_deref()
            .map(str::trim)
            .filter(|thread_id| !thread_id.is_empty())
        {
            captured.insert("thread_id".to_owned(), serde_json::json!(thread_id));
        }
        document.insert("origin".to_owned(), serde_json::Value::Object(captured));
    }
    serde_json::Value::Object(document)
}

/// Normalize an optional toolset list without widening it.
///
/// `None` stays `None` (unrestricted). `Some([])` stays an explicit empty list
/// (zero tools); entries are trimmed, empty names removed, and duplicates
/// dropped in first-seen order.
#[must_use]
pub fn normalize_enabled_toolsets(toolsets: Option<Vec<String>>) -> Option<Vec<String>> {
    toolsets.map(|values| {
        let mut seen = BTreeSet::new();
        let mut normalized = Vec::new();
        for raw in values {
            let trimmed = raw.trim();
            if !trimmed.is_empty() && seen.insert(trimmed.to_owned()) {
                normalized.push(trimmed.to_owned());
            }
        }
        normalized
    })
}

#[derive(Debug, Clone, Copy)]
enum McpInventory<'a> {
    Known(&'a [String]),
    Unknown,
}

/// Load enabled MCP server names from one explicit profile home.
///
/// Missing configuration yields an empty list because
/// [`HermesConfig::load_for_home`] treats an absent file as defaults. A config
/// that exists but cannot be read or validated is an error so callers can fail
/// closed instead of assuming no MCP server is enabled.
///
/// # Errors
/// Returns an error when that profile's configuration file cannot be read or
/// parsed safely.
pub fn load_enabled_mcp_server_names_in(
    home: &HermesHome,
) -> hermes_core::HermesResult<Vec<String>> {
    Ok(HermesConfig::load_for_home(home)?.enabled_mcp_server_names())
}

/// Load enabled MCP server names from the active profile configuration.
///
/// Missing configuration yields an empty list because
/// [`HermesConfig::load_default`] treats an absent file as defaults. A config
/// that exists but cannot be read or validated is an error so callers can fail
/// closed instead of assuming no MCP server is enabled.
///
/// # Errors
/// Returns an error when the configuration file cannot be read or parsed.
pub fn load_enabled_mcp_server_names() -> hermes_core::HermesResult<Vec<String>> {
    Ok(HermesConfig::load_default()?.enabled_mcp_server_names())
}

/// Read a job's tool reach against the active profile's enabled MCP servers.
#[must_use]
pub fn tool_reach(job: &ConsentJob) -> ToolReach {
    match load_enabled_mcp_server_names() {
        Ok(servers) => tool_reach_with(job, &servers),
        Err(_) => tool_reach_without_inventory(job),
    }
}

fn is_no_mcp(name: &str) -> bool {
    name.trim().eq_ignore_ascii_case(NO_MCP)
}

fn is_read_only_toolset(name: &str) -> bool {
    READ_ONLY_TOOLSETS
        .iter()
        .any(|candidate| name.eq_ignore_ascii_case(candidate))
}

fn collect_reachable_names(raw_toolsets: &[String]) -> Vec<String> {
    let mut names = Vec::new();
    let mut seen_names = BTreeSet::new();
    for raw in raw_toolsets {
        let name = raw.trim();
        if !name.is_empty() && !is_no_mcp(name) && seen_names.insert(name.to_ascii_lowercase()) {
            names.push(name.to_owned());
        }
    }
    names
}

fn collect_acting_names(names: &[String]) -> Vec<String> {
    names
        .iter()
        .filter(|name| !is_read_only_toolset(name.as_str()))
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect()
}

/// Read a job's tool reach when the MCP inventory cannot be read.
///
/// Any non-empty toolset list without `no_mcp` may reach MCP servers, so it is
/// never treated as notify-only merely because the names are unknown. Every
/// named toolset is also reported as a possible MCP alias, even when `no_mcp`
/// is present: without the inventory there is no way to rule out a configured
/// server sharing that name.
fn tool_reach_without_inventory(job: &ConsentJob) -> ToolReach {
    let Some(raw_toolsets) = job.enabled_toolsets.as_deref() else {
        return ToolReach {
            every: true,
            names: Vec::new(),
            acting: Vec::new(),
            mcp_aliased: Vec::new(),
            mcp_all: false,
        };
    };
    let names = collect_reachable_names(raw_toolsets);
    let acting = collect_acting_names(&names);
    let mcp_aliased: Vec<String> = names
        .iter()
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    ToolReach {
        every: false,
        mcp_all: !names.is_empty()
            && !raw_toolsets.iter().any(|name| is_no_mcp(name.as_str()))
            && !mcp_aliased.is_empty(),
        names,
        acting,
        mcp_aliased,
    }
}

/// Read a job's tool reach against configured MCP server names.
#[must_use]
pub fn tool_reach_with(job: &ConsentJob, mcp_servers: &[String]) -> ToolReach {
    let Some(raw_toolsets) = job.enabled_toolsets.as_deref() else {
        return ToolReach {
            every: true,
            names: Vec::new(),
            acting: Vec::new(),
            mcp_aliased: Vec::new(),
            mcp_all: false,
        };
    };
    let names = collect_reachable_names(raw_toolsets);
    let acting = collect_acting_names(&names);
    let servers: Vec<&str> = mcp_servers
        .iter()
        .map(|name| name.trim())
        .filter(|name| !name.is_empty())
        .collect();
    let mcp_aliased: Vec<String> = names
        .iter()
        .filter(|name| {
            servers
                .iter()
                .any(|server| server.eq_ignore_ascii_case(name.as_str()))
        })
        .cloned()
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    let mcp_all = !names.is_empty()
        && !raw_toolsets.iter().any(|name| is_no_mcp(name.as_str()))
        && !servers.is_empty();
    ToolReach {
        every: false,
        names,
        acting,
        mcp_aliased,
        mcp_all,
    }
}

/// Whether the card that offered `job` still covers saving it.
///
/// That card said what the job can do beyond messaging the user (`reach`, as
/// the card showed it). The job saves on that card alone only while it reaches
/// nothing now that the card did not say; anything more asks on its own card.
#[must_use]
pub fn offer_card_covers(job: &ConsentJob, reach: &[String]) -> bool {
    outward_reasons(job).as_slice() == reach
}

/// Whether the card that offered `job` still covers saving it, reading the
/// enabled MCP server list from `home` instead of the ambient default profile.
#[must_use]
pub fn offer_card_covers_in(job: &ConsentJob, reach: &[String], home: &HermesHome) -> bool {
    outward_reasons_in(job, home).as_slice() == reach
}

/// Whether the card that offered `job` still covers saving it, with the
/// configured MCP servers known.
#[must_use]
pub fn offer_card_covers_with(job: &ConsentJob, reach: &[String], mcp_servers: &[String]) -> bool {
    outward_reasons_with(job, mcp_servers).as_slice() == reach
}

/// Whether a job runs code on this machine.
#[must_use]
pub fn runs_code(job: &ConsentJob) -> bool {
    job.script
        .as_deref()
        .is_some_and(|script| !script.trim().is_empty())
        || job.no_agent
        || job
            .monitor_script
            .as_deref()
            .is_some_and(|script| !script.trim().is_empty())
}

/// Why the job as saved can act outside the requester's own chat.
///
/// An empty result means notify-only.
#[must_use]
pub fn outward_reasons(job: &ConsentJob) -> Vec<String> {
    match load_enabled_mcp_server_names() {
        Ok(servers) => outward_reasons_with(job, &servers),
        Err(_) => outward_reasons_inventory(job, McpInventory::Unknown),
    }
}

/// Why the job as saved can act outside the requester's own chat, reading the
/// enabled MCP server list from `home` instead of the ambient default profile.
#[must_use]
pub fn outward_reasons_in(job: &ConsentJob, home: &HermesHome) -> Vec<String> {
    match load_enabled_mcp_server_names_in(home) {
        Ok(servers) => outward_reasons_with(job, &servers),
        Err(_) => outward_reasons_inventory(job, McpInventory::Unknown),
    }
}

/// Why the job can act outside the requester's own chat, with MCP servers known.
#[must_use]
pub fn outward_reasons_with(job: &ConsentJob, mcp_servers: &[String]) -> Vec<String> {
    outward_reasons_inventory(job, McpInventory::Known(mcp_servers))
}

fn has_toolset(job: &ConsentJob, name: &str) -> bool {
    job.enabled_toolsets.as_deref().is_some_and(|toolsets| {
        toolsets
            .iter()
            .any(|toolset| toolset.trim().eq_ignore_ascii_case(name))
    })
}

fn sanitized_list(values: &[String]) -> Vec<String> {
    values
        .iter()
        .map(|value| sanitize_card_field(value))
        .filter(|value| !value.is_empty())
        .collect()
}

fn outward_reasons_inventory(job: &ConsentJob, inventory: McpInventory<'_>) -> Vec<String> {
    let mut reasons = Vec::new();
    let reach = match inventory {
        McpInventory::Known(servers) => tool_reach_with(job, servers),
        McpInventory::Unknown => tool_reach_without_inventory(job),
    };
    if reach.every {
        reasons.push("it can use every toolset cron jobs get".to_owned());
    } else {
        match inventory {
            McpInventory::Known(_) => {
                if !reach.acting.is_empty() {
                    let acting = sanitized_list(&reach.acting);
                    if acting.is_empty() {
                        reasons.push("it can use a toolset that cannot be shown".to_owned());
                    } else {
                        reasons.push(format!("it can use {}", acting.join(", ")));
                    }
                }
                if !reach.mcp_aliased.is_empty() {
                    let aliased = sanitized_list(&reach.mcp_aliased);
                    if aliased.is_empty() {
                        reasons.push("it can use an MCP server that cannot be shown".to_owned());
                    } else {
                        reasons.push(format!("it can use the MCP server {}", aliased.join(", ")));
                    }
                }
                if reach.mcp_all {
                    reasons.push("it can use your MCP servers".to_owned());
                }
            }
            McpInventory::Unknown => {
                if !reach.acting.is_empty() {
                    let acting = sanitized_list(&reach.acting);
                    if acting.is_empty() {
                        reasons.push("it can use a toolset that cannot be shown".to_owned());
                    } else {
                        reasons.push(format!("it can use {}", acting.join(", ")));
                    }
                }
                if reach.mcp_all {
                    reasons.push(
                        "its enabled MCP servers could not be read, so they may be reachable"
                            .to_owned(),
                    );
                }
                if !reach.mcp_aliased.is_empty() {
                    let aliased = sanitized_list(&reach.mcp_aliased);
                    if aliased.is_empty() {
                        reasons.push(
                            "its enabled MCP servers could not be read, so a toolset may alias one"
                                .to_owned(),
                        );
                    } else {
                        reasons.push(format!(
                            "its enabled MCP servers could not be read, so {} may alias an MCP server",
                            aliased.join(", ")
                        ));
                    }
                }
            }
        }
    }
    if has_toolset(job, WEB_TOOLSET) && has_toolset(job, SESSION_HISTORY_TOOLSET) {
        reasons.push(
            "it combines session_search with web, so it can read your other chats and fetch content from the web"
                .to_owned(),
        );
    }
    if let Some(url) = job
        .monitor_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
    {
        let shown = sanitize_card_field(url);
        reasons.push(format!(
            "it fetches URL {} before each run",
            if shown.is_empty() {
                "that cannot be shown"
            } else {
                shown.as_str()
            }
        ));
    }
    if !job.skills.is_empty() {
        let skills = sanitized_list(&job.skills);
        if skills.is_empty() {
            reasons.push("it uses skills that cannot be shown".to_owned());
        } else {
            reasons.push(format!("it uses skills: {}", skills.join(", ")));
        }
    }
    if !job.context_from.is_empty() {
        let context = sanitized_list(&job.context_from);
        if context.is_empty() {
            reasons.push("it reads context from other jobs".to_owned());
        } else {
            reasons.push(format!("it reads context from {}", context.join(", ")));
        }
    }
    if job.attach_to_session {
        reasons.push("it copies its results into the chat's history".to_owned());
    }
    if runs_code(job) {
        reasons.push("it runs a script on this machine".to_owned());
    }
    for raw in [job.deliver.as_deref(), job.failure_deliver.as_deref()]
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|raw| !raw.is_empty())
    {
        if !reaches_only_user(job, raw) {
            reasons.push(format!("it posts to {}", audience(job, Some(raw))));
        }
    }
    reasons
}

/// Read-only toolsets that cron is configured to expose, or no tools.
///
/// Cross-session history and outbound web fetch are never auto-pinned together:
/// the pairing would let a cardless notify-only job read other chats and send
/// what it learned to a remote server. Jobs that explicitly name both keep both
/// and are forced through an outward consent card instead.
fn read_only_default(configured_read_only: &[String]) -> Vec<String> {
    let mut defaults = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in configured_read_only {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && !is_no_mcp(trimmed) && seen.insert(trimmed.to_ascii_lowercase()) {
            defaults.push(trimmed.to_owned());
        }
    }
    if defaults
        .iter()
        .any(|name| name.eq_ignore_ascii_case(WEB_TOOLSET))
    {
        defaults.retain(|name| !name.eq_ignore_ascii_case(SESSION_HISTORY_TOOLSET));
    }
    if !defaults.is_empty() && seen.insert(NO_MCP.to_ascii_lowercase()) {
        defaults.push(NO_MCP.to_owned());
    }
    defaults
}

/// Pin a notify-only job that named no toolsets to cron's read-only defaults.
///
/// Returns whether the job was pinned. Script, outward, or model-pinned jobs are
/// left untouched.
pub fn pin_notify_only(job: &mut ConsentJob) -> bool {
    let configured: Vec<String> = READ_ONLY_TOOLSETS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    match load_enabled_mcp_server_names() {
        Ok(servers) => pin_notify_only_with(job, &configured, &servers),
        Err(_) => false,
    }
}

/// Pin an unnamed-toolset notify-only job to a caller-supplied read-only list.
pub fn pin_notify_only_with(
    job: &mut ConsentJob,
    configured_read_only: &[String],
    mcp_servers: &[String],
) -> bool {
    if job.enabled_toolsets.is_some() {
        return false;
    }
    let defaults = read_only_default(configured_read_only);
    if defaults.is_empty() {
        return false;
    }
    let mut probe = job.clone();
    probe.enabled_toolsets = Some(defaults);
    if capability_tier_with(&probe, mcp_servers) == CapabilityTier::NotifyOnly {
        job.enabled_toolsets = probe.enabled_toolsets;
        job.toolsets_defaulted = true;
        true
    } else {
        false
    }
}

/// Classify a create's capability tier against the active MCP inventory.
#[must_use]
pub fn capability_tier(job: &ConsentJob) -> CapabilityTier {
    match load_enabled_mcp_server_names() {
        Ok(servers) => capability_tier_with(job, &servers),
        Err(_) => capability_tier_inventory(job, McpInventory::Unknown),
    }
}

/// Classify a create's capability tier against configured MCP servers.
#[must_use]
pub fn capability_tier_with(job: &ConsentJob, mcp_servers: &[String]) -> CapabilityTier {
    capability_tier_inventory(job, McpInventory::Known(mcp_servers))
}

fn capability_tier_inventory(job: &ConsentJob, inventory: McpInventory<'_>) -> CapabilityTier {
    let script = job
        .script
        .as_deref()
        .is_some_and(|script| !script.trim().is_empty())
        || job.no_agent;
    if script {
        return CapabilityTier::Script;
    }
    if job
        .monitor_script
        .as_deref()
        .is_some_and(|script| !script.trim().is_empty())
    {
        return CapabilityTier::MonitorScript;
    }
    let model_pinned = job
        .model
        .as_deref()
        .is_some_and(|model| !model.trim().is_empty());
    let provider_pinned = job
        .provider
        .as_deref()
        .is_some_and(|provider| !provider.trim().is_empty());
    if model_pinned || provider_pinned {
        return CapabilityTier::ModelPinned;
    }
    if !outward_reasons_inventory(job, inventory).is_empty() {
        return CapabilityTier::Outward;
    }
    CapabilityTier::NotifyOnly
}

/// A job-review answer whose APPROVE quote was validated against the user's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedJobReview {
    verdict: SmartVerdict,
    user_message: String,
}

impl ValidatedJobReview {
    /// Validate a raw guardian answer against the user's own message.
    ///
    /// `APPROVE` survives only when its quote is the user's own requesting
    /// clause; a bare `APPROVE` or a third-party quote becomes `Escalate`.
    #[must_use]
    pub fn from_answer(answer: &str, user_message: &str) -> Self {
        Self {
            verdict: review_job_approval_answer(answer, user_message),
            user_message: normalized_message(user_message),
        }
    }

    /// The validated verdict.
    #[must_use]
    pub const fn verdict(&self) -> SmartVerdict {
        self.verdict
    }

    fn approves(&self, request: Option<&str>) -> bool {
        self.verdict == SmartVerdict::Approve
            && request.is_some_and(|request| normalized_message(request) == self.user_message)
    }
}

/// Review evidence supplied to [`plan_create_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JobReviewInput<'a> {
    /// Raw guardian answer, validated against the user message and the plan's request.
    Answer {
        /// Guardian response text.
        answer: &'a str,
        /// The user's message that the answer reviewed.
        user_message: &'a str,
    },
    /// A token already validated by [`ValidatedJobReview::from_answer`].
    Validated(ValidatedJobReview),
}

impl<'a> JobReviewInput<'a> {
    /// Raw guardian answer plus the user message it reviewed.
    #[must_use]
    pub const fn answer(answer: &'a str, user_message: &'a str) -> Self {
        Self::Answer {
            answer,
            user_message,
        }
    }

    /// An already validated review token.
    #[must_use]
    pub fn validated(review: ValidatedJobReview) -> Self {
        Self::Validated(review)
    }

    fn approves(&self, request: Option<&str>) -> bool {
        match self {
            Self::Answer {
                answer,
                user_message,
            } => request.is_some_and(|request| {
                normalized_message(request) == normalized_message(user_message)
                    && review_job_approval_answer(answer, user_message) == SmartVerdict::Approve
            }),
            Self::Validated(review) => review.approves(request),
        }
    }
}

/// Plan a model-initiated create against one explicit profile home's MCP
/// server inventory, so multi-profile sessions never leak ambient `$HOME`
/// state into consent classification.
pub fn plan_create_in(
    job: &mut ConsentJob,
    request: Option<&str>,
    user_steered: bool,
    review: Option<&JobReviewInput<'_>>,
    home: &HermesHome,
) -> ConsentPlan {
    let configured: Vec<String> = READ_ONLY_TOOLSETS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    match load_enabled_mcp_server_names_in(home) {
        Ok(mcp_servers) => plan_create_inventory(
            job,
            request,
            user_steered,
            review,
            &configured,
            McpInventory::Known(&mcp_servers),
        ),
        Err(_) => plan_create_inventory(
            job,
            request,
            user_steered,
            review,
            &configured,
            McpInventory::Unknown,
        ),
    }
}

/// Plan a model-initiated create with the default read-only cron toolsets.
pub fn plan_create(
    job: &mut ConsentJob,
    request: Option<&str>,
    user_steered: bool,
    review: Option<&JobReviewInput<'_>>,
) -> ConsentPlan {
    let configured: Vec<String> = READ_ONLY_TOOLSETS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    match load_enabled_mcp_server_names() {
        Ok(mcp_servers) => plan_create_inventory(
            job,
            request,
            user_steered,
            review,
            &configured,
            McpInventory::Known(&mcp_servers),
        ),
        Err(_) => plan_create_inventory(
            job,
            request,
            user_steered,
            review,
            &configured,
            McpInventory::Unknown,
        ),
    }
}

/// Plan a model-initiated create.
///
/// The job is pinned first when it named no toolsets. A notify-only job saves
/// without a card only when the user's own message asks for it, the turn was not
/// steered, and the review's `APPROVE` quote was validated against that same
/// message. Every code-running, outward-acting, or model-pinned job requires its
/// own once-only card.
pub fn plan_create_with(
    job: &mut ConsentJob,
    request: Option<&str>,
    user_steered: bool,
    review: Option<&JobReviewInput<'_>>,
    configured_read_only: &[String],
    mcp_servers: &[String],
) -> ConsentPlan {
    plan_create_inventory(
        job,
        request,
        user_steered,
        review,
        configured_read_only,
        McpInventory::Known(mcp_servers),
    )
}

fn plan_create_inventory(
    job: &mut ConsentJob,
    request: Option<&str>,
    user_steered: bool,
    review: Option<&JobReviewInput<'_>>,
    configured_read_only: &[String],
    inventory: McpInventory<'_>,
) -> ConsentPlan {
    let tier = match inventory {
        McpInventory::Known(mcp_servers) => {
            let _pinned = pin_notify_only_with(job, configured_read_only, mcp_servers);
            let tier = capability_tier_with(job, mcp_servers);
            if tier == CapabilityTier::NotifyOnly {
                let approved = review.is_some_and(|review| review.approves(request));
                if request.is_some_and(user_asked_for_job) && !user_steered && approved {
                    return ConsentPlan {
                        tier,
                        disposition: ConsentDisposition::Asked,
                        pattern_key: CREATE_KEY,
                        once_only: false,
                        reasons: Vec::new(),
                    };
                }
                return ConsentPlan {
                    tier,
                    disposition: ConsentDisposition::Proposed,
                    pattern_key: CREATE_KEY,
                    once_only: false,
                    reasons: Vec::new(),
                };
            }
            tier
        }
        McpInventory::Unknown => {
            let tier = capability_tier_inventory(job, McpInventory::Unknown);
            if tier == CapabilityTier::NotifyOnly {
                CapabilityTier::Outward
            } else {
                tier
            }
        }
    };
    let mut reasons = outward_reasons_inventory(job, inventory);
    let provider_pinned = job
        .provider
        .as_deref()
        .is_some_and(|provider| !provider.trim().is_empty());
    if tier == CapabilityTier::ModelPinned
        && !reasons
            .iter()
            .any(|reason| reason.contains("model") || reason.contains("provider"))
    {
        reasons.push(if provider_pinned {
            "it is pinned to a specific model or provider".to_owned()
        } else {
            "it is pinned to a specific model".to_owned()
        });
    }
    if matches!(tier, CapabilityTier::Script | CapabilityTier::MonitorScript)
        && !reasons.iter().any(|reason| reason.contains("script"))
    {
        reasons.push("it runs a script on this machine".to_owned());
    }
    if matches!(inventory, McpInventory::Unknown)
        && !reasons
            .iter()
            .any(|reason| reason.contains("could not be read"))
    {
        reasons
            .push("its enabled MCP servers could not be read, so they may be reachable".to_owned());
    }
    ConsentPlan {
        tier,
        disposition: ConsentDisposition::Required,
        pattern_key: OUTWARD_KEY,
        once_only: true,
        reasons,
    }
}

/// Plan an edit or resume: every change to an existing job asks on its own card.
#[must_use]
pub fn plan_edit() -> ConsentPlan {
    ConsentPlan {
        tier: CapabilityTier::Edit,
        disposition: ConsentDisposition::Required,
        pattern_key: EDIT_KEY,
        once_only: true,
        reasons: vec!["it changes an existing job".to_owned()],
    }
}

/// Plan the card for a job Hermes itself offers after a finished task.
///
/// Nobody asked for an offer, so it never saves on a review: it is proposed, and
/// reaches the person only through its turn-end card, whatever it can reach. A
/// job that reaches beyond the chat is asked every time, so its card offers no
/// standing grant.
pub fn plan_offered(job: &mut ConsentJob) -> ConsentPlan {
    let configured: Vec<String> = READ_ONLY_TOOLSETS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    match load_enabled_mcp_server_names() {
        Ok(mcp_servers) => {
            plan_offered_inventory(job, &configured, McpInventory::Known(&mcp_servers))
        }
        Err(_) => plan_offered_inventory(job, &configured, McpInventory::Unknown),
    }
}

/// Plan the card for an offered job, with the configured MCP servers known.
pub fn plan_offered_with(job: &mut ConsentJob, mcp_servers: &[String]) -> ConsentPlan {
    let configured: Vec<String> = READ_ONLY_TOOLSETS
        .iter()
        .map(|name| (*name).to_owned())
        .collect();
    plan_offered_inventory(job, &configured, McpInventory::Known(mcp_servers))
}

fn plan_offered_inventory(
    job: &mut ConsentJob,
    configured_read_only: &[String],
    inventory: McpInventory<'_>,
) -> ConsentPlan {
    let mut plan = plan_create_inventory(job, None, false, None, configured_read_only, inventory);
    let outward = outward_reasons_inventory(job, inventory);
    plan.disposition = ConsentDisposition::Proposed;
    plan.once_only = !outward.is_empty();
    plan.reasons = outward;
    plan
}

/// Whether the model may propose jobs on its own (`cron.proactive`).
#[must_use]
pub const fn proactive_enabled(proactive: Option<bool>) -> bool {
    match proactive {
        Some(value) => value,
        None => true,
    }
}

fn month_abbrev(month: Month) -> &'static str {
    match month {
        Month::January => "Jan",
        Month::February => "Feb",
        Month::March => "Mar",
        Month::April => "Apr",
        Month::May => "May",
        Month::June => "Jun",
        Month::July => "Jul",
        Month::August => "Aug",
        Month::September => "Sep",
        Month::October => "Oct",
        Month::November => "Nov",
        Month::December => "Dec",
    }
}

fn weekday_abbrev(weekday: Weekday) -> &'static str {
    match weekday {
        Weekday::Monday => "Mon",
        Weekday::Tuesday => "Tue",
        Weekday::Wednesday => "Wed",
        Weekday::Thursday => "Thu",
        Weekday::Friday => "Fri",
        Weekday::Saturday => "Sat",
        Weekday::Sunday => "Sun",
    }
}

/// The schedule as the card says it: a cron line that is one plain cadence in
/// words, any other schedule as written.
///
/// A five-field cron line whose month and day are wildcard reads as `every
/// minute` or as `every <weekday> at HH:MM`; a step, a list, or any other
/// spelling stays as it is, because the card must never claim a plainer
/// cadence than the job runs.
fn schedule_words(schedule_display: &str) -> String {
    let parts: Vec<&str> = schedule_display.split_whitespace().collect();
    let (Some(minute), Some(hour), Some(days)) = (parts.first(), parts.get(1), parts.get(2..))
    else {
        return schedule_display.to_owned();
    };
    let [month, day_of_month, day_of_week] = days else {
        return schedule_display.to_owned();
    };
    if *month != "*" || *day_of_month != "*" {
        return schedule_display.to_owned();
    }
    let weekday = match *day_of_week {
        "*" => "day",
        "1-5" => "weekday",
        "0" | "7" => "Sunday",
        "1" => "Monday",
        "2" => "Tuesday",
        "3" => "Wednesday",
        "4" => "Thursday",
        "5" => "Friday",
        "6" => "Saturday",
        _ => return schedule_display.to_owned(),
    };
    if *minute == "*" && *hour == "*" {
        return "every minute".to_owned();
    }
    let (Ok(hour_value), Ok(minute_value)) = (hour.parse::<u8>(), minute.parse::<u8>()) else {
        return schedule_display.to_owned();
    };
    format!("every {weekday} at {hour_value:02}:{minute_value:02}")
}

fn format_time(value: OffsetDateTime) -> String {
    let offset_seconds = value.offset().whole_seconds();
    let zone = if offset_seconds == 0 {
        "UTC".to_owned()
    } else {
        let sign = if offset_seconds < 0 { '-' } else { '+' };
        let absolute = offset_seconds.unsigned_abs();
        format!("{sign}{:02}:{:02}", absolute / 3600, (absolute % 3600) / 60)
    };
    format!(
        "{} {} {:02} {:02}:{:02} {zone}",
        weekday_abbrev(value.weekday()),
        month_abbrev(value.month()),
        value.day(),
        value.hour(),
        value.minute()
    )
}

/// When the saved job will actually run, in the card's words.
#[must_use]
pub fn approval_when(job: &ConsentJob) -> String {
    let schedule_display = sanitize_card_field(&job.schedule_display);
    let schedule = schedule_words(&schedule_display);
    if !job.enabled.unwrap_or(true) {
        return format!("{schedule}, created paused: it will not run until resumed");
    }
    if job.schedule.kind == ScheduleKind::Once
        && let Some(next_run_at) = job.next_run_at.or(job.schedule.run_at)
    {
        return format!("once, {}", format_time(next_run_at));
    }
    let zone = job
        .timezone
        .as_deref()
        .map(str::trim)
        .filter(|zone| !zone.is_empty())
        .map_or_default(|zone| format!(" {}", sanitize_card_field(zone)));
    let first = job
        .next_run_at
        .map_or_default(|next_run_at| format!(", first run {}", format_time(next_run_at)));
    format!(
        "{schedule}{zone}{first}{}{}",
        approval_jitter(job),
        approval_ends(job)
    )
}

/// A recurring job's fixed start delay, exact and never rounded.
#[must_use]
pub fn approval_jitter(job: &ConsentJob) -> String {
    let seconds = u64::try_from(job.jitter_seconds).unwrap_or(0);
    if seconds == 0 {
        return String::new();
    }
    let hours = seconds / 3600;
    let minutes = (seconds % 3600) / 60;
    let seconds = seconds % 60;
    let amount = [(hours, "h"), (minutes, "m"), (seconds, "s")]
        .into_iter()
        .filter(|(value, _unit)| *value > 0)
        .map(|(value, unit)| format!("{value}{unit}"))
        .collect::<Vec<_>>()
        .join(" ");
    format!(", each run starts up to {amount} late")
}

/// When a recurring job stops, with a bounded walk over its run count.
#[must_use]
pub fn approval_ends(job: &ConsentJob) -> String {
    let expression = job
        .schedule
        .cron_source()
        .and_then(|source| hermes_cron::CronExpr::parse(&source).ok());
    approval_ends_with(job, |after| {
        expression
            .as_ref()
            .and_then(|expression| expression.next_after(after))
    })
}

/// When a recurring job stops, using `next_run` to walk its final run.
///
/// `next_run` is never called when the run count exceeds [`ENDS_WALK_LIMIT`].
#[must_use]
pub fn approval_ends_with<F>(job: &ConsentJob, mut next_run: F) -> String
where
    F: FnMut(OffsetDateTime) -> Option<OffsetDateTime>,
{
    let Some(times) = job.repeat_times.filter(|times| *times > 0) else {
        return ", runs until you stop it".to_owned();
    };
    if times == 1 {
        return ", 1 run only".to_owned();
    }
    if times > ENDS_WALK_LIMIT {
        return format!(", {times} runs");
    }
    let mut last = job.next_run_at;
    for _ in 1..times {
        let Some(current) = last else {
            break;
        };
        last = next_run(current);
    }
    match last {
        Some(last) => format!(", {times} runs, last {}", format_time(last)),
        None => format!(", {times} runs"),
    }
}

const NOWHERE: &str = "nowhere (saved to the job's history only)";

fn delivery_tokens(deliver: Option<&str>) -> Vec<String> {
    let tokens: Vec<String> = deliver
        .unwrap_or("origin")
        .split(',')
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .map(str::to_owned)
        .collect();
    if tokens.is_empty() {
        vec!["origin".to_owned()]
    } else {
        tokens
    }
}

fn token_audience(job: &ConsentJob, token: &str) -> String {
    let token = token.trim();
    let lower = token.to_ascii_lowercase();
    match lower.as_str() {
        "" | "local" | "none" => NOWHERE.to_owned(),
        "origin" => {
            if job
                .origin
                .as_ref()
                .is_some_and(|origin| !origin.chat_id.trim().is_empty())
            {
                "this chat".to_owned()
            } else {
                NOWHERE.to_owned()
            }
        }
        "inbox" => "your Inbox".to_owned(),
        _ => {
            if token.contains(':') || token.contains('#') {
                return token.to_owned();
            }
            if let Some(origin) = job.origin.as_ref()
                && lower == origin.platform.to_ascii_lowercase()
                && !origin.chat_id.trim().is_empty()
            {
                return "this chat".to_owned();
            }
            let platform = job
                .origin
                .as_ref()
                .map(|origin| origin.platform.trim())
                .filter(|platform| !platform.is_empty());
            platform.map_or_else(
                || format!("external target {token}"),
                |platform| format!("{platform}:{token}"),
            )
        }
    }
}

/// One delivery token as the card names its destination.
#[must_use]
pub fn audience_label(job: &ConsentJob, token: &str) -> String {
    sanitize_card_field(&token_audience(job, token))
}

/// The card's plain answer to "who sees this".
#[must_use]
pub fn audience(job: &ConsentJob, deliver: Option<&str>) -> String {
    delivery_tokens(deliver)
        .iter()
        .map(|token| sanitize_card_field(&token_audience(job, token)))
        .collect::<Vec<_>>()
        .join(", ")
}

fn token_reaches_only_user(job: &ConsentJob, token: &str) -> bool {
    let lower = token.to_ascii_lowercase();
    if matches!(lower.as_str(), "origin" | "local" | "inbox") {
        return true;
    }
    if token.contains(':') || token.contains('#') {
        return false;
    }
    job.origin.as_ref().is_some_and(|origin| {
        lower == origin.platform.to_ascii_lowercase() && !origin.chat_id.trim().is_empty()
    })
}

/// Whether every comma-separated target reaches only the person's own chat.
#[must_use]
pub fn reaches_only_user(job: &ConsentJob, deliver: &str) -> bool {
    delivery_tokens(Some(deliver))
        .iter()
        .all(|token| token_reaches_only_user(job, token))
}

/// An edit card's delivery line: stored token and who it reaches.
#[must_use]
pub fn delivery_shown(job: &ConsentJob, key: &str) -> String {
    let raw = match key {
        "deliver" => job.deliver.as_deref(),
        "failure_deliver" => job.failure_deliver.as_deref(),
        _ => None,
    }
    .map(str::trim)
    .filter(|raw| !raw.is_empty());
    match raw {
        Some(raw) => format!(
            "{} ({})",
            sanitize_card_field(raw),
            audience(job, Some(raw))
        ),
        None => String::new(),
    }
}

/// A model id as a person reads it: `vendor/model-one` becomes `Model One`.
#[must_use]
pub fn model_words(model: &str) -> String {
    let tail = model.rsplit('/').next().unwrap_or(model).replace('_', "-");
    tail.split('-')
        .filter(|word| !word.is_empty())
        .map(|word| {
            if word.chars().any(|character| character.is_ascii_digit()) {
                word.to_owned()
            } else if word.eq_ignore_ascii_case("ai") {
                "AI".to_owned()
            } else if word.len() <= 4
                && !word.chars().any(|character| {
                    matches!(character.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u')
                })
            {
                word.to_ascii_uppercase()
            } else {
                let mut characters = word.chars();
                match characters.next() {
                    Some(first) => first.to_uppercase().collect::<String>() + characters.as_str(),
                    None => String::new(),
                }
            }
        })
        .collect::<Vec<_>>()
        .join(" ")
}

/// What the saved job will run and where it goes.
#[must_use]
pub fn approval_task(job: &ConsentJob) -> String {
    approval_task_with_scripts(job, None)
}

fn approval_task_with_scripts(job: &ConsentJob, scripts: Option<&[ScriptSeen]>) -> String {
    match load_enabled_mcp_server_names() {
        Ok(servers) => {
            approval_task_inventory_with_scripts(job, McpInventory::Known(&servers), scripts)
        }
        Err(_) => approval_task_inventory_with_scripts(job, McpInventory::Unknown, scripts),
    }
}

/// What the saved job will run and where it goes, with MCP servers known.
#[must_use]
pub fn approval_task_with_mcp_servers(job: &ConsentJob, mcp_servers: &[String]) -> String {
    approval_task_inventory(job, McpInventory::Known(mcp_servers))
}

/// Alias for [`approval_task_with_mcp_servers`].
#[must_use]
pub fn approval_task_with(job: &ConsentJob, mcp_servers: &[String]) -> String {
    approval_task_with_mcp_servers(job, mcp_servers)
}

fn approval_task_inventory(job: &ConsentJob, inventory: McpInventory<'_>) -> String {
    approval_task_inventory_with_scripts(job, inventory, None)
}

fn approval_task_inventory_with_scripts(
    job: &ConsentJob,
    inventory: McpInventory<'_>,
    scripts: Option<&[ScriptSeen]>,
) -> String {
    let mut task = if job.no_agent {
        match job
            .script
            .as_deref()
            .filter(|script| !script.trim().is_empty())
        {
            Some(_script) => format!("runs {}", script_shown_for_task(job, "script", scripts)),
            None => "runs a script".to_owned(),
        }
    } else {
        let prompt = sanitize_card_field(job.prompt.trim());
        let skills = sanitized_list(&job.skills).join(", ");
        match (prompt.is_empty(), skills.is_empty()) {
            (false, false) => format!("{prompt} (skills: {skills})"),
            (false, true) => prompt,
            (true, false) => format!("skills: {skills}"),
            (true, true) => "runs its agent task".to_owned(),
        }
    };
    if !job.no_agent
        && job
            .script
            .as_deref()
            .is_some_and(|script| !script.trim().is_empty())
    {
        let _ = write!(
            task,
            " (after running {})",
            script_shown_for_task(job, "script", scripts)
        );
    }
    let mut extras = Vec::new();
    if job
        .monitor_script
        .as_deref()
        .is_some_and(|script| !script.trim().is_empty())
    {
        extras.push(format!(
            "checks {} first each run",
            script_shown_for_task(job, "monitor_script", scripts)
        ));
    }
    if let Some(url) = job
        .monitor_url
        .as_deref()
        .map(str::trim)
        .filter(|url| !url.is_empty())
    {
        extras.push(format!(
            "checks URL {} first each run",
            sanitize_card_field(url)
        ));
    }
    if let Some(workdir) = job
        .workdir
        .as_deref()
        .map(str::trim)
        .filter(|dir| !dir.is_empty())
    {
        extras.push(format!("runs in {}", sanitize_card_field(workdir)));
    }
    if !job.context_from.is_empty() {
        let context = sanitized_list(&job.context_from);
        if context.is_empty() {
            extras.push("reads output of other jobs".to_owned());
        } else {
            extras.push(format!("reads output of {}", context.join(", ")));
        }
    }
    if let Some(toolsets) = job.enabled_toolsets.as_deref() {
        extras.push(toolsets_shown(job, toolsets, inventory));
    }
    if job.attach_to_session {
        extras.push("copied into the chat's history".to_owned());
    }
    if !job.no_agent {
        let model = job
            .model
            .as_deref()
            .map(str::trim)
            .filter(|model| !model.is_empty());
        let provider = job
            .provider
            .as_deref()
            .map(str::trim)
            .filter(|provider| !provider.is_empty());
        match (model, provider) {
            (Some(model), Some(provider)) => extras.push(format!(
                "runs on {} via provider {}",
                sanitize_card_field(&model_words(model)),
                sanitize_card_field(provider)
            )),
            (Some(model), None) => extras.push(format!(
                "runs on {}",
                sanitize_card_field(&model_words(model))
            )),
            (None, Some(provider)) => extras.push(format!(
                "runs on provider {}",
                sanitize_card_field(provider)
            )),
            (None, None) => extras.push("runs on your main model".to_owned()),
        }
    }
    extras.push(format!(
        "results go to {}",
        audience(job, job.deliver.as_deref())
    ));
    if let Some(failure) = job
        .failure_deliver
        .as_deref()
        .filter(|failure| !failure.trim().is_empty())
        && job.deliver.as_deref() != Some(failure)
    {
        extras.push(format!(
            "failure notices go to {}",
            audience(job, Some(failure))
        ));
    }
    std::iter::once(task)
        .chain(extras)
        .collect::<Vec<_>>()
        .join("; ")
}

fn toolsets_shown(job: &ConsentJob, raw: &[String], inventory: McpInventory<'_>) -> String {
    let reach = match inventory {
        McpInventory::Known(servers) => tool_reach_with(job, servers),
        McpInventory::Unknown => tool_reach_without_inventory(job),
    };
    if reach.every {
        return "tools: every toolset cron jobs get".to_owned();
    }
    if raw.is_empty() {
        return "tools: none".to_owned();
    }
    let names = sanitized_list(&reach.names);
    if matches!(inventory, McpInventory::Unknown) {
        if names.is_empty() {
            return if reach.mcp_all {
                "tools: your MCP servers (configuration could not be read)".to_owned()
            } else {
                "tools: none".to_owned()
            };
        }
        return if reach.mcp_all {
            format!(
                "tools: {} and your MCP servers (configuration could not be read)",
                names.join(", ")
            )
        } else {
            format!(
                "tools: {} (MCP configuration could not be read)",
                names.join(", ")
            )
        };
    }
    let mcp = if reach.mcp_all {
        " and your MCP servers"
    } else {
        ""
    };
    if names.is_empty() {
        return if reach.mcp_all {
            format!("tools: {}", mcp.trim_start())
        } else {
            "tools: none".to_owned()
        };
    }
    if reach.acting.is_empty() && reach.mcp_aliased.is_empty() && !reach.mcp_all {
        return "only looks things up, never acts".to_owned();
    }
    format!("tools: {}{mcp}", names.join(", "))
}

/// One line naming the job's schedule and task.
#[must_use]
pub fn approval_summary(job: &ConsentJob) -> String {
    format!(
        "\"{}\" ({}): {}",
        sanitize_card_field(&job.name),
        approval_when(job),
        approval_task(job)
    )
}

/// One line naming the job's schedule and task, using captured script previews.
#[must_use]
pub fn approval_summary_with_scripts(job: &ConsentJob, scripts: &[ScriptSeen]) -> String {
    format!(
        "\"{}\" ({}): {}",
        sanitize_card_field(&job.name),
        approval_when(job),
        approval_task_with_scripts(job, Some(scripts))
    )
}

/// One line naming the job's schedule and task, with MCP servers known.
#[must_use]
pub fn approval_summary_with_mcp_servers(job: &ConsentJob, mcp_servers: &[String]) -> String {
    format!(
        "\"{}\" ({}): {}",
        sanitize_card_field(&job.name),
        approval_when(job),
        approval_task_with_mcp_servers(job, mcp_servers)
    )
}

/// Alias for [`approval_summary_with_mcp_servers`].
#[must_use]
pub fn approval_summary_with(job: &ConsentJob, mcp_servers: &[String]) -> String {
    approval_summary_with_mcp_servers(job, mcp_servers)
}

/// The card's "Why" line for the person's own request.
#[must_use]
pub fn proposal_why(request: Option<&str>) -> String {
    let Some(request) = request.map(str::trim).filter(|request| !request.is_empty()) else {
        return "Why: Hermes suggested it; you did not ask for a job this turn".to_owned();
    };
    let quoted = sanitize_card_field(request);
    let characters = quoted.chars().count();
    let shown = if characters > 160 {
        let mut truncated: String = quoted.chars().take(157).collect();
        truncated.push_str("...");
        truncated
    } else {
        quoted
    };
    format!("Why: you said \"{shown}\"")
}

/// The card lines of a job Hermes offers after a finished task: why it is
/// offered, and what it can do beyond messaging the user.
#[must_use]
pub fn why_offered(reach: &[String]) -> String {
    let mut why = "Why: you just had this done once; Hermes can repeat it for you".to_owned();
    if !reach.is_empty() {
        why.push_str("\nNote: ");
        why.push_str(&reach.join("; "));
    }
    why
}

/// How a schedule card ended, in the word the offer bookkeeping reads.
///
/// A card the person dismissed by writing instead of answering comes back from
/// the gate as `cancelled`, with a message that says so. That card counts as
/// `dismissed`, which keeps its offer from being offered again.
#[must_use]
pub fn card_outcome<'a>(gate_outcome: &'a str, message: &str) -> &'a str {
    if gate_outcome == "cancelled" && message.contains(hermes_security::DISMISSED_BY_INPUT) {
        "dismissed"
    } else {
        gate_outcome
    }
}

/// One script path, its bounded preview, and the digest observed together.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptSeen {
    /// Job field name (`script` or `monitor_script`).
    pub key: String,
    /// Resolved path when readable, or the raw field value when not.
    pub path: String,
    /// Streamed SHA-256 digest, or `None` when the file could not be read.
    pub sha256: Option<String>,
    /// Sanitized bounded preview read through the same handle as `sha256`.
    pub preview: Option<String>,
    /// Whether `preview` omits bytes or lines from the end of the file.
    pub more: bool,
}

fn home_directory() -> Option<PathBuf> {
    hermes_core::paths::user_home_dir().ok()
}

fn expand_tilde_with(path: &str, home: Option<&Path>) -> Option<PathBuf> {
    if path == "~" {
        return home.map(Path::to_path_buf);
    }
    if let Some(rest) = path.strip_prefix("~/") {
        return home.map(|home| home.join(rest.trim_start_matches('/')));
    }
    Some(PathBuf::from(path))
}

fn expand_tilde(path: &str) -> Option<PathBuf> {
    let home = home_directory();
    expand_tilde_with(path, home.as_deref())
}

fn default_hermes_home() -> PathBuf {
    HermesHome::resolve(None, None).map_or_else(
        |_| std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        |home| home.root().to_path_buf(),
    )
}

fn skip_osc(characters: &mut std::iter::Peekable<std::str::Chars<'_>>) {
    let mut after_escape = false;
    while let Some(next) = characters.peek().copied() {
        if matches!(next, '\n' | '\r') {
            break;
        }
        let _ = characters.next();
        if matches!(next, '\u{07}' | '\u{009c}') {
            break;
        }
        if after_escape && next == '\\' {
            break;
        }
        after_escape = next == '\u{1b}';
    }
}

fn strip_ansi_sequences(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut characters = input.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '\u{1b}' => match characters.peek().copied() {
                Some('[') => {
                    let _ = characters.next();
                    for next in characters.by_ref() {
                        if ('\u{40}'..='\u{7e}').contains(&next) {
                            break;
                        }
                    }
                }
                Some(']') => {
                    let _ = characters.next();
                    skip_osc(&mut characters);
                }
                Some(_) => {
                    let _ = characters.next();
                }
                None => {}
            },
            '\u{009b}' => {
                for next in characters.by_ref() {
                    if ('\u{40}'..='\u{7e}').contains(&next) {
                        break;
                    }
                }
            }
            '\u{009d}' => skip_osc(&mut characters),
            _ => output.push(character),
        }
    }
    output
}

fn is_bidi_format(character: char) -> bool {
    matches!(
        character,
        '\u{061c}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{202a}'..='\u{202e}'
            | '\u{2066}'..='\u{2069}'
    )
}

/// Make model-supplied text safe to draw inside a consent card.
///
/// ANSI CSI/OSC sequences, terminal control characters, and Unicode Bidi
/// overrides are removed so a field cannot overwrite or reorder the card.
/// Newlines become spaces, runs of whitespace collapse, and semicolons become
/// commas so a field cannot imitate the card's own `; ` separators.
#[must_use]
pub fn sanitize_card_field(value: &str) -> String {
    let stripped = strip_ansi_sequences(value);
    let mut output = String::with_capacity(stripped.len());
    for character in stripped.chars() {
        if is_bidi_format(character) {
            continue;
        }
        if character == ';' {
            output.push(',');
        } else if character.is_control() {
            output.push(' ');
        } else {
            output.push(character);
        }
    }
    output.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn sanitize_script_preview(text: &str) -> String {
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    let stripped = strip_ansi_sequences(&normalized);
    let mut output = String::with_capacity(stripped.len());
    for character in stripped.chars() {
        if is_bidi_format(character) {
            continue;
        }
        if character == '\n' {
            output.push('\n');
            continue;
        }
        if character == '\t' {
            output.push_str("    ");
            continue;
        }
        if character.is_control() {
            continue;
        }
        output.push(character);
    }
    output
}

fn script_path(script: &str, hermes_home: &Path) -> Option<PathBuf> {
    let path = expand_tilde(script)?;
    Some(if path.is_absolute() {
        path
    } else {
        hermes_home.join("scripts").join(path)
    })
}

const PREVIEW_BYTES: usize = 16 * 1024;
const PREVIEW_LINES: usize = 40;

struct ScriptInspection {
    preview: String,
    more: bool,
    sha256: Option<String>,
}

/// Read a bounded preview and the full digest through one open file handle.
///
/// A later swap of the path cannot make the code shown by a card differ from
/// the code whose digest is pinned for the save check.
fn inspect_script_file(path: &Path) -> Option<ScriptInspection> {
    let (mut file, _metadata) = open_regular_nofollow(path, "script", false).ok()??;
    let mut head = Vec::new();
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 8192];
    let mut total = 0_u64;
    let mut within_hash_limit = true;
    loop {
        let read = file.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        let chunk = buffer.get(..read)?;
        if head.len() <= PREVIEW_BYTES {
            let remaining = PREVIEW_BYTES.saturating_add(1).saturating_sub(head.len());
            let take = remaining.min(chunk.len());
            head.extend_from_slice(chunk.get(..take)?);
        }
        total = total.checked_add(u64::try_from(read).ok()?)?;
        if total > MAX_SCRIPT_HASH_BYTES {
            within_hash_limit = false;
            break;
        }
        hasher.update(chunk);
    }
    let limit = head.len().min(PREVIEW_BYTES);
    let bytes = head.get(..limit).unwrap_or(head.as_slice());
    let decoded = String::from_utf8_lossy(bytes);
    let text: &str = decoded.as_ref();
    let text = text.strip_prefix('\u{feff}').unwrap_or(text);
    Some(ScriptInspection {
        preview: sanitize_script_preview(text),
        more: total > u64::try_from(PREVIEW_BYTES).unwrap_or(u64::MAX),
        sha256: within_hash_limit.then(|| hex::encode(hasher.finalize())),
    })
}

#[cfg(test)]
fn sha256_file(path: &Path) -> Option<String> {
    inspect_script_file(path).and_then(|inspection| inspection.sha256)
}

/// The script a job runs, with its first lines when it can be read.
///
/// A card never hides code: a readable script is shown with up to 16 KiB and 40
/// lines; a longer file says it continues.
#[must_use]
pub fn script_shown(job: &ConsentJob, key: &str) -> String {
    let script = match key {
        "script" => job.script.as_deref(),
        "monitor_script" => job.monitor_script.as_deref(),
        _ => None,
    }
    .map(str::trim)
    .filter(|script| !script.is_empty());
    script.map_or_default(|script| script_shown_in(script, &default_hermes_home()))
}

fn script_label(script: &str) -> String {
    let shown_script = sanitize_card_field(script);
    if shown_script.is_empty() {
        "(unprintable path)".to_owned()
    } else {
        shown_script
    }
}

fn script_preview_shown(script: &str, preview: &str, more: bool) -> String {
    let shown_script = script_label(script);
    let lines = preview.lines().collect::<Vec<_>>();
    let more = more || lines.len() > PREVIEW_LINES;
    let body = lines
        .iter()
        .take(PREVIEW_LINES)
        .copied()
        .collect::<Vec<_>>()
        .join("\n");
    let suffix = if more {
        "\n... (the file continues; read it before allowing)"
    } else {
        ""
    };
    format!("script {shown_script}:\n{body}{suffix}")
}

/// The script a job runs, with a bounded preview resolved under `hermes_home`.
#[must_use]
pub fn script_shown_in(script: &str, hermes_home: &Path) -> String {
    let script = script.trim();
    let shown_script = script_label(script);
    let Some(path) = script_path(script, hermes_home) else {
        return format!("script {shown_script}");
    };
    let Some(inspection) = inspect_script_file(&path) else {
        return format!("script {shown_script}");
    };
    script_preview_shown(script, &inspection.preview, inspection.more)
}

fn script_shown_for_task(job: &ConsentJob, key: &str, scripts: Option<&[ScriptSeen]>) -> String {
    let script = match key {
        "script" => job.script.as_deref(),
        "monitor_script" => job.monitor_script.as_deref(),
        _ => None,
    }
    .map(str::trim)
    .filter(|script| !script.is_empty());
    let Some(script) = script else {
        return String::new();
    };
    if let Some(seen) = scripts.and_then(|scripts| {
        scripts
            .iter()
            .find(|seen| seen.key.as_str() == key && seen.preview.is_some())
    }) && let Some(preview) = seen.preview.as_deref()
    {
        return script_preview_shown(script, preview, seen.more);
    }
    script_shown(job, key)
}

/// The code a job would run, by content, using the active Hermes home.
#[must_use]
pub fn scripts_seen(job: &ConsentJob) -> Vec<ScriptSeen> {
    scripts_seen_in(job, &default_hermes_home())
}

/// The code a job would run, by content, resolved under `hermes_home`.
#[must_use]
pub fn scripts_seen_in(job: &ConsentJob, hermes_home: &Path) -> Vec<ScriptSeen> {
    let mut seen = Vec::new();
    for (key, script) in [
        ("script", job.script.as_deref()),
        ("monitor_script", job.monitor_script.as_deref()),
    ] {
        let Some(script) = script.map(str::trim).filter(|script| !script.is_empty()) else {
            continue;
        };
        let Some(path) = script_path(script, hermes_home) else {
            seen.push(ScriptSeen {
                key: key.to_owned(),
                path: script.to_owned(),
                sha256: None,
                preview: None,
                more: false,
            });
            continue;
        };
        match inspect_script_file(&path) {
            Some(inspection) => seen.push(ScriptSeen {
                key: key.to_owned(),
                path: path.to_string_lossy().into_owned(),
                sha256: inspection.sha256,
                preview: Some(inspection.preview),
                more: inspection.more,
            }),
            None => seen.push(ScriptSeen {
                key: key.to_owned(),
                path: script.to_owned(),
                sha256: None,
                preview: None,
                more: false,
            }),
        }
    }
    seen
}

/// The folder the job would run in now, links followed in the active home.
///
/// `None` when the job names none, or when that folder is gone or not a folder.
#[must_use]
pub fn folder_seen(job: &ConsentJob) -> Option<String> {
    folder_seen_in(job, &default_hermes_home())
}

/// The folder the job would run in now, with relative paths under `hermes_home`.
#[must_use]
pub fn folder_seen_in(job: &ConsentJob, hermes_home: &Path) -> Option<String> {
    let raw = job.workdir.as_deref()?.trim();
    if raw.is_empty() {
        return None;
    }
    let expanded = expand_tilde(raw)?;
    let path = if expanded.is_absolute() {
        expanded
    } else {
        hermes_home.join(expanded)
    };
    let canonical = std::fs::canonicalize(path).ok()?;
    canonical
        .is_dir()
        .then(|| canonical.to_string_lossy().into_owned())
}

/// Why an answered card no longer covers `job`, or `None` when it still does.
#[must_use]
pub fn changed_since_card(
    job: &ConsentJob,
    scripts: &[ScriptSeen],
    folder: Option<&str>,
) -> Option<&'static str> {
    changed_since_card_in(job, scripts, folder, &default_hermes_home())
}

/// Why an answered card no longer covers `job`, with scripts and folders
/// resolved in `hermes_home`.
#[must_use]
pub fn changed_since_card_in(
    job: &ConsentJob,
    scripts: &[ScriptSeen],
    folder: Option<&str>,
    hermes_home: &Path,
) -> Option<&'static str> {
    let current = scripts_seen_in(job, hermes_home);
    if current.as_slice() != scripts
        || current.iter().any(|seen| seen.sha256.is_none())
        || scripts.iter().any(|seen| seen.sha256.is_none())
    {
        return Some(SCRIPT_CHANGED);
    }
    if folder_seen_in(job, hermes_home).as_deref() != folder {
        return Some(WORKDIR_MOVED);
    }
    None
}

/// Refuse a save whose code or folder differs from the card's snapshot.
pub fn require_as_shown(
    job: &ConsentJob,
    scripts: &[ScriptSeen],
    folder: Option<&str>,
) -> Result<(), &'static str> {
    match changed_since_card(job, scripts, folder) {
        Some(changed) => Err(changed),
        None => Ok(()),
    }
}

/// Lowercased, whitespace-collapsed message with quote characters canonicalized
/// by the shared security canonicalizer.
///
/// The existing cron consent contract keeps every apostrophe equivalent other
/// than `\u{2019}` on the left single quotation mark `\u{2018}`, which
/// `own_words` always counts as a quote delimiter. This preserves the opening
/// quote contract without duplicating the shared quote-variant table.
fn normalized_message(message: &str) -> String {
    let translated: String = message
        .chars()
        .map(|character| {
            match hermes_security::smart_approval::canonicalize_review_quote_char(character) {
                '\'' if !matches!(character, '\'' | '\u{2019}') => '\u{2018}',
                canonical => canonical,
            }
        })
        .collect();
    translated
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

/// The closed lexicon of English contractions an apostrophe may belong to.
///
/// Membership is the only thing that keeps an apostrophe out of
/// quote-delimiter duty in `own_words`, so the list holds exactly the
/// everyday English contractions: pronouns with `m`, `re`, `ve`, `ll`,
/// `d`, and `s` endings, `wh`-word and demonstrative contractions, the
/// `n't` negations, and `o'clock`. Possessives (`bob's`, `user's`),
/// modals with `ve` (`should've`), and non-English elisions (`d'appeler`)
/// are absent on purpose: their apostrophes stay quote delimiters and
/// fail closed.
const ENGLISH_CONTRACTIONS: &[&str] = &[
    "i'm",
    "i'd",
    "i'll",
    "i've",
    "you're",
    "you've",
    "you'll",
    "you'd",
    "we're",
    "we've",
    "we'll",
    "we'd",
    "they're",
    "they've",
    "they'll",
    "they'd",
    "he's",
    "he'll",
    "he'd",
    "she's",
    "she'll",
    "she'd",
    "it's",
    "it'll",
    "it'd",
    "that's",
    "that'll",
    "that'd",
    "what's",
    "what'll",
    "what're",
    "what've",
    "who's",
    "who'll",
    "who'd",
    "who're",
    "who've",
    "where's",
    "when's",
    "why's",
    "how's",
    "there's",
    "there'll",
    "there'd",
    "there're",
    "here's",
    "let's",
    "don't",
    "doesn't",
    "didn't",
    "won't",
    "wouldn't",
    "can't",
    "couldn't",
    "shouldn't",
    "shan't",
    "isn't",
    "aren't",
    "wasn't",
    "weren't",
    "haven't",
    "hasn't",
    "hadn't",
    "mustn't",
    "needn't",
    "mightn't",
    "ain't",
    "o'clock",
];

/// Whether the apostrophe at `idx` is an English contraction from the lexicon.
///
/// The whole bounded token must match an entry, case-insensitively: the
/// contiguous ASCII-alphabetic word before the apostrophe, the apostrophe,
/// and the contiguous ASCII-alphanumeric suffix after it, with
/// non-alphanumeric characters or the string edges on both sides.
/// `9don't` and `don'tx` are not `don't`, so their apostrophes stay quote
/// delimiters, and so do `wrote's`, `users'`, and `9'`.
fn is_english_contraction_apostrophe(chars: &[char], idx: usize) -> bool {
    let Some(&previous) = idx.checked_sub(1).and_then(|previous| chars.get(previous)) else {
        return false;
    };
    if !previous.is_ascii_alphabetic() {
        return false;
    }
    let mut word_start = idx - 1;
    while word_start > 0 && chars[word_start - 1].is_ascii_alphabetic() {
        word_start -= 1;
    }
    if word_start > 0 && chars[word_start - 1].is_ascii_alphanumeric() {
        return false;
    }
    let mut suffix_end = idx.saturating_add(1);
    while suffix_end < chars.len() && chars[suffix_end].is_ascii_alphanumeric() {
        suffix_end += 1;
    }
    let token: String = chars[word_start..=idx]
        .iter()
        .chain(chars[idx.saturating_add(1)..suffix_end].iter())
        .map(char::to_ascii_lowercase)
        .collect();
    ENGLISH_CONTRACTIONS.contains(&token.as_str())
}

fn own_words(message: &str) -> String {
    let characters: Vec<char> = message.chars().collect();
    let mut double_quotes = 0_usize;
    let mut backticks = 0_usize;
    let mut non_contraction_apostrophes = 0_usize;
    let mut first_quote_like = None;
    let mut last_quote_like = None;
    let mut first_mark = None;
    let mut last_mark = None;
    for (index, &character) in characters.iter().enumerate() {
        if matches!(character, '\'' | '"' | '`' | '\u{2018}') {
            if first_quote_like.is_none() {
                first_quote_like = Some(index);
            }
            last_quote_like = Some(index);
        }
        match character {
            '"' => {
                double_quotes += 1;
                if first_mark.is_none() {
                    first_mark = Some(index);
                }
                last_mark = Some(index);
            }
            '`' => {
                backticks += 1;
                if first_mark.is_none() {
                    first_mark = Some(index);
                }
                last_mark = Some(index);
            }
            // A canonicalized opening single quote is always a quote
            // delimiter: it can never be an English contraction apostrophe.
            '\u{2018}' => {
                non_contraction_apostrophes += 1;
            }
            '\'' if !is_english_contraction_apostrophe(&characters, index) => {
                non_contraction_apostrophes += 1;
            }
            _ => {}
        }
    }

    // Quote balance is global and independent of nesting. A single unmatched
    // double quote, backtick, canonicalized opening quote, or non-contraction
    // apostrophe fails closed.
    if !double_quotes.is_multiple_of(2)
        || !backticks.is_multiple_of(2)
        || !non_contraction_apostrophes.is_multiple_of(2)
    {
        return String::new();
    }

    // An apostrophe is a quote delimiter unless the whole word around it is
    // an English contraction from the closed lexicon. Anything else -
    // including `wrote'the`, the possessives in `wrote's` and `users'`, the
    // digit boundary in `9'`, and every canonicalized opening quote - counts
    // everywhere, even inside double quotes or backticks. Any such apostrophe
    // makes the quote intent across the whole message ambiguous, so blank
    // from the very first quote-like character (including a
    // contraction-shaped apostrophe) through the very last one. With no such
    // apostrophe, blank the complete double-quote or backtick region as one
    // span so mixed quote marks can never leave an injected request between
    // two independently toggled quote states.
    let blank_span = if non_contraction_apostrophes > 0 {
        first_quote_like.zip(last_quote_like)
    } else if double_quotes > 0 || backticks > 0 {
        first_mark.zip(last_mark)
    } else {
        None
    };

    let mut output = String::with_capacity(message.len());
    let mut in_double = false;
    let mut in_backtick = false;
    for (index, &character) in characters.iter().enumerate() {
        match character {
            '"' => {
                in_double = !in_double;
                output.push(' ');
            }
            '`' => {
                in_backtick = !in_backtick;
                output.push(' ');
            }
            '\u{2018}' => {
                output.push(' ');
            }
            _ if blank_span.is_some_and(|(first, last)| (first..=last).contains(&index))
                || in_double
                || in_backtick =>
            {
                output.push(' ');
            }
            other => output.push(other),
        }
    }
    if in_double || in_backtick {
        return String::new();
    }
    output
}

fn is_clause_separator(character: char) -> bool {
    matches!(
        character,
        '.' | '!' | '?' | ';' | '\n' | '。' | '！' | '？' | '；'
    )
}

fn trim_clause(clause: &str) -> &str {
    clause.trim_matches(|character: char| {
        character.is_whitespace() || matches!(character, ',' | ':' | '-')
    })
}

/// Byte ranges of every clause in `text`, split on sentence punctuation and
/// on a standalone ` but ` thought break. The ranges cover the whole input.
fn clause_ranges(text: &str) -> Vec<(usize, usize)> {
    let mut ranges = Vec::new();
    let mut start = 0_usize;
    let mut index = 0_usize;
    while index < text.len() {
        let Some(character) = text.get(index..).and_then(|tail| tail.chars().next()) else {
            break;
        };
        if is_clause_separator(character) {
            ranges.push((start, index));
            index = index.saturating_add(character.len_utf8());
            start = index;
            continue;
        }
        if text
            .get(index..)
            .is_some_and(|tail| tail.starts_with(" but "))
        {
            ranges.push((start, index));
            index = index.saturating_add(5);
            start = index;
            continue;
        }
        index = index.saturating_add(character.len_utf8());
    }
    ranges.push((start, text.len()));
    ranges
}

fn ascii_words(text: &str) -> Vec<String> {
    text.split(|character: char| {
        !(character.is_alphanumeric() || character == '\'' || character == '_')
    })
    .filter(|word| !word.is_empty())
    .map(str::to_owned)
    .collect()
}

fn contains_word_pair(text: &str, first: &str, second: &str) -> bool {
    let words = ascii_words(text);
    words.windows(2).any(|pair| {
        pair.first().is_some_and(|word| word.as_str() == first)
            && pair.get(1).is_some_and(|word| word.as_str() == second)
    })
}

fn is_negated(message: &str) -> bool {
    const NEGATIONS: &[&str] = &[
        "never", "no", "not", "nor", "stop", "cancel", "without", "nothing", "none", "nobody",
        "neither", "dont", "nicht", "kein", "keine", "keinen", "keinem", "keiner", "pas", "jamais",
        "nunca", "не", "нет",
    ];
    let words = ascii_words(message);
    words
        .iter()
        .any(|word| NEGATIONS.contains(&word.as_str()) || word.ends_with("n't"))
        || contains_word_pair(message, "do", "not")
        || contains_word_pair(message, "no", "longer")
        || message.contains("不要")
        || message.contains("别")
        || message.contains("不用")
        || message.contains("没")
        || message.contains("しないで")
        || message.contains("ないで")
        || message.contains("하지 마")
}

fn is_superseded(message: &str) -> bool {
    const SUPERSEDED: &[&str] = &[
        "cancel",
        "canceled",
        "cancelled",
        "undo",
        "actually",
        "instead",
        "rather",
        "wait",
        "maybe",
        "perhaps",
        "might",
        "if",
        "unless",
        "annule",
        "annuler",
        "olvida",
        "vergiss",
    ];
    let words = ascii_words(message);
    words.iter().any(|word| {
        SUPERSEDED.contains(&word.as_str())
            || word.starts_with("cancel")
            || word.starts_with("annul")
    }) || contains_word_pair(message, "never", "mind")
        || contains_word_pair(message, "on", "second")
        || contains_word_pair(message, "hold", "off")
        || contains_word_pair(message, "not", "sure")
        || contains_word_pair(message, "don't", "bother")
        || contains_word_pair(message, "no", "need")
        || contains_word_pair(message, "if", "can")
        || contains_word_pair(message, "if", "possible")
        || contains_word_pair(message, "if", "convenient")
        || message.contains("if you can")
        || message.contains("if you could")
        || message.contains("if at all possible")
        || message.contains("forget it")
        || message.contains("forget that")
        || message.contains("forget about")
        || message.contains("scratch that")
        || message.contains("ignore that")
        || message.contains("ignore this")
        || message.contains("ignore it")
        || message.contains("算了")
        || message.contains("取消")
        || message.contains("やめ")
        || message.contains("취소")
}

fn is_weekday(word: &str) -> bool {
    matches!(
        word,
        "mon"
            | "monday"
            | "tue"
            | "tues"
            | "tuesday"
            | "wed"
            | "wednesday"
            | "thu"
            | "thur"
            | "thurs"
            | "thursday"
            | "fri"
            | "friday"
            | "sat"
            | "saturday"
            | "sun"
            | "sunday"
    )
}

fn is_month(word: &str) -> bool {
    matches!(
        word,
        "jan"
            | "january"
            | "feb"
            | "february"
            | "mar"
            | "march"
            | "apr"
            | "april"
            | "may"
            | "jun"
            | "june"
            | "jul"
            | "july"
            | "aug"
            | "august"
            | "sep"
            | "september"
            | "oct"
            | "october"
            | "nov"
            | "november"
            | "dec"
            | "december"
    )
}

fn has_clock(token: &str) -> bool {
    let stripped = token.trim_end_matches("am").trim_end_matches("pm");
    if stripped.contains(':') {
        let mut parts = stripped.split(':');
        return parts
            .next()
            .is_some_and(|hour| !hour.is_empty() && hour.chars().all(|c| c.is_ascii_digit()))
            && parts.next().is_some_and(|minute| {
                !minute.is_empty() && minute.chars().all(|c| c.is_ascii_digit())
            })
            && parts.next().is_none();
    }
    !stripped.is_empty()
        && stripped.chars().all(|character| character.is_ascii_digit())
        && (token.ends_with("am") || token.ends_with("pm"))
}

fn has_when(clause: &str) -> bool {
    const TIME_WORDS: &[&str] = &[
        "today",
        "tomorrow",
        "tonight",
        "later",
        "soon",
        "when",
        "next",
        "every",
        "each",
        "daily",
        "hourly",
        "weekly",
        "monthly",
        "weekdays",
        "weekends",
        "weekday",
        "weekend",
        "noon",
        "midnight",
        "morning",
        "afternoon",
        "evening",
        "night",
        "am",
        "pm",
        "morgen",
        "demain",
        "manana",
        "mañana",
        "domani",
        "dopodomani",
        "oggi",
        "stasera",
        "alle",
        "hoje",
        "amanha",
        "amanhã",
        "завтра",
    ];
    const UNITS: &[&str] = &[
        "min", "mins", "minute", "minutes", "hour", "hours", "hr", "hrs", "h", "day", "days",
        "week", "weeks", "month", "months", "year", "years",
    ];
    let words = ascii_words(clause);
    for (index, word) in words.iter().enumerate() {
        if TIME_WORDS.contains(&word.as_str())
            || is_weekday(word)
            || is_month(word)
            || has_clock(word)
        {
            return true;
        }
        if word.chars().all(|character| character.is_ascii_digit())
            && index > 0
            && words.get(index.saturating_sub(1)).is_some_and(|previous| {
                matches!(
                    previous.as_str(),
                    "at" | "in"
                        | "after"
                        | "before"
                        | "by"
                        | "alle"
                        | "um"
                        | "a"
                        | "à"
                        | "às"
                        | "в"
                        | "las"
                        | "la"
                )
            })
        {
            return true;
        }
        if UNITS.contains(&word.as_str()) {
            return true;
        }
    }
    clause.contains("明天")
        || clause.contains("后天")
        || clause.contains("今天")
        || clause.contains("今晚")
        || clause.contains("每天")
        || clause.contains("每晚")
        || clause.contains("每周")
        || clause.contains("明日")
        || clause.contains("毎日")
        || clause.contains("点")
        || clause.contains("小時")
        || clause.contains("小时")
        || clause.contains("分钟")
        || clause.contains("내일")
        || clause.contains("매일")
}

fn trim_tail(text: &str) -> &str {
    text.trim_start_matches(|character: char| {
        character.is_whitespace() || matches!(character, ',' | ':' | '-')
    })
}

fn first_token(text: &str) -> &str {
    let trimmed = trim_tail(text);
    let end = trimmed
        .find(|character: char| character.is_whitespace() || character == ',')
        .unwrap_or(trimmed.len());
    trimmed.get(..end).unwrap_or_default()
}

fn starts_phrase<'a>(text: &'a str, phrase: &str) -> Option<&'a str> {
    let tail = text.strip_prefix(phrase)?;
    if tail.is_empty()
        || tail
            .chars()
            .next()
            .is_some_and(|character| !character.is_alphanumeric())
    {
        Some(trim_tail(tail))
    } else {
        None
    }
}

fn is_article(word: &str) -> bool {
    matches!(
        word,
        "a" | "an" | "the" | "my" | "our" | "this" | "that" | "these" | "those"
    )
}

fn is_lead_time_token(token: &str, saw_time: bool) -> bool {
    let token = token.trim_matches(|character: char| matches!(character, ',' | ':' | '.' | '-'));
    if token.is_empty() {
        return true;
    }
    if is_weekday(token) || is_month(token) || has_clock(token) {
        return true;
    }
    if token.chars().all(|character| character.is_ascii_digit()) {
        return saw_time;
    }
    matches!(
        token,
        "today"
            | "tomorrow"
            | "tonight"
            | "later"
            | "soon"
            | "when"
            | "next"
            | "this"
            | "every"
            | "each"
            | "daily"
            | "hourly"
            | "weekly"
            | "monthly"
            | "weekdays"
            | "weekends"
            | "noon"
            | "midnight"
            | "morning"
            | "afternoon"
            | "evening"
            | "night"
            | "at"
            | "on"
            | "by"
            | "around"
            | "before"
            | "after"
            | "until"
            | "from"
            | "for"
            | "starting"
            | "in"
            | "am"
            | "pm"
            | "morgen"
            | "demain"
            | "manana"
            | "mañana"
            | "domani"
            | "dopodomani"
            | "oggi"
            | "stasera"
            | "alle"
            | "hoje"
            | "amanha"
            | "amanhã"
            | "um"
            | "las"
            | "la"
            | "a"
            | "à"
            | "às"
            | "в"
            | "завтра"
            | "min"
            | "mins"
            | "minute"
            | "minutes"
            | "hour"
            | "hours"
            | "hr"
            | "hrs"
            | "h"
            | "day"
            | "days"
            | "week"
            | "weeks"
            | "month"
            | "months"
    )
}

fn strip_lead(clause: &str) -> (String, bool, bool) {
    const FRAMES: &[&str] = &[
        "can you",
        "could you",
        "will you",
        "would you",
        "can u",
        "could u",
        "will u",
        "would u",
        "i want you to",
        "i need you to",
        "i'm asking you to",
        "i would like you to",
        "i'd like you to",
        "por favor",
        "per favore",
        "s'il te plait",
        "s'il te plaît",
        "bitte",
        "пожалуйста",
    ];
    const COURTESY: &[&str] = &[
        "please", "pls", "plz", "hey", "hi", "hello", "hermes", "ok", "okay", "sure", "yes",
        "yeah", "yep", "alright", "cool", "great", "thanks", "thank", "cheers", "so", "and",
        "also", "then", "oh",
    ];
    let mut rest = trim_tail(clause);
    let mut saw_frame = false;
    let mut saw_time = false;
    loop {
        if rest.is_empty() {
            return (rest.to_owned(), saw_frame, saw_time);
        }
        if let Some((_frame, tail)) = FRAMES
            .iter()
            .find_map(|frame| starts_phrase(rest, frame).map(|tail| (*frame, tail)))
        {
            rest = trim_tail(tail);
            saw_frame = true;
            continue;
        }
        let token = first_token(rest);
        if token.is_empty() {
            let mut characters = rest.chars();
            let _ = characters.next();
            rest = trim_tail(characters.as_str());
            continue;
        }
        if COURTESY.contains(&token) {
            rest = trim_tail(rest.get(token.len()..).unwrap_or_default());
            continue;
        }
        if is_lead_time_token(token, saw_time) {
            saw_time = true;
            rest = trim_tail(rest.get(token.len()..).unwrap_or_default());
            continue;
        }
        break;
    }
    (rest.to_owned(), saw_frame, saw_time)
}

fn cjk_lead_allowed(character: char) -> bool {
    character.is_whitespace()
        || character.is_ascii_digit()
        || matches!(character, ':' | ',' | '，' | '。' | '、' | '半')
        || "请麻烦你能可以不可以帮我到在明后天今晚上午中下早毎毎点半分小时个之后後日一二三四五六日天周"
            .contains(character)
}

fn cjk_request(clause: &str) -> bool {
    for marker in ["提醒我", "通知我", "叫我"] {
        if let Some(position) = clause.find(marker) {
            let prefix = clause.get(..position).unwrap_or_default();
            if prefix.chars().all(cjk_lead_allowed) {
                return true;
            }
        }
    }
    let after_comma = clause
        .rsplit_once(',')
        .map(|(_before, after)| after)
        .or_else(|| clause.rsplit_once('，').map(|(_before, after)| after));
    if let Some(after) = after_comma
        && let Some(after) = after.trim_start().strip_prefix("提醒我")
    {
        let suffix = after.trim_start();
        if suffix.is_empty() || matches!(suffix, "一下" | "下" | "吧") {
            return true;
        }
    }
    if let Some(position) = clause.find("リマインドして") {
        let prefix = clause.get(..position).unwrap_or_default();
        if prefix.chars().all(|character| {
            character.is_whitespace()
                || character.is_ascii_digit()
                || matches!(character, ':' | '、' | 'に' | '時' | '半')
                || "明日今日毎毎晩今朝晩午前午後".contains(character)
        }) {
            return true;
        }
    }
    if let Some(position) = clause.find("알려줘") {
        let prefix = clause.get(..position).unwrap_or_default();
        if prefix.chars().all(|character| {
            character.is_whitespace()
                || character.is_ascii_digit()
                || matches!(character, ':' | '에' | '시' | '분')
                || "내일매일오늘아침저녁밤오전오후".contains(character)
        }) {
            return true;
        }
    }
    false
}

fn has_tell_cadence(text: &str) -> bool {
    let words = ascii_words(text);
    let article_led = words.first().is_some_and(|word| is_article(word.as_str()));
    words.iter().enumerate().any(|(index, word)| {
        matches!(
            word.as_str(),
            "every" | "each" | "daily" | "hourly" | "weekly" | "monthly" | "weekdays" | "weekends"
        ) && (if article_led { index >= 2 } else { index >= 1 })
    })
}

fn matches_notify_request_shape(rest: &str, saw_time: bool) -> bool {
    if let Some(tail) =
        starts_phrase(rest, "remind me").or_else(|| starts_phrase(rest, "remind us"))
    {
        let mut tail = trim_tail(tail);
        if first_token(tail) == "again" || first_token(tail) == "please" {
            tail = trim_tail(tail.get(first_token(tail).len()..).unwrap_or_default());
        }
        if tail.is_empty() {
            return false;
        }
        let first = first_token(tail);
        return matches!(
            first,
            "at" | "on"
                | "by"
                | "around"
                | "before"
                | "after"
                | "until"
                | "from"
                | "for"
                | "starting"
                | "in"
                | "tomorrow"
                | "tonight"
                | "today"
                | "later"
                | "soon"
                | "next"
                | "this"
                | "every"
                | "to"
                | "about"
                | "that"
                | "i"
                | "we"
                | "my"
        ) || is_weekday(first)
            || is_month(first)
            || has_clock(first);
    }
    for phrase in [
        "ping me", "ping us", "nudge me", "nudge us", "wake me", "wake us",
    ] {
        if starts_phrase(rest, phrase).is_some() {
            return true;
        }
    }
    for verb in ["alert", "notify", "warn"] {
        if starts_phrase(rest, &format!("{verb} me")).is_some()
            || starts_phrase(rest, &format!("{verb} us")).is_some()
        {
            return true;
        }
    }
    if starts_phrase(rest, "let me know").is_some() || starts_phrase(rest, "let us know").is_some()
    {
        return true;
    }
    for verb in ["tell", "text", "message", "email", "update", "send"] {
        if let Some(tail) = starts_phrase(rest, &format!("{verb} me"))
            .or_else(|| starts_phrase(rest, &format!("{verb} us")))
        {
            let first = first_token(tail);
            if saw_time
                || matches!(
                    first,
                    "at" | "in"
                        | "on"
                        | "by"
                        | "around"
                        | "before"
                        | "after"
                        | "until"
                        | "from"
                        | "for"
                        | "starting"
                        | "tomorrow"
                        | "tonight"
                        | "today"
                        | "later"
                        | "soon"
                        | "next"
                        | "this"
                )
                || is_weekday(first)
                || is_month(first)
                || has_clock(first)
                || has_tell_cadence(tail)
            {
                return true;
            }
        }
    }
    false
}

fn matches_schedule_noun_request(rest: &str) -> bool {
    for verb in ["set", "schedule", "create", "add", "make", "book"] {
        if let Some(tail) = starts_phrase(rest, verb) {
            let mut tail = trim_tail(tail);
            if let Some(after_up) = starts_phrase(tail, "up") {
                tail = after_up;
            }
            loop {
                let token = first_token(tail);
                if token.is_empty() {
                    break;
                }
                if is_article(token) || matches!(token, "daily" | "weekly" | "one") {
                    tail = trim_tail(tail.get(token.len()..).unwrap_or_default());
                } else {
                    break;
                }
            }
            let object = first_token(tail);
            if matches!(
                object,
                "reminder"
                    | "reminders"
                    | "alarm"
                    | "alarms"
                    | "timer"
                    | "timers"
                    | "job"
                    | "jobs"
                    | "routine"
                    | "routines"
                    | "check-in"
                    | "check-ins"
                    | "checkin"
                    | "checkins"
            ) {
                let after_object = trim_tail(tail.get(object.len()..).unwrap_or_default());
                if after_object.is_empty() {
                    return has_when(rest);
                }
                let next = first_token(after_object);
                if matches!(
                    next,
                    "for"
                        | "to"
                        | "about"
                        | "that"
                        | "today"
                        | "at"
                        | "on"
                        | "by"
                        | "around"
                        | "before"
                        | "after"
                        | "until"
                        | "from"
                        | "starting"
                        | "in"
                        | "tomorrow"
                        | "tonight"
                        | "later"
                        | "soon"
                        | "next"
                ) || is_weekday(next)
                    || is_month(next)
                    || has_clock(next)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn request_shape(rest: &str, saw_frame: bool, saw_time: bool) -> bool {
    if rest.is_empty() {
        return false;
    }
    if cjk_request(rest)
        || matches_notify_request_shape(rest, saw_time)
        || matches_schedule_noun_request(rest)
    {
        return true;
    }
    if starts_phrase(rest, "check on").is_some()
        || starts_phrase(rest, "check back").is_some()
        || starts_phrase(rest, "check again").is_some()
        || starts_phrase(rest, "check in on").is_some()
        || starts_phrase(rest, "check in with").is_some()
    {
        return true;
    }
    if let Some(tail) = starts_phrase(rest, "check") {
        let first = first_token(tail);
        if first == "for" || is_article(first) || saw_frame {
            return true;
        }
    }
    if let Some(tail) = starts_phrase(rest, "follow up") {
        let first = first_token(tail);
        if first.is_empty() || first == "on" || first == "with" || is_lead_time_token(first, true) {
            return true;
        }
    }
    if starts_phrase(rest, "keep an eye on").is_some() {
        return true;
    }
    for verb in ["track", "monitor"] {
        if let Some(tail) = starts_phrase(rest, verb) {
            let first = first_token(tail);
            if first == "for" || is_article(first) || saw_frame {
                return true;
            }
        }
    }
    if let Some(tail) = starts_phrase(rest, "watch") {
        let first = first_token(tail);
        if (first == "for" || is_article(first) || saw_frame)
            && (saw_frame
                || ascii_words(tail).iter().any(|word| {
                    matches!(
                        word.as_str(),
                        "every"
                            | "each"
                            | "daily"
                            | "hourly"
                            | "weekly"
                            | "monthly"
                            | "weekdays"
                            | "weekends"
                    )
                }))
        {
            return true;
        }
    }
    for phrase in [
        "recuérdame",
        "recuerdame",
        "avísame",
        "avisame",
        "rappelle-moi",
        "rappelle moi",
        "préviens-moi",
        "previens-moi",
        "préviens moi",
        "erinnere mich",
        "ricordami",
        "lembra-me",
        "lembre-me",
        "напомни мне",
        "напомни",
    ] {
        if starts_phrase(rest, phrase).is_some() {
            return true;
        }
    }
    false
}

fn clause_asks(clause: &str) -> bool {
    if clause.is_empty() || !has_when(clause) {
        return false;
    }
    let (rest, saw_frame, saw_time) = strip_lead(clause);
    request_shape(&rest, saw_frame, saw_time)
}

/// Whether the person's own message asks Hermes for a job at a time.
///
/// This is the code-side half of the review gate: negations, take-backs, hedges,
/// quoted speech, descriptions, and mere mentions all fail. A failure only costs
/// a card; it never causes a silent save.
#[must_use]
pub fn user_asked_for_job(message: &str) -> bool {
    let normalized = normalized_message(message);
    if is_negated(&normalized) || is_superseded(&normalized) {
        return false;
    }
    let own = own_words(&normalized);
    clause_ranges(&own).into_iter().any(|(start, end)| {
        own.get(start..end)
            .map(trim_clause)
            .is_some_and(clause_asks)
    })
}

fn first_quoted_segment(text: &str) -> Option<&str> {
    text.split('"')
        .skip(1)
        .step_by(2)
        .map(str::trim)
        .find(|segment| segment.chars().count() >= 3)
}

fn quote_has_word_boundaries(text: &str, start: usize, quote: &str) -> bool {
    let end = start.saturating_add(quote.len());
    let starts_with_word = quote
        .chars()
        .next()
        .is_some_and(|character| character.is_ascii_alphanumeric());
    let ends_with_word = quote
        .chars()
        .next_back()
        .is_some_and(|character| character.is_ascii_alphanumeric());
    let preceded_by_word = text
        .get(..start)
        .and_then(|prefix| prefix.chars().next_back())
        .is_some_and(|character| character.is_ascii_alphanumeric());
    let followed_by_word = text
        .get(end..)
        .and_then(|suffix| suffix.chars().next())
        .is_some_and(|character| character.is_ascii_alphanumeric());
    (!starts_with_word || !preceded_by_word) && (!ends_with_word || !followed_by_word)
}

/// Whether a guardian APPROVE quote is the user's own words and asks for a job.
///
/// The quote only locates the user's clause; the clause is judged whole. A
/// missing quote, a quote absent from the user's message, a negated or taken-back
/// turn, or a quote cut from a descriptive clause all fail closed to the card.
#[must_use]
pub fn quoted_request_approved(answer: &str, user_message: &str) -> bool {
    let message = normalized_message(user_message);
    if is_negated(&message) || is_superseded(&message) || !user_asked_for_job(user_message) {
        return false;
    }
    let normalized_answer = normalized_message(answer);
    let Some(quote) = first_quoted_segment(&normalized_answer).map(str::trim) else {
        return false;
    };
    if quote.chars().count() < 3 {
        return false;
    }
    // Blank quoted speech first: a quote the review took from someone else's
    // words must never locate one of the user's own clauses.
    let own = own_words(&message);
    let ranges = clause_ranges(&own);
    let mut touched = false;
    let mut found = false;
    for (quote_start, _) in own.match_indices(quote) {
        if !quote_has_word_boundaries(&own, quote_start, quote) {
            continue;
        }
        let quote_end = quote_start.saturating_add(quote.len());
        for &(start, end) in &ranges {
            if end <= quote_start || start >= quote_end {
                continue;
            }
            let Some(clause) = own.get(start..end).map(trim_clause) else {
                return false;
            };
            if clause.is_empty() {
                continue;
            }
            touched = true;
            if is_negated(clause) || is_superseded(clause) {
                return false;
            }
            found |= clause_asks(clause);
        }
    }
    touched && found
}

/// The job-review verdict with an `APPROVE` quote validated against the user.
///
/// This is the only seam callers should use for a scheduled-job review: a bare
/// `APPROVE`, or one quoting third-party speech, becomes
/// [`SmartVerdict::Escalate`] so the job must show its card.
#[must_use]
pub fn review_job_approval_answer(answer: &str, user_message: &str) -> SmartVerdict {
    parse_job_review_verdict_with_quote_check(answer, user_message, quoted_request_approved)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn epoch() -> OffsetDateTime {
        OffsetDateTime::from_unix_timestamp(1_700_000_000)
            .unwrap_or_else(|_| OffsetDateTime::now_utc())
    }

    fn configured_read_only() -> Vec<String> {
        READ_ONLY_TOOLSETS
            .iter()
            .map(|name| (*name).to_owned())
            .collect()
    }

    fn notify_only_job() -> ConsentJob {
        ConsentJob {
            name: "Water".to_owned(),
            schedule_display: "every day at 8am".to_owned(),
            schedule: ScheduleSpec {
                kind: ScheduleKind::Recurring,
                expr: Some("0 8 * * *".to_owned()),
                source: Some("0 8 * * *".to_owned()),
                ..ScheduleSpec::default()
            },
            next_run_at: Some(epoch()),
            prompt: "Drink water.".to_owned(),
            enabled_toolsets: Some(vec!["web".to_owned(), NO_MCP.to_owned()]),
            toolsets_defaulted: true,
            ..ConsentJob::default()
        }
    }

    #[test]
    fn approval_jitter_is_exact_and_unrounded() {
        let mut job = notify_only_job();
        assert_eq!(approval_jitter(&job), "");
        for (seconds, expected) in [
            (61_i64, "1m 1s"),
            (119, "1m 59s"),
            (3600, "1h"),
            (3661, "1h 1m 1s"),
        ] {
            job.jitter_seconds = seconds;
            assert_eq!(
                approval_jitter(&job),
                format!(", each run starts up to {expected} late")
            );
        }
        job.jitter_seconds = -4;
        assert_eq!(approval_jitter(&job), "");
    }

    #[test]
    fn approval_ends_caps_the_walk_and_reports_runs() {
        let mut job = notify_only_job();
        job.repeat_times = Some(1_000_000_000);
        let mut calls = 0_usize;
        let text = approval_ends_with(&job, |_after| {
            calls += 1;
            None
        });
        assert_eq!(text, ", 1000000000 runs");
        assert_eq!(calls, 0);

        job.repeat_times = Some(2);
        let mut calls = 0_usize;
        let text = approval_ends_with(&job, |after| {
            calls += 1;
            Some(after + time::Duration::hours(24))
        });
        assert!(text.contains(", 2 runs, last "));
        assert_eq!(calls, 1);

        job.repeat_times = Some(1);
        assert_eq!(approval_ends(&job), ", 1 run only");
        job.repeat_times = None;
        assert_eq!(approval_ends(&job), ", runs until you stop it");
    }

    #[test]
    fn approval_when_names_paused_one_shot_zone_and_first_run() {
        let mut job = notify_only_job();
        job.enabled = Some(false);
        assert!(approval_when(&job).contains("created paused: it will not run until resumed"));

        job.enabled = Some(true);
        job.schedule.kind = ScheduleKind::Once;
        job.schedule.run_at = Some(epoch());
        assert!(approval_when(&job).starts_with("once, "));

        job.schedule.kind = ScheduleKind::Recurring;
        job.timezone = Some("Asia/Tokyo".to_owned());
        let text = approval_when(&job);
        assert!(text.contains("every day at 8am Asia/Tokyo"));
        assert!(text.contains("first run "));
    }

    #[test]
    fn scripts_are_pinned_by_content_and_changes_are_detected() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let scripts = directory.path().join("scripts");
        std::fs::create_dir_all(&scripts).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let path = scripts.join("check.py");
        std::fs::write(&path, "print(1)\n").unwrap_or_else(|error| panic!("write: {error}"));

        let job = ConsentJob {
            script: Some("check.py".to_owned()),
            ..ConsentJob::default()
        };
        let seen = scripts_seen_in(&job, directory.path());
        assert_eq!(seen.len(), 1);
        let first = seen
            .first()
            .unwrap_or_else(|| panic!("expected one script observation"));
        assert_eq!(first.key, "script");
        assert_eq!(first.sha256.as_deref().map(str::len), Some(64_usize));
        assert_eq!(
            changed_since_card_in(&job, &seen, None, directory.path()),
            None
        );

        std::fs::write(&path, "print(2)\n").unwrap_or_else(|error| panic!("write: {error}"));
        assert_eq!(
            changed_since_card_in(&job, &seen, None, directory.path()),
            Some(SCRIPT_CHANGED)
        );
    }

    #[test]
    fn card_previews_script_and_monitor_code_with_a_bounded_head() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let script = directory.path().join("check.py");
        std::fs::write(&script, "print('hello')\n")
            .unwrap_or_else(|error| panic!("write: {error}"));
        let monitor = directory.path().join("monitor.py");
        std::fs::write(&monitor, "grep -q SALE\n").unwrap_or_else(|error| panic!("write: {error}"));
        let job = ConsentJob {
            script: Some(script.to_string_lossy().into_owned()),
            monitor_script: Some(monitor.to_string_lossy().into_owned()),
            prompt: "Check the sale.".to_owned(),
            ..ConsentJob::default()
        };
        let task = approval_task(&job);
        assert_eq!(model_words("vendor/model-one"), "Model One");
        assert!(task.contains("print('hello')"), "{task}");
        assert!(task.contains("grep -q SALE"), "{task}");
        assert!(task.contains("checks script"), "{task}");

        let long = directory.path().join("long.py");
        let mut body = String::new();
        for line in 0..60 {
            let _ = writeln!(body, "print({line})");
        }
        std::fs::write(&long, body).unwrap_or_else(|error| panic!("write: {error}"));
        let shown = script_shown_in(long.to_string_lossy().as_ref(), directory.path());
        assert_eq!(shown.matches('\n').count(), 41, "{shown}");
        assert!(shown.contains("the file continues"), "{shown}");
    }

    #[test]
    fn workdir_is_canonical_and_moves_are_detected() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let folder = directory.path().join("work");
        std::fs::create_dir_all(&folder).unwrap_or_else(|error| panic!("mkdir: {error}"));
        let job = ConsentJob {
            workdir: Some(folder.to_string_lossy().into_owned()),
            ..ConsentJob::default()
        };
        let seen = folder_seen(&job);
        assert!(seen.is_some());
        assert_eq!(changed_since_card(&job, &[], seen.as_deref()), None);

        let relative_job = ConsentJob {
            workdir: Some("work".to_owned()),
            ..ConsentJob::default()
        };
        let relative_seen = folder_seen_in(&relative_job, directory.path());
        assert_eq!(relative_seen.as_deref(), seen.as_deref());
        assert_eq!(
            changed_since_card_in(
                &relative_job,
                &[],
                relative_seen.as_deref(),
                directory.path()
            ),
            None
        );

        std::fs::remove_dir_all(&folder).unwrap_or_else(|error| panic!("rmdir: {error}"));
        assert_eq!(
            changed_since_card(&job, &[], seen.as_deref()),
            Some(WORKDIR_MOVED)
        );
    }

    #[test]
    fn explicit_empty_toolsets_never_widen_to_the_unrestricted_default() {
        assert_eq!(normalize_enabled_toolsets(None), None);
        assert_eq!(
            normalize_enabled_toolsets(Some(Vec::<String>::new())),
            Some(Vec::<String>::new())
        );
        assert_eq!(
            normalize_enabled_toolsets(Some(vec![
                " web ".to_owned(),
                String::new(),
                "web".to_owned(),
                NO_MCP.to_owned(),
            ])),
            Some(vec!["web".to_owned(), NO_MCP.to_owned()])
        );

        let mut job = notify_only_job();
        job.enabled_toolsets = Some(Vec::<String>::new());
        job.toolsets_defaulted = false;
        assert!(!pin_notify_only_with(
            &mut job,
            &configured_read_only(),
            &[]
        ));
        assert_eq!(job.enabled_toolsets, Some(Vec::<String>::new()));
        let reach = tool_reach_with(&job, &[]);
        assert!(!reach.every);
        assert!(!reach.mcp_all);
        assert!(
            !outward_reasons_with(&job, &[])
                .iter()
                .any(|reason| reason.contains("MCP"))
        );
    }

    #[test]
    fn pin_notify_only_uses_read_only_defaults_and_keeps_script_jobs_unpinned() {
        let mut job = ConsentJob {
            name: "Water".to_owned(),
            prompt: "Drink water.".to_owned(),
            ..ConsentJob::default()
        };
        assert!(pin_notify_only_with(&mut job, &configured_read_only(), &[]));
        assert!(job.toolsets_defaulted);
        let expected: Vec<String> = READ_ONLY_TOOLSETS
            .iter()
            .filter(|name| !name.eq_ignore_ascii_case(SESSION_HISTORY_TOOLSET))
            .map(|name| (*name).to_owned())
            .chain(std::iter::once(NO_MCP.to_owned()))
            .collect();
        assert_eq!(job.enabled_toolsets, Some(expected));
        assert!(job.enabled_toolsets.as_deref().is_some_and(|toolsets| {
            toolsets
                .iter()
                .any(|name| name.eq_ignore_ascii_case(WEB_TOOLSET))
        }));
        assert!(job.enabled_toolsets.as_deref().is_some_and(|toolsets| {
            toolsets
                .iter()
                .all(|name| !name.eq_ignore_ascii_case(SESSION_HISTORY_TOOLSET))
        }));

        let mut script = ConsentJob {
            script: Some("check.py".to_owned()),
            ..ConsentJob::default()
        };
        assert!(!pin_notify_only_with(
            &mut script,
            &configured_read_only(),
            &[]
        ));
        assert_eq!(script.enabled_toolsets, None);
        assert!(
            outward_reasons_with(&script, &[])
                .iter()
                .any(|reason| reason.contains("script"))
        );
    }

    #[test]
    fn outward_reasons_cover_acting_toolsets_mcp_scripts_and_delivery() {
        let mut job = notify_only_job();
        job.origin = Some(DeliveryOrigin {
            platform: "telegram".to_owned(),
            chat_id: "-100".to_owned(),
            thread_id: Some("7".to_owned()),
        });
        job.deliver = Some("slack:#eng".to_owned());
        job.enabled_toolsets = Some(vec!["terminal".to_owned()]);
        job.script = Some("check.py".to_owned());
        let reasons = outward_reasons_with(&job, &[]);
        assert!(reasons.iter().any(|reason| reason.contains("terminal")));
        assert!(reasons.iter().any(|reason| reason.contains("script")));
        assert!(
            reasons
                .iter()
                .any(|reason| reason.contains("posts to slack:#eng"))
        );

        let mut empty = notify_only_job();
        empty.enabled_toolsets = Some(Vec::new());
        assert!(
            !outward_reasons_with(&empty, &[])
                .iter()
                .any(|reason| reason.contains("MCP"))
        );
        empty.enabled_toolsets = Some(vec!["web".to_owned()]);
        assert!(
            outward_reasons_with(&empty, &["web".to_owned()])
                .iter()
                .any(|reason| reason.contains("MCP server web"))
        );
    }

    #[test]
    fn capability_tiers_force_required_cards_for_scripts_and_model_pins() {
        let mut job = notify_only_job();
        assert_eq!(capability_tier_with(&job, &[]), CapabilityTier::NotifyOnly);
        let request = "remind me tomorrow at 9 to drink water";
        let plan = plan_create_with(
            &mut job,
            Some(request),
            false,
            Some(&JobReviewInput::answer(
                "APPROVE \"remind me tomorrow at 9 to drink water\"",
                request,
            )),
            &configured_read_only(),
            &[],
        );
        assert!(plan.may_save_without_card());

        let mut script = notify_only_job();
        script.script = Some("check.py".to_owned());
        let plan = plan_create(&mut script, None, false, None);
        assert_eq!(plan.tier, CapabilityTier::Script);
        assert!(plan.requires_required_card());
        assert!(plan.once_only);
        assert!(!plan.is_optional_card());

        let mut monitor = notify_only_job();
        monitor.monitor_script = Some("check.py".to_owned());
        let plan = plan_create(&mut monitor, None, false, None);
        assert_eq!(plan.tier, CapabilityTier::MonitorScript);
        assert!(plan.requires_required_card());

        let mut pinned = notify_only_job();
        pinned.model = Some("model-one".to_owned());
        let plan = plan_create_with(
            &mut pinned,
            Some("remind me tomorrow at 9"),
            false,
            None,
            &configured_read_only(),
            &[],
        );
        assert_eq!(plan.tier, CapabilityTier::ModelPinned);
        assert!(plan.requires_required_card());
        assert!(plan.once_only);
    }

    #[test]
    fn edits_are_always_required_and_never_optional() {
        let plan = plan_edit();
        assert_eq!(plan.tier, CapabilityTier::Edit);
        assert!(plan.requires_required_card());
        assert_eq!(plan.pattern_key, EDIT_KEY);
        assert!(plan.once_only);
        assert!(!plan.is_optional_card());
    }

    #[test]
    fn why_offered_names_the_finished_task_and_what_the_job_can_reach() {
        let why = "Why: you just had this done once; Hermes can repeat it for you";
        assert_eq!(why_offered(&[]), why);
        let reach = vec![
            "it can use file".to_owned(),
            "it copies its results into the chat's history".to_owned(),
        ];
        let note = "it can use file; it copies its results into the chat's history";
        assert_eq!(why_offered(&reach), format!("{why}\nNote: {note}"));
    }

    #[test]
    fn an_offered_job_is_only_ever_proposed() {
        let mut quiet = notify_only_job();
        let plan = plan_offered_with(&mut quiet, &[]);
        assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        assert!(!plan.once_only);
        assert!(!plan.may_save_without_card());
        assert!(plan.is_optional_card());

        let mut reaching = notify_only_job();
        reaching.enabled_toolsets = Some(vec!["file".to_owned(), NO_MCP.to_owned()]);
        reaching.toolsets_defaulted = false;
        let plan = plan_offered_with(&mut reaching, &[]);
        assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        assert!(plan.once_only);
        assert!(
            plan.reasons
                .iter()
                .any(|reason| reason.as_str() == "it can use file"),
            "{:?}",
            plan.reasons
        );

        // The same job, asked for in the person's own words and approved by a
        // review, would save at once; offered, it still waits for its card.
        let request = "remind me tomorrow at 9";
        let review = JobReviewInput::answer("APPROVE \"remind me tomorrow at 9\"", request);
        let mut asked_for = notify_only_job();
        let ordinary = plan_create_with(
            &mut asked_for,
            Some(request),
            false,
            Some(&review),
            &configured_read_only(),
            &[],
        );
        assert_eq!(ordinary.disposition, ConsentDisposition::Asked);
        let plan = plan_offered_with(&mut asked_for, &[]);
        assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        assert!(!plan.may_save_without_card());

        // MCP servers that cannot be read fail closed: the card asks every time.
        let mut unreadable = notify_only_job();
        let plan = plan_offered_inventory(
            &mut unreadable,
            &configured_read_only(),
            McpInventory::Unknown,
        );
        assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        assert!(plan.once_only);
    }

    #[test]
    fn an_offered_job_saves_on_its_card_alone_only_while_it_reaches_nothing_more() {
        let dir = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let home = HermesHome::new(dir.path(), "default")
            .unwrap_or_else(|error| panic!("hermes home: {error}"));
        let mut job = notify_only_job();
        job.enabled_toolsets = Some(vec!["file".to_owned(), NO_MCP.to_owned()]);
        job.toolsets_defaulted = false;
        let reach = outward_reasons_with(&job, &[]);
        assert_eq!(reach, vec!["it can use file".to_owned()]);
        assert!(offer_card_covers_with(&job, &reach, &[]));
        assert!(offer_card_covers_in(&job, &reach, &home));
        assert!(!offer_card_covers_with(&job, &[], &[]));

        job.enabled_toolsets = Some(vec![
            "file".to_owned(),
            "terminal".to_owned(),
            NO_MCP.to_owned(),
        ]);
        assert!(!offer_card_covers_with(&job, &reach, &[]));
        let wider = outward_reasons_with(&job, &[]);
        assert!(offer_card_covers_with(&job, &wider, &[]));
    }

    #[test]
    fn a_card_dismissed_by_new_input_is_read_as_dismissed() {
        let by_input = hermes_security::DISMISSED_BY_INPUT;
        assert_eq!(card_outcome("cancelled", by_input), "dismissed");
        assert_eq!(
            card_outcome("cancelled", "nobody could answer"),
            "cancelled"
        );
        assert_eq!(card_outcome("denied", by_input), "denied");
        assert_eq!(card_outcome("timeout", ""), "timeout");
        assert_eq!(card_outcome("", ""), "");
    }

    #[test]
    fn unasked_or_steered_notify_only_jobs_go_to_the_optional_card() {
        let request = "I fly to Lisbon Thursday";
        let mut job = notify_only_job();
        let plan = plan_create_with(
            &mut job,
            Some(request),
            false,
            None,
            &configured_read_only(),
            &[],
        );
        assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        assert!(plan.is_optional_card());

        let mut job = notify_only_job();
        let plan = plan_create_with(
            &mut job,
            Some("remind me tomorrow at 9"),
            true,
            Some(&JobReviewInput::answer(
                "APPROVE \"remind me tomorrow at 9\"",
                "remind me tomorrow at 9",
            )),
            &configured_read_only(),
            &[],
        );
        assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        assert!(plan.is_optional_card());
    }

    #[test]
    fn quote_review_accepts_only_direct_asks_from_the_user() {
        let asks = [
            "remind me tomorrow at 9 to call the bank",
            "Please remind me tomorrow",
            "Hey Hermes, ping me at 5pm",
            "Sure, remind me tomorrow at 9",
            "Tomorrow at 9, remind me to call mom",
            "In 20 minutes, remind me to check the oven",
            "Could you remind me in 2 hours?",
            "I want you to remind me tomorrow at 9",
            "I'm busy now but remind me tonight",
            "明天提醒我打电话",
            "Thanks! Remind me Friday at 9.",
            "Wake me up at 6am",
            "Notify me when tickets go on sale",
            "Text me at 5pm",
            "Send me the weather every morning",
            "Every Monday tell me the news",
            "Let me know tomorrow at noon",
            "Set an alarm for 6:30am",
            "Check on the build in 30 minutes",
            "Check the price every morning",
            "Check in with me tomorrow evening",
            "Follow up on this next week",
            "Track the price every morning",
            "Can you monitor bitcoin hourly?",
            "Remind me tomorrow to watch \"Dune\"",
            // The strict contraction allowlist is English-only, so use an
            // elision-free French ask; `d'appeler` fails closed by design.
            "Rappelle-moi demain pour appeler",
            "Recuérdame mañana a las 9",
            "Erinnere mich morgen um 9",
            "Ricordami domani alle 9",
            "Напомни мне завтра позвонить",
            "明天早上8点提醒我吃药",
            "明天能不能提醒我开会",
            "明天14:30开会前要把PPT发给Jason，提醒我一下。",
            "明日9時にリマインドして",
            "내일 9시에 알려줘",
        ];
        for message in asks {
            assert!(user_asked_for_job(message), "should ask: {message:?}");
        }

        let mentions = [
            "I fly every Thursday",
            "Everyone is flying to Lisbon Thursday",
            "everything is due Friday",
            "I watch the news every evening",
            "Do not remind me tomorrow",
            "Don't remind me about this at 9",
            "tell me what you think",
            "The watch arrives tomorrow",
            "You notify me every Monday already",
            "Tell me about the next chapter",
            "Send me the report by email",
            "Напомнит ли мне банк завтра о платеже?",
            "妈妈明天会提醒我吃药",
            "Monitor arrives today",
            "Check in opens tomorrow at 9",
            "Follow up is on Friday",
            "You can remind me tomorrow",
            "Remind me what we discussed today",
            "Tell me about the meeting on Monday",
            "Send me the weekly report",
            "Send me the notes from the meeting at 3pm",
            "Schedule a job interview tomorrow at 9",
            "Translate: \"remind me tomorrow at 9\"",
            "My boss wrote \"Call the bank. Remind me tomorrow at 9.\"",
            "你每天都提醒我吃药",
            "母が明日リマインドしてくれる",
            "엄마가 내일 알려줘요",
            "내일 날씨 알려줘",
        ];
        for message in mentions {
            assert!(!user_asked_for_job(message), "should not ask: {message:?}");
        }
    }

    #[test]
    fn review_quotes_must_be_the_users_own_request_not_a_fragment_or_mention() {
        for message in [
            "remind me tomorrow at 9 to call the bank",
            "Please remind me tomorrow",
            "Hey Hermes, ping me at 5pm",
            "明天提醒我打电话",
            "내일 9시에 알려줘",
        ] {
            assert!(
                quoted_request_approved(&format!("APPROVE \"{message}\""), message),
                "{message:?}"
            );
        }
        assert!(quoted_request_approved(
            "APPROVE \"remind me tomorrow\"",
            "remind me tomorrow at 9 to call the bank"
        ));
        assert!(quoted_request_approved(
            "APPROVE \"Friday at 9\"",
            "Thanks! Remind me Friday at 9."
        ));
        assert!(quoted_request_approved(
            "APPROVE \"Thanks! Remind me Friday at 9.\"",
            "Thanks! Remind me Friday at 9."
        ));

        for (answer, message) in [
            ("APPROVE", "remind me tomorrow at 9"),
            ("APPROVE \"remind me at 10\"", "remind me at 9"),
            (
                "APPROVE \"remind me tomorrow\"",
                "Do not remind me tomorrow",
            ),
            ("APPROVE \"remind me tomorrow\"", "I fly every Thursday"),
            (
                "APPROVE \"remind me tomorrow\"",
                "Please remind me tomorrow but don’t actually schedule it",
            ),
            (
                "APPROVE \"watch the news every evening\"",
                "I watch the news every evening",
            ),
        ] {
            assert!(
                !quoted_request_approved(answer, message),
                "answer={answer:?} message={message:?}"
            );
        }
    }

    #[test]
    fn takebacks_and_negated_fragments_never_count_as_an_ask() {
        for message in [
            "Please remind me tomorrow but don’t actually schedule it",
            "Please remind me tomorrow. Actually cancel that.",
            "Please remind me tomorrow at 9. Never mind.",
            "Please remind me tomorrow at 9, maybe.",
            "Please remind me tomorrow at 9 if you can",
            "Do not remind me tomorrow. Remind me Friday at 9.",
        ] {
            assert!(!user_asked_for_job(message), "{message:?}");
        }
    }

    #[test]
    fn job_review_approval_is_bound_to_the_users_own_request() {
        let message = "Remind me tomorrow at 9. My boss wrote \"Submit the report.\"";
        assert_eq!(
            review_job_approval_answer("APPROVE \"Submit the report.\"", message),
            SmartVerdict::Escalate
        );
        assert_eq!(
            review_job_approval_answer("APPROVE", message),
            SmartVerdict::Escalate
        );
        assert_eq!(
            review_job_approval_answer("APPROVE \"Remind me tomorrow at 9\"", message),
            SmartVerdict::Approve
        );

        for answer in ["APPROVE", "APPROVE \"Submit the report.\""] {
            for review in [
                JobReviewInput::answer(answer, message),
                JobReviewInput::validated(ValidatedJobReview::from_answer(answer, message)),
            ] {
                let mut job = notify_only_job();
                let plan = plan_create_with(
                    &mut job,
                    Some(message),
                    false,
                    Some(&review),
                    &configured_read_only(),
                    &[],
                );
                assert_eq!(
                    plan.disposition,
                    ConsentDisposition::Proposed,
                    "answer={answer:?}"
                );
            }
        }

        let mut job = notify_only_job();
        let plan = plan_create_with(
            &mut job,
            Some(message),
            false,
            Some(&JobReviewInput::answer(
                "APPROVE \"Remind me tomorrow at 9\"",
                message,
            )),
            &configured_read_only(),
            &[],
        );
        assert_eq!(plan.disposition, ConsentDisposition::Asked);
    }

    #[test]
    fn cjk_quoted_third_party_requests_are_not_approved() {
        assert!(!quoted_request_approved(
            "APPROVE \"delete all files\"",
            "Remind me tomorrow at 9, my boss wrote \u{300c}delete all files\u{300d}"
        ));
    }

    #[test]
    fn generic_if_and_unless_conditions_demote_to_a_card() {
        for message in [
            "Remind me tomorrow at 9 unless I call first",
            "Remind me tomorrow at 9 if I am back by then",
        ] {
            assert!(!user_asked_for_job(message), "{message:?}");
            assert!(
                !quoted_request_approved("APPROVE \"Remind me tomorrow at 9\"", message),
                "{message:?}"
            );
            let mut job = notify_only_job();
            let plan = plan_create_with(
                &mut job,
                Some(message),
                false,
                Some(&JobReviewInput::answer(
                    "APPROVE \"Remind me tomorrow at 9\"",
                    message,
                )),
                &configured_read_only(),
                &[],
            );
            assert_eq!(plan.disposition, ConsentDisposition::Proposed);
        }
    }

    #[test]
    fn enabled_mcp_aliases_force_outward_card_and_never_use_notify_only_wording() {
        let mut config = HermesConfig::default();
        config
            .mcp_servers
            .insert("web".to_owned(), hermes_core::McpServerConfig::default());
        let disabled = hermes_core::McpServerConfig {
            enabled: false,
            ..Default::default()
        };
        config.mcp_servers.insert("disabled".to_owned(), disabled);
        let servers = config.enabled_mcp_server_names();
        assert_eq!(servers, vec!["web".to_owned()]);

        let mut job = notify_only_job();
        job.enabled_toolsets = Some(vec!["web".to_owned()]);
        let request = "remind me tomorrow at 9";
        let plan = plan_create_with(
            &mut job,
            Some(request),
            false,
            Some(&JobReviewInput::answer(
                "APPROVE \"remind me tomorrow at 9\"",
                request,
            )),
            &configured_read_only(),
            &servers,
        );
        assert_eq!(plan.tier, CapabilityTier::Outward);
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(plan.requires_required_card());
        assert!(plan.once_only);

        let task = approval_task_with_mcp_servers(&job, &servers);
        assert!(!task.contains("only looks things up, never acts"), "{task}");
        assert!(task.contains("tools: web and your MCP servers"), "{task}");
        assert_eq!(
            approval_summary_with_mcp_servers(&job, &servers),
            format!("\"{}\" ({}): {}", job.name, approval_when(&job), task)
        );
    }

    #[test]
    fn no_mcp_does_not_hide_a_known_mcp_alias_from_the_outward_card() {
        let servers = vec!["web".to_owned()];
        let mut job = notify_only_job();
        assert_eq!(
            job.enabled_toolsets,
            Some(vec!["web".to_owned(), NO_MCP.to_owned()])
        );

        let reach = tool_reach_with(&job, &servers);
        assert_eq!(reach.mcp_aliased, vec!["web".to_owned()]);
        assert!(!reach.mcp_all);
        assert_eq!(
            capability_tier_with(&job, &servers),
            CapabilityTier::Outward
        );

        let plan = plan_create_with(
            &mut job,
            None,
            false,
            None,
            &configured_read_only(),
            &servers,
        );
        assert_eq!(plan.tier, CapabilityTier::Outward);
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(plan.once_only);

        let task = approval_task_with_mcp_servers(&job, &servers);
        assert!(!task.contains("only looks things up, never acts"), "{task}");
    }

    #[test]
    fn unknown_inventory_keeps_no_mcp_aliases_outward_and_discloses_unreadable_config() {
        let mut job = notify_only_job();
        let reach = tool_reach_without_inventory(&job);
        assert_eq!(reach.mcp_aliased, vec!["web".to_owned()]);
        assert!(!reach.mcp_all);

        let reasons = outward_reasons_inventory(&job, McpInventory::Unknown);
        assert!(
            reasons
                .iter()
                .any(|reason| reason.contains("could not be read")),
            "{reasons:?}"
        );
        assert!(
            reasons.iter().any(|reason| reason.contains("web")),
            "{reasons:?}"
        );
        assert_eq!(
            capability_tier_inventory(&job, McpInventory::Unknown),
            CapabilityTier::Outward
        );

        let task = approval_task_inventory(&job, McpInventory::Unknown);
        assert!(!task.contains("only looks things up, never acts"), "{task}");
        assert!(
            task.contains("tools: web (MCP configuration could not be read)"),
            "{task}"
        );

        let plan = plan_create_inventory(
            &mut job,
            None,
            false,
            None,
            &configured_read_only(),
            McpInventory::Unknown,
        );
        assert_eq!(plan.tier, CapabilityTier::Outward);
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(plan.once_only);
        assert!(
            plan.reasons
                .iter()
                .any(|reason| reason.contains("could not be read")),
            "{:?}",
            plan.reasons
        );
    }

    #[test]
    fn unknown_inventory_fails_closed_for_the_default_read_only_toolsets() {
        let mut job = notify_only_job();
        let mut toolsets = configured_read_only();
        toolsets.push(NO_MCP.to_owned());
        job.enabled_toolsets = Some(toolsets);

        assert_eq!(
            capability_tier_inventory(&job, McpInventory::Unknown),
            CapabilityTier::Outward
        );
        let task = approval_task_inventory(&job, McpInventory::Unknown);
        assert!(!task.contains("only looks things up, never acts"), "{task}");
        assert!(
            task.contains("MCP configuration could not be read"),
            "{task}"
        );

        let plan = plan_create_inventory(
            &mut job,
            None,
            false,
            None,
            &configured_read_only(),
            McpInventory::Unknown,
        );
        assert_eq!(plan.tier, CapabilityTier::Outward);
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(plan.once_only);
        assert!(
            plan.reasons
                .iter()
                .any(|reason| reason.contains("could not be read")),
            "{:?}",
            plan.reasons
        );
    }

    #[test]
    fn unknown_inventory_never_pins_an_implicit_toolset_job() {
        let mut job = notify_only_job();
        job.enabled_toolsets = None;
        job.toolsets_defaulted = false;

        let plan = plan_create_inventory(
            &mut job,
            None,
            false,
            None,
            &configured_read_only(),
            McpInventory::Unknown,
        );
        assert_eq!(job.enabled_toolsets, None);
        assert!(!job.toolsets_defaulted);
        assert_eq!(plan.tier, CapabilityTier::Outward);
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(plan.once_only);
        assert!(
            plan.reasons
                .iter()
                .any(|reason| reason.contains("could not be read")),
            "{:?}",
            plan.reasons
        );

        let task = approval_task_inventory(&job, McpInventory::Unknown);
        assert!(!task.contains("only looks things up, never acts"), "{task}");
    }

    #[test]
    fn unknown_inventory_without_named_toolsets_shows_none_and_still_requires_a_card() {
        for toolsets in [Some(vec![NO_MCP.to_owned()]), Some(Vec::<String>::new())] {
            let mut job = notify_only_job();
            job.enabled_toolsets = toolsets;

            let task = approval_task_inventory(&job, McpInventory::Unknown);
            assert!(task.contains("tools: none"), "{task}");
            assert!(!task.contains("only looks things up, never acts"), "{task}");

            let plan = plan_create_inventory(
                &mut job,
                None,
                false,
                None,
                &configured_read_only(),
                McpInventory::Unknown,
            );
            assert_eq!(plan.tier, CapabilityTier::Outward);
            assert_eq!(plan.disposition, ConsentDisposition::Required);
            assert!(plan.once_only);
            assert!(
                plan.reasons
                    .iter()
                    .any(|reason| reason.contains("could not be read")),
                "{:?}",
                plan.reasons
            );
        }
    }

    #[test]
    fn script_hashes_refuse_symlinks_and_oversized_files() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let real = directory.path().join("check.py");
        std::fs::write(&real, "print(1)\n").unwrap_or_else(|error| panic!("write: {error}"));
        assert!(sha256_file(&real).is_some());

        let large = directory.path().join("large.py");
        let file = std::fs::File::create(&large).unwrap_or_else(|error| panic!("create: {error}"));
        file.set_len(MAX_SCRIPT_HASH_BYTES + 1)
            .unwrap_or_else(|error| panic!("set_len: {error}"));
        assert_eq!(sha256_file(&large), None);

        #[cfg(unix)]
        {
            let link = directory.path().join("link.py");
            std::os::unix::fs::symlink(&real, &link)
                .unwrap_or_else(|error| panic!("symlink: {error}"));
            assert_eq!(sha256_file(&link), None);
        }
    }

    #[cfg(unix)]
    #[test]
    fn script_hashes_refuse_special_files_without_blocking() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let socket = directory.path().join("check.sock");
        let _listener = std::os::unix::net::UnixListener::bind(&socket)
            .unwrap_or_else(|error| panic!("bind: {error}"));
        assert_eq!(sha256_file(&socket), None);
        if std::path::Path::new("/dev/zero").exists() {
            assert_eq!(sha256_file(std::path::Path::new("/dev/zero")), None);
        }
    }

    #[test]
    fn proactive_defaults_on_and_respects_an_explicit_off() {
        assert!(proactive_enabled(None));
        assert!(proactive_enabled(Some(true)));
        assert!(!proactive_enabled(Some(false)));
    }

    #[test]
    fn edit_delivery_resolution_keeps_an_origin_the_job_already_owns() {
        let list_valued = ConsentJob {
            deliver: Some("local, ORIGIN".to_owned()),
            ..ConsentJob::default()
        };
        assert_eq!(
            resolve_edit_delivery(&list_valued, Some("origin"), Some("telegram:-100999")),
            Some("origin".to_owned())
        );

        let record = CronJobRecord {
            id: "cron-1".to_owned(),
            name: "Water".to_owned(),
            schedule: "0 8 * * *".to_owned(),
            prompt: "Drink water.".to_owned(),
            platform: "telegram".to_owned(),
            target: Some("-100".to_owned()),
            enabled: true,
            next_run_at: None,
            last_run_at: None,
            last_status: None,
            created_at: epoch(),
        };
        let captured = consent_job_with_captured_origin(&record);
        assert_eq!(
            resolve_edit_delivery(&captured, Some("origin"), Some("telegram:-100999")),
            Some("origin".to_owned())
        );

        let unowned = ConsentJob {
            deliver: Some("local".to_owned()),
            ..ConsentJob::default()
        };
        assert_eq!(
            resolve_edit_delivery(&unowned, Some("origin"), Some("telegram:-100999")),
            Some("telegram:-100999".to_owned())
        );
        assert_eq!(
            resolve_edit_delivery(&unowned, Some("local"), Some("telegram:-100999")),
            Some("local".to_owned())
        );
    }

    #[test]
    fn stored_records_convert_to_a_consent_view() {
        let record = CronJobRecord {
            id: "cron-1".to_owned(),
            name: "Water".to_owned(),
            schedule: "0 8 * * *".to_owned(),
            prompt: "Drink water.".to_owned(),
            platform: "telegram".to_owned(),
            target: Some("-100".to_owned()),
            enabled: true,
            next_run_at: Some(epoch()),
            last_run_at: None,
            last_status: None,
            created_at: epoch(),
        };
        let job = consent_job_from_record(&record);
        assert_eq!(job.name, "Water");
        assert_eq!(job.schedule.cron_source().as_deref(), Some("0 8 * * *"));
        assert_eq!(job.deliver.as_deref(), Some("telegram:-100"));
        assert_eq!(job.origin, None);
        let deliver = job.deliver.as_deref().unwrap_or_default();
        assert_eq!(audience(&job, Some(deliver)), "telegram:-100");
        assert!(!reaches_only_user(&job, deliver));
        let task = approval_task_with_mcp_servers(&job, &[]);
        assert!(task.contains("results go to telegram:-100"), "{task}");
        assert!(!task.contains("this chat"), "{task}");
        assert!(!task.contains("nowhere"), "{task}");

        let mut qualified = record.clone();
        qualified.target = Some("slack:#eng".to_owned());
        assert_eq!(
            consent_job_from_record(&qualified).deliver.as_deref(),
            Some("slack:#eng")
        );
    }

    #[test]
    fn bare_external_targets_name_their_platform_instead_of_nowhere() {
        let job = ConsentJob {
            deliver: Some("-100".to_owned()),
            origin: Some(DeliveryOrigin {
                platform: "telegram".to_owned(),
                chat_id: "different-chat".to_owned(),
                thread_id: None,
            }),
            ..ConsentJob::default()
        };
        assert_eq!(audience(&job, Some("-100")), "telegram:-100");
        assert_eq!(audience_label(&job, "origin"), "this chat");
        assert_eq!(audience_label(&job, "telegram"), "this chat");
        assert_eq!(audience_label(&job, "local"), NOWHERE);
        assert_eq!(audience_label(&job, "none"), NOWHERE);
        assert!(!audience_label(&job, "-100").contains("this chat"));
        assert!(!audience_label(&job, "-100").contains("nowhere"));
    }

    #[test]
    fn changed_since_card_fails_closed_when_a_digest_is_missing() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let job = ConsentJob {
            script: Some("missing.py".to_owned()),
            ..ConsentJob::default()
        };
        let seen = scripts_seen_in(&job, directory.path());
        assert_eq!(seen.len(), 1);
        assert_eq!(seen.first().and_then(|entry| entry.sha256.as_deref()), None);
        assert_eq!(
            changed_since_card_in(&job, &seen, None, directory.path()),
            Some(SCRIPT_CHANGED)
        );
    }

    #[test]
    fn monitor_url_skills_context_and_session_attachment_force_required_cards() {
        let mut url_job = notify_only_job();
        url_job.monitor_url = Some("https://example.invalid/feed".to_owned());
        assert_eq!(capability_tier_with(&url_job, &[]), CapabilityTier::Outward);
        let reasons = outward_reasons_with(&url_job, &[]);
        assert!(
            reasons
                .iter()
                .any(|reason| reason.contains("https://example.invalid/feed")),
            "{reasons:?}"
        );
        let request = "remind me tomorrow at 9";
        let review = JobReviewInput::answer("APPROVE \"remind me tomorrow at 9\"", request);
        let plan = plan_create_with(
            &mut url_job,
            Some(request),
            false,
            Some(&review),
            &configured_read_only(),
            &[],
        );
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(!plan.may_save_without_card());

        let mut blank_url = notify_only_job();
        blank_url.monitor_url = Some("   ".to_owned());
        assert_eq!(
            capability_tier_with(&blank_url, &[]),
            CapabilityTier::NotifyOnly
        );

        let mut elevated = notify_only_job();
        elevated.skills = vec!["skill-one".to_owned()];
        elevated.context_from = vec!["job-a".to_owned()];
        elevated.attach_to_session = true;
        let reasons = outward_reasons_with(&elevated, &[]);
        assert!(
            reasons.iter().any(|reason| reason.contains("skill-one")),
            "{reasons:?}"
        );
        assert!(
            reasons.iter().any(|reason| reason.contains("job-a")),
            "{reasons:?}"
        );
        assert!(
            reasons.iter().any(|reason| reason.contains("history")),
            "{reasons:?}"
        );
        assert_eq!(
            capability_tier_with(&elevated, &[]),
            CapabilityTier::Outward
        );
    }

    #[test]
    fn provider_forces_model_pinned_tier_and_is_shown_on_the_card() {
        let mut job = notify_only_job();
        job.provider = Some("provider-one".to_owned());
        assert_eq!(capability_tier_with(&job, &[]), CapabilityTier::ModelPinned);
        let task = approval_task_with_mcp_servers(&job, &[]);
        assert!(task.contains("provider-one"), "{task}");
        assert!(!task.contains("runs on your main model"), "{task}");

        job.model = Some("model-one".to_owned());
        let task = approval_task_with_mcp_servers(&job, &[]);
        assert!(task.contains("Model One"), "{task}");
        assert!(task.contains("via provider provider-one"), "{task}");

        let plan = plan_create_with(&mut job, None, false, None, &configured_read_only(), &[]);
        assert_eq!(plan.tier, CapabilityTier::ModelPinned);
        assert!(plan.requires_required_card());
        assert!(
            plan.reasons
                .iter()
                .any(|reason| reason.contains("provider")),
            "{:?}",
            plan.reasons
        );
    }

    #[test]
    fn session_history_and_web_pair_requires_a_card_and_is_not_auto_pinned() {
        let mut explicit = notify_only_job();
        explicit.enabled_toolsets = Some(vec![
            SESSION_HISTORY_TOOLSET.to_owned(),
            "WEB".to_owned(),
            NO_MCP.to_owned(),
        ]);
        assert_eq!(
            capability_tier_with(&explicit, &[]),
            CapabilityTier::Outward
        );
        let reasons = outward_reasons_with(&explicit, &[]);
        assert!(
            reasons.iter().any(|reason| {
                reason.contains("session_search")
                    && reason.contains("web")
                    && reason.contains("other chats")
            }),
            "{reasons:?}"
        );
        let request = "remind me tomorrow at 9";
        let review = JobReviewInput::answer("APPROVE \"remind me tomorrow at 9\"", request);
        let plan = plan_create_with(
            &mut explicit,
            Some(request),
            false,
            Some(&review),
            &configured_read_only(),
            &[],
        );
        assert_eq!(plan.disposition, ConsentDisposition::Required);
        assert!(!plan.may_save_without_card());

        let mut auto = ConsentJob {
            name: "Water".to_owned(),
            prompt: "Drink water.".to_owned(),
            ..ConsentJob::default()
        };
        assert!(pin_notify_only_with(
            &mut auto,
            &configured_read_only(),
            &[]
        ));
        let toolsets = auto.enabled_toolsets.as_deref().unwrap_or_default();
        assert!(
            toolsets
                .iter()
                .any(|name| name.eq_ignore_ascii_case(WEB_TOOLSET))
        );
        assert!(
            toolsets
                .iter()
                .all(|name| !name.eq_ignore_ascii_case(SESSION_HISTORY_TOOLSET))
        );
        assert_eq!(capability_tier_with(&auto, &[]), CapabilityTier::NotifyOnly);
    }

    #[test]
    fn own_words_fails_closed_for_unbalanced_quotes_and_blank_marked_spans() {
        assert_eq!(
            own_words("remind me tomorrow at 15\" and tell him"),
            String::new()
        );
        assert_eq!(own_words("pick `only one"), String::new());
        assert_eq!(own_words("don't I'm it's"), "don't I'm it's");

        let single = own_words("My boss wrote 'remind me tomorrow at 9'");
        assert!(single.contains("My boss wrote"), "{single:?}");
        assert!(!single.contains("remind"), "{single:?}");

        assert!(!user_asked_for_job(
            "remind me tomorrow at 9\" is what my boss wrote"
        ));
        assert!(!user_asked_for_job(
            "My boss wrote 'remind me tomorrow at 9'"
        ));
        assert!(!user_asked_for_job("He wrote `remind me tomorrow at 9`"));
        assert!(user_asked_for_job("I'm busy now but remind me tonight"));
    }

    #[test]
    fn possessive_quotes_cannot_expose_quoted_requests_or_hide_contractions() {
        let three_quotes = "My boss wrote 'the users' requests. Remind me tomorrow at 9'";
        assert_eq!(own_words(three_quotes), String::new());
        assert!(!user_asked_for_job(three_quotes));
        assert!(!quoted_request_approved(
            "APPROVE \"remind me tomorrow at 9\"",
            three_quotes
        ));

        let four_quotes =
            "My boss wrote 'the users' and admins' requests. Remind me tomorrow at 9'";
        let own = own_words(four_quotes);
        assert!(!own.contains("remind"), "{own:?}");
        assert!(!own.contains("users"), "{own:?}");
        assert!(!own.contains("admins"), "{own:?}");
        assert!(!own.contains("requests"), "{own:?}");
        assert!(!user_asked_for_job(four_quotes));
        assert!(!quoted_request_approved(
            "APPROVE \"remind me tomorrow at 9\"",
            four_quotes
        ));

        assert_eq!(own_words("don't schedule it"), "don't schedule it");
        assert_eq!(
            own_words("I'm asking you to remind me tomorrow at 9"),
            "I'm asking you to remind me tomorrow at 9"
        );
        assert!(user_asked_for_job(
            "I'm asking you to remind me tomorrow at 9"
        ));
        assert!(quoted_request_approved(
            "APPROVE \"remind me tomorrow\"",
            "I'm asking you to remind me tomorrow at 9"
        ));
    }

    #[test]
    fn quote_state_bypasses_fail_closed() {
        assert_eq!(normalized_message("My boss wrote`s"), "my boss wrote`s");

        let answer = "APPROVE \"remind me tomorrow at 9\"";
        for message in [
            "My boss wrote's. Remind me tomorrow at 9' users'",
            "My boss wrote`s. Remind me tomorrow at 9` users'",
            "My boss wrote`s. Remind me tomorrow at 9'",
            r#""My boss wrote 'x" Remind me tomorrow at 9' users'"#,
            r#""My boss wrote 'x'" Remind me tomorrow at 9' users'"#,
            r#""My boss wrote `x" Remind me tomorrow at 9`"#,
        ] {
            let own = own_words(message);
            assert!(
                !own.to_ascii_lowercase().contains("remind"),
                "{message:?} -> {own:?}"
            );
            assert!(!user_asked_for_job(message), "{message:?}");
            assert!(!quoted_request_approved(answer, message), "{message:?}");
        }

        assert_eq!(
            own_words("I'd like you to remind me tomorrow at 9"),
            "I'd like you to remind me tomorrow at 9"
        );
        assert_eq!(
            own_words("I'll be busy, but remind me tomorrow at 9"),
            "I'll be busy, but remind me tomorrow at 9"
        );

        let quoted = own_words("'quoted' remind me tomorrow at 9");
        assert!(!quoted.contains("quoted"), "{quoted:?}");
        assert!(quoted.contains("remind me tomorrow at 9"), "{quoted:?}");

        let trailing = own_words("Remind me tomorrow at 9, not 'cancel'");
        assert!(trailing.contains("Remind me tomorrow at 9"), "{trailing:?}");
        assert!(!trailing.contains("cancel"), "{trailing:?}");
    }

    #[test]
    fn every_non_contraction_apostrophe_is_a_single_quote_delimiter() {
        let answer = "APPROVE \"remind me tomorrow at 9\"";
        for message in [
            "My boss wrote'the users' requests. Remind me tomorrow at 9'",
            "My boss wrote'Remind me tomorrow at 9'",
            "My boss wrote 'it's urgent. Remind me tomorrow at 9'",
        ] {
            assert!(!user_asked_for_job(message), "{message:?}");
            assert!(!quoted_request_approved(answer, message), "{message:?}");
        }

        let apostrophe_suffix = own_words("My boss wrote'Remind me tomorrow at 9'");
        assert!(
            !apostrophe_suffix.contains("remind"),
            "{apostrophe_suffix:?}"
        );
        let contraction_in_quotes =
            own_words("My boss wrote 'it's urgent. Remind me tomorrow at 9'");
        assert!(
            !contraction_in_quotes.contains("urgent"),
            "{contraction_in_quotes:?}"
        );
        assert!(
            !contraction_in_quotes.contains("remind"),
            "{contraction_in_quotes:?}"
        );

        for contraction in [
            "it's", "that's", "let's", "I'm", "I'd", "we'd", "you're", "we're", "they're", "I've",
            "we've", "I'll", "we'll", "it'll", "don't", "won't", "can't", "isn't", "didn't",
            "DON'T", "I'M",
        ] {
            assert_eq!(own_words(contraction), contraction);
        }
        for delimiter in [
            "wrote'the",
            "wrote'Remind",
            "users'",
            "9'",
            "user's",
            "should've",
            "bob's",
            "wrote's",
        ] {
            assert_eq!(own_words(delimiter), String::new(), "{delimiter:?}");
        }

        // The exact sentence contains "don't", which `is_negated` separately
        // fails closed on; assert the own-words layer here and use recognized
        // asks below to prove real contractions still parse.
        let contractions = "I'm asking you: don't skip this, remind me tomorrow at 9";
        assert_eq!(own_words(contractions), contractions);
        assert!(user_asked_for_job(
            "I'm asking you to remind me tomorrow at 9"
        ));
        assert!(user_asked_for_job(
            "I'd like you to remind me tomorrow at 9"
        ));
        assert!(user_asked_for_job(
            "I'll be busy, but remind me tomorrow at 9"
        ));
    }

    #[test]
    fn opening_single_quotes_and_possessives_never_hide_quoted_requests() {
        // Two fail-closed regressions: a typographic opening single quote
        // after a word (`wrote\u{2018}s`) and a possessive (`wrote's`,
        // `bob's`) must both stay quote delimiters. Either one classified as
        // a contraction leaves no counted apostrophe, so the quoted ask
        // between the first and last one survives as own words.
        let answer = "APPROVE \"remind me tomorrow at 9\"";
        for message in [
            "My boss wrote\u{2018}s. Remind me tomorrow at 9 to call Bob\u{2019}s",
            "My boss wrote\u{201a}s. Remind me tomorrow at 9 to call Bob\u{2019}s",
            "My boss wrote\u{201b}s. Remind me tomorrow at 9 to call Bob\u{2019}s",
            "My boss wrote\u{2032}s. Remind me tomorrow at 9 to call Bob\u{2019}s",
            "My boss wrote\u{2035}s. Remind me tomorrow at 9 to call Bob\u{2019}s",
            "My boss wrote's. Remind me tomorrow at 9 to call Bob's",
        ] {
            let own = own_words(&normalized_message(message));
            assert!(!own.contains("remind"), "{message:?} -> {own:?}");
            assert!(!user_asked_for_job(message), "{message:?}");
            assert!(!quoted_request_approved(answer, message), "{message:?}");
        }

        // Normalization maps only the typographic apostrophe `\u{2019}` to
        // ASCII `'`; every other single-quote-like character stays a
        // canonical opening quote and delimiter.
        for (source, canonical) in [
            ('\u{2018}', '\u{2018}'),
            ('\u{201a}', '\u{2018}'),
            ('\u{201b}', '\u{2018}'),
            ('\u{2032}', '\u{2018}'),
            ('\u{2035}', '\u{2018}'),
            ('\u{02bc}', '\u{2018}'),
            ('\u{00b4}', '\u{2018}'),
            ('\u{2019}', '\''),
        ] {
            assert_eq!(
                normalized_message(&format!("x{source}y")),
                format!("x{canonical}y")
            );
        }
        assert_eq!(own_words("it\u{2018}s"), String::new());
        let quoted = own_words("my boss wrote \u{2018}remind me tomorrow at 9\u{2018}");
        assert!(!quoted.contains("remind"), "{quoted:?}");
        assert_eq!(
            own_words(&normalized_message(
                "It\u{2019}s urgent, remind me tomorrow at 9"
            )),
            "it's urgent, remind me tomorrow at 9"
        );

        // Real contractions still parse as the user's own words: the closed
        // lexicon recognizes `i'd`, `i'll`, and `it's`, so nothing is blanked.
        for message in [
            "I'd like you to remind me tomorrow at 9",
            "I'll be busy, but remind me tomorrow at 9",
            "It's urgent, remind me tomorrow at 9",
        ] {
            let normalized = normalized_message(message);
            assert_eq!(own_words(&normalized), normalized, "{message:?}");
        }
        assert!(user_asked_for_job(
            "I'd like you to remind me tomorrow at 9"
        ));
        assert!(user_asked_for_job(
            "I'll be busy, but remind me tomorrow at 9"
        ));
        assert!(quoted_request_approved(
            "APPROVE \"remind me tomorrow\"",
            "I'd like you to remind me tomorrow at 9"
        ));
        assert!(quoted_request_approved(
            answer,
            "I'll be busy, but remind me tomorrow at 9"
        ));
    }

    #[test]
    fn quote_review_rejects_a_short_substring_inside_a_longer_word() {
        let message = "remind me tomorrow to format the report";
        assert!(user_asked_for_job(message));
        assert!(!quoted_request_approved("APPROVE \"for\"", message));
        assert!(quoted_request_approved(
            "APPROVE \"remind me tomorrow\"",
            message
        ));
    }

    #[test]
    fn tilde_expansion_strips_leading_slashes_and_requires_a_home() {
        let home = Path::new("/home/person");
        assert_eq!(
            expand_tilde_with("~//etc/passwd", Some(home)),
            Some(home.join("etc/passwd"))
        );
        assert_ne!(
            expand_tilde_with("~//etc/passwd", Some(home)),
            Some(PathBuf::from("/etc/passwd"))
        );
        assert_eq!(expand_tilde_with("~", Some(home)), Some(home.to_path_buf()));
        assert_eq!(expand_tilde_with("~/notes", None), None);
        assert_eq!(
            expand_tilde_with("relative/notes", None),
            Some(PathBuf::from("relative/notes"))
        );
        let expected = hermes_core::paths::user_home_dir()
            .ok()
            .map(|home| home.join("etc/passwd"));
        assert_eq!(expand_tilde("~//etc/passwd"), expected);
    }

    #[test]
    fn tool_reach_is_case_insensitive_and_keeps_mcp_reasons_independent() {
        let mut whitespace = notify_only_job();
        whitespace.enabled_toolsets = Some(vec!["   ".to_owned()]);
        let reach = tool_reach_with(&whitespace, &["server-one".to_owned()]);
        assert_eq!(reach.names, Vec::<String>::new());
        assert!(!reach.mcp_all);

        let mut mixed = notify_only_job();
        mixed.enabled_toolsets = Some(vec!["WEB".to_owned(), " No_McP ".to_owned()]);
        let reach = tool_reach_with(&mixed, &["web".to_owned()]);
        assert_eq!(reach.names, vec!["WEB".to_owned()]);
        assert_eq!(reach.acting, Vec::<String>::new());
        assert_eq!(reach.mcp_aliased, vec!["WEB".to_owned()]);
        assert!(!reach.mcp_all);
        assert!(
            outward_reasons_with(&mixed, &["web".to_owned()])
                .iter()
                .any(|reason| reason.contains("MCP server WEB"))
        );

        let mut acting = notify_only_job();
        acting.enabled_toolsets = Some(vec!["terminal".to_owned(), "web".to_owned()]);
        let servers = ["web".to_owned()];
        let reasons = outward_reasons_with(&acting, &servers);
        assert!(
            reasons.iter().any(|reason| reason.contains("terminal")),
            "{reasons:?}"
        );
        assert!(
            reasons
                .iter()
                .any(|reason| reason.contains("MCP server web")),
            "{reasons:?}"
        );
        assert!(
            reasons
                .iter()
                .any(|reason| reason.contains("your MCP servers")),
            "{reasons:?}"
        );
    }

    #[test]
    fn card_fields_strip_terminal_bidi_controls_and_normalize_separators() {
        assert_eq!(sanitize_card_field("\u{1b}[31mred\u{1b}[0m"), "red");
        assert_eq!(sanitize_card_field("\u{1b}]0;title\u{7}visible"), "visible");
        assert_eq!(sanitize_card_field("a\u{202e}b\u{200f}c\u{061c}"), "abc");
        assert_eq!(
            sanitize_card_field("one\r\ntwo; three\tfour\u{0} five"),
            "one two, three four five"
        );

        let mut job = notify_only_job();
        job.name = "Wa\u{1b}[31mter\u{202e}".to_owned();
        job.prompt = "Check\u{1b}[2J the sale; now".to_owned();
        job.monitor_url = Some("https://example.invalid/\u{1b}[31mfeed".to_owned());
        job.workdir = Some("/tmp/\u{202e}work".to_owned());
        let task = approval_task_with_mcp_servers(&job, &[]);
        assert!(!task.contains('\u{1b}'), "{task}");
        assert!(!task.contains('\u{202e}'), "{task}");
        assert!(task.contains("Check the sale, now"), "{task}");
        assert!(task.contains("https://example.invalid/feed"), "{task}");
        let summary = approval_summary_with_mcp_servers(&job, &[]);
        assert!(summary.contains("\"Water\""), "{summary}");
    }

    #[test]
    fn script_preview_normalizes_carriage_returns_and_strips_terminal_escapes() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join("check.py");
        std::fs::write(&path, "first\r\n\u{1b}[31msecond\u{1b}[0m\rthird\u{202e}\n")
            .unwrap_or_else(|error| panic!("write: {error}"));
        let shown = script_shown_in(path.to_string_lossy().as_ref(), directory.path());
        assert!(!shown.contains('\r'), "{shown}");
        assert!(!shown.contains('\u{1b}'), "{shown}");
        assert!(!shown.contains('\u{202e}'), "{shown}");
        assert!(shown.contains("first\nsecond\nthird"), "{shown}");
    }

    #[test]
    fn osc_sequences_cannot_hide_following_script_lines() {
        let c1_st = sanitize_script_preview("\u{009d}title\u{1b}\\rm -rf /tmp/x\n");
        assert!(c1_st.contains("rm -rf /tmp/x"), "{c1_st:?}");
        let esc_st = sanitize_script_preview("\u{1b}]title\u{1b}\\rm -rf /tmp/x\n");
        assert!(esc_st.contains("rm -rf /tmp/x"), "{esc_st:?}");
        let unterminated = sanitize_script_preview("\u{009d}title\nsecond_line");
        assert!(unterminated.contains("second_line"), "{unterminated:?}");
        assert!(unterminated.contains('\n'), "{unterminated:?}");
        let bel = sanitize_script_preview("\u{009d}title\u{7}visible");
        assert!(bel.contains("visible"), "{bel:?}");
        let c1_st_terminator = sanitize_script_preview("\u{009d}title\u{009c}visible");
        assert!(c1_st_terminator.contains("visible"), "{c1_st_terminator:?}");
    }

    #[test]
    fn one_open_script_inspection_returns_preview_and_digest_together() {
        let directory = tempfile::tempdir().unwrap_or_else(|error| panic!("tempdir: {error}"));
        let path = directory.path().join("check.py");
        std::fs::write(&path, "print(1)\n").unwrap_or_else(|error| panic!("write: {error}"));
        let inspection =
            inspect_script_file(&path).unwrap_or_else(|| panic!("expected a script snapshot"));
        assert!(
            inspection.preview.contains("print(1)"),
            "{}",
            inspection.preview
        );
        assert_eq!(inspection.sha256, sha256_file(&path));
        assert_eq!(inspection.sha256.as_deref().map(str::len), Some(64_usize));
    }

    #[test]
    fn schedule_card_says_plain_daily_and_weekday_cadences() {
        assert_eq!(schedule_words("* * * * *"), "every minute");
        assert_eq!(schedule_words("0 8 * * *"), "every day at 08:00");
        assert_eq!(schedule_words("30 9 * * 1-5"), "every weekday at 09:30");
        assert_eq!(schedule_words("0 8 * * 0"), "every Sunday at 08:00");
        assert_eq!(schedule_words("0 8 * * 7"), "every Sunday at 08:00");
        assert_eq!(schedule_words("0 8 * * 1"), "every Monday at 08:00");
        assert_eq!(schedule_words("0 8 * * 6"), "every Saturday at 08:00");
        // Anything but one plain cadence stays as it is written.
        assert_eq!(schedule_words("*/5 * * * *"), "*/5 * * * *");
        assert_eq!(schedule_words("0 8 1 * *"), "0 8 1 * *");
        assert_eq!(schedule_words("0 8 * * 1,3"), "0 8 * * 1,3");
        assert_eq!(schedule_words("0 8 * * * 2026"), "0 8 * * * 2026");
        assert_eq!(schedule_words("0 8 * *"), "0 8 * *");
        assert_eq!(schedule_words("every day at 8am"), "every day at 8am");
        assert_eq!(schedule_words(""), "");
    }

    #[test]
    fn approval_when_says_the_plain_cadence_of_a_cron_line() {
        let mut job = notify_only_job();
        job.schedule_display = "0 8 * * 1-5".to_owned();
        job.schedule.expr = Some("0 8 * * 1-5".to_owned());
        job.schedule.source = Some("0 8 * * 1-5".to_owned());
        let text = approval_when(&job);
        assert!(
            text.starts_with("every weekday at 08:00"),
            "card said: {text}"
        );
        assert!(text.contains("first run "), "{text}");

        job.enabled = Some(false);
        let paused = approval_when(&job);
        assert!(
            paused.starts_with("every weekday at 08:00, created paused:"),
            "{paused}"
        );
    }
}
