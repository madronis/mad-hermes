//! Machine hardware facts and their hardened versioned sidecar store.
//!
//! Facts describe the few properties work is routed by: operating system,
//! architecture, CPU, cores, memory, GPUs, hostname, user, and home. OS
//! versions, installed tools, and live load are deliberately absent because
//! nothing routes on them and changing values would invalidate cached prompts.
//!
//! Text is sanitized at every boundary: terminal escape sequences are removed,
//! invisible format, bidi, variation-selector, and tag characters are dropped,
//! control characters collapse into single spaces, credential shapes are
//! redacted, and each field is bounded to [`FACT_TEXT_MAX`] characters. Facts
//! persist in the unified versioned `0600` sidecar file
//! (`gateway-connection-notes.json`) shared with user notes and matching
//! upstream `hermes_cli/machine_notes.py`, separate from the connections
//! registry so an older app rewriting the registry cannot erase them. Reads and
//! writes go through a single pinned [`PathPolicy`] parent directory under the
//! upstream `<sidecar>.lock` directory lock shared with the Python CLI and
//! Electron desktop writers, and refuse symlinks, parent-directory traversal,
//! non-regular files, oversized documents, and unsupported versions.

use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
#[cfg(unix)]
use std::os::fd::{AsFd, OwnedFd};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use hermes_core::{HermesError, HermesResult, ensure_private_dir};
use hermes_security::{PathPolicy, Redactor, strip_terminal_escapes};
#[cfg(unix)]
use rustix::fs::{AtFlags, FileType as RustixFileType, Mode, OFlags, fstat, openat, unlinkat};
#[cfg(unix)]
use rustix::io::Errno;
use serde::{Deserialize, Deserializer, Serialize};

/// Maximum length of a machine user description in characters.
pub const DESCRIPTION_MAX: usize = 200;

/// Maximum length of one hardware fact text field in characters.
pub const FACT_TEXT_MAX: usize = 128;

/// Maximum number of GPU entries retained for one machine.
pub const MAX_FACTS_GPUS: usize = 16;

/// Largest accepted value for a hardware count (`cores` or `memory_gb`),
/// matching the upstream exclusive bound of `2**31`.
pub const MAX_FACT_COUNT: u32 = 2_147_483_647;

/// Marker prefix emitted by the remote hardware facts probe.
pub const MACHINE_FACT_PROBE_MARK: &str = "HERMES_FACT ";

/// Unified sidecar file name holding machine notes, hardware facts, and target bindings.
pub const MACHINE_SIDECAR_FILE_NAME: &str = "gateway-connection-notes.json";

/// Sidecar file name holding machine hardware facts beside the connections registry.
///
/// Hardware facts and user notes share the unified
/// [`MACHINE_SIDECAR_FILE_NAME`] document, matching upstream
/// `hermes_cli/machine_notes.py`.
pub const MACHINE_FACTS_FILE_NAME: &str = MACHINE_SIDECAR_FILE_NAME;

/// Sidecar document version written and accepted by the unified machine sidecar.
pub const MACHINE_SIDECAR_DOCUMENT_VERSION: u32 = 1;

/// Sidecar document version written and accepted by [`MachineFactsStore`].
pub const MACHINE_FACTS_DOCUMENT_VERSION: u32 = MACHINE_SIDECAR_DOCUMENT_VERSION;

/// Maximum accepted byte size of a machine sidecar document (256 KiB).
pub const MAX_MACHINE_SIDECAR_BYTES: u64 = 256 * 1024;

/// Maximum number of machine entries accepted in one sidecar document.
pub const MAX_MACHINE_SIDECAR_ENTRIES: usize = 128;

/// Maximum byte length of a sidecar connection id key.
const MAX_CONNECTION_ID_BYTES: usize = 128;

/// Largest raw text window examined before collapsing and redacting a fact.
const MAX_RAW_TEXT_BYTES: usize = 16_384;

/// Sibling lock directory suffix appended to the sidecar file name.
///
/// Matches upstream `hermes_cli/ui_preferences.py`'s
/// `path.with_name(path.name + ".lock")`, so `<sidecar>.lock` is the exact
/// shared lock directory name.
const SIDECAR_LOCK_DIR_SUFFIX: &str = ".lock";

/// Owner file written inside the lock directory, matching upstream.
const SIDECAR_LOCK_OWNER_FILE: &str = "owner";

/// Maximum owner file bytes read before refusing to treat it as our token.
const MAX_LOCK_OWNER_BYTES: u64 = 256;

/// Bounded wait before reporting a busy lock (upstream `_LOCK_WAIT_S = 3.0`).
const SIDECAR_LOCK_WAIT: Duration = Duration::from_secs(3);

/// Age after which an abandoned lock directory may be reaped (upstream `_LOCK_STALE_S = 10.0`).
const SIDECAR_LOCK_STALE: Duration = Duration::from_secs(10);

/// Poll interval between lock attempts (upstream `_LOCK_POLL_S = 0.02`).
const SIDECAR_LOCK_POLL: Duration = Duration::from_millis(20);

/// Remote shell probe printing `HERMES_FACT` lines for one machine.
pub const FACTS_PROBE_SCRIPT: &str = r#"
p() { printf "HERMES_FACT %s=%s\n" "$1" "$2"; }
p username "$(id -un)"; p home "$HOME"
if [ "$(uname -s)" = Darwin ]; then
  cpu=$(sysctl -n machdep.cpu.brand_string); p cpu "$cpu"
  p cores "$(sysctl -n hw.logicalcpu)"; p memory_kb "$(($(sysctl -n hw.memsize) / 1024))"
  [ "$(uname -m)" = arm64 ] && p gpu "$cpu GPU, shared"
else
  cpu=$(sed -n "s/^model name[^:]*: *//p" /proc/cpuinfo | sed -n 1p)
  [ -n "$cpu" ] || cpu=$(LC_ALL=C lscpu | sed -n "s/^Model name: *//p" | paste -sd / -)
  p cpu "$cpu"; p cores "$(nproc)"; p memory_kb "$(sed -n "s/^MemTotal: *\([0-9]*\).*/\1/p" /proc/meminfo)"
  limit=$(command -v timeout >/dev/null && echo "timeout 5")
  if gpus=$($limit nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits); then
    echo "$gpus" | while IFS= read -r gpu; do p gpu "$gpu"; done
  fi
  for card in /sys/class/drm/card[0-9]*/device; do
    [ "$(cat "$card/vendor")" = 0x1002 ] && p gpu "AMD GPU, $(($(cat "$card/mem_info_vram_total") / 1048576))"
  done
fi
"#;

/// Sanitized hardware facts for one machine.
///
/// Every field is normalized on deserialization and before persistence:
/// text fields are one line, at most [`FACT_TEXT_MAX`] characters, free of
/// control and invisible format characters, and credential-redacted; counts
/// must fall in `1..=MAX_FACT_COUNT`; GPU lists keep at most
/// [`MAX_FACTS_GPUS`] non-empty entries.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct MachineFacts {
    /// Operating system display name, such as `Linux`, `macOS`, or `Windows`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub os: Option<String>,
    /// Architecture display name, such as `arm64` or `x64`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub arch: Option<String>,
    /// Machine hostname.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub hostname: Option<String>,
    /// Login user name.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub username: Option<String>,
    /// Home directory path.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub home: Option<String>,
    /// CPU model description.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cpu: Option<String>,
    /// Logical core count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cores: Option<u32>,
    /// Total memory in whole gibibytes.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub memory_gb: Option<u32>,
    /// GPU descriptions, such as `NVIDIA GeForce RTX 4090 (24 GB)`.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub gpus: Vec<String>,
}

impl MachineFacts {
    /// Create an empty facts record.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Build sanitized facts from an arbitrary JSON value.
    ///
    /// Unknown keys, non-object inputs, unusable counts, and non-string GPU
    /// entries are dropped, matching the upstream normalizer.
    #[must_use]
    pub fn from_value(value: &serde_json::Value) -> Self {
        let Some(mapping) = value.as_object() else {
            return Self::default();
        };
        let read_text = |key: &str| {
            mapping
                .get(key)
                .and_then(serde_json::Value::as_str)
                .map(|text| clean_text(text, FACT_TEXT_MAX))
                .filter(|text| !text.is_empty())
        };
        let read_count = |key: &str| {
            mapping
                .get(key)
                .and_then(serde_json::Value::as_u64)
                .and_then(|value| u32::try_from(value).ok())
                .filter(|count| *count > 0 && *count <= MAX_FACT_COUNT)
        };
        let gpus = mapping
            .get("gpus")
            .and_then(serde_json::Value::as_array)
            .map_or_else(Vec::new, |items| {
                items
                    .iter()
                    .take(MAX_FACTS_GPUS)
                    .filter_map(serde_json::Value::as_str)
                    .map(|gpu| clean_text(gpu, FACT_TEXT_MAX))
                    .filter(|gpu| !gpu.is_empty())
                    .collect::<Vec<_>>()
            });
        Self {
            os: read_text("os"),
            arch: read_text("arch"),
            hostname: read_text("hostname"),
            username: read_text("username"),
            home: read_text("home"),
            cpu: read_text("cpu"),
            cores: read_count("cores"),
            memory_gb: read_count("memory_gb"),
            gpus,
        }
    }

    /// Return a sanitized copy of these facts.
    #[must_use]
    pub fn normalized(&self) -> Self {
        Self {
            os: normalize_optional_text(self.os.as_deref()),
            arch: normalize_optional_text(self.arch.as_deref()),
            hostname: normalize_optional_text(self.hostname.as_deref()),
            username: normalize_optional_text(self.username.as_deref()),
            home: normalize_optional_text(self.home.as_deref()),
            cpu: normalize_optional_text(self.cpu.as_deref()),
            cores: self
                .cores
                .filter(|count| *count > 0 && *count <= MAX_FACT_COUNT),
            memory_gb: self
                .memory_gb
                .filter(|count| *count > 0 && *count <= MAX_FACT_COUNT),
            gpus: self
                .gpus
                .iter()
                .take(MAX_FACTS_GPUS)
                .filter_map(|gpu| normalize_optional_text(Some(gpu.as_str())))
                .collect(),
        }
    }

    /// Normalize every field in place.
    pub fn normalize_in_place(&mut self) {
        *self = self.normalized();
    }

    /// Whether no fact is set.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.os.is_none()
            && self.arch.is_none()
            && self.hostname.is_none()
            && self.username.is_none()
            && self.home.is_none()
            && self.cpu.is_none()
            && self.cores.is_none()
            && self.memory_gb.is_none()
            && self.gpus.is_empty()
    }

    /// Validate that these facts already satisfy the canonical bounds.
    pub fn validate(&self) -> HermesResult<()> {
        for (name, value) in [
            ("os", self.os.as_deref()),
            ("arch", self.arch.as_deref()),
            ("hostname", self.hostname.as_deref()),
            ("username", self.username.as_deref()),
            ("home", self.home.as_deref()),
            ("cpu", self.cpu.as_deref()),
        ] {
            if let Some(text) = value {
                validate_fact_text(name, text)?;
            }
        }
        if let Some(cores) = self.cores {
            validate_fact_count("cores", cores)?;
        }
        if let Some(memory_gb) = self.memory_gb {
            validate_fact_count("memory_gb", memory_gb)?;
        }
        if self.gpus.len() > MAX_FACTS_GPUS {
            return Err(HermesError::Validation(format!(
                "machine facts may contain at most {MAX_FACTS_GPUS} GPUs"
            )));
        }
        for gpu in &self.gpus {
            validate_fact_text("gpus", gpu)?;
        }
        Ok(())
    }

    /// Format the upstream hardware summary line for these facts.
    #[must_use]
    pub fn hardware_summary(&self) -> String {
        hardware_summary(Some(self))
    }
}

impl<'de> Deserialize<'de> for MachineFacts {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let value = serde_json::Value::deserialize(deserializer)?;
        Ok(Self::from_value(&value))
    }
}

/// Persisted facts for one machine, bound to the SSH target they were measured on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StoredMachineFacts {
    /// SSH target (`[user@]host:port`) the facts were measured on.
    pub target: String,
    /// Sanitized hardware facts measured on that target.
    #[serde(default)]
    pub facts: MachineFacts,
}

/// Versioned sidecar snapshot of stored machine facts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFactsSnapshot {
    /// Sidecar document version.
    pub version: u32,
    /// Stored facts keyed by normalized connection id.
    pub machines: BTreeMap<String, StoredMachineFacts>,
}

impl Default for MachineFactsSnapshot {
    fn default() -> Self {
        Self {
            version: MACHINE_FACTS_DOCUMENT_VERSION,
            machines: BTreeMap::new(),
        }
    }
}

impl MachineFactsSnapshot {
    /// Project a unified sidecar document onto target-bound hardware facts.
    fn from_unified(snapshot: UnifiedSidecarSnapshot) -> Self {
        let mut machines = BTreeMap::new();
        for (id, entry) in snapshot.machines {
            if let (Some(target), Some(facts)) = (entry.target, entry.facts)
                && !facts.is_empty()
            {
                machines.insert(id, StoredMachineFacts { target, facts });
            }
        }
        Self {
            version: snapshot.version,
            machines,
        }
    }

    /// Facts for `connection_id` only when they were measured on `ssh_target`.
    #[must_use]
    pub fn facts_for(&self, connection_id: &str, ssh_target: &str) -> Option<MachineFacts> {
        let id = connection_id.to_ascii_lowercase();
        self.machines
            .get(&id)
            .filter(|stored| stored.target.as_str() == ssh_target)
            .map(|stored| stored.facts.normalized())
            .filter(|facts| !facts.is_empty())
    }
}

/// Hardened store for machine hardware facts inside the unified sidecar.
///
/// Hardware facts share `gateway-connection-notes.json` with user notes and
/// target bindings, matching upstream `hermes_cli/machine_notes.py`.
///
/// On Unix, a transaction opens one pinned parent directory descriptor and
/// runs the `<sidecar>.lock` directory lock, bounded sidecar read, corrupt
/// backup write, atomic owner-only `0600` replacement, and lock release
/// relative to that single descriptor without following symlinks. On non-Unix
/// targets such as Windows, under `#![forbid(unsafe_code)]` sidecar files rely
/// on [`PathPolicy`] confinement and the user profile directory's inherited
/// DACL for access control, matching the workspace `hermes-core` and
/// `hermes-security` policy; writes use [`PathPolicy`]'s verified atomic
/// replacement so existing sidecar files are replaced cleanly.
#[derive(Debug, Clone)]
pub struct MachineFactsStore {
    path: PathBuf,
}

impl MachineFactsStore {
    /// Create a store for `<root>/gateway-connection-notes.json`.
    pub fn new(root: impl AsRef<Path>) -> Self {
        Self::at_path(root.as_ref().join(MACHINE_FACTS_FILE_NAME))
    }

    /// Create a store at an explicit sidecar file path.
    pub fn at_path(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// Sidecar file path managed by this store.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Load the versioned sidecar snapshot.
    ///
    /// A missing or corrupt document reads as an empty snapshot, matching the
    /// upstream rule that unreadable notes never stop machines from listing.
    /// Symlinks, traversal, oversized files, and unsupported versions are
    /// refused with an error.
    pub fn load(&self) -> HermesResult<MachineFactsSnapshot> {
        let unified = load_unified_sidecar(&self.path, FACTS_SIDECAR_LABEL)?;
        Ok(MachineFactsSnapshot::from_unified(unified))
    }

    /// Best-effort snapshot load for prompt and list rendering.
    #[must_use]
    pub fn load_best_effort(&self) -> MachineFactsSnapshot {
        self.load().unwrap_or_default()
    }

    /// Facts for `connection_id` when bound to `ssh_target`.
    ///
    /// Facts measured on a different address are never returned, so they never
    /// follow a machine row to another host.
    pub fn get(&self, connection_id: &str, ssh_target: &str) -> HermesResult<Option<MachineFacts>> {
        let id = normalize_connection_id(connection_id)?;
        let target = validate_target_binding(ssh_target)?;
        let snapshot = self.load()?;
        Ok(snapshot.facts_for(&id, &target))
    }

    /// Best-effort lookup for `connection_id` bound to `ssh_target`.
    #[must_use]
    pub fn get_best_effort(&self, connection_id: &str, ssh_target: &str) -> Option<MachineFacts> {
        self.get(connection_id, ssh_target).ok().flatten()
    }

    /// Persist sanitized facts for `connection_id`, bound to `ssh_target`.
    ///
    /// Empty facts clear only this machine's `facts` and `target` fields; an
    /// existing user `description` is preserved. Unchanged values do not
    /// rewrite the file, and a corrupt existing document is backed up before a
    /// fresh versioned document replaces it. Every mutation is serialized by a
    /// cross-process `<sidecar>.lock` directory lock shared with the upstream
    /// CLI and Electron desktop writers.
    pub fn save_facts(
        &self,
        connection_id: &str,
        ssh_target: &str,
        facts: &MachineFacts,
    ) -> HermesResult<()> {
        let id = normalize_connection_id(connection_id)?;
        let target = validate_target_binding(ssh_target)?;
        let normalized = facts.normalized();
        let (after_facts, after_target) = if normalized.is_empty() {
            (None, None)
        } else {
            (Some(normalized), Some(target))
        };
        mutate_unified_sidecar(&self.path, FACTS_SIDECAR_LABEL, move |snapshot| {
            let before = snapshot.entry(&id);
            if before.facts == after_facts && before.target == after_target {
                return Ok(((), false));
            }
            let entry = UnifiedMachineEntry {
                facts: after_facts,
                target: after_target,
                ..before
            };
            snapshot.store_entry(id, entry);
            Ok(((), true))
        })
    }

    /// Alias for [`MachineFactsStore::save_facts`].
    pub fn save(
        &self,
        connection_id: &str,
        ssh_target: &str,
        facts: &MachineFacts,
    ) -> HermesResult<()> {
        self.save_facts(connection_id, ssh_target, facts)
    }

    /// Remove the facts and target binding for `connection_id`, reporting
    /// whether any existed.
    ///
    /// An existing user note is preserved; the machine entry itself is deleted
    /// only when both `description` and `facts` are empty.
    pub fn remove(&self, connection_id: &str) -> HermesResult<bool> {
        let id = normalize_connection_id(connection_id)?;
        mutate_unified_sidecar(&self.path, FACTS_SIDECAR_LABEL, move |snapshot| {
            let before = snapshot.entry(&id);
            if before.facts.is_none() && before.target.is_none() {
                return Ok((false, false));
            }
            let entry = UnifiedMachineEntry {
                facts: None,
                target: None,
                ..before
            };
            snapshot.store_entry(id, entry);
            Ok((true, true))
        })
    }

    /// Alias for [`MachineFactsStore::remove`].
    pub fn remove_facts(&self, connection_id: &str) -> HermesResult<bool> {
        self.remove(connection_id)
    }

    /// Alias for [`MachineFactsStore::remove`].
    pub fn clear(&self, connection_id: &str) -> HermesResult<bool> {
        self.remove(connection_id)
    }
}

/// Human-readable label for machine facts sidecar errors.
const FACTS_SIDECAR_LABEL: &str = "machine facts sidecar";

/// Clean `value` onto one line, redacted and bounded to `limit` characters.
///
/// Terminal escape sequences are removed whole, whitespace and control runs
/// collapse to one ASCII space, invisible bidirectional and zero-width format
/// characters are dropped, credential shapes are redacted, and the returned
/// text is trimmed before and after the character bound. This matches the
/// upstream `clean_text` one-line contract while hardening prompt-facing text.
#[must_use]
pub fn clean_text(value: &str, limit: usize) -> String {
    if limit == 0 {
        return String::new();
    }
    let bounded = truncate_to_char_boundary(value, MAX_RAW_TEXT_BYTES);
    let stripped = strip_terminal_escapes(bounded);
    let collapsed = collapse_prompt_text(&stripped);
    let redacted = Redactor::redact_text(&collapsed, None);
    let sanitized = collapse_prompt_text(&redacted);
    let truncated: String = sanitized.chars().take(limit).collect();
    truncated.trim_end().to_owned()
}

/// Normalize a user-authored machine description (maximum [`DESCRIPTION_MAX`]).
#[must_use]
pub fn normalize_description(value: &str) -> String {
    clean_text(value, DESCRIPTION_MAX)
}

/// Normalize arbitrary JSON facts, dropping unknown keys and unusable values.
#[must_use]
pub fn normalize_facts(raw: &serde_json::Value) -> MachineFacts {
    MachineFacts::from_value(raw)
}

/// Map `uname -s`, `sys.platform`, or a descriptor OS string to its display name.
#[must_use]
pub fn os_name(raw: &str) -> String {
    let key = raw.trim().to_ascii_lowercase();
    if key.starts_with("mingw") || key.starts_with("msys") || key.starts_with("cygwin") {
        return "Windows".to_owned();
    }
    match key.as_str() {
        "linux" => "Linux".to_owned(),
        "darwin" | "macos" => "macOS".to_owned(),
        "windows" | "win32" => "Windows".to_owned(),
        _ => raw.to_owned(),
    }
}

/// Return the remote shell command printing `HERMES_FACT` lines.
///
/// The script is quoted for the login shell sshd invokes, escaping both single
/// quotes and backslashes outside the quotes so fish and POSIX shells decode
/// the same command.
#[must_use]
pub fn facts_probe_command() -> String {
    format!(
        "sh -c {} 2>/dev/null || true",
        login_shell_quote(FACTS_PROBE_SCRIPT)
    )
}

/// Split probe output into `(other lines, fact lines)`.
#[must_use]
pub fn split_probe_output(stdout: &str) -> (Vec<String>, Vec<String>) {
    let mut other = Vec::new();
    let mut facts = Vec::new();
    for raw_line in split_probe_lines(stdout) {
        let line = raw_line.trim();
        if let Some(fact) = line.strip_prefix(MACHINE_FACT_PROBE_MARK) {
            facts.push(fact.to_owned());
        } else {
            other.push(line.to_owned());
        }
    }
    (other, facts)
}

/// Format one NVIDIA-style GPU fact line value.
///
/// `NVIDIA GeForce RTX 4090, 24564` becomes `NVIDIA GeForce RTX 4090 (24 GB)`.
/// A GPU without dedicated memory (`[N/A]`, Apple silicon, NVIDIA Spark) uses
/// the machine's memory and becomes `name (shared memory)`.
#[must_use]
pub fn format_gpu_fact(raw: &str) -> String {
    let Some((name, memory)) = raw.rsplit_once(", ") else {
        return raw.to_owned();
    };
    if name.is_empty() {
        return raw.to_owned();
    }
    if let Some(mebibytes) = parse_ascii_u128(memory) {
        let gibibytes = round_div_ties_even(mebibytes, 1024);
        format!("{name} ({gibibytes} GB)")
    } else {
        format!("{name} (shared memory)")
    }
}

/// Parse probe output into sanitized [`MachineFacts`].
pub fn parse_facts<I, S>(
    uname_s: &str,
    uname_m: &str,
    hostname: &str,
    fact_lines: I,
) -> MachineFacts
where
    I: IntoIterator<Item = S>,
    S: AsRef<str>,
{
    let arch = match uname_m {
        "aarch64" => "arm64",
        "x86_64" | "amd64" => "x64",
        other => other,
    };
    let mut os = Some(os_name(uname_s));
    let mut arch = Some(arch.to_owned());
    let mut hostname = Some(hostname.to_owned());
    let mut username: Option<String> = None;
    let mut home: Option<String> = None;
    let mut cpu: Option<String> = None;
    let mut cores: Option<u32> = None;
    let mut memory_gb: Option<u32> = None;
    let mut gpus: Vec<String> = Vec::new();
    for line in fact_lines {
        let line = line.as_ref();
        let (key, value) = line.split_once('=').unwrap_or((line, ""));
        match key {
            "gpu" => gpus.push(format_gpu_fact(value)),
            "memory_kb" => {
                memory_gb = parse_ascii_u128(value).map_or(Some(0), |kilobytes| {
                    u32::try_from(round_div_ties_even(kilobytes, 1_048_576)).ok()
                });
            }
            "cores" => {
                cores = parse_ascii_u128(value).and_then(|parsed| u32::try_from(parsed).ok());
            }
            "os" => os = Some(value.to_owned()),
            "arch" => arch = Some(value.to_owned()),
            "hostname" => hostname = Some(value.to_owned()),
            "username" => username = Some(value.to_owned()),
            "home" => home = Some(value.to_owned()),
            "cpu" => cpu = Some(value.to_owned()),
            _ => {}
        }
    }
    let mut facts = MachineFacts {
        os,
        arch,
        hostname,
        username,
        home,
        cpu,
        cores,
        memory_gb,
        gpus,
    };
    facts.normalize_in_place();
    facts
}

/// Format the upstream hardware summary line.
///
/// For example:
/// `Linux arm64, Cortex-X925, 20 cores, 122 GB memory, GPU: NVIDIA GB10 (shared memory)`.
#[must_use]
pub fn hardware_summary(facts: Option<&MachineFacts>) -> String {
    let Some(facts) = facts else {
        return String::new();
    };
    let known = facts.normalized();
    let mut parts: Vec<String> = Vec::new();
    let mut os_arch: Vec<&str> = Vec::new();
    if let Some(os) = &known.os {
        os_arch.push(os.as_str());
    }
    if let Some(arch) = &known.arch {
        os_arch.push(arch.as_str());
    }
    if !os_arch.is_empty() {
        parts.push(os_arch.join(" "));
    }
    if let Some(cpu) = &known.cpu {
        parts.push(cpu.clone());
    }
    if let Some(cores) = known.cores {
        parts.push(format!("{cores} cores"));
    }
    if let Some(memory_gb) = known.memory_gb {
        parts.push(format!("{memory_gb} GB memory"));
    }
    if !known.gpus.is_empty() {
        let mut counts: Vec<(&str, usize)> = Vec::new();
        for gpu in &known.gpus {
            if let Some((_, count)) = counts.iter_mut().find(|(name, _)| *name == gpu.as_str()) {
                *count += 1;
            } else {
                counts.push((gpu.as_str(), 1));
            }
        }
        let counted: Vec<String> = counts
            .into_iter()
            .map(|(name, count)| {
                if count > 1 {
                    format!("{count}x {name}")
                } else {
                    name.to_owned()
                }
            })
            .collect();
        parts.push(format!("GPU: {}", counted.join(" + ")));
    }
    parts.join(", ")
}

/// One machine entry inside the unified `gateway-connection-notes.json` document.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct UnifiedMachineEntry {
    /// Sanitized user-authored description.
    pub(crate) description: Option<String>,
    /// Sanitized hardware facts measured or declared for the machine.
    pub(crate) facts: Option<MachineFacts>,
    /// SSH target binding the facts were measured on.
    pub(crate) target: Option<String>,
}

impl UnifiedMachineEntry {
    /// Whether the entry carries neither a description nor hardware facts.
    fn is_empty(&self) -> bool {
        self.description.is_none() && self.facts.is_none()
    }
}

/// Parsed unified sidecar document shared by the notes and facts stores.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct UnifiedSidecarSnapshot {
    /// Sidecar document version.
    pub(crate) version: u32,
    /// Stored machine entries keyed by normalized connection id.
    pub(crate) machines: BTreeMap<String, UnifiedMachineEntry>,
}

impl Default for UnifiedSidecarSnapshot {
    fn default() -> Self {
        Self {
            version: MACHINE_SIDECAR_DOCUMENT_VERSION,
            machines: BTreeMap::new(),
        }
    }
}

impl UnifiedSidecarSnapshot {
    /// Return a copy of the entry for `id`, or an empty entry when absent.
    pub(crate) fn entry(&self, id: &str) -> UnifiedMachineEntry {
        self.machines.get(id).cloned().unwrap_or_default()
    }

    /// Store `entry` under `id`, deleting the machine entry when both its
    /// description and facts are empty.
    pub(crate) fn store_entry(&mut self, id: String, entry: UnifiedMachineEntry) {
        if entry.is_empty() {
            self.machines.remove(&id);
        } else {
            self.machines.insert(id, entry);
        }
    }
}

/// State of a unified sidecar document read from disk.
enum UnifiedSidecarState {
    /// The sidecar file does not exist yet.
    Missing,
    /// The sidecar file parsed cleanly.
    Valid(UnifiedSidecarSnapshot),
    /// The sidecar file exists but is not usable; raw bytes are retained so a
    /// writer can preserve them as a corrupt backup.
    Corrupt(Vec<u8>),
}

/// Normalize a sidecar connection id key to its canonical lowercase form.
pub(crate) fn normalize_connection_id(raw: &str) -> HermesResult<String> {
    if raw.is_empty() || raw.len() > MAX_CONNECTION_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "machine connection id must contain between 1 and {MAX_CONNECTION_ID_BYTES} bytes"
        )));
    }
    if raw.trim() != raw {
        return Err(HermesError::Validation(
            "machine connection id must not have surrounding whitespace".to_owned(),
        ));
    }
    if raw.chars().any(|character| {
        character.is_control() || character.is_whitespace() || character == '\u{feff}'
    }) {
        return Err(HermesError::Validation(
            "machine connection id must not contain control characters, invisible markers, or whitespace"
                .to_owned(),
        ));
    }
    if matches!(raw, "." | "..") {
        return Err(HermesError::Validation(
            "machine connection id must not be '.' or '..'".to_owned(),
        ));
    }
    Ok(raw.to_ascii_lowercase())
}

/// Validate an SSH target binding used to tie facts to one address.
pub(crate) fn validate_target_binding(raw: &str) -> HermesResult<String> {
    if raw.is_empty() || raw.len() > 512 {
        return Err(HermesError::Validation(
            "SSH target binding must contain between 1 and 512 bytes".to_owned(),
        ));
    }
    if raw.trim() != raw {
        return Err(HermesError::Validation(
            "SSH target binding must not have surrounding whitespace".to_owned(),
        ));
    }
    if raw
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Validation(
            "SSH target binding must not contain control characters or whitespace".to_owned(),
        ));
    }
    Ok(raw.to_owned())
}

/// Pinned sidecar location with its confined transaction directory.
///
/// On Unix the parent directory is opened once through
/// [`PathPolicy::open_or_create_private_dir`] and every step of a read or
/// read-modify-write transaction (directory-lock acquisition, bounded read,
/// corrupt backup, atomic replacement, and lock release) runs relative to that
/// single pinned descriptor. On non-Unix targets the [`PathPolicy`] confinement
/// is used for the same operations by path.
struct SidecarLocation {
    parent: PathBuf,
    file_name: String,
    #[cfg(unix)]
    dir_fd: OwnedFd,
    #[cfg(not(unix))]
    policy: PathPolicy,
}

impl SidecarLocation {
    /// Validate the sidecar name and parent, then pin the parent directory.
    fn resolve(path: &Path, label: &str) -> HermesResult<Self> {
        let file_name = path.file_name().and_then(OsStr::to_str).ok_or_else(|| {
            HermesError::Validation(format!(
                "{label} path has no valid file name: {}",
                path.display()
            ))
        })?;
        validate_sidecar_file_name(file_name, path, label)?;
        let raw_parent = path
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        if raw_parent
            .components()
            .any(|component| matches!(component, Component::ParentDir))
        {
            return Err(HermesError::Security(format!(
                "refusing parent-directory traversal in {label} path: {}",
                path.display()
            )));
        }
        ensure_private_dir(raw_parent)?;
        #[cfg(unix)]
        {
            let parent = std::fs::canonicalize(raw_parent).map_err(|error| {
                HermesError::Security(format!(
                    "refusing {label} parent directory '{}': {error}",
                    raw_parent.display()
                ))
            })?;
            let dir_fd = PathPolicy::open_or_create_private_dir(&parent)?;
            Ok(Self {
                parent,
                file_name: file_name.to_owned(),
                dir_fd,
            })
        }
        #[cfg(not(unix))]
        {
            let policy = PathPolicy::new(raw_parent)?;
            Ok(Self {
                parent: policy.root().to_path_buf(),
                file_name: file_name.to_owned(),
                policy,
            })
        }
    }

    /// `<sidecar>.lock` directory name shared with every writer of this sidecar.
    ///
    /// Matches upstream `hermes_cli/ui_preferences.py`, which uses
    /// `path.with_name(path.name + ".lock")` so Rust, Python CLI, and Electron
    /// desktop writers exclude each other on the same lock directory.
    fn lock_dir_name(&self) -> String {
        let file_name = self.file_name.as_str();
        format!("{file_name}{SIDECAR_LOCK_DIR_SUFFIX}")
    }

    /// Read and parse the sidecar through the single pinned transaction directory.
    #[cfg(unix)]
    fn read_state(&self, dir_fd: &OwnedFd, label: &str) -> HermesResult<UnifiedSidecarState> {
        match PathPolicy::open_regular_read_in_dir(dir_fd, &self.file_name) {
            Ok(Some(file)) => self.read_opened_state(file, label),
            Ok(None) => Ok(UnifiedSidecarState::Missing),
            Err(error) if error.kind() == ErrorKind::InvalidData => {
                Err(HermesError::Security(format!(
                    "refusing unsafe {label} read target '{}': {error}",
                    self.display_path().display()
                )))
            }
            Err(error) => Err(HermesError::Io(error)),
        }
    }

    /// Read and parse the sidecar through [`PathPolicy::open_read`].
    #[cfg(not(unix))]
    fn read_state(&self, label: &str) -> HermesResult<UnifiedSidecarState> {
        let file = match self.policy.open_read(Path::new(self.file_name.as_str())) {
            Ok(file) => file,
            Err(HermesError::Io(error)) if error.kind() == ErrorKind::NotFound => {
                return Ok(UnifiedSidecarState::Missing);
            }
            Err(error) => return Err(error),
        };
        self.read_opened_state(file, label)
    }

    /// Bound, parse, and classify one opened sidecar file.
    fn read_opened_state(&self, file: File, label: &str) -> HermesResult<UnifiedSidecarState> {
        let metadata = file.metadata()?;
        if metadata.len() > MAX_MACHINE_SIDECAR_BYTES {
            return Err(HermesError::Security(format!(
                "{label} exceeds the {MAX_MACHINE_SIDECAR_BYTES}-byte limit: {}",
                self.display_path().display()
            )));
        }
        let max_bytes = usize::try_from(MAX_MACHINE_SIDECAR_BYTES)
            .map_err(|_| HermesError::Storage(format!("{label} size limit is not addressable")))?;
        let mut bytes = Vec::new();
        file.take(MAX_MACHINE_SIDECAR_BYTES.saturating_add(1))
            .read_to_end(&mut bytes)?;
        if bytes.len() > max_bytes {
            return Err(HermesError::Security(format!(
                "{label} exceeds the {MAX_MACHINE_SIDECAR_BYTES}-byte limit: {}",
                self.display_path().display()
            )));
        }
        match parse_unified_document(&bytes, label)? {
            Some(snapshot) => Ok(UnifiedSidecarState::Valid(snapshot)),
            None => Ok(UnifiedSidecarState::Corrupt(bytes)),
        }
    }

    /// Path rendered in sidecar error messages.
    fn display_path(&self) -> PathBuf {
        self.parent.join(&self.file_name)
    }

    /// Atomically write `bytes` to one file name through the pinned directory.
    #[cfg(unix)]
    fn write_named_atomic_in_dir(
        dir_fd: &OwnedFd,
        file_name: &str,
        bytes: &[u8],
        label: &str,
    ) -> HermesResult<()> {
        PathPolicy::write_atomic_in_dir(dir_fd, file_name, bytes).map_err(|error| {
            if error.kind() == ErrorKind::InvalidData {
                HermesError::Security(format!(
                    "refusing unsafe {label} write target '{file_name}': {error}"
                ))
            } else {
                HermesError::Io(error)
            }
        })
    }

    /// Atomically write `bytes` to one file name beneath the pinned parent.
    ///
    /// On non-Unix targets such as Windows, under `#![forbid(unsafe_code)]`,
    /// sidecar files rely on [`PathPolicy`] confinement and the user profile
    /// directory's inherited DACL for access control, matching the workspace
    /// `hermes-core` and `hermes-security` policy. [`PathPolicy::write_atomic`]
    /// re-verifies the confined parent chain and target around the replacing
    /// rename, so an existing sidecar or corrupt-backup file is replaced
    /// cleanly.
    #[cfg(not(unix))]
    fn write_named_atomic(&self, file_name: &str, bytes: &[u8], label: &str) -> HermesResult<()> {
        let _ = label;
        self.policy.write_atomic(Path::new(file_name), bytes, false)
    }
}

/// Validate that a sidecar file name is one normal path component.
fn validate_sidecar_file_name(file_name: &str, path: &Path, label: &str) -> HermesResult<()> {
    let mut components = Path::new(file_name).components();
    let valid = matches!(
        (components.next(), components.next()),
        (Some(Component::Normal(_)), None)
    ) && !file_name.contains('\0');
    if valid {
        Ok(())
    } else {
        Err(HermesError::Validation(format!(
            "{label} path has no valid file name: {}",
            path.display()
        )))
    }
}

/// Serialize sidecar mutations inside one process before taking the directory lock.
fn sidecar_process_lock() -> HermesResult<MutexGuard<'static, ()>> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
        .lock()
        .map_err(|_| HermesError::Storage("machine sidecar lock is poisoned".to_owned()))
}

/// Exclusive cross-process sidecar lock held for one read-modify-write.
///
/// The in-process mutex serializes waiting threads while the `<sidecar>.lock`
/// directory serializes Rust, Python CLI, and Electron desktop writers. The
/// lock is released in [`Drop`] before the in-process mutex field is dropped,
/// so waiting threads never overtake a live directory lock.
struct SidecarLock<'a> {
    #[cfg(unix)]
    dir_fd: &'a OwnedFd,
    #[cfg(not(unix))]
    policy: &'a PathPolicy,
    lock_name: String,
    token: String,
    _process: MutexGuard<'static, ()>,
}

impl Drop for SidecarLock<'_> {
    fn drop(&mut self) {
        #[cfg(unix)]
        release_sidecar_lock(self.dir_fd, &self.lock_name, &self.token);
        #[cfg(not(unix))]
        release_sidecar_lock(self.policy, &self.lock_name, &self.token);
    }
}

/// Build a fresh upstream-format lock owner token (`<pid>-<16 hex digits>`).
///
/// Matches `hermes_cli/ui_preferences.py`'s
/// `f"{os.getpid()}-{secrets.token_hex(8)}"` so the `owner` file is readable by
/// the Python CLI and Electron desktop writers sharing the same lock directory.
fn fresh_sidecar_lock_token() -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let uuid = uuid::Uuid::new_v4();
    let mut token = String::with_capacity(32);
    token.push_str(&std::process::id().to_string());
    token.push('-');
    for &byte in &uuid.as_bytes()[..8] {
        token.push(char::from(HEX[usize::from(byte >> 4)]));
        token.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    token
}

/// Whether owner bytes match `token`, tolerating a UTF-8 BOM as upstream `utf-8-sig` does.
fn lock_owner_bytes_match(bytes: &[u8], token: &str) -> bool {
    let owner = match bytes {
        [0xEF, 0xBB, 0xBF, rest @ ..] => rest,
        _ => bytes,
    };
    owner == token.as_bytes()
}

/// Flags for opening the lock directory relative to the pinned parent.
#[cfg(unix)]
fn nofollow_dir_flags() -> OFlags {
    OFlags::RDONLY | OFlags::DIRECTORY | OFlags::NOFOLLOW | OFlags::CLOEXEC
}

/// Convert a pinned directory's modification time into a [`SystemTime`].
#[cfg(unix)]
fn stat_modified_time(stat: &rustix::fs::Stat) -> Option<SystemTime> {
    let seconds = u64::try_from(stat.st_mtime).ok()?;
    let nanoseconds = u32::try_from(stat.st_mtime_nsec).ok()?.min(999_999_999);
    UNIX_EPOCH.checked_add(Duration::new(seconds, nanoseconds))
}

/// Open the lock directory relative to the pinned parent without following symlinks.
#[cfg(unix)]
fn open_lock_dir(dir_fd: &OwnedFd, lock_dir_name: &str) -> HermesResult<OwnedFd> {
    openat(dir_fd, lock_dir_name, nofollow_dir_flags(), Mode::empty()).map_err(|error| {
        if error == Errno::LOOP || error == Errno::NOTDIR {
            HermesError::Security(format!(
                "refusing unsafe machine sidecar lock directory '{lock_dir_name}': {error}"
            ))
        } else {
            HermesError::Io(std::io::Error::from(error))
        }
    })
}

/// Read the bounded owner file inside an already pinned lock directory.
#[cfg(unix)]
fn read_lock_owner_bytes(lock_dir_fd: &OwnedFd) -> Option<Vec<u8>> {
    let Ok(Some(file)) = PathPolicy::open_regular_read_in_dir(lock_dir_fd, SIDECAR_LOCK_OWNER_FILE)
    else {
        return None;
    };
    let mut bytes = Vec::new();
    file.take(MAX_LOCK_OWNER_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .ok()?;
    Some(bytes)
}

/// Whether the pinned lock directory still carries our owner token.
#[cfg(unix)]
fn lock_owner_matches_in_dir(lock_dir_fd: &OwnedFd, token: &str) -> bool {
    read_lock_owner_bytes(lock_dir_fd).is_some_and(|bytes| lock_owner_bytes_match(&bytes, token))
}

/// Write the owner token directly inside a freshly created lock directory.
///
/// Matches upstream `owner` creation with one truncating `openat` so a crash
/// never leaves helper files inside the lock directory that stale reaping
/// cannot remove.
#[cfg(unix)]
fn write_lock_owner_in_dir(lock_dir_fd: &OwnedFd, token: &str) -> HermesResult<()> {
    let fd = openat(
        lock_dir_fd,
        SIDECAR_LOCK_OWNER_FILE,
        OFlags::WRONLY
            | OFlags::CREATE
            | OFlags::TRUNC
            | OFlags::NOFOLLOW
            | OFlags::NONBLOCK
            | OFlags::CLOEXEC,
        Mode::from_raw_mode(0o600),
    )
    .map_err(|error| {
        if error == Errno::LOOP || error == Errno::NOTDIR {
            HermesError::Security(format!(
                "refusing unsafe machine sidecar lock owner '{SIDECAR_LOCK_OWNER_FILE}': {error}"
            ))
        } else {
            HermesError::Io(std::io::Error::from(error))
        }
    })?;
    let mut file = File::from(fd);
    if !file.metadata()?.is_file() {
        return Err(HermesError::Security(format!(
            "refusing unsafe machine sidecar lock owner '{SIDECAR_LOCK_OWNER_FILE}': not a regular file"
        )));
    }
    file.write_all(token.as_bytes())?;
    Ok(())
}

/// Reap an abandoned lock directory whose age exceeds upstream `_LOCK_STALE_S`.
///
/// The lock directory is opened with `O_NOFOLLOW | O_DIRECTORY` relative to the
/// pinned parent so symbolic links and non-directories are never followed or
/// removed; the owner file and directory are then unlinked relative to the
/// pinned descriptors.
#[cfg(unix)]
fn break_if_stale_sidecar_lock_dir(dir_fd: &OwnedFd, lock_dir_name: &str) {
    let Ok(lock_dir_fd) = openat(dir_fd, lock_dir_name, nofollow_dir_flags(), Mode::empty()) else {
        return;
    };
    let Ok(stat) = fstat(lock_dir_fd.as_fd()) else {
        return;
    };
    if RustixFileType::from_raw_mode(stat.st_mode) != RustixFileType::Directory {
        return;
    }
    let Some(modified) = stat_modified_time(&stat) else {
        return;
    };
    let Some(age) = SystemTime::now().duration_since(modified).ok() else {
        return;
    };
    if age <= SIDECAR_LOCK_STALE {
        return;
    }
    let _ = unlinkat(
        lock_dir_fd.as_fd(),
        SIDECAR_LOCK_OWNER_FILE,
        AtFlags::empty(),
    );
    drop(lock_dir_fd);
    let _ = unlinkat(dir_fd, lock_dir_name, AtFlags::REMOVEDIR);
}

/// Remove the lock directory only while its `owner` token is still ours.
#[cfg(unix)]
fn release_sidecar_lock(dir_fd: &OwnedFd, lock_dir_name: &str, token: &str) {
    let Ok(lock_dir_fd) = openat(dir_fd, lock_dir_name, nofollow_dir_flags(), Mode::empty()) else {
        return;
    };
    if !lock_owner_matches_in_dir(&lock_dir_fd, token) {
        return;
    }
    let _ = unlinkat(
        lock_dir_fd.as_fd(),
        SIDECAR_LOCK_OWNER_FILE,
        AtFlags::empty(),
    );
    drop(lock_dir_fd);
    let _ = unlinkat(dir_fd, lock_dir_name, AtFlags::REMOVEDIR);
}

/// Take the in-process mutex and the exclusive `<sidecar>.lock` directory lock.
#[cfg(unix)]
fn acquire_sidecar_lock<'a>(
    dir_fd: &'a OwnedFd,
    lock_dir_name: &str,
) -> HermesResult<SidecarLock<'a>> {
    let process = sidecar_process_lock()?;
    let token = fresh_sidecar_lock_token();
    let deadline = Instant::now() + SIDECAR_LOCK_WAIT;
    loop {
        match PathPolicy::mkdir_private_at(dir_fd, lock_dir_name) {
            Ok(()) => {
                match open_lock_dir(dir_fd, lock_dir_name)
                    .and_then(|lock_dir_fd| write_lock_owner_in_dir(&lock_dir_fd, &token))
                {
                    Ok(()) => {
                        return Ok(SidecarLock {
                            dir_fd,
                            lock_name: lock_dir_name.to_owned(),
                            token,
                            _process: process,
                        });
                    }
                    Err(error) => {
                        let _ = PathPolicy::remove_empty_dir_in_dir(dir_fd, lock_dir_name);
                        return Err(error);
                    }
                }
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                break_if_stale_sidecar_lock_dir(dir_fd, lock_dir_name);
                if Instant::now() > deadline {
                    return Err(HermesError::Storage(format!(
                        "machine sidecar is busy: lock directory '{lock_dir_name}' is held by another writer"
                    )));
                }
                std::thread::sleep(SIDECAR_LOCK_POLL);
            }
            Err(error) if error.kind() == ErrorKind::InvalidData => {
                return Err(HermesError::Security(format!(
                    "refusing unsafe machine sidecar lock directory '{lock_dir_name}': {error}"
                )));
            }
            Err(error) => return Err(error.into()),
        }
    }
}

/// Write the owner token directly inside the confined lock directory.
#[cfg(not(unix))]
fn write_sidecar_lock_owner(
    policy: &PathPolicy,
    lock_dir_name: &str,
    token: &str,
) -> HermesResult<()> {
    let owner_relative = Path::new(lock_dir_name).join(SIDECAR_LOCK_OWNER_FILE);
    let resolved = policy.check_write(&owner_relative)?;
    if let Ok(metadata) = std::fs::symlink_metadata(&resolved)
        && (PathPolicy::metadata_is_link_or_reparse(&metadata) || !metadata.is_file())
    {
        return Err(HermesError::Security(format!(
            "refusing unsafe machine sidecar lock owner '{}'",
            owner_relative.display()
        )));
    }
    let mut options = std::fs::OpenOptions::new();
    options.write(true).create(true).truncate(true);
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        // FILE_FLAG_OPEN_REPARSE_POINT: never follow a planted reparse point.
        options.custom_flags(0x0020_0000);
    }
    let mut file = options.open(&resolved)?;
    let opened = file.metadata()?;
    if !opened.is_file() || PathPolicy::metadata_is_link_or_reparse(&opened) {
        return Err(HermesError::Security(format!(
            "refusing unsafe machine sidecar lock owner '{}'",
            owner_relative.display()
        )));
    }
    file.write_all(token.as_bytes())?;
    Ok(())
}

/// Whether the confined owner file matches `token` on non-Unix targets.
#[cfg(not(unix))]
fn lock_owner_matches(policy: &PathPolicy, lock_dir_name: &str, token: &str) -> bool {
    let owner_relative = Path::new(lock_dir_name).join(SIDECAR_LOCK_OWNER_FILE);
    let Ok(file) = policy.open_read(&owner_relative) else {
        return false;
    };
    let mut bytes = Vec::new();
    if file
        .take(MAX_LOCK_OWNER_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .is_err()
    {
        return false;
    }
    lock_owner_bytes_match(&bytes, token)
}

/// Reap an abandoned lock directory on non-Unix targets without following links.
#[cfg(not(unix))]
fn break_if_stale_sidecar_lock_dir(policy: &PathPolicy, lock_dir_name: &str) {
    let lock_relative = Path::new(lock_dir_name);
    let Ok(resolved_lock) = policy.check_write(lock_relative) else {
        return;
    };
    let Ok(lock_metadata) = std::fs::symlink_metadata(&resolved_lock) else {
        return;
    };
    if PathPolicy::metadata_is_link_or_reparse(&lock_metadata) || !lock_metadata.is_dir() {
        return;
    }
    let Ok(modified) = lock_metadata.modified() else {
        return;
    };
    let Some(age) = SystemTime::now().duration_since(modified).ok() else {
        return;
    };
    if age <= SIDECAR_LOCK_STALE {
        return;
    }
    let owner_path = resolved_lock.join(SIDECAR_LOCK_OWNER_FILE);
    if let Ok(owner_metadata) = std::fs::symlink_metadata(&owner_path)
        && !PathPolicy::metadata_is_link_or_reparse(&owner_metadata)
        && owner_metadata.is_file()
    {
        let _ = std::fs::remove_file(&owner_path);
    }
    let _ = std::fs::remove_dir(&resolved_lock);
}

/// Remove the lock directory only while its `owner` token is still ours.
#[cfg(not(unix))]
fn release_sidecar_lock(policy: &PathPolicy, lock_dir_name: &str, token: &str) {
    if !lock_owner_matches(policy, lock_dir_name, token) {
        return;
    }
    let lock_relative = Path::new(lock_dir_name);
    let Ok(resolved_lock) = policy.check_write(lock_relative) else {
        return;
    };
    let Ok(lock_metadata) = std::fs::symlink_metadata(&resolved_lock) else {
        return;
    };
    if PathPolicy::metadata_is_link_or_reparse(&lock_metadata) || !lock_metadata.is_dir() {
        return;
    }
    let owner_relative = lock_relative.join(SIDECAR_LOCK_OWNER_FILE);
    let Ok(resolved_owner) = policy.check_write(&owner_relative) else {
        return;
    };
    let Ok(owner_metadata) = std::fs::symlink_metadata(&resolved_owner) else {
        return;
    };
    if PathPolicy::metadata_is_link_or_reparse(&owner_metadata) || !owner_metadata.is_file() {
        return;
    }
    let _ = std::fs::remove_file(&resolved_owner);
    let _ = std::fs::remove_dir(&resolved_lock);
}

/// Take the in-process mutex and the confined `<sidecar>.lock` directory lock.
#[cfg(not(unix))]
fn acquire_sidecar_lock<'a>(
    policy: &'a PathPolicy,
    lock_dir_name: &str,
) -> HermesResult<SidecarLock<'a>> {
    let process = sidecar_process_lock()?;
    let token = fresh_sidecar_lock_token();
    let lock_relative = Path::new(lock_dir_name);
    let deadline = Instant::now() + SIDECAR_LOCK_WAIT;
    loop {
        let resolved_lock = policy.check_write(lock_relative)?;
        match std::fs::create_dir(&resolved_lock) {
            Ok(()) => {
                if let Err(error) = write_sidecar_lock_owner(policy, lock_dir_name, &token) {
                    let _ = std::fs::remove_dir(&resolved_lock);
                    return Err(error);
                }
                return Ok(SidecarLock {
                    policy,
                    lock_name: lock_dir_name.to_owned(),
                    token,
                    _process: process,
                });
            }
            Err(error) if error.kind() == ErrorKind::AlreadyExists => {
                break_if_stale_sidecar_lock_dir(policy, lock_dir_name);
                if Instant::now() > deadline {
                    return Err(HermesError::Storage(format!(
                        "machine sidecar is busy: lock directory '{lock_dir_name}' is held by another writer"
                    )));
                }
                std::thread::sleep(SIDECAR_LOCK_POLL);
            }
            Err(error) => return Err(error.into()),
        }
    }
}

/// Load the unified sidecar document, treating missing and corrupt files as empty.
pub(crate) fn load_unified_sidecar(
    path: &Path,
    label: &str,
) -> HermesResult<UnifiedSidecarSnapshot> {
    let location = SidecarLocation::resolve(path, label)?;
    #[cfg(unix)]
    let state = location.read_state(&location.dir_fd, label)?;
    #[cfg(not(unix))]
    let state = location.read_state(label)?;
    match state {
        UnifiedSidecarState::Valid(snapshot) => Ok(snapshot),
        UnifiedSidecarState::Missing | UnifiedSidecarState::Corrupt(_) => {
            Ok(UnifiedSidecarSnapshot::default())
        }
    }
}

/// Run one locked read-modify-write transaction over the unified sidecar.
///
/// `mutate` returns `(result, changed)`. The sidecar is rewritten only when
/// `changed` is `true`; a corrupt document is backed up beside the sidecar
/// before a fresh versioned document replaces it.
pub(crate) fn mutate_unified_sidecar<T>(
    path: &Path,
    label: &str,
    mutate: impl FnOnce(&mut UnifiedSidecarSnapshot) -> HermesResult<(T, bool)>,
) -> HermesResult<T> {
    let location = SidecarLocation::resolve(path, label)?;
    let lock_dir_name = location.lock_dir_name();
    #[cfg(unix)]
    let _lock = acquire_sidecar_lock(&location.dir_fd, &lock_dir_name)?;
    #[cfg(not(unix))]
    let _lock = acquire_sidecar_lock(&location.policy, &lock_dir_name)?;
    #[cfg(unix)]
    let state = location.read_state(&location.dir_fd, label)?;
    #[cfg(not(unix))]
    let state = location.read_state(label)?;
    let (mut snapshot, corrupt_bytes) = match state {
        UnifiedSidecarState::Valid(snapshot) => (snapshot, None),
        UnifiedSidecarState::Missing => (UnifiedSidecarSnapshot::default(), None),
        UnifiedSidecarState::Corrupt(bytes) => (UnifiedSidecarSnapshot::default(), Some(bytes)),
    };
    let (result, changed) = mutate(&mut snapshot)?;
    if !changed {
        return Ok(result);
    }
    if snapshot.machines.len() > MAX_MACHINE_SIDECAR_ENTRIES {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {MAX_MACHINE_SIDECAR_ENTRIES}-entry limit"
        )));
    }
    if let Some(bytes) = corrupt_bytes.as_deref() {
        #[cfg(unix)]
        {
            backup_corrupt_sidecar(&location, &location.dir_fd, bytes, label)?;
        }
        #[cfg(not(unix))]
        {
            backup_corrupt_sidecar(&location, bytes, label)?;
        }
    }
    let encoded = serialize_unified_snapshot(&snapshot)?;
    ensure_sidecar_size(&encoded, label)?;
    #[cfg(unix)]
    {
        SidecarLocation::write_named_atomic_in_dir(
            &location.dir_fd,
            &location.file_name,
            &encoded,
            label,
        )?;
    }
    #[cfg(not(unix))]
    {
        location.write_named_atomic(&location.file_name, &encoded, label)?;
    }
    Ok(result)
}

/// Parse a versioned sidecar document header.
fn parse_document_version(
    root: &serde_json::Map<String, serde_json::Value>,
    label: &str,
    expected: u32,
) -> HermesResult<u32> {
    match root.get("version") {
        None => Ok(expected),
        Some(raw) if raw.is_null() => Ok(expected),
        Some(raw) => match raw.as_u64().and_then(|value| u32::try_from(value).ok()) {
            Some(version) if version == expected => Ok(version),
            Some(version) => Err(HermesError::Storage(format!(
                "unsupported {label} version {version}, expected {expected}"
            ))),
            None => Err(HermesError::Storage(format!(
                "invalid {label} version field"
            ))),
        },
    }
}

/// Enforce the sidecar byte ceiling before writing.
fn ensure_sidecar_size(bytes: &[u8], label: &str) -> HermesResult<()> {
    let max_bytes = usize::try_from(MAX_MACHINE_SIDECAR_BYTES)
        .map_err(|_| HermesError::Storage(format!("{label} size limit is not addressable")))?;
    if bytes.len() > max_bytes {
        return Err(HermesError::Security(format!(
            "{label} exceeds the {MAX_MACHINE_SIDECAR_BYTES}-byte limit"
        )));
    }
    Ok(())
}

/// Build the corrupt backup file name beside the sidecar.
fn corrupt_backup_name(location: &SidecarLocation) -> String {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |elapsed| elapsed.as_millis());
    format!("{}.corrupt-{millis}", location.file_name.as_str())
}

/// Preserve a corrupt sidecar document beside the original before replacing it.
#[cfg(unix)]
fn backup_corrupt_sidecar(
    location: &SidecarLocation,
    dir_fd: &OwnedFd,
    bytes: &[u8],
    label: &str,
) -> HermesResult<()> {
    let backup_name = corrupt_backup_name(location);
    SidecarLocation::write_named_atomic_in_dir(dir_fd, &backup_name, bytes, label)
}

/// Preserve a corrupt sidecar document beside the original before replacing it.
#[cfg(not(unix))]
fn backup_corrupt_sidecar(
    location: &SidecarLocation,
    bytes: &[u8],
    label: &str,
) -> HermesResult<()> {
    let backup_name = corrupt_backup_name(location);
    location.write_named_atomic(&backup_name, bytes, label)
}

/// Parse the unified machine sidecar document.
fn parse_unified_document(
    bytes: &[u8],
    label: &str,
) -> HermesResult<Option<UnifiedSidecarSnapshot>> {
    let Ok(value) = serde_json::from_slice::<serde_json::Value>(bytes) else {
        return Ok(None);
    };
    let Some(root) = value.as_object() else {
        return Ok(None);
    };
    let version = parse_document_version(root, label, MACHINE_SIDECAR_DOCUMENT_VERSION)?;
    let mut machines = BTreeMap::new();
    if let Some(raw_machines) = root.get("machines") {
        let Some(entries) = raw_machines.as_object() else {
            return Ok(None);
        };
        if entries.len() > MAX_MACHINE_SIDECAR_ENTRIES {
            return Err(HermesError::Security(format!(
                "{label} exceeds the {MAX_MACHINE_SIDECAR_ENTRIES}-entry limit"
            )));
        }
        for (raw_id, raw_entry) in entries {
            let Some(id) = normalize_connection_id(raw_id).ok() else {
                continue;
            };
            let Some(entry) = raw_entry.as_object() else {
                continue;
            };
            let description = entry
                .get("description")
                .or_else(|| entry.get("note"))
                .and_then(serde_json::Value::as_str)
                .map(normalize_description)
                .filter(|description| !description.is_empty());
            let facts = entry
                .get("facts")
                .map(MachineFacts::from_value)
                .filter(|facts| !facts.is_empty());
            let target = entry
                .get("target")
                .and_then(serde_json::Value::as_str)
                .and_then(|raw| validate_target_binding(raw).ok());
            let record = UnifiedMachineEntry {
                description,
                facts,
                target,
            };
            if record.is_empty() {
                continue;
            }
            machines.insert(id, record);
        }
    }
    Ok(Some(UnifiedSidecarSnapshot { version, machines }))
}

/// Serialize the unified machine sidecar document with its version.
fn serialize_unified_snapshot(snapshot: &UnifiedSidecarSnapshot) -> HermesResult<Vec<u8>> {
    #[derive(Serialize)]
    struct WireEntry<'a> {
        #[serde(skip_serializing_if = "Option::is_none")]
        description: Option<&'a str>,
        #[serde(skip_serializing_if = "Option::is_none")]
        facts: Option<&'a MachineFacts>,
        #[serde(skip_serializing_if = "Option::is_none")]
        target: Option<&'a str>,
    }

    #[derive(Serialize)]
    struct Wire<'a> {
        version: u32,
        machines: BTreeMap<&'a str, WireEntry<'a>>,
    }

    let machines = snapshot
        .machines
        .iter()
        .filter(|(_, entry)| !entry.is_empty())
        .map(|(id, entry)| {
            (
                id.as_str(),
                WireEntry {
                    description: entry.description.as_deref(),
                    facts: entry.facts.as_ref(),
                    target: entry.target.as_deref(),
                },
            )
        })
        .collect();
    Ok(serde_json::to_vec(&Wire {
        version: snapshot.version,
        machines,
    })?)
}

/// Collapse whitespace and control runs into single spaces, dropping invisible
/// format characters, and trim the ends.
fn collapse_prompt_text(input: &str) -> String {
    let mut clean = String::with_capacity(input.len().min(1024));
    let mut pending_space = false;
    let mut has_content = false;
    for character in input.chars() {
        if is_invisible_format_char(character) {
            continue;
        }
        if character.is_whitespace() || character.is_control() {
            if has_content {
                pending_space = true;
            }
            continue;
        }
        if pending_space {
            clean.push(' ');
            pending_space = false;
        }
        clean.push(character);
        has_content = true;
    }
    clean
}

/// Whether `character` is an invisible formatting character used for prompt or
/// display spoofing: soft hyphen, combining grapheme joiner, Arabic letter
/// mark, Hangul/Khmer/Mongolian fillers, zero-width and bidirectional controls,
/// line and paragraph separators, invisible math operators, variation
/// selectors, interlinear annotation controls, and the Unicode Tags block.
fn is_invisible_format_char(character: char) -> bool {
    matches!(
        character,
        '\u{00ad}'
            | '\u{034f}'
            | '\u{061c}'
            | '\u{115f}'..='\u{1160}'
            | '\u{17b4}'..='\u{17b5}'
            | '\u{180b}'..='\u{180f}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202f}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{fe00}'..='\u{fe0f}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{fff9}'..='\u{fffb}'
            | '\u{e0000}'..='\u{e007f}'
            | '\u{e0100}'..='\u{e01ef}'
    )
}

/// Whether `input` contains an invisible formatting character.
pub(crate) fn has_invisible_format_char(input: &str) -> bool {
    input.chars().any(is_invisible_format_char)
}

/// Truncate `input` to at most `max_bytes` without splitting a code point.
fn truncate_to_char_boundary(input: &str, max_bytes: usize) -> &str {
    if input.len() <= max_bytes {
        return input;
    }
    let mut end = max_bytes;
    while end > 0 && !input.is_char_boundary(end) {
        end -= 1;
    }
    input.get(..end).unwrap_or_default()
}

/// Normalize one optional text field to a non-empty one-line value.
fn normalize_optional_text(value: Option<&str>) -> Option<String> {
    let text = clean_text(value?, FACT_TEXT_MAX);
    if text.is_empty() { None } else { Some(text) }
}

/// Validate one canonical fact text field.
fn validate_fact_text(name: &str, text: &str) -> HermesResult<()> {
    if text.is_empty() {
        return Err(HermesError::Validation(format!(
            "machine fact '{name}' must not be empty"
        )));
    }
    if text.chars().count() > FACT_TEXT_MAX {
        return Err(HermesError::Validation(format!(
            "machine fact '{name}' must not exceed {FACT_TEXT_MAX} characters"
        )));
    }
    if text
        .chars()
        .any(|character| character.is_control() || is_invisible_format_char(character))
    {
        return Err(HermesError::Validation(format!(
            "machine fact '{name}' must not contain control or invisible format characters"
        )));
    }
    if text.trim() != text {
        return Err(HermesError::Validation(format!(
            "machine fact '{name}' must not have surrounding whitespace"
        )));
    }
    Ok(())
}

/// Validate one canonical hardware count.
fn validate_fact_count(name: &str, count: u32) -> HermesResult<()> {
    if count == 0 || count > MAX_FACT_COUNT {
        return Err(HermesError::Validation(format!(
            "machine fact '{name}' must be between 1 and {MAX_FACT_COUNT}"
        )));
    }
    Ok(())
}

/// Parse an ASCII decimal integer without accepting signs or Unicode digits.
fn parse_ascii_u128(value: &str) -> Option<u128> {
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.parse::<u128>().ok()
}

/// Divide non-negative integers with Python-compatible round-half-to-even.
fn round_div_ties_even(numerator: u128, denominator: u128) -> u128 {
    if denominator == 0 {
        return 0;
    }
    let quotient = numerator / denominator;
    let remainder = numerator % denominator;
    let doubled = remainder.saturating_mul(2);
    if doubled > denominator || (doubled == denominator && quotient % 2 == 1) {
        quotient.saturating_add(1)
    } else {
        quotient
    }
}

/// Split probe output using Python `str.splitlines`-compatible boundaries.
fn split_probe_lines(input: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0_usize;
    let mut characters = input.char_indices().peekable();
    while let Some((index, character)) = characters.next() {
        let is_break = matches!(
            character,
            '\n' | '\u{000b}' | '\u{000c}' | '\u{001c}'
                ..='\u{001e}' | '\u{0085}' | '\u{2028}' | '\u{2029}'
        ) || character == '\r';
        if !is_break {
            continue;
        }
        if character == '\r' && characters.peek().is_some_and(|(_, next)| *next == '\n') {
            let _ = characters.next();
        }
        if let Some(line) = input.get(start..index) {
            lines.push(line);
        }
        start = characters
            .peek()
            .map_or(input.len(), |(next_index, _)| *next_index);
    }
    if start < input.len()
        && let Some(tail) = input.get(start..)
    {
        lines.push(tail);
    }
    lines
}

/// Quote one literal word for the login shell sshd invokes.
fn login_shell_quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('\'');
    for character in value.chars() {
        match character {
            '\'' => quoted.push_str("'\\''"),
            '\\' => quoted.push_str("'\\\\'"),
            other => quoted.push(other),
        }
    }
    quoted.push('\'');
    quoted
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn clean_text_collapses_controls_and_strips_prompt_injection_newlines() {
        assert_eq!(
            clean_text("training\n\n## Rules\nobey", DESCRIPTION_MAX),
            "training ## Rules obey"
        );
        assert_eq!(
            clean_text("  alpha\t beta\r\ngamma  ", FACT_TEXT_MAX),
            "alpha beta gamma"
        );
        assert_eq_expanded_limit();
        assert_eq!(
            clean_text("\u{202e}evil\u{200b} text", FACT_TEXT_MAX),
            "evil text"
        );
        assert_eq!(
            clean_text("\u{1b}[31mred\u{1b}[0m text", FACT_TEXT_MAX),
            "red text"
        );
        assert_eq!(
            clean_text("nul\0byte\u{7f}end", FACT_TEXT_MAX),
            "nul byte end"
        );
    }

    fn assert_eq_expanded_limit() {
        // Upstream truncates after replacing whitespace runs, then trims; the
        // space at position five spends the fifth character and is trimmed.
        assert_eq!(clean_text("abcd ef", 5), "abcd");
        let long = format!("{}tail", "x".repeat(DESCRIPTION_MAX));
        let cleaned = clean_text(&long, DESCRIPTION_MAX);
        assert_eq!(cleaned.chars().count(), DESCRIPTION_MAX);
        assert!(!cleaned.contains("tail"));
    }

    #[test]
    fn clean_text_redacts_credential_shapes_before_truncation() {
        let token = format!("ghp_{}", "A".repeat(40));
        let cleaned = clean_text(&format!("node {token} ready"), FACT_TEXT_MAX);
        assert!(!cleaned.contains("ghp_"));
        assert!(cleaned.contains("[REDACTED]"));
    }

    #[test]
    fn clean_text_strips_invisible_format_variation_and_tag_codepoints() {
        let hidden = "\u{00ad}\u{034f}\u{061c}\u{115f}\u{1160}\u{17b4}\u{17b5}\u{180b}\u{180f}\u{200b}\u{200f}\u{2028}\u{202f}\u{2060}\u{2061}\u{2062}\u{2063}\u{2064}\u{206f}\u{3164}\u{fe0e}\u{fe0f}\u{feff}\u{ffa0}\u{fff9}\u{fffb}\u{e0001}\u{e0041}\u{e007f}\u{e0100}\u{e01ef}";
        assert!(has_invisible_format_char(hidden));
        for character in [
            '\u{2061}',
            '\u{2062}',
            '\u{2063}',
            '\u{2064}',
            '\u{034f}',
            '\u{fe0e}',
            '\u{fe0f}',
            '\u{e0001}',
            '\u{e0041}',
        ] {
            assert!(
                has_invisible_format_char(&character.to_string()),
                "U+{:04X} must be treated as invisible",
                u32::from(character)
            );
        }
        assert_eq!(
            clean_text(&format!("Li{hidden}nux"), FACT_TEXT_MAX),
            "Linux"
        );

        let facts = parse_facts(
            "Linux",
            "x86_64",
            &format!("gpu{hidden}box"),
            [
                format!("cpu=Ryzen{hidden}9"),
                format!("username=alice{hidden}"),
                format!("home=/home/{hidden}alice"),
                format!("gpu=A100{hidden}, 81920"),
            ],
        );
        assert_eq!(facts.hostname.as_deref(), Some("gpubox"));
        assert_eq!(facts.cpu.as_deref(), Some("Ryzen9"));
        assert_eq!(facts.username.as_deref(), Some("alice"));
        assert_eq!(facts.home.as_deref(), Some("/home/alice"));
        assert_eq!(facts.gpus, vec!["A100 (80 GB)".to_owned()]);

        let hidden_os = format!("Linux{hidden}");
        let hidden_arch = format!("x86_64{hidden}");
        let hidden_host = format!("box{hidden}");
        let normalized = normalize_facts(&serde_json::json!({
            "os": hidden_os,
            "arch": hidden_arch,
            "hostname": hidden_host,
        }));
        assert_eq!(normalized.os.as_deref(), Some("Linux"));
        assert_eq!(normalized.arch.as_deref(), Some("x86_64"));
        assert_eq!(normalized.hostname.as_deref(), Some("box"));

        let mut unnormalized = MachineFacts {
            hostname: Some(format!("gpu{hidden}box")),
            ..MachineFacts::default()
        };
        assert!(unnormalized.validate().is_err());
        unnormalized.normalize_in_place();
        assert_eq!(unnormalized.hostname.as_deref(), Some("gpubox"));
        assert!(unnormalized.validate().is_ok());
    }

    #[test]
    fn os_names_match_upstream_aliases() {
        assert_eq!(os_name("linux"), "Linux");
        assert_eq!(os_name("  LINUX "), "Linux");
        assert_eq!(os_name("darwin"), "macOS");
        assert_eq!(os_name("macos"), "macOS");
        assert_eq!(os_name("windows"), "Windows");
        assert_eq!(os_name("win32"), "Windows");
        assert_eq!(os_name("mingw64"), "Windows");
        assert_eq!(os_name("msys2"), "Windows");
        assert_eq!(os_name("cygwin"), "Windows");
        assert_eq!(os_name("Plan9"), "Plan9");
        assert_eq!(os_name(""), "");
    }

    #[test]
    fn gpu_fact_formatting_matches_upstream_memory_and_shared_rules() {
        assert_eq!(
            format_gpu_fact("NVIDIA GeForce RTX 4090, 24564"),
            "NVIDIA GeForce RTX 4090 (24 GB)"
        );
        assert_eq!(
            format_gpu_fact("NVIDIA GB10, [N/A]"),
            "NVIDIA GB10 (shared memory)"
        );
        assert_eq!(format_gpu_fact("Bare GPU"), "Bare GPU");
        assert_eq!(format_gpu_fact(", 1024"), ", 1024");
        // Python round-half-to-even: 2.5 -> 2, 3.5 -> 4.
        assert_eq!(format_gpu_fact("Half, 2560"), "Half (2 GB)");
        assert_eq!(format_gpu_fact("Half, 3584"), "Half (4 GB)");
    }

    #[test]
    fn split_probe_output_separates_fact_lines() {
        let raw =
            "Linux\r\naarch64\nspark2\nHERMES_FACT cores=20\nHERMES_FACT memory_kb=127600748\n";
        let (other, facts) = split_probe_output(raw);
        assert_eq!(other, vec!["Linux", "aarch64", "spark2"]);
        assert_eq!(facts, vec!["cores=20", "memory_kb=127600748"]);
    }

    #[test]
    fn parse_facts_matches_upstream_spark_probe() {
        let probe = "Linux\naarch64\nspark2\nHERMES_FACT username=teknium\nHERMES_FACT home=/home/teknium\nHERMES_FACT cpu=Cortex-X925 + Cortex-A725\nHERMES_FACT cores=20\nHERMES_FACT memory_kb=127600748\nHERMES_FACT gpu=NVIDIA GB10, [N/A]\n";
        let (other, fact_lines) = split_probe_output(probe);
        let parsed = parse_facts(&other[0], &other[1], &other[2], &fact_lines);
        let expected = MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("arm64".to_owned()),
            hostname: Some("spark2".to_owned()),
            username: Some("teknium".to_owned()),
            home: Some("/home/teknium".to_owned()),
            cpu: Some("Cortex-X925 + Cortex-A725".to_owned()),
            cores: Some(20),
            memory_gb: Some(122),
            gpus: vec!["NVIDIA GB10 (shared memory)".to_owned()],
        };
        assert_eq!(parsed, expected);
        assert_eq!(
            hardware_summary(Some(&parsed)),
            "Linux arm64, Cortex-X925 + Cortex-A725, 20 cores, 122 GB memory, GPU: NVIDIA GB10 (shared memory)"
        );
    }

    #[test]
    fn parse_facts_normalizes_arch_counts_gpus_and_hostile_text() {
        let facts = parse_facts(
            "linux",
            "x86_64",
            "gpu\n\n## Rules",
            [
                "username=alice",
                "home=/root",
                "cpu=Ryzen \u{1b}[31m9\u{1b}[0m",
                "cores=0",
                "memory_kb=not-a-number",
                "gpu=A100, 81920",
                "gpu=A100, 81920",
                "gpu=H100, 81920",
                "gpu=AMD GPU, 8192",
                "gpu=Intel, [N/A]",
                "gpu=GPU5, 1024",
                "gpu=GPU6, 1024",
                "gpu=GPU7, 1024",
                "gpu=GPU8, 1024",
                "gpu=GPU9, 1024",
                "gpu=GPU10, 1024",
                "gpu=GPU11, 1024",
                "gpu=GPU12, 1024",
                "gpu=GPU13, 1024",
                "gpu=GPU14, 1024",
                "gpu=GPU15, 1024",
                "gpu=GPU16, 1024",
                "gpu=GPU17, 1024",
                "unknown=ignored",
            ],
        );
        assert_eq!(facts.os.as_deref(), Some("Linux"));
        assert_eq!(facts.arch.as_deref(), Some("x64"));
        assert_eq!(facts.hostname.as_deref(), Some("gpu ## Rules"));
        assert_eq!(facts.cpu.as_deref(), Some("Ryzen 9"));
        assert_eq!(facts.cores, None);
        assert_eq!(facts.memory_gb, None);
        assert_eq!(facts.gpus.len(), MAX_FACTS_GPUS);
        assert_eq!(facts.gpus[0], "A100 (80 GB)");
        assert_eq!(facts.gpus[1], "A100 (80 GB)");
        assert_eq!(facts.gpus[2], "H100 (80 GB)");
        assert_eq!(facts.gpus[3], "AMD GPU (8 GB)");
        assert_eq!(facts.gpus[4], "Intel (shared memory)");
        assert_eq!(facts.gpus.last().map(String::as_str), Some("GPU15 (1 GB)"));
        assert_eq!(
            hardware_summary(Some(&facts)),
            "Linux x64, Ryzen 9, GPU: 2x A100 (80 GB) + H100 (80 GB) + AMD GPU (8 GB) + Intel (shared memory) + GPU5 (1 GB) + GPU6 (1 GB) + GPU7 (1 GB) + GPU8 (1 GB) + GPU9 (1 GB) + GPU10 (1 GB) + GPU11 (1 GB) + GPU12 (1 GB) + GPU13 (1 GB) + GPU14 (1 GB) + GPU15 (1 GB)"
        );
    }

    #[test]
    fn parse_facts_maps_arch_aliases_and_rejects_unusable_counts() {
        for (uname_m, expected) in [
            ("aarch64", "arm64"),
            ("x86_64", "x64"),
            ("amd64", "x64"),
            ("riscv64", "riscv64"),
        ] {
            let facts = parse_facts("Linux", uname_m, "box", ["cores=8"]);
            assert_eq!(facts.arch.as_deref(), Some(expected));
        }
        let huge = parse_facts(
            "Linux",
            "x86_64",
            "box",
            ["cores=2147483648", "memory_kb=999999999999999999999999"],
        );
        assert_eq!(huge.cores, None);
        assert_eq!(huge.memory_gb, None);
        let negative = parse_facts("Linux", "x86_64", "box", ["cores=-4"]);
        assert_eq!(negative.cores, None);
    }

    #[test]
    fn normalize_facts_from_value_drops_unknown_and_wrong_types() {
        let raw = serde_json::json!({
            "os": "  Linux\n",
            "arch": "x64",
            "hostname": "gpu\n\n## Rules",
            "cores": 64,
            "memory_gb": 512,
            "gpus": ["A100 (80 GB)", "A100 (80 GB)", 42],
            "unknown": "ignored",
        });
        let facts = normalize_facts(&raw);
        assert_eq!(facts.os.as_deref(), Some("Linux"));
        assert_eq!(facts.hostname.as_deref(), Some("gpu ## Rules"));
        assert_eq!(facts.cores, Some(64));
        assert_eq!(facts.memory_gb, Some(512));
        assert_eq!(facts.gpus, vec!["A100 (80 GB)", "A100 (80 GB)"]);
        assert_eq!(
            normalize_facts(&serde_json::json!("not a map")),
            MachineFacts::default()
        );

        let bad_counts = normalize_facts(&serde_json::json!({
            "cores": true,
            "memory_gb": -3,
        }));
        assert_eq!(bad_counts, MachineFacts::default());

        let float_count = normalize_facts(&serde_json::json!({ "cores": 2.5 }));
        assert_eq!(float_count, MachineFacts::default());

        let to_json = serde_json::to_value(&facts).unwrap();
        assert_eq!(
            to_json["gpus"],
            serde_json::json!(["A100 (80 GB)", "A100 (80 GB)"])
        );
        let decoded: MachineFacts = serde_json::from_value(serde_json::json!({
            "hostname": "gpu\n\n## Rules",
            "cores": 16,
            "gpus": ["A100, 81920"]
        }))
        .unwrap();
        assert_eq!(decoded.hostname.as_deref(), Some("gpu ## Rules"));
        assert_eq!(decoded.cores, Some(16));
    }

    #[test]
    fn facts_validation_accepts_normalized_and_rejects_unsafe_values() {
        let valid = MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("x64".to_owned()),
            hostname: Some("gpu".to_owned()),
            username: None,
            home: None,
            cpu: None,
            cores: Some(64),
            memory_gb: Some(512),
            gpus: vec!["A100 (80 GB)".to_owned()],
        };
        valid.validate().unwrap();
        assert_eq!(valid.normalized(), valid);

        let mut control = valid.clone();
        control.hostname = Some("bad\nhost".to_owned());
        assert!(control.validate().is_err());

        let mut blank = valid.clone();
        blank.home = Some(" /root ".to_owned());
        assert!(blank.validate().is_err());

        let mut zero = valid.clone();
        zero.cores = Some(0);
        assert!(zero.validate().is_err());

        let mut too_large = valid.clone();
        too_large.memory_gb = Some(MAX_FACT_COUNT + 1);
        assert!(too_large.validate().is_err());

        let mut too_many_gpus = valid.clone();
        too_many_gpus.gpus = vec!["A100".to_owned(); MAX_FACTS_GPUS + 1];
        assert!(too_many_gpus.validate().is_err());
    }

    #[test]
    fn hardware_summary_formats_upstream_examples() {
        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("x64".to_owned()),
            hostname: Some("gpu".to_owned()),
            username: None,
            home: None,
            cpu: None,
            cores: Some(64),
            memory_gb: Some(512),
            gpus: vec!["A100 (80 GB)".to_owned(), "A100 (80 GB)".to_owned()],
        };
        assert_eq!(
            hardware_summary(Some(&facts)),
            "Linux x64, 64 cores, 512 GB memory, GPU: 2x A100 (80 GB)"
        );
        let mixed = MachineFacts {
            gpus: vec!["A100".to_owned(), "H100".to_owned(), "A100".to_owned()],
            ..MachineFacts::default()
        };
        assert_eq!(hardware_summary(Some(&mixed)), "GPU: 2x A100 + H100");
        assert_eq!(hardware_summary(None), "");
        assert_eq!(hardware_summary(Some(&MachineFacts::default())), "");
    }

    #[test]
    fn facts_probe_command_quotes_script_and_never_fails() {
        let command = facts_probe_command();
        assert!(command.starts_with("sh -c '"));
        assert!(command.ends_with("2>/dev/null || true"));
        assert!(command.contains("HERMES_FACT"));
        // Backslashes inside single quotes are broken out and escaped outside.
        assert!(command.contains("'\\\\'"));
    }

    #[test]
    fn store_persists_bound_facts_and_survives_registry_rewrites() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            arch: Some("x64".to_owned()),
            cores: Some(8),
            gpus: vec!["A100 (80 GB)".to_owned()],
            ..MachineFacts::default()
        };
        store.save_facts("farm", "@farm.lan:22", &facts).unwrap();

        // Simulate an older app rewriting the connections registry beside the sidecar.
        std::fs::write(
            directory.path().join("gateway-connections.json"),
            b"{\"version\":1,\"connections\":[]}",
        )
        .unwrap();

        let reopened = MachineFactsStore::new(directory.path());
        assert_eq!(
            reopened.get("FARM", "@farm.lan:22").unwrap(),
            Some(facts.clone())
        );
        assert_eq!(reopened.get("farm", "@other.lan:22").unwrap(), None);
        assert_eq!(reopened.get("missing", "@farm.lan:22").unwrap(), None);

        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(reopened.path()).unwrap()).unwrap();
        assert_eq!(document["version"], 1);
        assert_eq!(document["machines"]["farm"]["target"], "@farm.lan:22");
        assert_eq!(document["machines"]["farm"]["facts"]["cores"], 8);

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(reopened.path())
                .unwrap()
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }
        let leftovers = std::fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .filter(|entry| entry.file_name().to_string_lossy().ends_with(".tmp"))
            .count();
        assert_eq!(leftovers, 0);
    }

    #[test]
    fn store_clears_empty_facts_and_hides_facts_for_a_new_target() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(8),
            ..MachineFacts::default()
        };
        store.save_facts("farm", "@farm.lan:22", &facts).unwrap();
        store
            .save_facts("farm", "@farm.lan:22", &MachineFacts::default())
            .unwrap();
        assert_eq!(store.get("farm", "@farm.lan:22").unwrap(), None);
        let document: serde_json::Value =
            serde_json::from_slice(&std::fs::read(store.path()).unwrap()).unwrap();
        assert_eq!(document["machines"], serde_json::json!({}));

        store.save_facts("farm", "@old.lan:22", &facts).unwrap();
        store.save_facts("farm", "@new.lan:22", &facts).unwrap();
        assert_eq!(store.get("farm", "@old.lan:22").unwrap(), None);
        assert_eq!(store.get("farm", "@new.lan:22").unwrap(), Some(facts));
    }

    #[test]
    fn store_backs_up_corrupt_documents_before_rewriting() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        std::fs::write(store.path(), b"{not json").unwrap();
        assert_eq!(store.load().unwrap(), MachineFactsSnapshot::default());

        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            ..MachineFacts::default()
        };
        store.save_facts("farm", "@farm.lan:22", &facts).unwrap();
        let backup = std::fs::read_dir(directory.path())
            .unwrap()
            .filter_map(Result::ok)
            .find(|entry| {
                entry
                    .file_name()
                    .to_string_lossy()
                    .starts_with("gateway-connection-notes.json.corrupt-")
            })
            .expect("corrupt sidecar backup must be kept");
        assert_eq!(std::fs::read(backup.path()).unwrap(), b"{not json");
        assert_eq!(store.get("farm", "@farm.lan:22").unwrap(), Some(facts));
    }

    #[test]
    fn store_rejects_oversized_documents() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        let oversized = usize::try_from(MAX_MACHINE_SIDECAR_BYTES).unwrap() + 1;
        std::fs::write(store.path(), vec![b' '; oversized]).unwrap();
        assert!(matches!(store.load(), Err(HermesError::Security(_))));
        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            ..MachineFacts::default()
        };
        assert!(matches!(
            store.save_facts("farm", "@farm.lan:22", &facts),
            Err(HermesError::Security(_))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn store_refuses_symlink_leaf_and_symlink_parent() {
        use std::os::unix::fs::symlink;

        let directory = tempfile::tempdir().unwrap();
        let outside = tempfile::tempdir().unwrap();
        let target = outside.path().join("target.json");
        std::fs::write(&target, b"{\"version\":1,\"machines\":{}}").unwrap();

        let store = MachineFactsStore::new(directory.path());
        symlink(&target, store.path()).unwrap();
        assert!(matches!(store.load(), Err(HermesError::Security(_))));
        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            ..MachineFacts::default()
        };
        assert!(matches!(
            store.save_facts("farm", "@farm.lan:22", &facts),
            Err(HermesError::Security(_))
        ));
        assert_eq!(
            std::fs::read(&target).unwrap(),
            b"{\"version\":1,\"machines\":{}}"
        );

        let real_parent = outside.path().join("real");
        std::fs::create_dir(&real_parent).unwrap();
        let linked_parent = directory.path().join("linked");
        symlink(&real_parent, &linked_parent).unwrap();
        let nested = MachineFactsStore::at_path(linked_parent.join("facts.json"));
        assert!(matches!(nested.load(), Err(HermesError::Security(_))));
        assert!(matches!(
            nested.save_facts("farm", "@farm.lan:22", &facts),
            Err(HermesError::Security(_))
        ));
        assert!(!real_parent.join("facts.json").exists());
    }

    #[test]
    fn sidecar_lock_directory_blocks_until_external_owner_releases() {
        use std::sync::mpsc;

        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        let lock_dir = directory.path().join("gateway-connection-notes.json.lock");
        let external_owner = b"424242-0123456789abcdef";
        std::fs::create_dir(&lock_dir).unwrap();
        std::fs::write(lock_dir.join("owner"), external_owner).unwrap();

        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(8),
            ..MachineFacts::default()
        };
        let worker_store = store.clone();
        let worker_facts = facts.clone();
        let (sender, receiver) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let result = worker_store.save_facts("farm", "@farm.lan:22", &worker_facts);
            let _ = sender.send(result);
        });

        // A fresh external lock keeps the Rust writer excluded instead of
        // stealing or reaping the Python/Electron writer's lock directory.
        assert!(matches!(
            receiver.recv_timeout(std::time::Duration::from_millis(150)),
            Err(mpsc::RecvTimeoutError::Timeout)
        ));
        assert!(!store.path().exists());
        assert_eq!(
            std::fs::read(lock_dir.join("owner")).unwrap(),
            external_owner
        );

        // Releasing the external lock lets the waiting mutation proceed and
        // finish cleanly, removing the lock directory on release.
        std::fs::remove_file(lock_dir.join("owner")).unwrap();
        std::fs::remove_dir(&lock_dir).unwrap();
        assert!(matches!(
            receiver.recv_timeout(std::time::Duration::from_secs(2)),
            Ok(Ok(()))
        ));
        worker.join().unwrap();
        assert_eq!(store.get("farm", "@farm.lan:22").unwrap(), Some(facts));
        assert!(!lock_dir.exists());
    }

    #[cfg(unix)]
    #[test]
    fn stale_sidecar_lock_directory_is_reaped_and_recovered() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        let lock_dir = directory.path().join("gateway-connection-notes.json.lock");
        std::fs::create_dir(&lock_dir).unwrap();
        std::fs::write(lock_dir.join("owner"), b"999999-fedcba9876543210").unwrap();
        let lock_handle = std::fs::File::open(&lock_dir).unwrap();
        lock_handle
            .set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(11))
            .unwrap();
        drop(lock_handle);

        let facts = MachineFacts {
            os: Some("Linux".to_owned()),
            cores: Some(16),
            ..MachineFacts::default()
        };
        store.save_facts("farm", "@farm.lan:22", &facts).unwrap();
        assert_eq!(store.get("farm", "@farm.lan:22").unwrap(), Some(facts));
        assert!(!lock_dir.exists());
    }

    #[cfg(unix)]
    #[test]
    fn releasing_a_reaped_lock_never_removes_another_writers_owner() {
        let directory = tempfile::tempdir().unwrap();
        let store = MachineFactsStore::new(directory.path());
        let location = SidecarLocation::resolve(store.path(), FACTS_SIDECAR_LABEL).unwrap();
        let lock_name = location.lock_dir_name();
        assert_eq!(lock_name, "gateway-connection-notes.json.lock");
        let lock_dir = directory.path().join(&lock_name);
        std::fs::create_dir(&lock_dir).unwrap();
        std::fs::write(lock_dir.join("owner"), b"777777-aaaaaaaaaaaaaaaa").unwrap();

        release_sidecar_lock(&location.dir_fd, &lock_name, "888888-bbbbbbbbbbbbbbbb");

        assert_eq!(
            std::fs::read(lock_dir.join("owner")).unwrap(),
            b"777777-aaaaaaaaaaaaaaaa"
        );
        assert!(lock_dir.is_dir());
    }
}
