//! Compatibility helpers for plugin metadata, ACP edit locations, xAI answers,
//! skill collision notes, and safe context-file reads.
#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{self, Read};
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};

const MAX_CONTEXT_FILE_BYTES: u64 = 2 * 1024 * 1024;

enum RegularFileOpen {
    File(fs::File),
    Missing,
    Rejected,
}

#[cfg(unix)]
fn open_regular_file(path: &Path) -> io::Result<RegularFileOpen> {
    use rustix::fs::{FileType, Mode, OFlags};

    let descriptor = match rustix::fs::open(
        path,
        OFlags::RDONLY | OFlags::NONBLOCK | OFlags::NOFOLLOW | OFlags::CLOEXEC,
        Mode::empty(),
    ) {
        Ok(descriptor) => descriptor,
        Err(error) if error == rustix::io::Errno::NOENT => {
            return Ok(RegularFileOpen::Missing);
        }
        Err(error) if error == rustix::io::Errno::LOOP => {
            return Ok(RegularFileOpen::Rejected);
        }
        Err(error) => return Err(io::Error::from(error)),
    };
    let status = rustix::fs::fstat(&descriptor).map_err(io::Error::from)?;
    if FileType::from_raw_mode(status.st_mode) != FileType::RegularFile {
        return Ok(RegularFileOpen::Rejected);
    }
    Ok(RegularFileOpen::File(fs::File::from(descriptor)))
}

#[cfg(windows)]
fn open_regular_file(path: &Path) -> io::Result<RegularFileOpen> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};

    let file = match fs::OpenOptions::new()
        .read(true)
        .custom_flags(0x0020_0000)
        .open(path)
    {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(RegularFileOpen::Missing);
        }
        Err(error) => return Err(error),
    };
    let metadata = file.metadata()?;
    if (metadata.file_attributes() & 0x0400) != 0 || !metadata.is_file() {
        return Ok(RegularFileOpen::Rejected);
    }
    Ok(RegularFileOpen::File(file))
}

#[cfg(all(not(unix), not(windows)))]
fn open_regular_file(path: &Path) -> io::Result<RegularFileOpen> {
    let metadata = match fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(RegularFileOpen::Missing);
        }
        Err(error) => return Err(error),
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Ok(RegularFileOpen::Rejected);
    }
    let file = match fs::File::open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == io::ErrorKind::NotFound => {
            return Ok(RegularFileOpen::Missing);
        }
        Err(error) => return Err(error),
    };
    if !file.metadata()?.is_file() {
        return Ok(RegularFileOpen::Rejected);
    }
    Ok(RegularFileOpen::File(file))
}

fn read_bounded_file(file: fs::File) -> io::Result<Option<Vec<u8>>> {
    let mut bytes = Vec::new();
    file.take(MAX_CONTEXT_FILE_BYTES + 1)
        .read_to_end(&mut bytes)?;
    if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > MAX_CONTEXT_FILE_BYTES {
        return Ok(None);
    }
    Ok(Some(bytes))
}

/// Install pins available to a read-only plugin listing, plus a non-fatal diagnostic.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PluginListingMetadata {
    /// Valid install pins, or an empty map when the sidecar cannot be read.
    pub pins: BTreeMap<String, Value>,
    /// Warning to show outside structured stdout when pin information is unavailable.
    pub warning: Option<String>,
}

/// Read plugin install metadata strictly for install, update, and removal paths.
///
/// A missing sidecar is an empty install record. Malformed JSON, a non-object
/// document, invalid UTF-8, non-regular files, oversized files, and I/O failures
/// remain errors so writers fail closed.
///
/// # Errors
///
/// Returns a descriptive error when the sidecar cannot be safely read and parsed.
pub fn read_plugin_install_metadata(path: &Path) -> Result<BTreeMap<String, Value>, String> {
    let file = match open_regular_file(path) {
        Ok(RegularFileOpen::File(file)) => file,
        Ok(RegularFileOpen::Missing) => return Ok(BTreeMap::new()),
        Ok(RegularFileOpen::Rejected) => {
            return Err("Could not read plugin install metadata: not a regular file".to_owned());
        }
        Err(error) => {
            return Err(format!("Could not read plugin install metadata: {error}"));
        }
    };
    let Some(bytes) = read_bounded_file(file)
        .map_err(|error| format!("Could not read plugin install metadata: {error}"))?
    else {
        return Err(format!(
            "Could not read plugin install metadata: exceeds {MAX_CONTEXT_FILE_BYTES} bytes"
        ));
    };
    let text = String::from_utf8(bytes)
        .map_err(|error| format!("Could not read plugin install metadata: {error}"))?;
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    serde_json::from_str(text)
        .map_err(|error| format!("Could not read plugin install metadata: {error}"))
}

/// Read pins for a plugin list without allowing one damaged sidecar to hide the list.
#[must_use]
pub fn plugin_metadata_for_listing(path: &Path) -> PluginListingMetadata {
    match read_plugin_install_metadata(path) {
        Ok(pins) => PluginListingMetadata {
            pins,
            warning: None,
        },
        Err(error) => PluginListingMetadata {
            pins: BTreeMap::new(),
            warning: Some(format!(
                "{error} (pin info hidden; install/update/remove refuse until the file is fixed)"
            )),
        },
    }
}

/// A file location sent to an ACP client. Lines are 1-based.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallLocation {
    /// Resolved file path to open.
    pub path: String,
    /// First relevant line, when one is known.
    pub line: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ChangedLine {
    path: String,
    line: u64,
}

/// Extract the argument location for a tool start, excluding search pagination offsets.
#[must_use]
pub fn extract_locations(arguments: &Value, tool_name: &str) -> Vec<ToolCallLocation> {
    let Some(path) = arguments
        .get("path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())
    else {
        return Vec::new();
    };
    let line = arguments.get("line").and_then(Value::as_u64);
    let offset = arguments
        .get("offset")
        .and_then(Value::as_u64)
        .filter(|offset| *offset > 0);
    let line = if tool_name == "search_files" {
        line
    } else {
        offset.or(line)
    };
    vec![ToolCallLocation {
        path: path.to_owned(),
        line: line.map(|line| line.max(1)),
    }]
}

fn parse_range_count(range: &str) -> Option<usize> {
    let mut parts = range.split(',');
    let start = parts.next()?;
    if start.is_empty() || !start.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    let count = match parts.next() {
        Some(value) => {
            if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            value.parse::<usize>().ok()?
        }
        None => 1,
    };
    if parts.next().is_some() {
        return None;
    }
    Some(count)
}

fn parse_hunk_counts(line: &str) -> Option<(usize, usize)> {
    let rest = line.strip_prefix("@@ -")?;
    let space = rest.find(' ')?;
    let old_range = &rest[..space];
    let rest = rest.get(space + 1..)?;
    let plus = rest.strip_prefix('+')?;
    let marker = plus.find(" @@")?;
    let new_range = &plus[..marker];
    Some((parse_range_count(old_range)?, parse_range_count(new_range)?))
}

fn diff_file_header_rows(lines: &[&str]) -> BTreeSet<usize> {
    let mut rows = BTreeSet::new();
    let mut old_left = 0_usize;
    let mut new_left = 0_usize;
    for (index, line) in lines.iter().enumerate() {
        let next_plus = lines
            .get(index + 1)
            .is_some_and(|next| next.starts_with("+++ "));
        let next_hunk = lines
            .get(index + 2)
            .is_some_and(|next| next.starts_with("@@ -"));
        if (old_left, new_left) != (1, 1) && line.starts_with("--- ") && next_plus && next_hunk {
            old_left = 0;
            new_left = 0;
        }
        if old_left > 0 || new_left > 0 {
            if !line.starts_with('\\') {
                if !line.starts_with('+') {
                    old_left = old_left.saturating_sub(1);
                }
                if !line.starts_with('-') {
                    new_left = new_left.saturating_sub(1);
                }
            }
            continue;
        }
        if let Some((old_count, new_count)) = parse_hunk_counts(line) {
            old_left = old_count;
            new_left = new_count;
        } else if line.starts_with("--- ") || line.starts_with("+++ ") {
            rows.insert(index);
        }
    }
    rows
}

fn hunk_new_line(raw: &str) -> Option<u64> {
    let rest = raw.strip_prefix("@@ -")?;
    let space = rest.find(' ')?;
    let new_range = rest.get(space + 1..)?.strip_prefix('+')?;
    let marker = new_range.find(" @@")?;
    new_range
        .get(..marker)?
        .split(',')
        .next()?
        .parse::<u64>()
        .ok()
}

/// Return each file's first changed new-file line from a unified diff.
fn first_changed_lines(diff_text: &str) -> Vec<ChangedLine> {
    let lines: Vec<&str> = diff_text.lines().collect();
    let header_rows = diff_file_header_rows(&lines);
    let mut found = Vec::new();
    let mut path = None::<String>;
    let mut line = 1_u64;
    let mut recorded = false;
    let mut index = 0_usize;
    while index < lines.len() {
        let Some(raw) = lines.get(index).copied() else {
            break;
        };
        let new_header = lines.get(index + 1).copied();
        if header_rows.contains(&index)
            && raw.starts_with("--- ")
            && let Some(header) = new_header.filter(|line| line.starts_with("+++ "))
            && header_rows.contains(&(index + 1))
        {
            let new_path = header.trim_start_matches("+++ ").trim();
            let new_path = new_path
                .strip_prefix("a/")
                .or_else(|| new_path.strip_prefix("b/"))
                .unwrap_or(new_path);
            path = (new_path != "/dev/null").then(|| new_path.to_owned());
            line = 1;
            recorded = new_path == "/dev/null";
            index = index.saturating_add(2);
            continue;
        }
        if raw.starts_with("@@") {
            if let Some(new_line) = hunk_new_line(raw) {
                line = new_line;
            } else {
                recorded = true;
            }
        } else if path.is_none() || recorded {
            // No surviving file, or this file's first edit was already recorded.
        } else if raw.starts_with(['+', '-']) {
            if let Some(path) = path.as_ref() {
                found.push(ChangedLine {
                    path: path.clone(),
                    line: line.max(1),
                });
            }
            recorded = true;
        } else if raw.starts_with(' ') {
            line = line.saturating_add(1);
        }
        index = index.saturating_add(1);
    }
    found
}

fn strip_ansi(text: &str) -> String {
    let mut plain = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(character) = chars.next() {
        if character != '\u{1b}' {
            plain.push(character);
            continue;
        }
        if chars.peek() == Some(&'[') {
            chars.next();
            for code in chars.by_ref() {
                if ('\u{40}'..='\u{7e}').contains(&code) {
                    break;
                }
            }
        } else {
            chars.next();
        }
    }
    plain
}

fn json_truthy(value: &Value) -> bool {
    match value {
        Value::Null | Value::Bool(false) => false,
        Value::Bool(true) => true,
        Value::Number(number) => number
            .as_f64()
            .is_some_and(|number| number.is_finite() && number != 0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(items) => !items.is_empty(),
    }
}

/// Locate successful patch and write completions at their actual first edited lines.
///
/// Failed calls and deleted files have no location. A write without a structured
/// diff uses the rendered inline diff supplied beside the tool result.
#[must_use]
pub fn edit_locations(
    tool_name: &str,
    result: Option<&str>,
    inline_diff: Option<&str>,
) -> Vec<ToolCallLocation> {
    if !matches!(tool_name, "patch" | "write_file") {
        return Vec::new();
    }
    let Some(data) = result.and_then(|raw| serde_json::from_str::<Value>(raw).ok()) else {
        return Vec::new();
    };
    let Some(object) = data.as_object() else {
        return Vec::new();
    };
    if object.get("error").is_some_and(json_truthy)
        || object.get("success") == Some(&Value::Bool(false))
    {
        return Vec::new();
    }
    let diff = object
        .get("diff")
        .and_then(Value::as_str)
        .filter(|diff| !diff.is_empty())
        .map(str::to_owned)
        .or_else(|| inline_diff.map(|diff| format!("--- file\n+++ file\n{}", strip_ansi(diff))));
    let changed = diff.as_deref().map_or_else(Vec::new, first_changed_lines);
    let resolved = object
        .get("resolved_path")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty());
    if let Some(path) = resolved
        && (changed.len() == 1 || (tool_name == "write_file" && changed.is_empty()))
    {
        return vec![ToolCallLocation {
            path: path.to_owned(),
            line: changed.first().map(|change| change.line),
        }];
    }
    changed
        .into_iter()
        .map(|change| ToolCallLocation {
            path: change.path,
            line: Some(change.line),
        })
        .collect()
}

fn xai_messages(payload: &Value) -> Vec<&Map<String, Value>> {
    payload
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
        .collect()
}

fn xai_message_text(messages: &[&Map<String, Value>]) -> String {
    messages
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_array))
        .flatten()
        .filter(|chunk| {
            matches!(
                chunk.get("type").and_then(Value::as_str),
                Some("output_text" | "text")
            )
        })
        .filter_map(|chunk| chunk.get("text").and_then(Value::as_str))
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
        .trim()
        .to_owned()
}

/// Extract an xAI answer without pre-search commentary when a final answer exists.
///
/// Aggregate output text is only a fallback because some relays concatenate the
/// commentary into it. Narration-only replies retain their narration verbatim.
#[must_use]
pub fn xai_answer_text(payload: &Value) -> String {
    let messages = xai_messages(payload);
    let final_messages: Vec<_> = messages
        .iter()
        .copied()
        .filter(|message| message.get("phase").and_then(Value::as_str) != Some("commentary"))
        .collect();
    let answer = xai_message_text(&final_messages);
    if !answer.is_empty() {
        return answer;
    }
    if let Some(output) = payload
        .get("output_text")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|output| !output.is_empty())
    {
        return output.to_owned();
    }
    xai_message_text(&messages)
}

/// Text and citation annotations selected from xAI message items.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct XaiOutputChunks {
    /// Output-text blocks from final messages, or all messages if none are final.
    pub text_blocks: Vec<String>,
    /// Annotations from exactly the same selected message items.
    pub annotations: Vec<Value>,
}

/// Collect xAI web-search text and annotations while excluding final-answer narration.
#[must_use]
pub fn collect_xai_output_chunks(payload: &Value) -> XaiOutputChunks {
    let messages = xai_messages(payload);
    let final_messages: Vec<_> = messages
        .iter()
        .copied()
        .filter(|message| message.get("phase").and_then(Value::as_str) != Some("commentary"))
        .collect();
    let selected = if final_messages.is_empty() {
        &messages
    } else {
        &final_messages
    };
    let chunks: Vec<&Map<String, Value>> = selected
        .iter()
        .filter_map(|message| message.get("content").and_then(Value::as_array))
        .flatten()
        .filter_map(Value::as_object)
        .filter(|chunk| chunk.get("type").and_then(Value::as_str) == Some("output_text"))
        .collect();
    let text_blocks = chunks
        .iter()
        .filter_map(|chunk| chunk.get("text").and_then(Value::as_str))
        .filter(|text| !text.trim().is_empty())
        .map(str::to_owned)
        .collect();
    let annotations = chunks
        .iter()
        .filter_map(|chunk| chunk.get("annotations").and_then(Value::as_array))
        .flatten()
        .filter(|annotation| matches!(annotation, Value::Object(_)))
        .cloned()
        .collect();
    XaiOutputChunks {
        text_blocks,
        annotations,
    }
}

/// Resolution state of one scanned skill copy.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkillCatalogStatus {
    /// The copy is listed normally.
    Unique,
    /// A higher-precedence skill hides this copy.
    Shadowed,
    /// Same-tier copies make the name or exact relative path ambiguous.
    Ambiguous,
}

/// One scanned skill copy and its resolver-provided collision information.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillCatalogEntry {
    /// Requested load name, including a folder-name alias that won a collision.
    pub name: String,
    /// Path to this copy's skill definition file.
    pub path: PathBuf,
    /// Numeric precedence tier; lower values win.
    pub tier: u8,
    /// Resolver state for this copy.
    pub status: SkillCatalogStatus,
    /// Loadable name, or `None` when even the exact path is ambiguous.
    pub load_name: Option<String>,
    /// Winning paths recorded by alias-aware skill resolution.
    pub shadowed_by: Vec<PathBuf>,
}

fn same_physical_file(left: &Path, right: &Path) -> bool {
    if left == right {
        return true;
    }
    if let (Ok(left), Ok(right)) = (fs::canonicalize(left), fs::canonicalize(right))
        && left == right
    {
        return true;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(left), Ok(right)) = (fs::metadata(left), fs::metadata(right)) {
            return left.dev() == right.dev() && left.ino() == right.ino();
        }
    }
    false
}

fn bounded_skill_digest(path: &Path) -> Option<[u8; 32]> {
    let RegularFileOpen::File(file) = open_regular_file(path).ok()? else {
        return None;
    };
    let mut bounded = file.take(MAX_CONTEXT_FILE_BYTES + 1);
    let mut hasher = Sha256::new();
    let mut buffer = [0_u8; 8192];
    let mut total = 0_u64;
    loop {
        let read = bounded.read(&mut buffer).ok()?;
        if read == 0 {
            break;
        }
        total = total.checked_add(u64::try_from(read).ok()?)?;
        if total > MAX_CONTEXT_FILE_BYTES {
            return None;
        }
        hasher.update(buffer.get(..read)?);
    }
    Some(hasher.finalize().into())
}

fn provably_same_skill(left: &Path, right: &Path) -> bool {
    if same_physical_file(left, right) {
        return true;
    }
    match (bounded_skill_digest(left), bounded_skill_digest(right)) {
        (Some(left), Some(right)) => left == right,
        _ => false,
    }
}

/// Describe copies omitted from a skill table without false unloadable warnings.
///
/// Alias-aware `shadowed_by` paths cover declared-name and folder-name winners.
/// Canonical paths deduplicate linked folders on every platform; same-inode
/// hardlink deduplication is Unix-only (`#[cfg(unix)]`). Byte-identical shadowed
/// copies within the read bound remain silent.
#[must_use]
pub fn hidden_skill_notes(catalog: &[SkillCatalogEntry]) -> Vec<String> {
    let mut notes = Vec::new();
    for skill in catalog {
        if skill.status == SkillCatalogStatus::Ambiguous && skill.load_name.is_none() {
            let clashing: Vec<_> = catalog
                .iter()
                .filter(|other| other.tier == skill.tier && other.name == skill.name)
                .collect();
            let same_file = clashing.len() > 1
                && clashing.first().is_some_and(|first| {
                    clashing
                        .iter()
                        .skip(1)
                        .all(|other| same_physical_file(&first.path, &other.path))
                });
            if same_file {
                notes.push(format!(
                    "  {}: {} - the same file is reached through two skill folders; it still loads",
                    skill.name,
                    skill.path.display()
                ));
            } else {
                notes.push(format!(
                    "  {}: {} - shares its name and path with another skill in the same tier, so it cannot load; rename one",
                    skill.name,
                    skill.path.display()
                ));
            }
        } else if skill.status == SkillCatalogStatus::Shadowed
            && !skill.shadowed_by.is_empty()
            && !skill
                .shadowed_by
                .iter()
                .any(|winner| provably_same_skill(&skill.path, winner))
        {
            let winners = skill
                .shadowed_by
                .iter()
                .map(|path| path.display().to_string())
                .collect::<Vec<_>>()
                .join("; ");
            notes.push(format!(
                "  {}: {} - shadowed by {winners}",
                skill.name,
                skill.path.display()
            ));
        }
    }
    notes
}

fn decode_utf16_context(bytes: &[u8], little_endian: bool) -> io::Result<String> {
    if !bytes.len().is_multiple_of(2) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "UTF-16 context file has an odd byte count",
        ));
    }
    let units = bytes.as_chunks::<2>().0.iter().map(|&pair_bytes| {
        if little_endian {
            u16::from_le_bytes(pair_bytes)
        } else {
            u16::from_be_bytes(pair_bytes)
        }
    });
    char::decode_utf16(units)
        .map(|character| {
            character.map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))
        })
        .collect()
}

fn decode_context_file(bytes: Vec<u8>) -> io::Result<String> {
    let text = if let Some(bytes) = bytes.strip_prefix(&[0xff, 0xfe]) {
        decode_utf16_context(bytes, true)?
    } else if let Some(bytes) = bytes.strip_prefix(&[0xfe, 0xff]) {
        decode_utf16_context(bytes, false)?
    } else {
        let decoded = String::from_utf8(bytes)
            .map_err(|error| io::Error::new(io::ErrorKind::InvalidData, error))?;
        decoded
            .strip_prefix('\u{feff}')
            .unwrap_or(&decoded)
            .to_owned()
    };
    Ok(text.replace("\r\n", "\n").replace('\r', "\n"))
}

/// Read a bounded regular context file without following symbolic links.
///
/// Missing files, symlinks, non-regular files including FIFOs and devices, and
/// files over two MiB return `Ok(None)`. Unix opens once with nonblocking flags
/// and checks the open descriptor before reading, so symlinks are refused
/// fail-closed and special files cannot block the reader. UTF-8 and UTF-16 byte
/// order marks are decoded, and all newline styles are normalized to `\n`.
///
/// # Errors
///
/// Returns an I/O error when an opened regular file cannot be read or decoded.
pub fn read_context_file(path: &Path) -> io::Result<Option<String>> {
    let RegularFileOpen::File(file) = open_regular_file(path)? else {
        return Ok(None);
    };
    let Some(bytes) = read_bounded_file(file)? else {
        return Ok(None);
    };
    decode_context_file(bytes).map(Some)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use serde_json::json;
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn damaged_plugin_metadata_degrades_only_the_listing_pins() {
        let temp = tempdir().unwrap();
        let sidecar = temp.path().join(".install-metadata.json");
        for damaged in [b"{broken".as_slice(), b"{\"demo\": \"\xff\"}".as_slice()] {
            fs::write(&sidecar, damaged).unwrap();
            let listing = plugin_metadata_for_listing(&sidecar);
            assert_eq!(listing.pins, BTreeMap::new());
            assert!(
                listing
                    .warning
                    .as_deref()
                    .is_some_and(|warning| warning.contains("pin info hidden"))
            );
            assert!(read_plugin_install_metadata(&sidecar).is_err());
            assert_eq!(fs::read(&sidecar).unwrap(), damaged);
        }
    }

    #[test]
    fn valid_and_missing_plugin_metadata_keep_their_normal_meaning() {
        let temp = tempdir().unwrap();
        let sidecar = temp.path().join("metadata.json");
        let missing = plugin_metadata_for_listing(&sidecar);
        assert_eq!(missing, PluginListingMetadata::default());
        fs::write(
            &sidecar,
            b"\xef\xbb\xbf{\"demo\": {\"pinned_sha\": \"abc\"}}",
        )
        .unwrap();
        let listing = plugin_metadata_for_listing(&sidecar);
        assert_eq!(listing.pins["demo"]["pinned_sha"], "abc");
        assert_eq!(listing.warning, None);
        fs::write(&sidecar, b"[]").unwrap();
        assert!(read_plugin_install_metadata(&sidecar).is_err());
    }

    #[test]
    fn acp_argument_lines_do_not_confuse_search_offsets_with_lines() {
        let search = extract_locations(
            &json!({"path": "src", "offset": 50, "line": 8}),
            "search_files",
        );
        assert_eq!(
            search,
            vec![ToolCallLocation {
                path: "src".to_owned(),
                line: Some(8),
            }]
        );
        let read = extract_locations(&json!({"path": "src/lib.rs", "offset": 4}), "read_file");
        assert_eq!(read[0].line, Some(4));
        let zero = extract_locations(&json!({"path": "src/lib.rs", "line": 0}), "read_file");
        assert_eq!(zero[0].line, Some(1));
        assert_eq!(
            extract_locations(&json!({"command": "pwd"}), "shell"),
            Vec::<ToolCallLocation>::new()
        );
    }

    #[test]
    fn acp_patch_and_write_locations_use_the_first_real_changed_line() {
        let patch = concat!(
            "--- a//repo/f.txt\n",
            "+++ b//repo/f.txt\n",
            "@@ -2,5 +2,5 @@\n",
            " b\n c\n d\n-e\n+E\n f\n"
        );
        let result = json!({"success": true, "diff": patch, "resolved_path": "/repo/f.txt"});
        assert_eq!(
            edit_locations("patch", Some(&result.to_string()), None),
            vec![ToolCallLocation {
                path: "/repo/f.txt".to_owned(),
                line: Some(5),
            }]
        );

        let inline = format!("\u{1b}[31m{}\u{1b}[0m\n+NEW", " x\n".repeat(79));
        let write = json!({"bytes_written": 9, "resolved_path": "/repo/f.txt"});
        assert_eq!(
            edit_locations("write_file", Some(&write.to_string()), Some(&inline)),
            vec![ToolCallLocation {
                path: "/repo/f.txt".to_owned(),
                line: Some(80),
            }]
        );
    }

    #[test]
    fn acp_diff_headers_added_files_failures_and_deletions_are_disambiguated() {
        let marker = concat!(
            "--- a//repo/f.txt\n+++ b//repo/f.txt\n@@ -1,3 +1,4 @@\n",
            " a\n-old\n+++ marker\n+next\n b\n"
        );
        let result = json!({"success": true, "diff": marker, "resolved_path": "/repo/f.txt"});
        assert_eq!(
            edit_locations("patch", Some(&result.to_string()), None)[0].line,
            Some(2)
        );

        let multiple = concat!(
            "--- a//repo/f.txt\n+++ b//repo/f.txt\n@@ -80,2 +80,2 @@\n-e\n+E\n f\n",
            "--- /dev/null\n+++ a//repo/new.txt\n+one\n+two"
        );
        let result = json!({"success": true, "diff": multiple});
        assert_eq!(
            edit_locations("patch", Some(&result.to_string()), None),
            vec![
                ToolCallLocation {
                    path: "/repo/f.txt".to_owned(),
                    line: Some(80),
                },
                ToolCallLocation {
                    path: "/repo/new.txt".to_owned(),
                    line: Some(1),
                },
            ]
        );

        let deleted = "--- a//repo/gone.txt\n+++ /dev/null\n@@ -1,1 +0,0 @@\n-old\n";
        let result = json!({"success": true, "diff": deleted, "resolved_path": "/repo/gone.txt"});
        assert_eq!(
            edit_locations("patch", Some(&result.to_string()), None),
            Vec::<ToolCallLocation>::new()
        );
        let failed = json!({"error": "old_string not found"});
        assert_eq!(
            edit_locations("patch", Some(&failed.to_string()), None),
            Vec::<ToolCallLocation>::new()
        );
    }

    #[test]
    fn acp_hunk_body_header_lookalikes_stay_in_the_sql_file() {
        let patch = concat!(
            "--- a/q.sql\n",
            "+++ b/q.sql\n",
            "@@ -1 +1 @@\n",
            "--- old comment\n",
            "+++ /etc/passwd\n"
        );
        let result = json!({"success": true, "diff": patch});
        let locations = edit_locations("patch", Some(&result.to_string()), None);
        assert_eq!(
            locations,
            vec![ToolCallLocation {
                path: "q.sql".to_owned(),
                line: Some(1),
            }]
        );
        assert!(
            !locations
                .iter()
                .any(|location| location.path == "/etc/passwd")
        );
    }

    #[test]
    fn xai_answers_drop_commentary_but_never_drop_narration_only_replies() {
        let payload = json!({
            "output_text": "I'll search X for that.\n\nthe answer",
            "output": [
                {"type": "message", "phase": "commentary", "content": [
                    {"type": "output_text", "text": "I'll search X for that."}
                ]},
                {"type": "message", "phase": "final_answer", "content": [
                    {"type": "output_text", "text": "the answer"}
                ]}
            ]
        });
        assert_eq!(xai_answer_text(&payload), "the answer");

        let narration_only = json!({
            "output": [
                {"type": "message", "phase": "commentary", "content": [
                    {"type": "output_text", "text": "I found no posts."}
                ]},
                {"type": "message", "phase": "final_answer", "content": []}
            ]
        });
        assert_eq!(xai_answer_text(&narration_only), "I found no posts.");
    }

    #[test]
    fn xai_web_chunks_never_pair_commentary_citations_with_final_json() {
        let payload = json!({"output": [
            {"type": "message", "phase": "commentary", "content": [
                {"type": "output_text", "text": "Searching now.", "annotations": [
                    {"type": "url_citation", "url": "https://narration.example"}
                ]}
            ]},
            {"type": "message", "phase": "final_answer", "content": [
                {"type": "output_text", "text": "{\"web\": []}"}
            ]}
        ]});
        let chunks = collect_xai_output_chunks(&payload);
        assert_eq!(chunks.text_blocks, vec!["{\"web\": []}"]);
        assert_eq!(chunks.annotations, Vec::<Value>::new());
        let narration = collect_xai_output_chunks(&narration_only_payload());
        assert_eq!(narration.text_blocks, vec!["I found no posts."]);
    }

    #[test]
    fn xai_web_chunks_exclude_blank_text_and_non_object_annotations() {
        let payload = json!({"output": [
            {"type": "message", "phase": "final_answer", "content": [
                {"type": "output_text", "text": " \n\t"},
                {"type": "output_text", "text": "the answer", "annotations": [
                    {"type": "url_citation", "url": "https://example.invalid/source"},
                    "not an annotation",
                    42,
                    null,
                    ["not an annotation"]
                ]}
            ]}
        ]});
        let chunks = collect_xai_output_chunks(&payload);
        assert_eq!(chunks.text_blocks, vec!["the answer"]);
        assert_eq!(
            chunks.annotations,
            vec![json!({
                "type": "url_citation",
                "url": "https://example.invalid/source"
            })]
        );
    }

    fn narration_only_payload() -> Value {
        json!({"output": [{"type": "message", "phase": "commentary", "content": [
            {"type": "output_text", "text": "I found no posts."}
        ]}]})
    }

    fn skill(
        name: &str,
        path: &Path,
        tier: u8,
        status: SkillCatalogStatus,
        load_name: Option<&str>,
        shadowed_by: &[&Path],
    ) -> SkillCatalogEntry {
        SkillCatalogEntry {
            name: name.to_owned(),
            path: path.to_path_buf(),
            tier,
            status,
            load_name: load_name.map(str::to_owned),
            shadowed_by: shadowed_by
                .iter()
                .map(|path| (*path).to_path_buf())
                .collect(),
        }
    }

    #[test]
    fn skill_notes_name_same_name_and_folder_name_collision_winners() {
        let temp = tempdir().unwrap();
        let local = temp.path().join("local/dup/SKILL.md");
        let external = temp.path().join("external/dup/SKILL.md");
        let folder_winner = temp.path().join("local/folder/SKILL.md");
        let folder_loser = temp.path().join("external/folder/SKILL.md");
        let first_twin = temp.path().join("a/twin/SKILL.md");
        let second_twin = temp.path().join("b/twin/SKILL.md");
        for (path, body) in [
            (&local, "local"),
            (&external, "external"),
            (&folder_winner, "other-name"),
            (&folder_loser, "team"),
            (&first_twin, "a"),
            (&second_twin, "b"),
        ] {
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, body).unwrap();
        }
        let catalog = vec![
            skill(
                "dup",
                &external,
                3,
                SkillCatalogStatus::Shadowed,
                None,
                &[&local],
            ),
            skill(
                "folder",
                &folder_loser,
                3,
                SkillCatalogStatus::Shadowed,
                None,
                &[&folder_winner],
            ),
            skill(
                "twin",
                &first_twin,
                3,
                SkillCatalogStatus::Ambiguous,
                None,
                &[],
            ),
            skill(
                "twin",
                &second_twin,
                3,
                SkillCatalogStatus::Ambiguous,
                None,
                &[],
            ),
        ];
        let notes = hidden_skill_notes(&catalog).join("\n");
        assert!(notes.contains(&format!(
            "dup: {} - shadowed by {}",
            external.display(),
            local.display()
        )));
        assert!(notes.contains(&format!(
            "folder: {} - shadowed by {}",
            folder_loser.display(),
            folder_winner.display()
        )));
        assert_eq!(notes.matches("cannot load").count(), 2);
    }

    #[test]
    fn identical_shadowed_skill_copies_stay_silent() {
        let temp = tempdir().unwrap();
        let winner = temp.path().join("winner.md");
        let copy = temp.path().join("copy.md");
        fs::write(&winner, "same").unwrap();
        fs::write(&copy, "same").unwrap();
        let catalog = vec![skill(
            "mirror",
            &copy,
            3,
            SkillCatalogStatus::Shadowed,
            None,
            &[&winner],
        )];
        assert_eq!(hidden_skill_notes(&catalog), Vec::<String>::new());
    }

    #[cfg(unix)]
    #[test]
    fn linked_and_hardlinked_skill_folders_are_never_called_unloadable() {
        let temp = tempdir().unwrap();
        let original = temp.path().join("a/linked/SKILL.md");
        let linked = temp.path().join("b/linked/SKILL.md");
        let hardlinked = temp.path().join("c/linked/SKILL.md");
        fs::create_dir_all(original.parent().unwrap()).unwrap();
        fs::create_dir_all(linked.parent().unwrap()).unwrap();
        fs::create_dir_all(hardlinked.parent().unwrap()).unwrap();
        fs::write(&original, "linked").unwrap();
        std::os::unix::fs::symlink(&original, &linked).unwrap();
        fs::hard_link(&original, &hardlinked).unwrap();
        let catalog = [&original, &linked, &hardlinked]
            .into_iter()
            .map(|path| skill("linked", path, 3, SkillCatalogStatus::Ambiguous, None, &[]))
            .collect::<Vec<_>>();
        let notes = hidden_skill_notes(&catalog);
        assert_eq!(notes.len(), 3);
        assert!(notes.iter().all(|note| note.contains("it still loads")));
        assert!(!notes.iter().any(|note| note.contains("cannot load")));
    }

    #[test]
    fn ordinary_context_files_still_read_and_missing_files_are_empty() {
        let temp = tempdir().unwrap();
        let context = temp.path().join("AGENTS.md");
        fs::write(&context, "Regular rules.").unwrap();
        assert_eq!(
            read_context_file(&context).unwrap(),
            Some("Regular rules.".to_owned())
        );
        let fallback = temp.path().join("FALLBACK.md");
        fs::write(&fallback, "Fallback rules.").unwrap();
        assert_eq!(
            read_context_file(&fallback).unwrap(),
            Some("Fallback rules.".to_owned())
        );
        assert_eq!(
            read_context_file(&temp.path().join("missing.md")).unwrap(),
            None
        );
    }

    #[test]
    fn context_boms_and_newlines_match_upstream_decoding() {
        let temp = tempdir().unwrap();
        let utf8 = temp.path().join("utf8.md");
        fs::write(&utf8, b"\xef\xbb\xbfalpha\r\nbeta\rgamma").unwrap();
        assert_eq!(
            read_context_file(&utf8).unwrap(),
            Some("alpha\nbeta\ngamma".to_owned())
        );

        let little_endian_path = temp.path().join("utf16-le.md");
        fs::write(
            &little_endian_path,
            [
                0xff, 0xfe, b'A', 0, b'\r', 0, b'\n', 0, b'B', 0, b'\r', 0, b'C', 0,
            ],
        )
        .unwrap();
        assert_eq!(
            read_context_file(&little_endian_path).unwrap(),
            Some("A\nB\nC".to_owned())
        );

        let big_endian_path = temp.path().join("utf16-be.md");
        fs::write(
            &big_endian_path,
            [
                0xfe, 0xff, 0, b'A', 0, b'\r', 0, b'\n', 0, b'B', 0, b'\r', 0, b'C',
            ],
        )
        .unwrap();
        assert_eq!(
            read_context_file(&big_endian_path).unwrap(),
            Some("A\nB\nC".to_owned())
        );
    }

    #[test]
    fn oversized_context_and_metadata_files_are_rejected_within_the_bound() {
        let temp = tempdir().unwrap();
        let oversized = temp.path().join("oversized.md");
        let size = usize::try_from(MAX_CONTEXT_FILE_BYTES).unwrap();
        fs::write(&oversized, vec![b'x'; size + 1]).unwrap();
        assert_eq!(read_context_file(&oversized).unwrap(), None);
        assert!(read_plugin_install_metadata(&oversized).is_err());
        assert!(bounded_skill_digest(&oversized).is_none());
    }

    #[cfg(all(unix, not(target_vendor = "apple")))]
    fn create_fifo(path: &Path) {
        use rustix::fs::{CWD, FileType, Mode, mknodat};

        mknodat(CWD, path, FileType::Fifo, Mode::RUSR | Mode::WUSR, 0).unwrap();
    }

    #[cfg(target_vendor = "apple")]
    fn create_fifo(path: &Path) {
        assert!(
            std::process::Command::new("/usr/bin/mkfifo")
                .arg(path)
                .status()
                .unwrap()
                .success()
        );
    }

    #[cfg(unix)]
    #[test]
    fn direct_fifo_is_skipped_by_context_metadata_and_skill_reads() {
        let temp = tempdir().unwrap();
        let fifo = temp.path().join("AGENTS.md");
        create_fifo(&fifo);
        assert_eq!(read_context_file(&fifo).unwrap(), None);
        assert!(read_plugin_install_metadata(&fifo).is_err());
        assert!(bounded_skill_digest(&fifo).is_none());
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_fifo_is_skipped_fail_closed() {
        let temp = tempdir().unwrap();
        let fifo = temp.path().join("pipe");
        create_fifo(&fifo);
        let link = temp.path().join("AGENTS.md");
        std::os::unix::fs::symlink(&fifo, &link).unwrap();
        assert_eq!(read_context_file(&link).unwrap(), None);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_regular_file_is_refused_fail_closed() {
        let temp = tempdir().unwrap();
        let target = temp.path().join("target.md");
        fs::write(&target, "target contents").unwrap();
        let link = temp.path().join("AGENTS.md");
        std::os::unix::fs::symlink(&target, &link).unwrap();
        assert_eq!(read_context_file(&link).unwrap(), None);
        assert_eq!(
            read_context_file(&target).unwrap(),
            Some("target contents".to_owned())
        );
    }

    #[cfg(unix)]
    #[test]
    fn symlink_to_zero_device_is_skipped_fail_closed() {
        let temp = tempdir().unwrap();
        let link = temp.path().join("AGENTS.md");
        std::os::unix::fs::symlink("/dev/zero", &link).unwrap();
        assert_eq!(read_context_file(&link).unwrap(), None);
    }
}
