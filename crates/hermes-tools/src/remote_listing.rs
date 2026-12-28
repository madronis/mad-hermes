//! Directory listing for `read_file` on terminal-backed remote filesystems.
//!
//! Only a POSIX shell, `find`, and the platform's `stat` are required. GNU,
//! BusyBox, and BSD stat formats are supported, with a glob fallback when
//! `find` is absent. Every path and generated script is single-quoted.
#![forbid(unsafe_code)]
use std::collections::BTreeMap;
/// The filesystem kind of one remote directory entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteEntryKind {
    /// A directory, displayed with a trailing slash.
    Directory,
    /// A regular file.
    File,
    /// A symbolic link, including a dangling link.
    Symlink,
    /// A FIFO, socket, device, or other non-regular entry.
    Other,
}
/// Metadata for one entry, obtained with `lstat` semantics rather than by
/// following a symbolic link.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteDirectoryEntry {
    /// The entry name without its leading `./`.
    pub name: String,
    /// The entry's filesystem kind.
    pub kind: RemoteEntryKind,
    /// The link's own size or the non-link entry's byte size.
    pub size: u64,
    /// The modification time formatted by the remote `stat`.
    pub modified: String,
    /// The symbolic link target, or `None` for other kinds.
    pub target: Option<String>,
}
impl RemoteDirectoryEntry {
    fn display_name(&self) -> String {
        match self.kind {
            RemoteEntryKind::Directory => format!("{}/", self.name),
            RemoteEntryKind::Symlink => {
                format!("{} -> {}", self.name, self.target.as_deref().unwrap_or("?"))
            }
            RemoteEntryKind::File | RemoteEntryKind::Other => self.name.clone(),
        }
    }
}
/// The three independently executable shell probes used for one listing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteListingCommands {
    /// Emit size, mode, modification time, and slash-framed entry names.
    pub stats: String,
    /// Emit slash-framed link records terminated by the caller's marker.
    pub links: String,
    /// Confirm a readable directory and print its physical path.
    pub probe: String,
}
/// Quote one arbitrary non-NUL string as a literal POSIX shell word.
#[must_use]
pub fn posix_shell_quote(value: &str) -> Option<String> {
    if value.contains('\0') {
        return None;
    }
    Some(format!("'{}'", value.replace('\'', "'\"'\"'")))
}
fn stat_script() -> &'static str {
    "command -v stat >/dev/null || exit 3; [ $# -gt 0 ] || exit 0; \
     if stat -c %s . >/dev/null 2>&1; then \
     stat -c 'gnu %f %s %y/%n/' \"$@\"; \
     else stat -f 'bsd %p %z %Sm/%N/' -t '%Y-%m-%d %H:%M' \"$@\"; fi"
}
fn each_entry(folder: &str, script: &str) -> Option<String> {
    let folder = posix_shell_quote(folder)?;
    let runner = format!("sh -c {} sh", posix_shell_quote(script)?);
    Some(format!(
        "( CDPATH= cd {folder} && if command -v find >/dev/null; then \
         find . ! -name . -prune -exec {runner} {{}} +; \
         else for f in ./* ./.[!.]* ./..?*; do \
         [ -e \"$f\" ] || [ -L \"$f\" ] || continue; \
         sh -c {} sh \"$f\" || exit; done; fi ) 2>/dev/null",
        posix_shell_quote(script)?
    ))
}
impl RemoteListingCommands {
    /// Build injection-safe listing probes for `path` and a unique link marker.
    /// No probe invokes Python or evaluates an entry name as shell source.
    #[must_use]
    pub fn new(path: &str, marker: &str) -> Option<Self> {
        let folder_path = if path.starts_with('-') {
            format!("./{path}")
        } else {
            path.to_owned()
        };
        let link_script = format!(
            "for f do [ -L \"$f\" ] && {{ printf %s/ \"$f\"; readlink \"$f\"; \
             printf '%s\\n' {}; }}; done; :",
            posix_shell_quote(marker)?
        );
        let folder = posix_shell_quote(&folder_path)?;
        Some(Self {
            stats: each_entry(&folder_path, stat_script())?,
            links: each_entry(&folder_path, &link_script)?,
            probe: format!(
                "[ -d {folder} ] && echo dir && \
                 ( CDPATH= cd {folder} && [ -r . ] && pwd -P ) 2>/dev/null"
            ),
        })
    }
}
fn entry_kind(mode: u32, flavor: &str) -> Option<RemoteEntryKind> {
    let kind = match mode & 0o170_000 {
        0o040_000 => RemoteEntryKind::Directory,
        0o100_000 => RemoteEntryKind::File,
        0o120_000 => RemoteEntryKind::Symlink,
        _ => RemoteEntryKind::Other,
    };
    matches!(flavor, "gnu" | "bsd").then_some(kind)
}
/// Parse slash-framed GNU/BSD stat output and marker-framed link output.
/// Names may contain whitespace, newlines, leading dashes, or shell metacharacters.
#[must_use]
pub fn parse_remote_entries(
    stats: &str,
    links: &str,
    marker: &str,
) -> Option<Vec<RemoteDirectoryEntry>> {
    let mut targets = BTreeMap::new();
    let terminator = format!("{marker}\n");
    if !links.is_empty() && !links.ends_with(&terminator) {
        return None;
    }
    for record in links.split_terminator(terminator.as_str()) {
        let (name, target) = record.strip_prefix("./")?.split_once('/')?;
        targets.insert(
            name.to_owned(),
            target.strip_suffix('\n').unwrap_or(target).to_owned(),
        );
    }
    if stats.is_empty() {
        return Some(Vec::new());
    }
    let fields: Vec<_> = stats.split('/').collect();
    let (triples, remainder) = fields.as_chunks::<3>();
    let mut entries = Vec::new();
    for [metadata, dot, name] in triples {
        if *dot != "." || name.is_empty() {
            return None;
        }
        let mut parts = metadata.trim().splitn(4, ' ');
        let flavor = parts.next()?;
        let mode_text = parts.next()?;
        let size = parts.next()?.parse::<u64>().ok()?;
        let modified = parts.next()?;
        let radix = if flavor == "gnu" { 16 } else { 8 };
        let mode = u32::from_str_radix(mode_text, radix).ok()?;
        let kind = entry_kind(mode, flavor)?;
        let target = (kind == RemoteEntryKind::Symlink).then(|| {
            targets
                .get(*name)
                .cloned()
                .unwrap_or_else(|| "?".to_owned())
        });
        entries.push(RemoteDirectoryEntry {
            name: (*name).to_owned(),
            kind,
            size,
            modified: modified.get(..16).unwrap_or(modified).to_owned(),
            target,
        });
    }
    (matches!(remainder, [tail] if tail.trim().is_empty()) && !entries.is_empty())
        .then_some(entries)
}
/// Render the shared host-style listing: directories first, then names, with
/// optional entry and whole-row character budgets.
#[must_use]
pub fn render_remote_listing(
    path: &str,
    entries: &[RemoteDirectoryEntry],
    max_entries: usize,
    max_chars: Option<usize>,
) -> String {
    let mut sorted = entries.to_vec();
    sorted.sort_by(|left, right| {
        (left.kind != RemoteEntryKind::Directory, &left.name)
            .cmp(&(right.kind != RemoteEntryKind::Directory, &right.name))
    });
    let directories = sorted
        .iter()
        .filter(|entry| entry.kind == RemoteEntryKind::Directory)
        .count();
    let header = format!(
        "{path}: {} entries ({directories} dirs, {} other). size  mtime  name",
        sorted.len(),
        sorted.len().saturating_sub(directories)
    );
    let mut output = header.clone();
    for entry in sorted.iter().take(max_entries) {
        let row = format!(
            "{:>10}  {}  {}",
            entry.size,
            entry.modified,
            entry.display_name()
        );
        let next_len = output.len().saturating_add(row.len()).saturating_add(1);
        if max_chars.is_some_and(|limit| next_len > limit) {
            break;
        }
        output.push('\n');
        output.push_str(&row);
    }
    output
}
#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    #[test]
    fn commands_are_posix_quoted_and_never_contain_python() {
        let commands = RemoteListingCommands::new("/tmp/a'; touch /tmp/nope; '", "mark").unwrap();
        assert!(!commands.stats.contains("python"));
        assert!(commands.stats.contains("stat -c") && commands.stats.contains("stat -f"));
        assert!(commands.stats.contains("find .") && commands.stats.contains("./.[!.]*"));
        assert!(commands.probe.contains("'\"'\"'"));
        assert!(RemoteListingCommands::new("bad\0path", "mark").is_none());
    }
    #[test]
    fn parses_special_names_links_and_non_regular_entries() {
        let stats = concat!(
            "gnu 41ed 12 2026-12-28 12:34:56.000000000 +0000/./zeta sub/\n",
            "gnu 81a4 5 2026-12-28 12:35:56.000000000 +0000/./sp ace/\n",
            "gnu a1ff 7 2026-12-28 12:36:56.000000000 +0000/./new\nline/\n",
            "gnu c1b6 0 2026-12-28 12:37:56.000000000 +0000/./-rf/\n"
        );
        let links = "./new\nline/../target with spaces\nMARK\n";
        let entries = parse_remote_entries(stats, links, "MARK").unwrap();
        assert_eq!(entries.len(), 4);
        assert_eq!(entries[0].kind, RemoteEntryKind::Directory);
        assert_eq!(entries[2].name, "new\nline");
        assert_eq!(entries[2].target.as_deref(), Some("../target with spaces"));
        assert_eq!(entries[3].kind, RemoteEntryKind::Other);
        assert!(parse_remote_entries("gnu broken", "", "MARK").is_none());
    }
    #[test]
    fn listing_sorts_directories_first_and_caps_only_whole_rows() {
        let entries = parse_remote_entries(
            "gnu 81a4 5 2026-12-28 12:35:00 +0000/./alpha/\ngnu 41ed 9 2026-12-28 12:34:00 +0000/./zeta/",
            "",
            "MARK",
        )
        .unwrap();
        let shown = render_remote_listing("/work", &entries, 10, None);
        assert!(shown.find("zeta/").unwrap() < shown.find("alpha").unwrap());
        let short = render_remote_listing("/work", &entries, 10, Some(shown.len() - 2));
        assert_eq!(short.lines().count(), 2);
        assert!(short.ends_with("zeta/"));
    }
}
