//! Plugin catalog freshness based on commit identity, with legacy date fallback.
#![forbid(unsafe_code)]

use std::cmp::Ordering;
use std::io::Read;
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime};

use time::format_description::well_known::Rfc3339;
use time::{OffsetDateTime, PrimitiveDateTime};
use walkdir::WalkDir;

const GIT_PROBE_TIMEOUT: Duration = Duration::from_secs(10);
const GIT_POLL_INTERVAL: Duration = Duration::from_millis(10);
const GIT_PIPE_DRAIN_TIMEOUT: Duration = Duration::from_millis(750);
const MAX_GIT_PIPE_BYTES: usize = 4096;
const MAX_CATALOG_MTIME_ENTRIES: usize = 65_536;
const MAX_CATALOG_MTIME_DEPTH: usize = 64;
const SAFE_GIT_ENV: &[&str] = &[
    "PATH",
    "PATHEXT",
    "SYSTEMROOT",
    "WINDIR",
    "COMSPEC",
    "TMP",
    "TEMP",
    "TMPDIR",
];

struct ProbeOutput {
    code: Option<i32>,
    stdout: Vec<u8>,
}

fn stop_child(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn git_command(root: &Path, args: &[&str]) -> Command {
    let mut command = Command::new("git");
    command
        .args(["--no-optional-locks", "--no-replace-objects", "-C"])
        .arg(root)
        .args([
            "-c",
            "core.fsmonitor=false",
            "-c",
            "core.askPass=false",
            "-c",
            "core.pager=cat",
            "-c",
            "credential.helper=",
            "-c",
            "gpg.program=false",
            "-c",
            "protocol.allow=never",
            "-c",
            "protocol.file.allow=never",
            "-c",
            "remote.origin.promisor=false",
            "-c",
            "log.showSignature=false",
        ])
        .args(args)
        .env_clear()
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_OPTIONAL_LOCKS", "0")
        .env("GIT_CONFIG_NOSYSTEM", "1")
        .env(
            "GIT_CONFIG_GLOBAL",
            if cfg!(windows) { "NUL" } else { "/dev/null" },
        )
        .env("GIT_NO_LAZY_FETCH", "1")
        .env("LC_ALL", "C")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    for key in SAFE_GIT_ENV {
        if let Some(value) = std::env::var_os(key) {
            command.env(key, value);
        }
    }
    command
}

fn join_bounded<T: Send + 'static>(handle: thread::JoinHandle<T>, timeout: Duration) -> Option<T> {
    let (sender, receiver) = mpsc::channel();
    let joiner = thread::Builder::new()
        .name("plugin-catalog-reader-join".to_owned())
        .spawn(move || {
            let result = handle.join().ok();
            let _ = sender.send(result);
        })
        .ok()?;
    let received = receiver.recv_timeout(timeout).ok().flatten();
    drop(joiner);
    received
}

fn run_git(root: &Path, args: &[&str]) -> Option<ProbeOutput> {
    let mut child = git_command(root, args).spawn().ok()?;
    let Some(stdout) = child.stdout.take() else {
        stop_child(&mut child);
        return None;
    };
    let Some(stderr) = child.stderr.take() else {
        stop_child(&mut child);
        return None;
    };
    let limit = u64::try_from(MAX_GIT_PIPE_BYTES)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let stdout_reader = match thread::Builder::new()
        .name("plugin-catalog-stdout".to_owned())
        .spawn(move || {
            let mut bytes = Vec::new();
            let mut pipe = stdout.take(limit);
            pipe.read_to_end(&mut bytes).map(|_| bytes)
        }) {
        Ok(handle) => handle,
        Err(_) => {
            stop_child(&mut child);
            return None;
        }
    };
    let stderr_reader = match thread::Builder::new()
        .name("plugin-catalog-stderr".to_owned())
        .spawn(move || {
            let mut bytes = Vec::new();
            let mut pipe = stderr.take(limit);
            pipe.read_to_end(&mut bytes).map(|_| bytes)
        }) {
        Ok(handle) => handle,
        Err(_) => {
            stop_child(&mut child);
            drop(join_bounded(stdout_reader, GIT_PIPE_DRAIN_TIMEOUT));
            return None;
        }
    };
    let started = Instant::now();
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) if started.elapsed() < GIT_PROBE_TIMEOUT => {
                thread::sleep(GIT_POLL_INTERVAL);
            }
            Ok(None) | Err(_) => {
                stop_child(&mut child);
                drop(join_bounded(stdout_reader, GIT_PIPE_DRAIN_TIMEOUT));
                drop(join_bounded(stderr_reader, GIT_PIPE_DRAIN_TIMEOUT));
                return None;
            }
        }
    };
    let Some(stdout_result) = join_bounded(stdout_reader, GIT_PIPE_DRAIN_TIMEOUT) else {
        drop(join_bounded(stderr_reader, GIT_PIPE_DRAIN_TIMEOUT));
        return None;
    };
    let Some(stderr_result) = join_bounded(stderr_reader, GIT_PIPE_DRAIN_TIMEOUT) else {
        return None;
    };
    let stdout = stdout_result.ok()?;
    let stderr = stderr_result.ok()?;
    if stdout.len() > MAX_GIT_PIPE_BYTES || stderr.len() > MAX_GIT_PIPE_BYTES {
        return None;
    }
    Some(ProbeOutput {
        code: status.code(),
        stdout,
    })
}

fn successful_stdout(output: ProbeOutput) -> Option<String> {
    if output.code != Some(0) {
        return None;
    }
    String::from_utf8(output.stdout)
        .ok()
        .map(|text| text.trim().to_owned())
}

fn git_text(root: &Path, args: &[&str]) -> Option<String> {
    run_git(root, args).and_then(successful_stdout)
}

/// Whether `raw` is exactly one lowercase 40-hex commit object name.
#[must_use]
pub fn is_source_commit(raw: &str) -> bool {
    raw.len() == 40
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Name the checked-out commit that a published catalog was built from.
#[must_use]
pub fn source_commit(catalog_dir: &Path) -> Option<String> {
    git_text(catalog_dir, &["rev-parse", "--verify", "HEAD"])
        .filter(|commit| is_source_commit(commit))
}

fn parse_commit_epoch(raw: &str) -> Option<i64> {
    if raw.is_empty() || raw.len() > 19 || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    raw.parse().ok()
}

/// Read a fresh catalog commit time without signature rendering or caching.
#[must_use]
pub fn commit_time(root: &Path, pathspec: Option<&str>) -> Option<i64> {
    if !root.join(".git").exists() {
        return None;
    }
    let mut args = vec!["log", "-1", "--no-show-signature", "--format=%ct", "--"];
    if let Some(path) = pathspec {
        args.push(path);
    }
    git_text(root, &args).and_then(|text| parse_commit_epoch(&text))
}

fn catalog_worktree_mtime(catalog_dir: &Path) -> Option<i64> {
    let mut newest = None::<i64>;
    let mut entries = 0_usize;
    for entry in WalkDir::new(catalog_dir)
        .follow_links(false)
        .max_depth(MAX_CATALOG_MTIME_DEPTH)
    {
        entries = entries.saturating_add(1);
        if entries > MAX_CATALOG_MTIME_ENTRIES {
            return None;
        }
        let Ok(entry) = entry else {
            continue;
        };
        if entry.file_type().is_symlink() || !entry.file_type().is_file() {
            continue;
        }
        let Ok(metadata) = entry.metadata() else {
            continue;
        };
        let Ok(modified) = metadata.modified() else {
            continue;
        };
        let Ok(elapsed) = modified.duration_since(SystemTime::UNIX_EPOCH) else {
            continue;
        };
        let Ok(seconds) = i64::try_from(elapsed.as_secs()) else {
            continue;
        };
        newest = Some(newest.map_or(seconds, |current| current.max(seconds)));
    }
    newest
}

fn in_tree_catalog_time(root: &Path, catalog_dir: &Path) -> Option<i64> {
    let resolved = commit_time(root, Some("plugin-catalog"));
    if resolved.is_some() || !root.join(".git").exists() {
        return resolved;
    }
    catalog_worktree_mtime(catalog_dir)
}

fn generated_time(raw: Option<&str>) -> Option<i64> {
    let raw = raw?;
    if let Ok(time) = OffsetDateTime::parse(raw, &Rfc3339) {
        return Some(time.unix_timestamp());
    }
    naive_generated_time(raw)
}

/// Parse a timezone-free ISO-8601 stamp as UTC, the way `datetime.fromisoformat` reads one.
///
/// Any one character may separate the date from the time, and the seconds may
/// carry a fractional part, which cannot move the stamp to another second.
fn naive_generated_time(raw: &str) -> Option<i64> {
    let format =
        time::format_description::parse("[year]-[month]-[day]T[hour]:[minute]:[second]").ok()?;
    let mut chars = raw.chars();
    let date: String = chars.by_ref().take(10).collect();
    chars.next()?;
    let time_of_day: String = chars.collect();
    let whole_seconds = time_of_day
        .split_once('.')
        .filter(|(_, fraction)| {
            !fraction.is_empty() && fraction.bytes().all(|byte| byte.is_ascii_digit())
        })
        .map_or(time_of_day.as_str(), |(seconds, _)| seconds);
    let normalized = format!("{date}T{whole_seconds}");
    PrimitiveDateTime::parse(&normalized, &format)
        .ok()
        .map(|time| time.assume_utc().unix_timestamp())
}

fn compare_catalog_times(generated_at: Option<&str>, tree_time: Option<i64>) -> Option<bool> {
    let published = generated_time(generated_at)?;
    let tree = tree_time?;
    Some(tree > published)
}

/// What a checkout holds of a published source commit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalPresence {
    /// The commit object is not present locally.
    Absent,
    /// The commit is present, but some requested objects are missing.
    Partial,
    /// The commit and every requested object are present.
    Complete,
}

/// Check local object presence without triggering a promisor-pack walk.
///
/// In a partial clone every lookup of a missing object (`cat-file -e`,
/// `merge-base`) walks all promisor packs, even with lazy fetch disabled.
/// `rev-list --missing=print` turns lookups off and prints a missing start
/// commit as `?<oid>` on newer Git; older Git fails it as a bad object. Both
/// spellings are `Absent` here, matching upstream `local_presence`.
#[must_use]
pub fn local_presence(root: &Path, commit: &str, paths: &[&str]) -> LocalPresence {
    if !is_source_commit(commit) {
        return LocalPresence::Absent;
    }
    let mut args = vec!["rev-list"];
    if !paths.is_empty() {
        args.extend(["--objects", "--sparse"]);
    }
    args.extend(["--no-walk", "--missing=print", commit, "--"]);
    args.extend(paths.iter().copied());
    let Some(listing) = git_text(root, &args) else {
        return LocalPresence::Absent;
    };
    let mut lines = listing.lines();
    let Some(first) = lines.next() else {
        return LocalPresence::Absent;
    };
    if first.starts_with('?') {
        return LocalPresence::Absent;
    }
    if lines.any(|line| line.starts_with('?')) {
        LocalPresence::Partial
    } else {
        LocalPresence::Complete
    }
}

/// Return whether the checkout contains the published source commit.
///
/// Missing objects are absent, not an error requiring a network fetch. Shallow
/// history, malformed commit names, unavailable repositories, and unreadable
/// object databases return `None`.
#[must_use]
pub fn has_commit(root: &Path, commit: Option<&str>) -> Option<bool> {
    let commit = commit.filter(|raw| is_source_commit(raw))?;
    if !root.join(".git").exists() {
        return None;
    }
    if git_text(root, &["rev-parse", "--is-shallow-repository"]).as_deref() != Some("false") {
        return None;
    }
    if local_presence(root, commit, &[]) == LocalPresence::Absent {
        return Some(false);
    }
    // Once presence is established, a failed merge-base is an explicit
    // "not contained" answer, not an indeterminate one: upstream's bounded
    // probe returns "" on failure and compares that with the commit.
    let base = git_text(root, &["merge-base", commit, "HEAD"]);
    Some(base.as_deref() == Some(commit))
}

/// Compare catalogs by ancestry first, falling back to legacy commit/build times.
#[must_use]
pub fn tree_is_newer(
    root: &Path,
    catalog_dir: &Path,
    source_commit: Option<&str>,
    generated_at: Option<&str>,
) -> Option<bool> {
    if let Some(contained) = has_commit(root, source_commit) {
        return Some(contained);
    }
    compare_catalog_times(generated_at, in_tree_catalog_time(root, catalog_dir))
}

/// One plugin pin and its optional display version.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogPin {
    /// Full commit object name selected by one catalog.
    pub sha: String,
    /// Optional semantic display version used only when history is inconclusive.
    pub version: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Pep440PreKind {
    Alpha,
    Beta,
    ReleaseCandidate,
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Pep440LocalSegment {
    Numeric(u64),
    Alphanumeric(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Pep440Version {
    epoch: u64,
    release: Vec<u64>,
    pre: Option<(Pep440PreKind, u64)>,
    post: Option<u64>,
    dev: Option<u64>,
    local: Option<Vec<Pep440LocalSegment>>,
}

impl Pep440Version {
    fn parse(raw: &str) -> Option<Self> {
        let raw = raw.trim();
        if raw.is_empty() || raw.len() > 128 {
            return None;
        }
        let raw = raw
            .strip_prefix('v')
            .or_else(|| raw.strip_prefix('V'))
            .unwrap_or(raw);
        let (base, local) = match raw.split_once('+') {
            Some((base, local)) => (base, Some(parse_pep440_local(local)?)),
            None => (raw, None),
        };
        let (epoch, rest) = match base.split_once('!') {
            Some((epoch, rest)) => {
                if epoch.is_empty() || !epoch.bytes().all(|byte| byte.is_ascii_digit()) {
                    return None;
                }
                (epoch.parse::<u64>().ok()?, rest)
            }
            None => (0, base),
        };
        let release_end = rest
            .find(|character: char| !(character.is_ascii_digit() || character == '.'))
            .unwrap_or(rest.len());
        let raw_release = rest.get(..release_end)?;
        if raw_release.is_empty() || raw_release.starts_with('.') || raw_release.contains("..") {
            return None;
        }
        let release_part = raw_release.trim_end_matches('.');
        if release_part.is_empty() {
            return None;
        }
        let mut release = Vec::new();
        for part in release_part.split('.') {
            if part.is_empty() || !part.bytes().all(|byte| byte.is_ascii_digit()) {
                return None;
            }
            release.push(part.parse::<u64>().ok()?);
        }
        let suffix_start =
            release_end.saturating_sub(raw_release.len().saturating_sub(release_part.len()));
        let suffix = rest.get(suffix_start..)?;
        if !suffix.is_empty()
            && suffix
                .chars()
                .all(|character| matches!(character, '.' | '-' | '_'))
        {
            return None;
        }
        let (pre, post, dev) = parse_pep440_suffix(suffix)?;
        Some(Self {
            epoch,
            release,
            pre,
            post,
            dev,
            local,
        })
    }
}

fn parse_pep440_local(raw: &str) -> Option<Vec<Pep440LocalSegment>> {
    if raw.is_empty() {
        return None;
    }
    let normalized = raw.replace('-', ".").replace('_', ".");
    let mut segments = Vec::new();
    for segment in normalized.split('.') {
        if segment.is_empty() {
            return None;
        }
        if segment.bytes().all(|byte| byte.is_ascii_digit()) {
            segments.push(Pep440LocalSegment::Numeric(segment.parse::<u64>().ok()?));
        } else if segment.bytes().all(|byte| byte.is_ascii_alphanumeric()) {
            segments.push(Pep440LocalSegment::Alphanumeric(
                segment.to_ascii_lowercase(),
            ));
        } else {
            return None;
        }
    }
    Some(segments)
}

fn pep440_pre_kind(word: &str) -> Option<Pep440PreKind> {
    match word {
        "a" | "alpha" => Some(Pep440PreKind::Alpha),
        "b" | "beta" => Some(Pep440PreKind::Beta),
        "c" | "rc" | "pre" | "preview" => Some(Pep440PreKind::ReleaseCandidate),
        _ => None,
    }
}

fn take_pep440_number(rest: &str, default_zero: bool) -> Option<(u64, &str)> {
    let trimmed = rest.trim_start_matches(|character: char| {
        character == '-' || character == '_' || character == '.'
    });
    let end = trimmed
        .find(|character: char| !character.is_ascii_digit())
        .unwrap_or(trimmed.len());
    if end == 0 {
        return default_zero.then_some((0, trimmed));
    }
    Some((
        trimmed.get(..end)?.parse::<u64>().ok()?,
        trimmed.get(end..)?,
    ))
}

fn parse_pep440_suffix(
    suffix: &str,
) -> Option<(Option<(Pep440PreKind, u64)>, Option<u64>, Option<u64>)> {
    let mut rest = suffix;
    let mut pre = None;
    let mut post = None;
    let mut dev = None;
    loop {
        rest = rest.trim_start_matches(|character: char| {
            character == '-' || character == '_' || character == '.'
        });
        if rest.is_empty() {
            break;
        }
        if rest
            .as_bytes()
            .first()
            .is_some_and(|byte| byte.is_ascii_digit())
        {
            if post.is_some() {
                return None;
            }
            let (value, after) = take_pep440_number(rest, false)?;
            post = Some(value);
            rest = after;
            continue;
        }
        let letters_end = rest
            .find(|character: char| !character.is_ascii_alphabetic())
            .unwrap_or(rest.len());
        if letters_end == 0 {
            return None;
        }
        let word = rest.get(..letters_end)?.to_ascii_lowercase();
        let tail = rest.get(letters_end..)?;
        if pre.is_none()
            && let Some(kind) = pep440_pre_kind(&word)
        {
            let (value, after) = take_pep440_number(tail, true)?;
            pre = Some((kind, value));
            rest = after;
            continue;
        }
        if post.is_none() && matches!(word.as_str(), "post" | "rev" | "r") {
            let (value, after) = take_pep440_number(tail, true)?;
            post = Some(value);
            rest = after;
            continue;
        }
        if dev.is_none() && word == "dev" {
            let (value, after) = take_pep440_number(tail, true)?;
            dev = Some(value);
            rest = after;
            continue;
        }
        return None;
    }
    Some((pre, post, dev))
}

fn compare_release(left: &[u64], right: &[u64]) -> Ordering {
    let length = left.len().max(right.len());
    for index in 0..length {
        let ordering = left
            .get(index)
            .copied()
            .unwrap_or(0)
            .cmp(&right.get(index).copied().unwrap_or(0));
        if ordering != Ordering::Equal {
            return ordering;
        }
    }
    Ordering::Equal
}

fn compare_local(
    left: Option<&[Pep440LocalSegment]>,
    right: Option<&[Pep440LocalSegment]>,
) -> Ordering {
    match (left, right) {
        (None, None) => Ordering::Equal,
        (None, Some(_)) => Ordering::Less,
        (Some(_), None) => Ordering::Greater,
        (Some(left), Some(right)) => {
            for (left_segment, right_segment) in left.iter().zip(right.iter()) {
                let ordering = match (left_segment, right_segment) {
                    (Pep440LocalSegment::Numeric(left), Pep440LocalSegment::Numeric(right)) => {
                        left.cmp(right)
                    }
                    (
                        Pep440LocalSegment::Alphanumeric(left),
                        Pep440LocalSegment::Alphanumeric(right),
                    ) => left.cmp(right),
                    (Pep440LocalSegment::Numeric(_), Pep440LocalSegment::Alphanumeric(_)) => {
                        Ordering::Greater
                    }
                    (Pep440LocalSegment::Alphanumeric(_), Pep440LocalSegment::Numeric(_)) => {
                        Ordering::Less
                    }
                };
                if ordering != Ordering::Equal {
                    return ordering;
                }
            }
            left.len().cmp(&right.len())
        }
    }
}

impl Ord for Pep440Version {
    fn cmp(&self, other: &Self) -> Ordering {
        self.epoch
            .cmp(&other.epoch)
            .then_with(|| compare_release(&self.release, &other.release))
            .then_with(|| match (self.pre, other.pre) {
                (Some((left_kind, left_number)), Some((right_kind, right_number))) => left_kind
                    .cmp(&right_kind)
                    .then_with(|| left_number.cmp(&right_number)),
                (None, None) => Ordering::Equal,
                (None, Some(_)) => {
                    if self.post.is_none() && self.dev.is_some() {
                        Ordering::Less
                    } else {
                        Ordering::Greater
                    }
                }
                (Some(_), None) => {
                    if other.post.is_none() && other.dev.is_some() {
                        Ordering::Greater
                    } else {
                        Ordering::Less
                    }
                }
            })
            .then_with(|| match (self.post, other.post) {
                (None, None) => Ordering::Equal,
                (None, Some(_)) => Ordering::Less,
                (Some(_), None) => Ordering::Greater,
                (Some(left), Some(right)) => left.cmp(&right),
            })
            .then_with(|| match (self.dev, other.dev) {
                (None, None) => Ordering::Equal,
                (Some(_), None) => Ordering::Less,
                (None, Some(_)) => Ordering::Greater,
                (Some(left), Some(right)) => left.cmp(&right),
            })
            .then_with(|| compare_local(self.local.as_deref(), other.local.as_deref()))
    }
}

impl PartialOrd for Pep440Version {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Prefer the in-tree pin only when commit history or its newer version proves it newer.
///
/// The history closure is lazy: equal pins never spawn a Git probe. Unknown
/// history and incomparable versions retain the published pin. When history
/// cannot tell, catalog versions follow PEP 440 so two-part releases and
/// `a`/`b`/`rc` pre-releases compare instead of falling through.
#[must_use]
pub fn prefer_in_tree_entry<F>(tree: &CatalogPin, live: &CatalogPin, history: F) -> bool
where
    F: FnOnce() -> Option<bool>,
{
    if tree.sha == live.sha {
        return false;
    }
    if let Some(tree_is_newer) = history() {
        return tree_is_newer;
    }
    match (
        tree.version.as_deref().and_then(Pep440Version::parse),
        live.version.as_deref().and_then(Pep440Version::parse),
    ) {
        (Some(tree_version), Some(live_version)) => tree_version > live_version,
        _ => false,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::too_many_lines)]
mod tests {
    use std::fs;
    use std::io::Write;
    use std::path::PathBuf;
    use std::process::Output;

    use tempfile::tempdir;

    use super::*;

    struct Repo {
        root: PathBuf,
    }

    impl Repo {
        fn new(root: PathBuf) -> Self {
            fs::create_dir_all(&root).unwrap();
            let repo = Self { root };
            repo.git(&["init", "-q", "-b", "main"]);
            Self { root: repo.root }
        }

        fn output_with_date(&self, args: &[&str], input: Option<&[u8]>, at: i64) -> Output {
            let mut command = Command::new("git");
            command
                .args(args)
                .current_dir(&self.root)
                .env("GIT_AUTHOR_NAME", "Test")
                .env("GIT_AUTHOR_EMAIL", "invalid")
                .env("GIT_COMMITTER_NAME", "Test")
                .env("GIT_COMMITTER_EMAIL", "invalid")
                .env("GIT_AUTHOR_DATE", format!("{at} +0000"))
                .env("GIT_COMMITTER_DATE", format!("{at} +0000"))
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped());
            let mut child = command.spawn().unwrap();
            if let Some(bytes) = input {
                child.stdin.take().unwrap().write_all(bytes).unwrap();
            }
            let output = child.wait_with_output().unwrap();
            assert!(
                output.status.success(),
                "git {args:?}: {}",
                String::from_utf8_lossy(&output.stderr)
            );
            output
        }

        fn output(&self, args: &[&str]) -> Output {
            self.output_with_date(args, None, 1_000_000_000)
        }

        fn git(&self, args: &[&str]) -> String {
            String::from_utf8(self.output(args).stdout)
                .unwrap()
                .trim()
                .to_owned()
        }

        fn commit_at(&self, text: &str, name: &str, at: i64) -> String {
            let path = self.root.join(name);
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).unwrap();
            }
            fs::write(path, text).unwrap();
            self.output(&["add", "-A"]);
            self.output_with_date(&["commit", "-qm", text], None, at);
            self.git(&["rev-parse", "HEAD"])
        }

        fn commit(&self, text: &str) -> String {
            self.commit_at(text, "plugin-catalog/shared.yaml", 1_000_000_000)
        }
    }

    fn clone_repo(upstream: &Repo, root: &Path, extra: &[&str]) -> Repo {
        let mut command = Command::new("git");
        command
            .arg("clone")
            .arg("-q")
            .args(extra)
            .arg(&upstream.root)
            .arg(root)
            .env("GIT_AUTHOR_NAME", "Test")
            .env("GIT_AUTHOR_EMAIL", "invalid")
            .env("GIT_COMMITTER_NAME", "Test")
            .env("GIT_COMMITTER_EMAIL", "invalid")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let output = command.output().unwrap();
        assert!(
            output.status.success(),
            "git clone: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        Repo {
            root: root.to_path_buf(),
        }
    }

    fn pin(sha: &str, version: Option<&str>) -> CatalogPin {
        CatalogPin {
            sha: sha.to_owned(),
            version: version.map(str::to_owned),
        }
    }

    #[test]
    fn source_commit_is_validated_and_names_the_real_head() {
        let temp = tempdir().unwrap();
        let outside = temp.path().join("outside");
        fs::create_dir(&outside).unwrap();
        assert_eq!(source_commit(&outside), None);
        let repo = Repo::new(temp.path().join("repo"));
        let head = repo.commit("one");
        assert_eq!(source_commit(&repo.root.join("plugin-catalog")), Some(head));
        assert!(is_source_commit(&"a".repeat(40)));
        for invalid in [
            "",
            "main",
            "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
            "gggggggggggggggggggggggggggggggggggggggg",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;true",
        ] {
            assert!(!is_source_commit(invalid), "{invalid}");
        }
    }

    #[test]
    fn date_parsing_is_strict_and_checkout_time_is_never_cached() {
        assert_eq!(parse_commit_epoch("1000000000"), Some(1_000_000_000));
        for invalid in [
            "",
            "-1",
            "+1",
            "1.0",
            "1\nstatus ok",
            "9999999999999999999",
            "NaN",
        ] {
            assert_eq!(parse_commit_epoch(invalid), None, "{invalid}");
        }
        let temp = tempdir().unwrap();
        let repo = Repo::new(temp.path().join("repo"));
        repo.commit_at("old", "plugin-catalog/shared.yaml", 1_000_000_000);
        assert_eq!(
            commit_time(&repo.root, Some("plugin-catalog")),
            Some(1_000_000_000)
        );
        repo.commit_at("new", "plugin-catalog/shared.yaml", 1_000_000_100);
        assert_eq!(
            commit_time(&repo.root, Some("plugin-catalog")),
            Some(1_000_000_100)
        );
    }

    #[test]
    fn signed_commit_bytes_keep_lf_and_signature_output_cannot_corrupt_dates() {
        let temp = tempdir().unwrap();
        let repo = Repo::new(temp.path().join("repo"));
        repo.commit_at("signed", "plugin-catalog/shared.yaml", 1_000_000_100);
        let raw = repo
            .output_with_date(&["cat-file", "commit", "HEAD"], None, 1_000_000_100)
            .stdout;
        let split = raw.windows(2).position(|pair| pair == b"\n\n").unwrap();
        let mut signed = raw[..split].to_vec();
        signed.extend_from_slice(
            b"\ngpgsig -----BEGIN SSH SIGNATURE-----\n U1NIU0lH\n -----END SSH SIGNATURE-----\n",
        );
        signed.extend_from_slice(&raw[split..]);
        assert!(!signed.windows(2).any(|pair| pair == b"\r\n"));
        let signature = repo.output_with_date(
            &["hash-object", "-t", "commit", "-w", "--stdin"],
            Some(&signed),
            1_000_000_100,
        );
        let signed_head = String::from_utf8(signature.stdout).unwrap();
        repo.git(&["reset", "-q", "--hard", signed_head.trim()]);
        repo.git(&["config", "log.showSignature", "true"]);
        assert_eq!(
            commit_time(&repo.root, Some("plugin-catalog")),
            Some(1_000_000_100)
        );
    }

    #[derive(Clone, Copy)]
    enum History {
        LateSite,
        TakenBack,
        MergedAfterBuild,
        LocalEdit,
        OlderReleaseMerged,
        UnrelatedTreelessCommit,
    }

    fn history(kind: History, parent: &Path) -> (Repo, String) {
        let upstream = Repo::new(parent.join("upstream"));
        upstream.git(&["config", "uploadpack.allowFilter", "true"]);
        let checkout_root = parent.join("checkout");
        match kind {
            History::LateSite => {
                let feed = upstream.commit("v1");
                upstream.commit("v2");
                (clone_repo(&upstream, &checkout_root, &[]), feed)
            }
            History::TakenBack => {
                upstream.commit("v1");
                let feed = upstream.commit("v2");
                upstream.commit("v1");
                (clone_repo(&upstream, &checkout_root, &[]), feed)
            }
            History::MergedAfterBuild => {
                upstream.commit("v1");
                upstream.git(&["checkout", "-q", "-b", "pr"]);
                upstream.commit("v2");
                upstream.git(&["checkout", "-q", "main"]);
                let feed = upstream.commit_at("other", "other.txt", 1_000_000_000);
                upstream.git(&["merge", "-q", "--no-ff", "-m", "merge", "pr"]);
                (
                    clone_repo(
                        &upstream,
                        &checkout_root,
                        &["--filter=tree:0", "--no-local"],
                    ),
                    feed,
                )
            }
            History::LocalEdit => {
                let feed = upstream.commit("v1");
                let checkout = clone_repo(&upstream, &checkout_root, &[]);
                checkout.commit("mine");
                (checkout, feed)
            }
            History::OlderReleaseMerged => {
                upstream.commit("v1");
                let checkout = clone_repo(&upstream, &checkout_root, &[]);
                checkout.commit_at("notes", "notes.txt", 1_000_000_000);
                upstream.commit("v2");
                upstream.git(&["tag", "release"]);
                let feed = upstream.commit("v3");
                checkout.git(&["fetch", "-q", "--tags", "origin"]);
                checkout.git(&["merge", "-q", "--no-ff", "-m", "merge", "release"]);
                (checkout, feed)
            }
            History::UnrelatedTreelessCommit => {
                upstream.commit("v1");
                let checkout = clone_repo(
                    &upstream,
                    &checkout_root,
                    &["--filter=tree:0", "--no-local"],
                );
                checkout.commit_at("notes", "notes.txt", 1_000_000_000);
                let feed = upstream.commit("v2");
                (checkout, feed)
            }
        }
    }

    #[test]
    fn checkout_keeps_pins_exactly_when_it_contains_the_feed_commit() {
        for (kind, ours) in [
            (History::LateSite, true),
            (History::TakenBack, true),
            (History::MergedAfterBuild, true),
            (History::LocalEdit, true),
            (History::OlderReleaseMerged, false),
            (History::UnrelatedTreelessCommit, false),
        ] {
            let temp = tempdir().unwrap();
            let (checkout, feed) = history(kind, temp.path());
            let generated = if ours {
                "2099-01-01T00:00:00Z"
            } else {
                "2000-01-01T00:00:00Z"
            };
            assert_eq!(
                tree_is_newer(
                    &checkout.root,
                    &checkout.root.join("plugin-catalog"),
                    Some(&feed),
                    Some(generated),
                ),
                Some(ours)
            );
        }
    }

    #[test]
    fn checkout_updated_by_another_process_counts_immediately() {
        let temp = tempdir().unwrap();
        let upstream = Repo::new(temp.path().join("upstream"));
        upstream.commit("v1");
        let checkout = clone_repo(&upstream, &temp.path().join("checkout"), &[]);
        let feed = upstream.commit("v2");
        assert_eq!(has_commit(&checkout.root, Some(&feed)), Some(false));
        checkout.git(&["pull", "-q"]);
        assert_eq!(has_commit(&checkout.root, Some(&feed)), Some(true));
    }

    #[test]
    fn shallow_missing_and_malformed_history_fall_back_to_dates() {
        let temp = tempdir().unwrap();
        let upstream = Repo::new(temp.path().join("upstream"));
        upstream.commit("v1");
        let old = upstream.git(&["rev-parse", "HEAD"]);
        upstream.commit("v2");
        let checkout = clone_repo(
            &upstream,
            &temp.path().join("checkout"),
            &["--depth", "1", "--no-local"],
        );
        assert_eq!(has_commit(&checkout.root, Some(&old)), None);
        assert_eq!(has_commit(&checkout.root, Some("main")), None);
        assert_eq!(has_commit(&temp.path().join("missing"), Some(&old)), None);
        assert_eq!(
            compare_catalog_times(Some("2000-01-01T00:00:00Z"), Some(1_000_000_000)),
            Some(true)
        );
        assert_eq!(
            compare_catalog_times(Some("2099-01-01T00:00:00Z"), Some(1_000_000_000)),
            Some(false)
        );
        assert_eq!(compare_catalog_times(None, Some(1_000_000_000)), None);
        assert_eq!(
            compare_catalog_times(Some("invalid"), Some(1_000_000_000)),
            None
        );
        assert_eq!(
            compare_catalog_times(Some("2000-01-01T00:00:00Z"), None),
            None
        );
        assert_eq!(generated_time(Some("1970-01-01T00:00:00Z")), Some(0));
        assert_eq!(generated_time(Some("1970-01-01T00:00:00")), Some(0));
        assert_eq!(
            generated_time(Some("2026-01-01T00:00:00")),
            Some(1_767_225_600)
        );
        assert_eq!(
            generated_time(Some("1970-01-01T00:00:00+01:00")),
            Some(-3_600)
        );
    }

    #[test]
    fn local_presence_never_uses_object_lookup_and_missing_is_explicit() {
        let temp = tempdir().unwrap();
        let repo = Repo::new(temp.path().join("repo"));
        let head = repo.commit("one");
        assert_eq!(
            local_presence(&repo.root, &head, &[]),
            LocalPresence::Complete
        );
        assert_eq!(has_commit(&repo.root, Some(&head)), Some(true));
        let missing = "c".repeat(40);
        assert_eq!(
            local_presence(&repo.root, &missing, &[]),
            LocalPresence::Absent
        );
        assert_eq!(has_commit(&repo.root, Some(&missing)), Some(false));
    }

    #[test]
    fn pins_use_history_then_versions_and_equal_pins_never_probe_git() {
        let tree = pin(&"a".repeat(40), Some("2.0.0"));
        let live = pin(&"b".repeat(40), Some("1.0.0"));
        assert!(prefer_in_tree_entry(&tree, &live, || Some(true)));
        assert!(!prefer_in_tree_entry(&tree, &live, || Some(false)));
        assert!(prefer_in_tree_entry(&tree, &live, || None));
        assert!(!prefer_in_tree_entry(&live, &tree, || None));
        assert!(!prefer_in_tree_entry(
            &tree,
            &pin(&live.sha, Some("0.1.0")),
            || { panic!("equal pins must not inspect history") }
        ));
        let unversioned = pin(&"c".repeat(40), None);
        assert!(!prefer_in_tree_entry(&unversioned, &live, || None));
    }

    #[test]
    fn pep440_versions_compare_two_part_releases_and_pre_releases() {
        assert!(prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("2026.1")),
            &pin(&"b".repeat(40), Some("2025.12")),
            || None
        ));
        assert!(prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0.0")),
            &pin(&"b".repeat(40), Some("1.0.0rc1")),
            || None
        ));
        assert!(prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0.0rc1")),
            &pin(&"b".repeat(40), Some("1.0.0-beta.1")),
            || None
        ));
        assert!(prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0.0-beta.1")),
            &pin(&"b".repeat(40), Some("1.0.0a1")),
            || None
        ));
        assert!(!prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0.0a1")),
            &pin(&"b".repeat(40), Some("1.0.0")),
            || None
        ));
        assert!(!prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0")),
            &pin(&"b".repeat(40), Some("1.0.0")),
            || None
        ));
        assert!(prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0.0.post1")),
            &pin(&"b".repeat(40), Some("1.0.0")),
            || None
        ));
        assert!(!prefer_in_tree_entry(
            &pin(&"a".repeat(40), Some("1.0.0.dev1")),
            &pin(&"b".repeat(40), Some("1.0.0")),
            || None
        ));
    }

    #[test]
    fn pep440_epochs_and_local_versions_order_like_packaging() {
        let newer = |left: &str, right: &str| {
            prefer_in_tree_entry(
                &pin(&"a".repeat(40), Some(left)),
                &pin(&"b".repeat(40), Some(right)),
                || None,
            )
        };
        // An epoch outranks any release number.
        assert!(newer("1!0.1", "99.0"));
        assert!(!newer("99.0", "1!0.1"));
        // A local version outranks none, and local segments compare pairwise.
        assert!(newer("1.0+b", "1.0+a"));
        assert!(newer("1.0+a", "1.0"));
        assert!(!newer("1.0", "1.0+a"));
        // A numeric local segment outranks an alphanumeric one.
        assert!(newer("1.0+1", "1.0+a"));
        assert!(newer("1.0+a.1", "1.0+a"));
    }

    #[test]
    fn naive_iso_stamps_with_a_space_separator_or_fraction_read_as_utc() {
        let utc_midnight = Some(1_767_225_600);
        for raw in [
            "2026-01-01 00:00:00",
            "2026-01-01T00:00:00.500000",
            "2026-01-01 00:00:00.123456",
            "2026-01-01t00:00:00.999",
        ] {
            assert_eq!(generated_time(Some(raw)), utc_midnight, "{raw}");
        }
        assert_eq!(
            compare_catalog_times(Some("2000-01-01 00:00:00"), Some(1_000_000_000)),
            Some(true)
        );
        for invalid in [
            "2026-01-01 00:00:00.",
            "2026-01-01T00:00:00.abc",
            "2026-01-01",
            "2026-01-01 ",
        ] {
            assert_eq!(generated_time(Some(invalid)), None, "{invalid}");
        }
    }

    #[test]
    fn merge_base_failure_after_presence_is_not_contained() {
        let temp = tempdir().unwrap();
        let repo = Repo::new(temp.path().join("repo"));
        repo.commit("one");
        // An unrelated root commit is present locally yet shares no history with
        // HEAD, so the merge-base probe fails after presence has been established.
        repo.git(&["checkout", "-q", "--orphan", "orphan"]);
        let unrelated = repo.commit_at("unrelated", "notes.txt", 1_000_000_000);
        repo.git(&["checkout", "-q", "main"]);

        assert_eq!(
            local_presence(&repo.root, &unrelated, &[]),
            LocalPresence::Complete
        );
        assert_eq!(has_commit(&repo.root, Some(&unrelated)), Some(false));
    }

    #[test]
    fn invalid_feed_commit_cannot_inject_arguments_or_a_shell() {
        let temp = tempdir().unwrap();
        let repo = Repo::new(temp.path().join("repo"));
        repo.commit("one");
        for malicious in [
            "main",
            "--help",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa;touch-marker",
            "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa$(true)",
        ] {
            assert_eq!(has_commit(&repo.root, Some(malicious)), None);
        }
        assert!(!repo.root.join("touch-marker").exists());
    }
}
