//! Direct fetch of a pinned plugin commit, without cloning the default branch first.
//!
//! A pinned install used to clone the repository's default branch, then fetch the reviewed
//! commit, and use only the second. [`PinnedCommitFetchPlan`] fetches the commit directly:
//! `init`, `remote add origin -- <url>`, `fetch --depth 1 origin <sha>`, `checkout --detach
//! FETCH_HEAD`. A server that refuses (an unadvertised object, a missing commit) makes the
//! caller fall back to the ordinary shallow clone of a branch or tag ([`ShallowClonePlan`]).
//!
//! Pure: a plan is an argv sequence plus the fixed safe git configuration every step runs
//! under. Nothing is executed here, and the runner owns the scrubbed environment, the working
//! directory, and the timeouts.
//!
//! Fail-closed: a revision is only ever a strict hex commit id or a branch/tag name built from
//! an allowlist of characters, and a remote URL must match an allowed transport shape. All of
//! them refuse a leading `-` (option injection), NUL, whitespace, and shell metacharacters, so
//! no value reaches git as anything but one literal argument. A remote never carries
//! credentials: user info in an `http://` or `https://` URL is refused outright, and an `ssh`
//! remote may name the `git` user and nothing else, so no secret ever reaches a plan, git's
//! argv, `.git/config`, or a failure message; authentication is never carried by the URL.
//! Where a remote may point is decided by [`FetchPolicy`], which fails closed: no `file://`
//! remote, and no loopback, private, link-local, reserved, or local host, unless each is
//! explicitly opted in.

#![forbid(unsafe_code)]

use std::borrow::Cow;
use std::fmt;

/// Length of a SHA-1 commit id in hex digits.
pub const SHA1_COMMIT_HEX_LEN: usize = 40;

/// Length of a SHA-256 commit id in hex digits.
pub const SHA256_COMMIT_HEX_LEN: usize = 64;

/// Characters a remote URL may consist of beyond ASCII alphanumerics.
///
/// Every reserved character a git remote needs (`:/?#&=%@+`) is listed; brackets, braces,
/// quotes, backticks, backslashes, wildcards, and shell separators are not, so a URL that
/// carries one is refused instead of being quoted into an argument.
const URL_PUNCTUATION: &str = "-._~:/?#&=%@+";

/// Characters a branch or tag name may consist of beyond ASCII alphanumerics.
const REF_PUNCTUATION: &str = "-._/@+";

/// Maximum accepted remote URL length.
const MAX_REMOTE_URL_LEN: usize = 2_048;

/// The `core.hooksPath` value naming the null device.
///
/// `NUL` is the Win32 null device in every working directory; other platforms use `/dev/null`.
#[cfg(windows)]
pub const GIT_HOOKS_PATH_NULL: &str = "core.hooksPath=NUL";
/// The `core.hooksPath` value naming the null device.
///
/// `NUL` is the Win32 null device in every working directory; other platforms use `/dev/null`.
#[cfg(not(windows))]
pub const GIT_HOOKS_PATH_NULL: &str = "core.hooksPath=/dev/null";

/// The fixed safe git configuration every step of a plan runs under.
///
/// Forced on the command line, it outranks any repository or global setting: no repository
/// hook, file-system monitor, external transport helper, or credential helper can start.
pub const SAFE_GIT_CONFIG: [&str; 4] = [
    "core.fsmonitor=false",
    GIT_HOOKS_PATH_NULL,
    "protocol.ext.allow=never",
    "credential.helper=",
];

/// Why a plugin source or revision cannot be planned.
///
/// No variant carries the refused value: a URL may hold a secret, so it is never echoed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PinnedFetchError {
    /// The revision is neither a strict hex commit id nor a safe branch or tag name.
    UnsafeRevision,
    /// The remote URL or subdirectory does not match an allowed shape, or the URL carries
    /// embedded credentials.
    UnsafeRemoteUrl,
    /// The remote is a `file://` URL and local files are not allowed.
    LocalFileNotAllowed,
    /// The remote host is not a public one (loopback, private, link-local, reserved, a local
    /// name, or a spelling that could be read as another address) and such hosts are not
    /// allowed.
    PrivateHostNotAllowed,
}

impl fmt::Display for PinnedFetchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsafeRevision => formatter.write_str(
                "plugin revision must be a full 40 or 64 character commit SHA or a valid branch or tag name",
            ),
            Self::UnsafeRemoteUrl => formatter.write_str(
                "plugin source must be an https, http, ssh, file, or git@host:path git remote without embedded credentials",
            ),
            Self::LocalFileNotAllowed => formatter.write_str(
                "plugin source must not be a file:// remote unless local files are allowed",
            ),
            Self::PrivateHostNotAllowed => formatter.write_str(
                "plugin source host must be public: loopback, private, link-local, reserved, and local hosts are refused unless allowed",
            ),
        }
    }
}

impl std::error::Error for PinnedFetchError {}

/// A strict hex commit id.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct CommitSha {
    hex: String,
    digits: usize,
}

impl CommitSha {
    /// The commit id in lowercase.
    #[must_use]
    pub fn hex(&self) -> &str {
        &self.hex
    }

    /// Number of hex digits (`40` or `64`).
    #[must_use]
    pub const fn digits(&self) -> usize {
        self.digits
    }

    /// Whether a `rev-parse` output names this commit, spelled in either case.
    #[must_use]
    pub fn matches(&self, resolved: &str) -> bool {
        resolved.trim().eq_ignore_ascii_case(&self.hex)
    }

    /// The revision expression that peels an annotated tag object to the commit it points at,
    /// for `rev-parse --verify`.
    ///
    /// A catalog pin is hex, but that does not make it a commit: a tag object has an id of its
    /// own, and a pin recorded as `git rev-parse <tag>` names the tag object. Git detaches at
    /// the commit, so the checkout is verified against the peeled commit.
    #[must_use]
    pub fn peel_ref(&self) -> String {
        format!("{}^{{commit}}", self.hex)
    }
}

impl fmt::Display for CommitSha {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.hex)
    }
}

/// Parse a strict hex commit id: exactly 40 or 64 ASCII hex digits and nothing else.
///
/// Uppercase input is accepted and stored lowercase so two spellings of one commit compare
/// equal. NUL, whitespace, a leading `-`, and any other character refuse the value.
#[must_use]
pub fn parse_commit_sha(value: &str) -> Option<CommitSha> {
    let digits = value.len();
    if digits != SHA1_COMMIT_HEX_LEN && digits != SHA256_COMMIT_HEX_LEN {
        return None;
    }
    if !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    Some(CommitSha {
        hex: value.to_ascii_lowercase(),
        digits,
    })
}

/// What a plugin revision names.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum PluginRevision {
    /// A pinned commit, fetched directly.
    Commit(CommitSha),
    /// A branch or tag name, installed by a shallow clone instead.
    BranchOrTag {
        /// The branch or tag name, handed to git as one literal argument.
        name: String,
    },
}

/// Whether a branch or tag name is safe to hand to git as one argument.
///
/// One level is allowed (a tag or a branch without a slash). The name is built from
/// [`REF_PUNCTUATION`] and alphanumerics only, may not contain `..` or `@{`, may not be `@`,
/// and no path component of it may be empty, start with a dot, or end with `.` or `.lock`.
fn is_safe_ref_name(name: &str) -> bool {
    let allowed =
        |byte: u8| byte.is_ascii_alphanumeric() || REF_PUNCTUATION.contains(char::from(byte));
    let components_ok = name.split('/').all(|component| {
        !component.is_empty()
            && !component.starts_with('.')
            && !component.ends_with('.')
            && !std::path::Path::new(component)
                .extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("lock"))
    });
    !name.is_empty()
        && !name.starts_with('-')
        && name.bytes().all(allowed)
        && !name.contains("..")
        && !name.contains("@{")
        && name != "@"
        && !name.ends_with('/')
        && components_ok
}

/// Classify a revision: a strict hex commit id is pinned, anything else must be a safe branch
/// or tag name.
///
/// # Errors
///
/// [`PinnedFetchError::UnsafeRevision`] when the value is neither.
pub fn classify_revision(revision: &str) -> Result<PluginRevision, PinnedFetchError> {
    if let Some(sha) = parse_commit_sha(revision) {
        return Ok(PluginRevision::Commit(sha));
    }
    if is_safe_ref_name(revision) {
        return Ok(PluginRevision::BranchOrTag {
            name: revision.to_owned(),
        });
    }
    Err(PinnedFetchError::UnsafeRevision)
}

/// The transport a validated remote uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RemoteTransport {
    /// `https://host[:port]/path`, without user info.
    Https,
    /// `http://host[:port]/path`, without user info.
    Http,
    /// `ssh://[git@]host[:port]/path`.
    Ssh,
    /// `file:///absolute/path`, only when local files are allowed.
    File,
    /// `[git@]host:path`.
    Scp,
}

/// Where a plugin remote may point.
///
/// [`FetchPolicy::default`] fails closed: no `file://` remote, and no host that is not public.
/// The fields are private, so a relaxation is only ever an explicit, named opt-in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FetchPolicy {
    /// Whether a `file://` remote may be fetched.
    allow_local_file: bool,
    /// Whether a host that is not public may be contacted.
    allow_private_hosts: bool,
}

impl FetchPolicy {
    /// Also admit `file://` remotes.
    #[must_use]
    pub const fn allow_local_files() -> Self {
        Self {
            allow_local_file: true,
            allow_private_hosts: false,
        }
    }

    /// Also admit loopback, private, link-local, and reserved hosts and local network names.
    #[must_use]
    pub const fn allow_private_hosts() -> Self {
        Self {
            allow_local_file: false,
            allow_private_hosts: true,
        }
    }

    /// Admit both `file://` remotes and hosts that are not public.
    #[must_use]
    pub const fn allow_private_and_local() -> Self {
        Self {
            allow_local_file: true,
            allow_private_hosts: true,
        }
    }

    /// Whether a `file://` remote may be fetched under this policy.
    #[must_use]
    pub const fn allows_local_file(self) -> bool {
        self.allow_local_file
    }

    /// Whether a host that is not public may be contacted under this policy.
    #[must_use]
    pub const fn allows_private_hosts(self) -> bool {
        self.allow_private_hosts
    }

    /// Whether a remote on `host` may be fetched under this policy.
    ///
    /// A public host is always admitted. Any other well-formed host is admitted only by the
    /// private-hosts opt-in, and a malformed host, or one spelled in a way that could be read
    /// as another address, never is.
    #[must_use]
    pub fn admits_host(self, host: &str) -> bool {
        match classify_host(host) {
            Some(HostClass::Public) => true,
            Some(_) => self.allow_private_hosts,
            None => false,
        }
    }
}

/// What kind of host a remote names.
///
/// Every class but [`HostClass::Public`] is refused by default.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HostClass {
    /// A public host name, or a public address written as a dotted IPv4 literal.
    Public,
    /// A loopback address (`127.0.0.0/8`), the unspecified address (`0.0.0.0/8`), or a
    /// `localhost` name.
    Loopback,
    /// A private address (`10.0.0.0/8`, `172.16.0.0/12`, `192.168.0.0/16`, or the shared
    /// address space `100.64.0.0/10`), or a name that is local to a network (`.local`,
    /// `.internal`, `.lan`, or a single label).
    Private,
    /// A link-local address (`169.254.0.0/16`, which includes the cloud metadata services), or
    /// the name of a cloud metadata service.
    LinkLocal,
    /// A reserved, multicast, or benchmark address, or a spelling that git or curl could read
    /// as an address other than the dotted IPv4 one it looks like.
    Reserved,
}

/// Name suffixes that are local to a network and are never public hosts.
const LOCAL_NAME_SUFFIXES: [&str; 6] = [
    "localhost",
    "local",
    "internal",
    "localdomain",
    "home.arpa",
    "lan",
];

/// Names of the cloud metadata services, bare or under a domain.
const METADATA_NAMES: [&str; 3] = ["metadata", "instance-data", "metadata.google.internal"];

/// Whether `name` is `suffix` itself or ends on `.<suffix>`.
fn has_suffix(name: &str, suffix: &str) -> bool {
    name == suffix
        || name
            .strip_suffix(suffix)
            .is_some_and(|head| head.ends_with('.'))
}

/// Classify the host of a remote from its text alone.
///
/// The classification is static: it reads a dotted IPv4 literal or a host name and resolves
/// nothing. A public name that resolves to a private address is not seen here, so the runner
/// must still confine the connection it opens to an address it verified. `None` is returned
/// for a malformed host, and for any spelling that git or curl could read as an address other
/// than the dotted IPv4 one it looks like (a hex or octal octet, or fewer or more than four
/// parts), so no alternate spelling slips past the address classes.
#[must_use]
pub fn classify_host(host: &str) -> Option<HostClass> {
    let host = host.strip_suffix('.').unwrap_or(host);
    if host.is_empty() {
        return None;
    }
    let labels: Vec<&str> = host.split('.').collect();
    if labels.iter().any(|label| !is_host_label(label)) {
        return None;
    }
    let numeric = labels
        .iter()
        .all(|label| label.bytes().all(|byte| byte.is_ascii_digit()));
    if numeric {
        return parse_ipv4(&labels).map(ipv4_class);
    }
    let lower = host.to_ascii_lowercase();
    if has_suffix(&lower, "localhost") {
        return Some(HostClass::Loopback);
    }
    if METADATA_NAMES.iter().any(|name| has_suffix(&lower, name)) {
        return Some(HostClass::LinkLocal);
    }
    if LOCAL_NAME_SUFFIXES
        .iter()
        .any(|suffix| has_suffix(&lower, suffix))
        || !lower.contains('.')
    {
        return Some(HostClass::Private);
    }
    Some(HostClass::Public)
}

/// Whether `label` is a plain DNS label: ASCII letters, digits, and inner hyphens, and not a
/// hex number.
fn is_host_label(label: &str) -> bool {
    let lower = label.to_ascii_lowercase();
    let hex_number = lower.strip_prefix("0x").is_some_and(|digits| {
        !digits.is_empty() && digits.bytes().all(|byte| byte.is_ascii_hexdigit())
    });
    !hex_number
        && !label.is_empty()
        && label.len() <= 63
        && !label.starts_with('-')
        && !label.ends_with('-')
        && label
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
}

/// A dotted IPv4 address written in full: four decimal octets, none with a leading zero.
fn parse_ipv4(labels: &[&str]) -> Option<[u8; 4]> {
    if labels.len() != 4 {
        return None;
    }
    let mut octets = [0u8; 4];
    for (octet, label) in octets.iter_mut().zip(labels) {
        if label.len() > 3 || (label.len() > 1 && label.starts_with('0')) {
            return None;
        }
        *octet = label.parse::<u8>().ok()?;
    }
    Some(octets)
}

/// The class of a dotted IPv4 address.
fn ipv4_class(octets: [u8; 4]) -> HostClass {
    let [a, b, c, _] = octets;
    match (a, b, c) {
        (0 | 127, _, _) => HostClass::Loopback,
        (10, _, _) | (172, 16..=31, _) | (192, 168, _) | (100, 64..=127, _) => HostClass::Private,
        (169, 254, _) => HostClass::LinkLocal,
        (224..=255, _, _) | (198, 18..=31, _) | (192, 0, _) | (198, 51, 100) | (203, 0, 113) => {
            HostClass::Reserved
        }
        _ => HostClass::Public,
    }
}

/// Validate a plugin remote URL against the fail-closed default policy.
///
/// # Errors
///
/// Every [`PinnedFetchError`] the URL earns under [`FetchPolicy::default`].
pub fn validate_remote_url(url: &str) -> Result<RemoteTransport, PinnedFetchError> {
    validate_remote_url_with(url, &FetchPolicy::default())
}

/// Validate a plugin remote URL against `policy`.
///
/// Accepted shapes: `https://`, `http://`, and `ssh://` with a non-empty host and a path;
/// `file://` with an absolute path, only when the policy allows local files; and `[git@]host:path`.
/// Refused: a leading `-` (option injection), NUL and control characters, whitespace, shell
/// metacharacters, a remote helper (`ext::`, `fd::`, or any other `transport::` spelling),
/// `..` path segments, any other scheme, credentials embedded in the URL, and any host the
/// policy does not admit.
///
/// # Errors
///
/// [`PinnedFetchError::UnsafeRemoteUrl`] for a refused shape or embedded credentials,
/// [`PinnedFetchError::LocalFileNotAllowed`] for a `file://` remote without the opt-in, and
/// [`PinnedFetchError::PrivateHostNotAllowed`] for a host the policy does not admit.
pub fn validate_remote_url_with(
    url: &str,
    policy: &FetchPolicy,
) -> Result<RemoteTransport, PinnedFetchError> {
    let allowed =
        |byte: u8| byte.is_ascii_alphanumeric() || URL_PUNCTUATION.contains(char::from(byte));
    if url.is_empty()
        || url.len() > MAX_REMOTE_URL_LEN
        || url.starts_with('-')
        || !url.bytes().all(allowed)
    {
        return Err(PinnedFetchError::UnsafeRemoteUrl);
    }
    let (transport, host) = match url.split_once("://") {
        Some((scheme, rest)) => url_transport(scheme, rest)?,
        None => scp_transport(url)?,
    };
    match transport {
        RemoteTransport::File if policy.allows_local_file() => Ok(transport),
        RemoteTransport::File => Err(PinnedFetchError::LocalFileNotAllowed),
        _ if policy.admits_host(host) => Ok(transport),
        _ => Err(PinnedFetchError::PrivateHostNotAllowed),
    }
}

/// The transport of a `scheme://rest` URL and its bare host, or the refusal.
fn url_transport<'a>(
    scheme: &str,
    rest: &'a str,
) -> Result<(RemoteTransport, &'a str), PinnedFetchError> {
    match scheme {
        "https" | "http" | "ssh" => {
            let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
            let authority = &rest[..authority_end];
            let (user, host) = authority
                .rsplit_once('@')
                .map_or((None, authority), |(user, host)| (Some(user), host));
            // Credentials never ride in a URL: http(s) admits no user info at all, and ssh
            // admits the `git` user and no password.
            let user_ok = match user {
                None => true,
                Some("git") => scheme == "ssh",
                Some(_) => false,
            };
            let host = host_after_port(host);
            let has_path = rest[authority_end..].starts_with('/');
            if host.is_empty() || !has_path || has_dot_segments(rest) || !user_ok {
                return Err(PinnedFetchError::UnsafeRemoteUrl);
            }
            Ok((
                match scheme {
                    "https" => RemoteTransport::Https,
                    "http" => RemoteTransport::Http,
                    _ => RemoteTransport::Ssh,
                },
                host,
            ))
        }
        "file" if rest.starts_with('/') && !has_dot_segments(rest) => {
            Ok((RemoteTransport::File, ""))
        }
        _ => Err(PinnedFetchError::UnsafeRemoteUrl),
    }
}

/// `host[:port]` with a numeric port removed.
fn host_after_port(host: &str) -> &str {
    match host.rsplit_once(':') {
        Some((name, port))
            if !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit()) =>
        {
            name
        }
        _ => host,
    }
}

/// The transport of a `[git@]host:path` remote and its bare host, or the refusal.
fn scp_transport(url: &str) -> Result<(RemoteTransport, &str), PinnedFetchError> {
    let Some((head, path)) = url.split_once(':') else {
        return Err(PinnedFetchError::UnsafeRemoteUrl);
    };
    let (user, host) = head.rsplit_once('@').unwrap_or(("", head));
    // The `git` user and no other, so no password ever rides in a URL.
    let user_ok = !head.contains('@') || user == "git";
    let host_ok = !host.is_empty() && !host.contains('/') && !host.contains('@');
    let path_ok = !path.is_empty()
        && !path.starts_with(['/', '-', ':'])
        && !path.contains('@')
        && !has_dot_segments(path);
    if !user_ok || !host_ok || !path_ok {
        return Err(PinnedFetchError::UnsafeRemoteUrl);
    }
    Ok((RemoteTransport::Scp, host))
}

fn has_dot_segments(url: &str) -> bool {
    url.split(['/', ':']).any(|segment| segment == "..")
}

/// One git invocation of a plan.
///
/// Its `Debug` output is redacted: user info of a URL argument is replaced, so a credential
/// that reached a plan by mistake is never printed.
#[derive(Clone, PartialEq, Eq)]
pub struct GitStep {
    /// Sub-command the step runs (`init`, `remote`, `config`, `fetch`, `checkout`, `clone`,
    /// or `rev-parse`).
    pub verb: &'static str,
    /// Arguments after the sub-command.
    pub args: Vec<String>,
}

impl fmt::Debug for GitStep {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GitStep")
            .field("verb", &self.verb)
            .field("args", &RedactedArgs(&self.args))
            .finish()
    }
}

/// Debug view of a plan's arguments with the user info of any URL redacted.
struct RedactedArgs<'a>(&'a [String]);

impl fmt::Debug for RedactedArgs<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_list()
            .entries(self.0.iter().map(|arg| Redacted(arg)))
            .finish()
    }
}

/// Debug view of one argument, with the user info of a URL redacted.
struct Redacted<'a>(&'a str);

impl fmt::Debug for Redacted<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&redact_user_info(self.0), formatter)
    }
}

/// `arg` with the user info (`user:password@`) of a `scheme://` URL replaced.
fn redact_user_info(arg: &str) -> Cow<'_, str> {
    let Some((scheme, rest)) = arg.split_once("://") else {
        return Cow::Borrowed(arg);
    };
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let Some(at) = rest[..authority_end].rfind('@') else {
        return Cow::Borrowed(arg);
    };
    Cow::Owned(format!("{scheme}://[redacted]@{}", &rest[at + 1..]))
}

impl GitStep {
    /// The full argument vector of this step: the executable, the fixed safe configuration
    /// ([`SAFE_GIT_CONFIG`]), the sub-command, and its arguments.
    #[must_use]
    pub fn argv(&self) -> Vec<String> {
        let mut argv = Vec::with_capacity(2 + 2 * SAFE_GIT_CONFIG.len() + self.args.len());
        argv.push("git".to_owned());
        for key in SAFE_GIT_CONFIG {
            argv.push("-c".to_owned());
            argv.push((*key).to_owned());
        }
        argv.push(self.verb.to_owned());
        argv.extend(self.args.iter().cloned());
        argv
    }
}

fn config_step(key: &str, value: &str) -> GitStep {
    GitStep {
        verb: "config",
        args: vec![key.to_owned(), value.to_owned()],
    }
}

/// Whether the checkout landed on the commit the pin names.
///
/// `rev_parse_head` is the output of the plan's last step. `resolved_commit` is the output of
/// `rev-parse --verify <sha>^{commit}` ([`CommitSha::peel_ref`]), or the requested id itself
/// when that resolves to nothing: a pin may name an annotated tag object, which git detaches at
/// the commit it points at.
#[must_use]
pub fn head_matches_pinned(rev_parse_head: &str, resolved_commit: &str) -> bool {
    rev_parse_head
        .trim()
        .eq_ignore_ascii_case(resolved_commit.trim())
}

/// Direct fetch of one pinned commit into a fresh repository.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PinnedCommitFetchPlan {
    steps: Vec<GitStep>,
    sha: CommitSha,
}

impl PinnedCommitFetchPlan {
    /// The commit the plan checks out.
    #[must_use]
    pub fn commit(&self) -> &CommitSha {
        &self.sha
    }

    /// The steps in order; every one runs under [`SAFE_GIT_CONFIG`].
    #[must_use]
    pub fn steps(&self) -> &[GitStep] {
        &self.steps
    }

    /// The argument vector of every step, in order.
    #[must_use]
    pub fn argvs(&self) -> Vec<Vec<String>> {
        self.steps.iter().map(GitStep::argv).collect()
    }
}

/// Shallow clone of a branch or tag: the fallback for a server that refuses a direct commit
/// fetch, and the path every non-commit revision takes.
///
/// The clone step names `<target>` as the directory to clone into; the runner substitutes its
/// staging directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShallowClonePlan {
    steps: Vec<GitStep>,
}

impl ShallowClonePlan {
    /// The steps in order; every one runs under [`SAFE_GIT_CONFIG`].
    #[must_use]
    pub fn steps(&self) -> &[GitStep] {
        &self.steps
    }

    /// The argument vector of every step, in order.
    #[must_use]
    pub fn argvs(&self) -> Vec<Vec<String>> {
        self.steps.iter().map(GitStep::argv).collect()
    }
}

/// How a plugin source is fetched.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PluginFetchPlan {
    /// Fetch the pinned commit directly.
    Pinned(PinnedCommitFetchPlan),
    /// Shallow clone a branch or tag.
    ShallowClone(ShallowClonePlan),
}

/// Plan how to fetch a plugin source at `revision`, under the fail-closed default policy.
///
/// # Errors
///
/// Every [`PinnedFetchError`] the source or revision earns under [`FetchPolicy::default`].
pub fn plugin_fetch_plan(
    url: &str,
    revision: &str,
    subdir: Option<&str>,
) -> Result<PluginFetchPlan, PinnedFetchError> {
    plugin_fetch_plan_with(url, revision, subdir, &FetchPolicy::default())
}

/// Plan how to fetch a plugin source at `revision` under `policy`.
///
/// A strict hex commit id is fetched directly, without the default branch. A branch or tag name
/// is installed by a shallow clone. `subdir` restricts a monorepo checkout to one directory
/// through a blobless partial clone; the sparse-checkout pattern file itself is written by the
/// runner, never passed on the command line. The remote is validated first and then handed to
/// git verbatim, so a refused remote never reaches a step.
///
/// # Errors
///
/// [`PinnedFetchError::UnsafeRevision`] for an unsafe revision, and the policy's verdict on the
/// source ([`PinnedFetchError::UnsafeRemoteUrl`], [`PinnedFetchError::LocalFileNotAllowed`], or
/// [`PinnedFetchError::PrivateHostNotAllowed`]) for an unsafe, local, or non-public one.
pub fn plugin_fetch_plan_with(
    url: &str,
    revision: &str,
    subdir: Option<&str>,
    policy: &FetchPolicy,
) -> Result<PluginFetchPlan, PinnedFetchError> {
    validate_remote_url_with(url, policy)?;
    if subdir.is_some_and(|dir| !is_safe_subdir(dir)) {
        return Err(PinnedFetchError::UnsafeRemoteUrl);
    }
    let partial = subdir.is_some();
    match classify_revision(revision)? {
        PluginRevision::Commit(sha) => Ok(PluginFetchPlan::Pinned(PinnedCommitFetchPlan {
            steps: pinned_steps(url, &sha, partial),
            sha,
        })),
        PluginRevision::BranchOrTag { name } => {
            Ok(PluginFetchPlan::ShallowClone(ShallowClonePlan {
                steps: shallow_clone_steps(url, &name, partial),
            }))
        }
    }
}

/// A subdirectory is a sparse-checkout pattern: a relative, traversal-free path whose first
/// character is neither a dot nor a dash.
fn is_safe_subdir(dir: &str) -> bool {
    let allowed =
        |byte: u8| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'/');
    !dir.is_empty()
        && !dir.starts_with(['/', '-', '.'])
        && !dir.ends_with('/')
        && !dir.contains("..")
        && !dir.contains("//")
        && dir.bytes().all(allowed)
}

fn pinned_steps(url: &str, sha: &CommitSha, partial: bool) -> Vec<GitStep> {
    let mut steps = vec![
        GitStep {
            verb: "init",
            args: vec!["--quiet".to_owned()],
        },
        GitStep {
            verb: "remote",
            args: vec![
                "add".to_owned(),
                "origin".to_owned(),
                "--".to_owned(),
                url.to_owned(),
            ],
        },
    ];
    if partial {
        steps.push(config_step("remote.origin.promisor", "true"));
        steps.push(config_step("remote.origin.partialclonefilter", "blob:none"));
    }
    let mut fetch = vec!["--depth".to_owned(), "1".to_owned(), "--no-tags".to_owned()];
    if partial {
        fetch.push("--filter=blob:none".to_owned());
    }
    fetch.push("origin".to_owned());
    fetch.push(sha.hex().to_owned());
    steps.push(GitStep {
        verb: "fetch",
        args: fetch,
    });
    if partial {
        steps.push(config_step("core.sparseCheckout", "true"));
    }
    steps.push(GitStep {
        verb: "checkout",
        args: vec!["--detach".to_owned(), "FETCH_HEAD".to_owned()],
    });
    steps.push(GitStep {
        verb: "rev-parse",
        args: vec!["--verify".to_owned(), "--quiet".to_owned(), sha.peel_ref()],
    });
    steps.push(GitStep {
        verb: "rev-parse",
        args: vec!["HEAD".to_owned()],
    });
    steps
}

fn shallow_clone_steps(url: &str, name: &str, partial: bool) -> Vec<GitStep> {
    let mut clone = vec!["--depth".to_owned(), "1".to_owned()];
    if partial {
        clone.push("--filter=blob:none".to_owned());
    }
    clone.push("--no-checkout".to_owned());
    clone.push("--".to_owned());
    clone.push(url.to_owned());
    clone.push("<target>".to_owned());
    let mut steps = vec![
        GitStep {
            verb: "clone",
            args: clone,
        },
        GitStep {
            verb: "fetch",
            args: vec![
                "--depth".to_owned(),
                "1".to_owned(),
                "origin".to_owned(),
                name.to_owned(),
            ],
        },
    ];
    if partial {
        steps.push(config_step("core.sparseCheckout", "true"));
    }
    steps.push(GitStep {
        verb: "checkout",
        args: vec!["--detach".to_owned(), "FETCH_HEAD".to_owned()],
    });
    steps.push(GitStep {
        verb: "rev-parse",
        args: vec!["HEAD".to_owned()],
    });
    steps
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::{
        FetchPolicy, GIT_HOOKS_PATH_NULL, GitStep, HostClass, PinnedCommitFetchPlan,
        PinnedFetchError, PluginFetchPlan, PluginRevision, RemoteTransport, SAFE_GIT_CONFIG,
        SHA1_COMMIT_HEX_LEN, SHA256_COMMIT_HEX_LEN, classify_host, classify_revision,
        head_matches_pinned, parse_commit_sha, plugin_fetch_plan, plugin_fetch_plan_with,
        validate_remote_url, validate_remote_url_with,
    };

    const URL: &str = "https://github.com/example/plugins.git";
    const SHA1: &str = "0123456789abcdef0123456789abcdef01234567";
    /// Every relaxation opted in, for the sources only an explicit opt-in admits.
    const PERMISSIVE: FetchPolicy = FetchPolicy::allow_private_and_local();

    fn verbs(steps: &[GitStep]) -> Vec<&'static str> {
        steps.iter().map(|step| step.verb).collect()
    }

    fn safe_prefix() -> Vec<String> {
        let mut prefix = vec!["git".to_owned()];
        for key in SAFE_GIT_CONFIG {
            prefix.push("-c".to_owned());
            prefix.push((*key).to_owned());
        }
        prefix
    }

    fn pinned(url: &str, revision: &str, subdir: Option<&str>) -> PinnedCommitFetchPlan {
        match plugin_fetch_plan(url, revision, subdir).unwrap() {
            PluginFetchPlan::Pinned(plan) => plan,
            PluginFetchPlan::ShallowClone(_) => panic!("a commit SHA must be fetched directly"),
        }
    }

    fn steps_of(plan: &PluginFetchPlan) -> &[GitStep] {
        match plan {
            PluginFetchPlan::Pinned(pinned) => pinned.steps(),
            PluginFetchPlan::ShallowClone(cloned) => cloned.steps(),
        }
    }

    #[test]
    fn a_strict_commit_id_is_hex_and_stored_lowercase() {
        let sha = parse_commit_sha(SHA1).unwrap();
        assert_eq!(sha.hex(), SHA1);
        assert_eq!(sha.digits(), SHA1_COMMIT_HEX_LEN);
        assert_eq!(sha.to_string(), SHA1);
        let upper = parse_commit_sha("ABCDEF0123456789ABCDEF0123456789ABCDEF01").unwrap();
        assert_eq!(upper.hex(), "abcdef0123456789abcdef0123456789abcdef01");
        let sha256 = "a".repeat(SHA256_COMMIT_HEX_LEN);
        assert_eq!(
            parse_commit_sha(&sha256).unwrap().digits(),
            SHA256_COMMIT_HEX_LEN
        );
        assert!(upper.matches("ABCDEF0123456789ABCDEF0123456789ABCDEF01\n"));
        assert_eq!(sha.peel_ref(), format!("{SHA1}^{{commit}}"));

        for rejected in [
            String::new(),
            "a".repeat(39),
            "a".repeat(41),
            "a".repeat(63),
            "a".repeat(65),
            format!("{}\0", "a".repeat(40)),
            format!(" {}", "a".repeat(40)),
            format!("{} ", "a".repeat(40)),
            format!("{}\n", "a".repeat(40)),
            format!("-{}", "a".repeat(39)),
            format!("{}g", "a".repeat(39)),
            format!("{};", "a".repeat(39)),
            format!("{} $HOME", "a".repeat(38)),
        ] {
            assert_eq!(parse_commit_sha(&rejected), None, "{rejected:?}");
        }
    }

    #[test]
    fn revisions_split_into_pinned_commits_and_branch_or_tag_names() {
        assert_eq!(
            classify_revision(SHA1),
            Ok(PluginRevision::Commit(parse_commit_sha(SHA1).unwrap()))
        );
        let long_name = "x".repeat(39);
        for name in [
            "main",
            "release/2024-q1",
            "v1.2.3",
            "feature_a+b",
            long_name.as_str(),
        ] {
            assert_eq!(
                classify_revision(name),
                Ok(PluginRevision::BranchOrTag {
                    name: name.to_owned()
                }),
                "{name}"
            );
        }
        for unsafe_name in [
            "",
            "-oProxyCommand=touch x",
            "main; rm -rf /",
            "..",
            "a..b",
            "a@{1",
            "@",
            ".hidden",
            "release/.hidden/x",
            "release//x",
            "release/",
            "release.",
            "v1.lock",
            "main branch",
            "a~b",
            "a^b",
            "a:b",
            "a?b",
            "a*b",
            "a[b",
            "a\\b",
            "main\n",
            "main\0",
        ] {
            assert_eq!(
                classify_revision(unsafe_name),
                Err(PinnedFetchError::UnsafeRevision),
                "{unsafe_name:?}"
            );
        }
    }

    #[test]
    fn remote_urls_must_match_an_allowed_transport() {
        for (url, transport) in [
            (URL, RemoteTransport::Https),
            (
                "ssh://git@example.com:2222/example.git",
                RemoteTransport::Ssh,
            ),
            ("git@example.com:example/plugins.git", RemoteTransport::Scp),
            ("example.com:plugins.git", RemoteTransport::Scp),
            ("http://example.com:8080/example.git", RemoteTransport::Http),
            ("http://1.1.1.1/example.git", RemoteTransport::Http),
        ] {
            assert_eq!(validate_remote_url(url), Ok(transport), "{url}");
        }
        // Admitted only by the matching opt-in.
        for (url, transport, policy) in [
            (
                "http://git.internal:8080/example.git",
                RemoteTransport::Http,
                FetchPolicy::allow_private_hosts(),
            ),
            (
                "http://127.0.0.1:3000/example.git",
                RemoteTransport::Http,
                PERMISSIVE,
            ),
            (
                "file:///srv/plugins/example",
                RemoteTransport::File,
                FetchPolicy::allow_local_files(),
            ),
        ] {
            assert_eq!(
                validate_remote_url_with(url, &policy),
                Ok(transport),
                "{url}"
            );
        }
        for refused in [
            "",
            "-oProxyCommand=touch x",
            "ext::sh%20-c%20touch",
            "fd::3",
            "git::https://example.com/repo.git",
            "git://example.com/repo.git",
            "https://example.com/a b",
            "https://example.com/repo.git\n",
            "https://example.com/repo.git\0",
            "https://example.com/repo.git;rm -rf /",
            "https://example.com/$(id)",
            "https://example.com/repo.git`id`",
            "https://example.com/repo.git|x",
            "https://example.com/a/../b",
            "file:///srv/../etc",
            "file://relative/path",
            "https:///repo.git",
            "https://example.com",
            "-user@example.com:repo.git",
            "user@:repo.git",
            "example.com:-oProxyCommand=x",
            "example.com:..",
            // No credentials ever ride in a URL, whatever the transport.
            "https://user:token@github.com/org/repo.git",
            "https://token@example.com/repo.git",
            "http://user:password@127.0.0.1/repo.git",
            "http://user@example.com/repo.git",
            "ssh://git:secret@example.com/repo.git",
            "ssh://deploy@example.com/repo.git",
            "alice@example.com:example/plugins.git",
            "git:secret@example.com:example/plugins.git",
            "user:password@example.com:repo.git",
            "example.com:user@host/repo.git",
        ] {
            assert_eq!(
                validate_remote_url(refused),
                Err(PinnedFetchError::UnsafeRemoteUrl),
                "{refused:?}"
            );
            assert_eq!(
                validate_remote_url_with(refused, &PERMISSIVE),
                Err(PinnedFetchError::UnsafeRemoteUrl),
                "{refused:?} under every opt-in"
            );
        }
        // Spellings that git or curl could read as a loopback address are never admitted, not
        // even by the private-hosts opt-in: the opt-in is for networks, not for parser confusion.
        for disguised in [
            "http://0x7f.0.0.1/repo.git",
            "http://127.1/repo.git",
            "http://2130706433/repo.git",
            "http://0177.0.0.1/repo.git",
        ] {
            assert_eq!(
                validate_remote_url(disguised),
                Err(PinnedFetchError::PrivateHostNotAllowed),
                "{disguised:?}"
            );
            assert_eq!(
                validate_remote_url_with(disguised, &PERMISSIVE),
                Err(PinnedFetchError::PrivateHostNotAllowed),
                "{disguised:?} under every opt-in"
            );
        }
    }

    #[test]
    fn hosts_are_classified_from_their_text_alone() {
        for (host, class) in [
            ("github.com", Some(HostClass::Public)),
            ("1.1.1.1", Some(HostClass::Public)),
            ("9.255.255.255", Some(HostClass::Public)),
            ("11.0.0.1", Some(HostClass::Public)),
            ("126.0.0.1", Some(HostClass::Public)),
            ("128.0.0.1", Some(HostClass::Public)),
            ("172.15.0.1", Some(HostClass::Public)),
            ("172.32.0.1", Some(HostClass::Public)),
            ("192.169.0.1", Some(HostClass::Public)),
            ("100.63.0.1", Some(HostClass::Public)),
            ("100.128.0.1", Some(HostClass::Public)),
            ("169.253.0.1", Some(HostClass::Public)),
            ("127.0.0.1", Some(HostClass::Loopback)),
            ("127.255.255.255", Some(HostClass::Loopback)),
            ("0.0.0.0", Some(HostClass::Loopback)),
            ("0.1.2.3", Some(HostClass::Loopback)),
            ("localhost", Some(HostClass::Loopback)),
            ("LOCALHOST", Some(HostClass::Loopback)),
            ("api.localhost", Some(HostClass::Loopback)),
            ("localhost.", Some(HostClass::Loopback)),
            ("10.1.2.3", Some(HostClass::Private)),
            ("172.16.0.1", Some(HostClass::Private)),
            ("172.31.255.1", Some(HostClass::Private)),
            ("192.168.1.1", Some(HostClass::Private)),
            ("100.64.0.1", Some(HostClass::Private)),
            ("100.127.255.1", Some(HostClass::Private)),
            ("169.254.169.254", Some(HostClass::LinkLocal)),
            ("metadata.google.internal", Some(HostClass::LinkLocal)),
            ("metadata", Some(HostClass::LinkLocal)),
            ("instance-data", Some(HostClass::LinkLocal)),
            ("printer.local", Some(HostClass::Private)),
            ("git.internal", Some(HostClass::Private)),
            ("gitea.lan", Some(HostClass::Private)),
            ("host.home.arpa", Some(HostClass::Private)),
            ("gitea", Some(HostClass::Private)),
            ("224.0.0.1", Some(HostClass::Reserved)),
            ("239.1.1.1", Some(HostClass::Reserved)),
            ("240.0.0.1", Some(HostClass::Reserved)),
            ("255.255.255.255", Some(HostClass::Reserved)),
            ("198.18.0.1", Some(HostClass::Reserved)),
            ("198.19.255.1", Some(HostClass::Reserved)),
            ("192.0.2.1", Some(HostClass::Reserved)),
            ("198.51.100.1", Some(HostClass::Reserved)),
            ("203.0.113.1", Some(HostClass::Reserved)),
            // Malformed, or spelled in a way git or curl could read as another address.
            ("", None),
            (".", None),
            ("example..com", None),
            ("-a.example.com", None),
            ("a-.example.com", None),
            ("a_b.example.com", None),
            (
                "a.1234567890123456789012345678901234567890123456789012345678901234.com",
                None,
            ),
            ("1.2.3", None),
            ("1.2.3.4.5", None),
            ("010.0.0.1", None),
            ("0x7f.0.0.1", None),
            ("0X7f.0.0.1", None),
            ("300.1.1.1", None),
            ("256.1.1.1", None),
            ("::1", None),
            ("fe80::1", None),
            ("1", None),
            ("123", None),
        ] {
            assert_eq!(classify_host(host), class, "{host:?}");
        }
    }

    #[test]
    fn private_loopback_and_metadata_hosts_are_refused_by_default() {
        for url in [
            "http://127.0.0.1/repo.git",
            "http://localhost/repo.git",
            "http://10.1.2.3/repo.git",
            "http://192.168.1.1/repo.git",
            "http://169.254.169.254/latest/meta-data",
            "https://metadata.google.internal/computeMetadata/v1/",
            "http://git.internal/repo.git",
            "http://printer.local/repo.git",
        ] {
            assert_eq!(
                validate_remote_url(url),
                Err(PinnedFetchError::PrivateHostNotAllowed),
                "{url}"
            );
            assert_eq!(
                plugin_fetch_plan(url, SHA1, None),
                Err(PinnedFetchError::PrivateHostNotAllowed),
                "{url}"
            );
            assert_eq!(
                plugin_fetch_plan(url, "main", None),
                Err(PinnedFetchError::PrivateHostNotAllowed),
                "{url}"
            );
            // The private-hosts opt-in admits it, and nothing else does.
            assert!(
                validate_remote_url_with(url, &FetchPolicy::allow_private_hosts()).is_ok(),
                "{url}"
            );
            assert_eq!(
                validate_remote_url_with(url, &FetchPolicy::allow_local_files()),
                Err(PinnedFetchError::PrivateHostNotAllowed),
                "{url}"
            );
        }
        // The refusal never echoes the URL.
        let rendered = PinnedFetchError::PrivateHostNotAllowed.to_string();
        assert!(!rendered.contains("169.254.169.254"));
        // A public host needs no opt-in.
        assert!(FetchPolicy::default().admits_host("github.com"));
    }

    #[test]
    fn local_file_remotes_are_refused_unless_opted_in() {
        for url in ["file:///srv/private/repo", "file:///srv/plugins/example"] {
            assert_eq!(
                validate_remote_url(url),
                Err(PinnedFetchError::LocalFileNotAllowed),
                "{url}"
            );
            assert_eq!(
                plugin_fetch_plan(url, SHA1, None),
                Err(PinnedFetchError::LocalFileNotAllowed),
                "{url}"
            );
            assert_eq!(
                validate_remote_url_with(url, &FetchPolicy::allow_private_hosts()),
                Err(PinnedFetchError::LocalFileNotAllowed),
                "{url}: the private-hosts opt-in does not reach local files"
            );
            assert_eq!(
                validate_remote_url_with(url, &FetchPolicy::allow_local_files()),
                Ok(RemoteTransport::File),
                "{url}"
            );
        }
    }

    #[test]
    fn every_relaxation_is_an_explicit_opt_in() {
        let closed = FetchPolicy::default();
        assert!(!closed.allows_local_file());
        assert!(!closed.allows_private_hosts());
        let local = FetchPolicy::allow_local_files();
        assert!(local.allows_local_file());
        assert!(!local.allows_private_hosts());
        let private = FetchPolicy::allow_private_hosts();
        assert!(!private.allows_local_file());
        assert!(private.allows_private_hosts());
        assert!(PERMISSIVE.allows_local_file());
        assert!(PERMISSIVE.allows_private_hosts());
        // The opt-ins never admit a malformed host.
        assert!(!PERMISSIVE.admits_host("0x7f.0.0.1"));
        assert!(!PERMISSIVE.admits_host("example..com"));
        assert!(PERMISSIVE.admits_host("127.0.0.1"));
        assert!(!closed.admits_host("127.0.0.1"));
    }

    #[test]
    fn debug_output_redacts_url_user_info() {
        // The planner never builds a step with credentials; this is the second line of defence
        // for a step that reaches a log by another route.
        let secret = "https://user:token@example.com/repo.git";
        let step = GitStep {
            verb: "remote",
            args: vec![
                "add".to_owned(),
                "origin".to_owned(),
                "--".to_owned(),
                secret.to_owned(),
            ],
        };
        let rendered = format!("{step:?}");
        assert!(!rendered.contains("token"), "{rendered}");
        assert!(!rendered.contains("user:"), "{rendered}");
        assert!(
            rendered.contains("https://[redacted]@example.com/repo.git"),
            "{rendered}"
        );
        assert!(rendered.contains("GitStep"), "{rendered}");
        assert!(rendered.contains("remote"), "{rendered}");
        // The step itself is untouched: what git runs is exactly what was planned.
        assert_eq!(step.args[3], secret);
        // A URL without user info, and a plain argument, are shown as they are.
        let plain = GitStep {
            verb: "fetch",
            args: vec![URL.to_owned(), "origin".to_owned()],
        };
        assert_eq!(
            format!("{plain:?}"),
            r#"GitStep { verb: "fetch", args: ["https://github.com/example/plugins.git", "origin"] }"#
        );
    }

    #[test]
    fn a_pinned_commit_is_fetched_without_the_default_branch() {
        let plan = pinned(URL, SHA1, None);
        assert_eq!(
            verbs(plan.steps()),
            [
                "init",
                "remote",
                "fetch",
                "checkout",
                "rev-parse",
                "rev-parse"
            ]
        );
        let argvs = plan.argvs();
        let prefix = safe_prefix();
        let peel = format!("{SHA1}^{{commit}}");
        assert!(argvs.iter().all(|argv| !argv.contains(&"clone".to_owned())));
        for argv in &argvs {
            assert_eq!(&argv[..prefix.len()], prefix.as_slice());
        }
        assert_eq!(
            plan.steps()[1].args,
            ["add", "origin", "--", URL].map(str::to_owned)
        );
        assert_eq!(
            plan.steps()[2].args,
            ["--depth", "1", "--no-tags", "origin", SHA1].map(str::to_owned)
        );
        assert_eq!(
            plan.steps()[3].args,
            ["--detach", "FETCH_HEAD"].map(str::to_owned)
        );
        assert_eq!(
            plan.steps()[4].args,
            ["--verify", "--quiet", peel.as_str()].map(str::to_owned)
        );
        assert_eq!(plan.steps()[5].args, ["HEAD"].map(str::to_owned));
        assert_eq!(plan.commit().hex(), SHA1);
        assert!(argvs[2].ends_with(&["origin".to_owned(), SHA1.to_owned()]));

        // An uppercase pin is fetched by its lowercase spelling.
        let upper = pinned(URL, &SHA1.to_ascii_uppercase(), None);
        assert_eq!(upper.steps()[2].args.last().map(String::as_str), Some(SHA1));
    }

    #[test]
    fn the_checkout_is_verified_against_the_peeled_commit() {
        let peeled = "b".repeat(40);
        assert!(head_matches_pinned(&peeled, &peeled));
        assert!(head_matches_pinned(&format!("{peeled}\n"), &peeled));
        assert!(head_matches_pinned(&peeled.to_ascii_uppercase(), &peeled));
        assert!(!head_matches_pinned(SHA1, &peeled));
        // The requested id resolves to nothing: it stands in for the peeled commit.
        assert!(head_matches_pinned(SHA1, SHA1));
        assert_eq!(
            SAFE_GIT_CONFIG,
            [
                "core.fsmonitor=false",
                GIT_HOOKS_PATH_NULL,
                "protocol.ext.allow=never",
                "credential.helper=",
            ]
        );
    }

    #[test]
    fn a_subdirectory_install_is_a_blobless_partial_clone() {
        let plan = pinned(URL, SHA1, Some("plugins/widget"));
        let argvs = plan.argvs();
        assert!(
            argvs
                .iter()
                .any(|argv| argv.contains(&"--filter=blob:none".to_owned()))
        );
        assert_eq!(
            verbs(plan.steps()),
            [
                "init",
                "remote",
                "config",
                "config",
                "fetch",
                "config",
                "checkout",
                "rev-parse",
                "rev-parse",
            ]
        );
        assert_eq!(
            plan.steps()[2].args,
            ["remote.origin.promisor", "true"].map(str::to_owned)
        );
        assert_eq!(
            plan.steps()[3].args,
            ["remote.origin.partialclonefilter", "blob:none"].map(str::to_owned)
        );
        assert_eq!(
            plan.steps()[5].args,
            ["core.sparseCheckout", "true"].map(str::to_owned)
        );
        for unsafe_subdir in [
            "", "/abs", "-x", "./x", "a/../b", "a//b", "x/", "a;b", "a b",
        ] {
            assert_eq!(
                plugin_fetch_plan(URL, SHA1, Some(unsafe_subdir)),
                Err(PinnedFetchError::UnsafeRemoteUrl),
                "{unsafe_subdir:?}"
            );
        }
    }

    #[test]
    fn embedded_credentials_are_refused_before_any_plan_is_built() {
        // Regression: a URL with credentials used to be fetched as given, with a scrub of the
        // origin afterwards. The secret still reached git's argv and `.git/config` for as long
        // as the fetch ran, and every failure message; now it is refused before a step exists.
        for secret in [
            "https://user:token@example.com/repo.git",
            "https://token@example.com/repo.git",
            "http://user:token@10.0.0.1/repo.git",
            "ssh://git:token@example.com/repo.git",
        ] {
            for revision in [SHA1, "main"] {
                assert_eq!(
                    plugin_fetch_plan(secret, revision, None),
                    Err(PinnedFetchError::UnsafeRemoteUrl),
                    "{secret} at {revision}"
                );
                assert_eq!(
                    plugin_fetch_plan_with(secret, revision, None, &PERMISSIVE),
                    Err(PinnedFetchError::UnsafeRemoteUrl),
                    "{secret} at {revision} under every opt-in"
                );
            }
        }
        // The refusal names no part of the URL, so a secret is never echoed back.
        let rendered = PinnedFetchError::UnsafeRemoteUrl.to_string();
        assert!(!rendered.contains("token") && !rendered.contains("example.com"));

        // No plan carries a step that rewrites the origin: nothing is ever stored to scrub.
        for plan in [
            plugin_fetch_plan(URL, SHA1, None).unwrap(),
            plugin_fetch_plan(URL, "main", None).unwrap(),
        ] {
            assert!(
                !steps_of(&plan)
                    .iter()
                    .any(|step| step.args.iter().any(|arg| arg == "set-url")),
                "no step rewrites the origin"
            );
        }
        // An scp-like remote names the `git` user and no secret, so it is planned as it is.
        let scp = pinned("git@example.com:example/plugins.git", SHA1, None);
        assert_eq!(
            verbs(scp.steps()),
            [
                "init",
                "remote",
                "fetch",
                "checkout",
                "rev-parse",
                "rev-parse"
            ]
        );
        assert_eq!(
            scp.steps()[1].args,
            ["add", "origin", "--", "git@example.com:example/plugins.git"].map(str::to_owned)
        );
    }

    #[test]
    fn a_branch_or_tag_falls_back_to_a_shallow_clone() {
        for name in ["main", "v1.2.3"] {
            let PluginFetchPlan::ShallowClone(plan) = plugin_fetch_plan(URL, name, None).unwrap()
            else {
                panic!("a branch or tag must be cloned");
            };
            assert_eq!(
                verbs(plan.steps()),
                ["clone", "fetch", "checkout", "rev-parse"]
            );
            let argvs = plan.argvs();
            assert_eq!(
                &argvs[0][safe_prefix().len()..],
                [
                    "clone",
                    "--depth",
                    "1",
                    "--no-checkout",
                    "--",
                    URL,
                    "<target>",
                ]
                .map(str::to_owned)
                .as_slice()
            );
            assert_eq!(
                plan.steps()[1].args,
                ["--depth", "1", "origin", name].map(str::to_owned)
            );
            assert!(!argvs.iter().flatten().any(|arg| arg == "init"));
        }
        let subdir = match plugin_fetch_plan(URL, "main", Some("plugins/widget")).unwrap() {
            PluginFetchPlan::ShallowClone(plan) => plan,
            PluginFetchPlan::Pinned(_) => panic!("a branch or tag must be cloned"),
        };
        assert_eq!(
            verbs(subdir.steps()),
            ["clone", "fetch", "config", "checkout", "rev-parse"]
        );
        assert_eq!(
            plugin_fetch_plan("ext::sh", SHA1, None),
            Err(PinnedFetchError::UnsafeRemoteUrl)
        );
        assert_eq!(
            plugin_fetch_plan(URL, "--upload-pack=evil", None),
            Err(PinnedFetchError::UnsafeRevision)
        );
    }
}
