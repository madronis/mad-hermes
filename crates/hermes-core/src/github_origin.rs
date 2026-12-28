//! GitHub remote parsing that ignores credential-bearing userinfo.
//!
//! A source install whose `origin` carries credentials
//! (`https://user:token@github.com/me/fork`) must still be recognized as the
//! fork it names. Parsing the repository once, instead of comparing raw URL
//! strings, keeps token-bearing official origins official and token-bearing
//! forks on their own release pointer.

#![forbid(unsafe_code)]

/// Official Hermes repository slug used when no GitHub origin can be parsed.
pub const OFFICIAL_REPOSITORY: &str = "NousResearch/hermes-agent";

/// Return the `owner/name` slug named by a GitHub remote URL.
///
/// Accepted forms are `https://github.com/owner/name`,
/// `https://user[:token]@github.com/owner/name`, the scp-like
/// `git@github.com:owner/name`, and `ssh://git@github.com/owner/name`. An
/// optional `.git` suffix and one trailing slash are ignored. Userinfo may not
/// contain `/`, `?`, `#`, a backslash, or whitespace, so a lookalike host hidden
/// in a query or path is never accepted.
#[must_use]
pub fn github_repository(remote: &str) -> Option<String> {
    let remote = remote.trim();
    if remote.is_empty() {
        return None;
    }
    let path = if let Some(rest) = strip_prefix_ignore_ascii_case(remote, "https://") {
        github_path_from_https(rest)?
    } else if let Some(rest) = strip_prefix_ignore_ascii_case(remote, "git@github.com:") {
        rest
    } else {
        strip_prefix_ignore_ascii_case(remote, "ssh://git@github.com/")?
    };
    repository_slug(path)
}

/// Return whether `remote` names the official Hermes repository.
#[must_use]
pub fn is_official_repository(remote: &str) -> bool {
    github_repository(remote)
        .is_some_and(|repository| repository.eq_ignore_ascii_case(OFFICIAL_REPOSITORY))
}

/// Return whether `remote` names a GitHub fork rather than the official repo.
///
/// A token-bearing official origin is recognized through [`github_repository`]
/// instead of a raw string comparison. An unparseable origin keeps the legacy
/// string comparison, so a lookalike host hidden in a query is treated as a
/// fork rather than silently falling back to the official release pointer.
#[must_use]
pub fn is_fork(remote: &str) -> bool {
    if remote.trim().is_empty() {
        return false;
    }
    if let Some(repository) = github_repository(remote) {
        return !repository.eq_ignore_ascii_case(OFFICIAL_REPOSITORY);
    }
    let normalized = normalize_repository_url(remote);
    !OFFICIAL_REPOSITORY_URLS
        .iter()
        .any(|official| normalize_repository_url(official) == normalized)
}

/// Normalize one URL for the legacy official-origin comparison.
fn normalize_repository_url(url: &str) -> &str {
    let url = url.trim().trim_end_matches('/');
    url.strip_suffix(".git").unwrap_or(url)
}

/// Official clone URLs accepted by the legacy comparison.
const OFFICIAL_REPOSITORY_URLS: [&str; 4] = [
    "https://github.com/NousResearch/hermes-agent.git",
    "git@github.com:NousResearch/hermes-agent.git",
    "https://github.com/NousResearch/hermes-agent",
    "git@github.com:NousResearch/hermes-agent",
];

/// Return the GitHub repository slug for `origin`, falling back to the official
/// repository when the origin is absent or not a GitHub URL.
#[must_use]
pub fn source_repository(origin: Option<&str>) -> String {
    origin
        .and_then(github_repository)
        .unwrap_or_else(|| OFFICIAL_REPOSITORY.to_owned())
}

/// Parse the authority and path of an `https://` GitHub remote.
fn github_path_from_https(rest: &str) -> Option<&str> {
    let authority_end = rest.find(['/', '?', '#', '\\']).unwrap_or(rest.len());
    let authority = rest.get(..authority_end)?;
    let path_with_marker = rest.get(authority_end..)?;
    let (host, userinfo) = match authority.rsplit_once('@') {
        Some((userinfo, host)) => (host, Some(userinfo)),
        None => (authority, None),
    };
    if host.is_empty() || !host.eq_ignore_ascii_case("github.com") {
        return None;
    }
    if let Some(userinfo) = userinfo
        && (userinfo.is_empty()
            || userinfo.chars().any(|character| {
                character.is_whitespace() || matches!(character, '/' | '?' | '#' | '\\')
            }))
    {
        return None;
    }
    let path = path_with_marker.strip_prefix('/')?;
    if path
        .chars()
        .any(|character| matches!(character, '?' | '#' | '\\'))
    {
        return None;
    }
    Some(path)
}

/// Validate one `owner/name` path and normalize its `.git` suffix.
fn repository_slug(path: &str) -> Option<String> {
    let path = path.strip_suffix('/').unwrap_or(path);
    let path = strip_git_suffix(path);
    let mut components = path.split('/');
    let owner = components.next()?;
    let name = components.next()?;
    if components.next().is_some()
        || !valid_github_component(owner)
        || !valid_github_component(name)
    {
        return None;
    }
    Some(format!("{owner}/{name}"))
}

/// Strip one case-insensitive `.git` suffix.
fn strip_git_suffix(path: &str) -> &str {
    let Some(suffix) = path.get(path.len().saturating_sub(4)..) else {
        return path;
    };
    if suffix.eq_ignore_ascii_case(".git") {
        path.get(..path.len().saturating_sub(4)).unwrap_or(path)
    } else {
        path
    }
}

/// Whether one GitHub owner or repository component is safe to render.
fn valid_github_component(component: &str) -> bool {
    !component.is_empty()
        && component != "."
        && component != ".."
        && component.chars().all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, '_' | '.' | '-')
        })
}

/// Strip an ASCII-case-insensitive prefix without slicing through a code point.
fn strip_prefix_ignore_ascii_case<'a>(value: &'a str, prefix: &str) -> Option<&'a str> {
    let head = value.get(..prefix.len())?;
    head.eq_ignore_ascii_case(prefix)
        .then(|| value.get(prefix.len()..))
        .flatten()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_bearing_https_origins_name_their_repository() {
        for (remote, expected) in [
            ("https://user:token@github.com/me/fork", Some("me/fork")),
            ("https://user@github.com/me/fork.git", Some("me/fork")),
            (
                "https://github.com/NousResearch/hermes-agent.git/",
                Some("NousResearch/hermes-agent"),
            ),
            ("git@github.com:me/fork.git", Some("me/fork")),
            ("ssh://git@github.com/me/fork", Some("me/fork")),
        ] {
            assert_eq!(github_repository(remote).as_deref(), expected, "{remote}");
        }
    }

    #[test]
    fn lookalike_hosts_and_credential_breaks_are_refused() {
        for remote in [
            "https://github.com.evil.example/me/fork",
            "https://example.com?next=@github.com/me/fork",
            "https://user/extra@github.com/me/fork",
            "https://user?token@github.com/me/fork",
            "https://user#token@github.com/me/fork",
            "https://user\\token@github.com/me/fork",
            "https://@github.com/me/fork",
            "https://github.com/me/fork?ref=main",
            "https://github.com/me/fork/extra",
            "https://github.com/",
            "file:///tmp/github.com/me/fork",
        ] {
            assert_eq!(github_repository(remote), None, "{remote}");
        }
    }

    #[test]
    fn official_and_fork_verdicts_ignore_userinfo() {
        assert!(is_official_repository(
            "https://user:token@github.com/NousResearch/hermes-agent"
        ));
        assert!(!is_fork(
            "https://user:token@github.com/NousResearch/hermes-agent"
        ));
        assert!(is_fork("https://user:token@github.com/me/fork"));
        assert!(is_fork(
            "https://example.com?next=@github.com/NousResearch/hermes-agent"
        ));
        assert!(!is_fork("https://github.com/NousResearch/hermes-agent.git"));
        assert!(is_fork("file:///tmp/hermes"));
        assert_eq!(
            source_repository(Some("https://user:token@github.com/me/fork")),
            "me/fork"
        );
        assert_eq!(source_repository(None), OFFICIAL_REPOSITORY);
    }
}
