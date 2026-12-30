//! Workspace-confined resolution of files declared in Kanban handoffs.
//!
//! Relative paths belong to the task workspace, never the completing process's
//! directory. A caller working in a workspace subfolder may name a file there,
//! but a same-named root file makes the declaration ambiguous rather than
//! silently substituting one artifact for another.
//!
//! A handoff may also declare a URL. [`download_url_with_cap`] fetches it over
//! http(s) with the same connect-time address policy as the relay media path:
//! every hop is SSRF-checked, redirects are followed manually, and the
//! connection is pinned to the validated addresses so a name that rebinds
//! between the pre-flight lookup and the dial is refused too. DNS resolution
//! runs on the blocking pool under a bounded wait and a process-wide
//! in-flight cap.

use std::collections::BTreeSet;
use std::net::{IpAddr, SocketAddr};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use hermes_core::{HermesError, HermesResult};
use hermes_security::SsrfPolicy;
use reqwest::redirect::Policy;
use url::{Host, Url};

/// Maximum local files one handoff may declare.
pub const MAX_KANBAN_ARTIFACTS: usize = 64;

/// Maximum bytes one Kanban attachment URL download accepts.
pub const MAX_KANBAN_ATTACH_URL_BYTES: usize = 32 * 1024 * 1024;

/// Maximum redirects followed for one Kanban attachment URL download.
pub const MAX_KANBAN_ATTACH_URL_REDIRECTS: usize = 5;

/// Maximum wall-clock time one Kanban attachment DNS lookup may take.
const KANBAN_DNS_TIMEOUT: Duration = Duration::from_secs(10);

/// Why a Kanban attachment URL download was refused or failed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum KanbanAttachUrlError {
    /// The URL, a redirect, or the dialed address is not a public http(s) target.
    #[error("URL blocked by SSRF protection (private/internal address): {url}")]
    Refused {
        /// Sanitized URL origin.
        url: String,
    },
    /// The host did not resolve to usable addresses within the wait bound.
    #[error("host did not resolve: {url}")]
    Unresolved {
        /// Sanitized URL origin.
        url: String,
    },
    /// The body exceeded the cap.
    #[error("attachment exceeds the {max}-byte cap")]
    TooLarge {
        /// Maximum accepted body size.
        max: usize,
    },
    /// Too many redirects.
    #[error("too many redirects")]
    RedirectLoop,
    /// The transport failed.
    #[error("download failed")]
    Transport,
}

/// Resolve a redirect `location` against `base` into an absolute URL.
#[must_use]
pub fn kanban_redirect_target(base: &str, location: &str) -> Option<String> {
    let base = Url::parse(base).ok()?;
    base.join(location).ok().map(|url| url.to_string())
}

/// Resolve, validate, and pin the addresses a Kanban attachment download dials.
///
/// This is the connect-time recheck after the URL safety verdict: the host is
/// resolved and every answer validated immediately before the request, so a
/// name that answers publicly once and privately at connect time is refused.
/// The operating-system resolver blocks, so domain names are resolved on the
/// blocking pool through [`SsrfPolicy::resolve_and_validate_url_with_timeout`],
/// which bounds the wait and caps the concurrent in-flight lookups. A policy
/// violation is [`KanbanAttachUrlError::Refused`]; a host that does not
/// resolve is [`KanbanAttachUrlError::Unresolved`].
async fn plan_kanban_dial(
    raw: &str,
    allow_private: bool,
) -> Result<(Url, Vec<SocketAddr>), KanbanAttachUrlError> {
    let safe_url = hermes_security::ssrf::sanitize_url_for_error(raw);
    let url = SsrfPolicy::validate_url(raw, allow_private).map_err(|_| {
        KanbanAttachUrlError::Refused {
            url: safe_url.clone(),
        }
    })?;
    let port = url
        .port_or_known_default()
        .ok_or_else(|| KanbanAttachUrlError::Refused {
            url: safe_url.clone(),
        })?;
    let addrs = match url.host() {
        Some(Host::Ipv4(ip)) => vec![SocketAddr::new(IpAddr::V4(ip), port)],
        Some(Host::Ipv6(ip)) => vec![SocketAddr::new(IpAddr::V6(ip), port)],
        Some(Host::Domain(_)) => {
            let owned = raw.to_owned();
            tokio::task::spawn_blocking(move || {
                SsrfPolicy::resolve_and_validate_url_with_timeout(
                    &owned,
                    allow_private,
                    KANBAN_DNS_TIMEOUT,
                )
            })
            .await
            .map_err(|_| KanbanAttachUrlError::Transport)?
            .map_err(|error| kanban_resolution_error(&error, safe_url.clone()))?
            .1
        }
        None => return Err(KanbanAttachUrlError::Refused { url: safe_url }),
    };
    SsrfPolicy::validate_resolved_addrs(&addrs, allow_private)
        .map_err(|_| KanbanAttachUrlError::Refused { url: safe_url })?;
    Ok((url, addrs))
}

/// Map a domain-resolution policy failure to the Kanban dial error.
///
/// The URL verdict has already passed when the policy runs, so
/// [`SsrfPolicy::resolve_and_validate_url_with_timeout`] can only fail because
/// the name did not produce usable answers within the wait bound
/// ([`KanbanAttachUrlError::Unresolved`]) or because an answer is not a
/// publicly dialable address ([`KanbanAttachUrlError::Refused`]). Resolution
/// failures are recognized by the markers the policy puts in its resolver
/// messages (`cannot resolve host`, `DNS resolution`, `resolved to no
/// addresses`) and by its timeout error; every other refusal is an address
/// verdict.
fn kanban_resolution_error(error: &HermesError, url: String) -> KanbanAttachUrlError {
    let unresolved = match error {
        HermesError::Timeout(_) => true,
        HermesError::Security(message) => {
            message.contains("cannot resolve host")
                || message.contains("DNS resolution")
                || message.contains("resolved to no addresses")
        }
        _ => false,
    };
    if unresolved {
        KanbanAttachUrlError::Unresolved { url }
    } else {
        KanbanAttachUrlError::Refused { url }
    }
}

/// Build a client that connects only to the validated `addresses`.
///
/// The client carries the configured extra CA certificates, follows no
/// redirect, uses no proxy, and answers within a fixed time, so the connection
/// cannot be steered to a different address than the one just validated.
fn build_kanban_pinned_client(
    origin: &Url,
    addresses: &[SocketAddr],
) -> Result<reqwest::Client, KanbanAttachUrlError> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy()
        .timeout(Duration::from_secs(30));
    if let Some(Host::Domain(domain)) = origin.host() {
        builder = builder.resolve_to_addrs(domain, addresses);
    }
    builder.build().map_err(|_| KanbanAttachUrlError::Transport)
}

/// Download `url` over http(s), capped at `max_bytes`, with connect-time SSRF checks.
///
/// Every hop is SSRF-checked (redirects followed manually) and the connection
/// is pinned to the validated addresses, so a name that rebinds in between is
/// refused too. The body is capped while streaming, so nothing oversize is
/// buffered. `allow_private` opts into loopback/private targets for tests.
pub async fn download_url_with_cap(
    url: &str,
    max_bytes: usize,
    allow_private: bool,
) -> Result<(Vec<u8>, Option<String>), KanbanAttachUrlError> {
    let mut current = url.to_owned();
    for _ in 0..=MAX_KANBAN_ATTACH_URL_REDIRECTS {
        let (origin, addrs) = plan_kanban_dial(&current, allow_private).await?;
        let client = build_kanban_pinned_client(&origin, &addrs)?;
        let mut response = client
            .get(current.as_str())
            .header(reqwest::header::USER_AGENT, "hermes-kanban/attach")
            .send()
            .await
            .map_err(|_| KanbanAttachUrlError::Transport)?;
        let status = response.status();
        if status.is_redirection() {
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .and_then(|value| value.to_str().ok())
                .map(str::to_owned)
                .ok_or(KanbanAttachUrlError::Transport)?;
            current = kanban_redirect_target(&current, &location)
                .ok_or(KanbanAttachUrlError::Transport)?;
            continue;
        }
        if !status.is_success() {
            return Err(KanbanAttachUrlError::Transport);
        }
        let content_type = response
            .headers()
            .get(reqwest::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        let mut body = Vec::new();
        while let Some(chunk) = response
            .chunk()
            .await
            .map_err(|_| KanbanAttachUrlError::Transport)?
        {
            if body.len().saturating_add(chunk.len()) > max_bytes {
                return Err(KanbanAttachUrlError::TooLarge { max: max_bytes });
            }
            body.extend_from_slice(&chunk);
        }
        return Ok((body, content_type));
    }
    Err(KanbanAttachUrlError::RedirectLoop)
}

/// Files ready for delivery and declarations that could not be delivered.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct KanbanArtifactHandoff {
    /// Existing workspace-confined files, deduplicated by resolved identity.
    pub artifacts: Vec<PathBuf>,
    /// Missing, non-file, or workspace-escaping declarations, named explicitly.
    pub missing_artifacts: Vec<PathBuf>,
}

/// Resolve declared artifact paths against a task workspace and optional caller cwd.
///
/// Errors are reserved for malformed input and an ambiguous declaration that
/// names two different existing files. Missing or escaping paths stay in
/// [`KanbanArtifactHandoff::missing_artifacts`] so the caller can name them in
/// its handoff without pretending they were delivered.
///
/// # Errors
///
/// Returns [`HermesError::Validation`] for more than 64 entries, an empty
/// workspace, or a relative name that resolves to two different files.
pub fn resolve_kanban_artifacts(
    workspace: &Path,
    caller_cwd: Option<&Path>,
    declared: &[String],
) -> HermesResult<KanbanArtifactHandoff> {
    if workspace.as_os_str().is_empty() {
        return Err(HermesError::Validation(
            "kanban artifact workspace must not be empty".to_owned(),
        ));
    }
    if declared.len() > MAX_KANBAN_ARTIFACTS {
        return Err(HermesError::Validation(format!(
            "kanban handoff exceeds the {MAX_KANBAN_ARTIFACTS}-artifact limit"
        )));
    }
    let root = canonical_or_owned(workspace);
    let caller = caller_cwd.map(canonical_or_owned);
    let caller_inside = caller.as_deref().filter(|path| path.starts_with(&root));
    let mut handoff = KanbanArtifactHandoff::default();
    let mut delivered = BTreeSet::new();
    let mut missing = BTreeSet::new();

    for raw in declared {
        let path = Path::new(raw.trim());
        if raw.trim().is_empty() {
            continue;
        }
        let relative_escape = path
            .components()
            .any(|component| matches!(component, Component::ParentDir));
        if relative_escape {
            if missing.insert(path.to_path_buf()) {
                handoff.missing_artifacts.push(path.to_path_buf());
            }
            continue;
        }

        let mut candidates = Vec::new();
        if path.is_absolute() {
            candidates.push(path.to_path_buf());
        } else {
            candidates.push(root.join(path));
            if let Some(caller) = caller_inside.filter(|cwd| *cwd != root.as_path()) {
                candidates.push(caller.join(path));
            }
        }
        let existing = candidates
            .iter()
            .filter_map(|candidate| confined_file(candidate, &root))
            .collect::<Vec<_>>();
        if existing.len() > 1 {
            let paths = candidates
                .iter()
                .map(|candidate| candidate.display().to_string())
                .collect::<Vec<_>>()
                .join(" or ");
            return Err(HermesError::Validation(format!(
                "kanban artifact '{}' could be either of two files: {paths}. List the full path of the one you mean",
                path.display()
            )));
        }

        if let Some(file) = existing.first() {
            if delivered.insert(file.clone()) {
                handoff.artifacts.push(file.clone());
            }
        } else {
            let unresolved = candidates
                .first()
                .cloned()
                .unwrap_or_else(|| path.to_path_buf());
            if missing.insert(unresolved.clone()) {
                handoff.missing_artifacts.push(unresolved);
            }
        }
    }
    Ok(handoff)
}

fn canonical_or_owned(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_path_buf())
}

fn confined_file(candidate: &Path, root: &Path) -> Option<PathBuf> {
    if !candidate.starts_with(root) || !candidate.is_file() {
        return None;
    }
    let resolved = candidate.canonicalize().ok()?;
    resolved.starts_with(root).then_some(resolved)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn strings(paths: &[String]) -> Vec<String> {
        paths.to_vec()
    }

    #[test]
    fn relative_files_come_from_the_workspace_not_the_process_cwd() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("task");
        let elsewhere = directory.path().join("elsewhere");
        std::fs::create_dir_all(workspace.join("out")).unwrap();
        std::fs::create_dir_all(elsewhere.join("out")).unwrap();
        std::fs::write(workspace.join("out/report.md"), "real").unwrap();
        std::fs::write(elsewhere.join("out/report.md"), "decoy").unwrap();

        let handoff = resolve_kanban_artifacts(
            &workspace,
            Some(&elsewhere),
            &strings(&["out/report.md".to_owned(), "./out/report.md".to_owned()]),
        )
        .unwrap();

        let canonical_ws = workspace.canonicalize().unwrap();
        assert_eq!(
            handoff.artifacts,
            [canonical_ws.join("out").join("report.md")]
        );
        assert_eq!(handoff.missing_artifacts, Vec::<PathBuf>::new());
        assert_eq!(
            std::fs::read_to_string(&handoff.artifacts[0]).unwrap(),
            "real"
        );
    }

    #[test]
    fn subfolder_result_is_never_swapped_for_the_root_file() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("task");
        std::fs::create_dir_all(workspace.join("out")).unwrap();
        std::fs::write(workspace.join("report.md"), "old").unwrap();
        std::fs::write(workspace.join("out/report.md"), "real").unwrap();

        let error = resolve_kanban_artifacts(
            &workspace,
            Some(&workspace.join("out")),
            &strings(&["report.md".to_owned()]),
        )
        .unwrap_err();
        let error_text = error.to_string().replace('\\', "/");
        assert!(error_text.contains("report.md or "));
        assert!(error_text.contains("out/report.md"));

        std::fs::remove_file(workspace.join("report.md")).unwrap();
        let handoff = resolve_kanban_artifacts(
            &workspace,
            Some(&workspace.join("out")),
            &strings(&["report.md".to_owned()]),
        )
        .unwrap();
        let canonical_ws = workspace.canonicalize().unwrap();
        assert_eq!(
            handoff.artifacts,
            [canonical_ws.join("out").join("report.md")]
        );
    }

    #[test]
    fn missing_and_escaping_declarations_are_named() {
        let directory = tempdir().unwrap();
        let workspace = directory.path().join("task");
        std::fs::create_dir_all(&workspace).unwrap();
        let outside = directory.path().join("outside.md");
        std::fs::write(&outside, "private").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, workspace.join("link.md")).unwrap();

        let mut declared = strings(&["out/missing.md".to_owned(), "../outside.md".to_owned()]);
        #[cfg(unix)]
        declared.push("link.md".to_owned());
        let handoff = resolve_kanban_artifacts(&workspace, None, &declared).unwrap();

        let canonical_ws = workspace.canonicalize().unwrap();
        assert_eq!(handoff.artifacts, Vec::<PathBuf>::new());
        assert!(
            handoff
                .missing_artifacts
                .contains(&canonical_ws.join("out/missing.md"))
        );
        assert!(
            handoff
                .missing_artifacts
                .contains(&PathBuf::from("../outside.md"))
        );
        #[cfg(unix)]
        assert!(
            handoff
                .missing_artifacts
                .contains(&canonical_ws.join("link.md"))
        );
    }

    async fn serve(app: axum::Router) -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, app).await.unwrap();
        });
        format!("http://{address}")
    }

    #[test]
    fn kanban_redirect_target_resolves_relative_and_absolute_locations() {
        assert_eq!(
            kanban_redirect_target("https://cdn.example/a/b", "../c"),
            Some("https://cdn.example/c".to_owned())
        );
        assert_eq!(
            kanban_redirect_target("https://cdn.example/a/b", "/root"),
            Some("https://cdn.example/root".to_owned())
        );
        assert_eq!(
            kanban_redirect_target("https://cdn.example/a/b", "https://other.example/x"),
            Some("https://other.example/x".to_owned())
        );
        assert_eq!(kanban_redirect_target("not a url", "/x"), None);
    }

    #[tokio::test]
    async fn kanban_dial_plan_refuses_private_loopback_and_link_local_literals() {
        for url in [
            "http://127.0.0.1/x",
            "http://10.0.0.1/x",
            "http://192.168.1.1/x",
            "http://169.254.169.254/latest/meta-data/",
            "http://[::1]/x",
        ] {
            let safe = hermes_security::ssrf::sanitize_url_for_error(url);
            assert_eq!(
                plan_kanban_dial(url, false).await,
                Err(KanbanAttachUrlError::Refused { url: safe }),
                "{url}"
            );
        }
    }

    #[tokio::test]
    async fn kanban_dial_plan_allows_public_literals() {
        let (url, addrs) = plan_kanban_dial("http://93.184.216.34:8080/x", false)
            .await
            .unwrap();
        assert_eq!(url.host_str(), Some("93.184.216.34"));
        assert_eq!(addrs, vec![SocketAddr::from(([93, 184, 216, 34], 8080))]);
    }

    #[tokio::test]
    async fn download_url_with_cap_fetches_the_body_and_content_type() {
        let app = axum::Router::new().route("/x", axum::routing::get(|| async { "hello" }));
        let base = serve(app).await;
        let (body, content_type) = download_url_with_cap(&format!("{base}/x"), 1024, true)
            .await
            .unwrap();
        assert_eq!(body, b"hello");
        assert_eq!(content_type.as_deref(), Some("text/plain; charset=utf-8"));
    }

    #[tokio::test]
    async fn download_url_with_cap_enforces_the_size_cap() {
        let app = axum::Router::new().route("/big", axum::routing::get(|| async { "0123456789" }));
        let base = serve(app).await;
        let error = download_url_with_cap(&format!("{base}/big"), 4, true)
            .await
            .unwrap_err();
        assert_eq!(error, KanbanAttachUrlError::TooLarge { max: 4 });
    }

    #[tokio::test]
    async fn download_url_with_cap_follows_redirects_manually() {
        let app = axum::Router::new()
            .route(
                "/start",
                axum::routing::get(|| async {
                    axum::http::Response::builder()
                        .status(axum::http::StatusCode::FOUND)
                        .header("location", "/final")
                        .body(axum::body::Body::empty())
                        .unwrap()
                }),
            )
            .route("/final", axum::routing::get(|| async { "done" }));
        let base = serve(app).await;
        let (body, _) = download_url_with_cap(&format!("{base}/start"), 1024, true)
            .await
            .unwrap();
        assert_eq!(body, b"done");
    }

    #[tokio::test]
    async fn download_url_with_cap_refuses_a_private_target_without_the_opt_in() {
        let app = axum::Router::new().route("/x", axum::routing::get(|| async { "secret" }));
        let base = serve(app).await;
        let error = download_url_with_cap(&format!("{base}/x"), 1024, false)
            .await
            .unwrap_err();
        assert!(
            matches!(error, KanbanAttachUrlError::Refused { .. }),
            "{error}"
        );
    }
}
