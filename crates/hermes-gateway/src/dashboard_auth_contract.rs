//! Dashboard public-address resolution and control-socket ticket binding.
//!
//! A browser reaches the dashboard through a configured public URL, a reverse
//! proxy prefix, or the socket's own host. A provider sign-in redirect must
//! return to that exact address, so the dashboard passes it to the gateway as
//! `browser_base`; a native client never carries one. The control socket
//! accepts the value only on an interactive ticket, only in canonical form,
//! and never for a non-interactive purpose.

use std::collections::BTreeSet;

/// Environment variable pinning the dashboard's public address.
pub const DASHBOARD_PUBLIC_URL_ENV: &str = "HERMES_DASHBOARD_PUBLIC_URL";

/// Ticket `via` value naming a signed-in dashboard client's relayed chat.
pub const DASHBOARD_LOGIN: &str = "dashboard-login";

/// Maximum accepted length of a canonical public address.
pub const MAX_PUBLIC_URL_BYTES: usize = 2048;

/// Maximum accepted length of a forwarded path prefix.
pub const MAX_FORWARDED_PREFIX_BYTES: usize = 512;

/// Ticket purpose that may carry a browser address.
pub const TICKET_PURPOSE_INTERACTIVE: &str = "interactive";

/// Ticket purposes the control socket accepts.
const TICKET_PURPOSES: &[&str] = &[TICKET_PURPOSE_INTERACTIVE, "observe", "control"];

/// Ticket scopes the control socket accepts.
const TICKET_SCOPES: &[&str] = &["profile", "host"];

/// Refusal for one control-socket bootstrap binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BootstrapRefusal {
    /// The ticket names a profile this process does not serve.
    UnknownProfile,
    /// The instance id the caller addressed is not this process.
    InstanceMismatch,
    /// The purpose is not a known ticket capability.
    UnknownPurpose,
    /// The subject (the signed-in principal) is empty.
    MissingSubject,
    /// The scope is neither `profile` nor `host`.
    InvalidScope,
    /// A host-scoped ticket may only be interactive.
    HostScopeNotInteractive,
    /// `via` is only the dashboard-login relay marker on an interactive ticket.
    InvalidVia,
    /// A browser address only belongs on an interactive ticket.
    BrowserBaseNotInteractive,
    /// The browser address is not a canonical public URL of bounded length.
    InvalidBrowserBase,
}

impl BootstrapRefusal {
    /// Stable error text the control socket returns.
    #[must_use]
    pub const fn message(self) -> &'static str {
        match self {
            Self::UnknownProfile => "unknown profile",
            Self::InstanceMismatch => "unknown instance",
            Self::UnknownPurpose => "unknown ticket purpose",
            Self::MissingSubject => "missing ticket subject",
            Self::InvalidScope => "invalid ticket scope",
            Self::HostScopeNotInteractive => "host scope requires an interactive ticket",
            Self::InvalidVia => "invalid ticket origin",
            Self::BrowserBaseNotInteractive => "a browser address requires an interactive ticket",
            Self::InvalidBrowserBase => "invalid browser address",
        }
    }
}

/// One control-socket `session-ticket` binding request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BootstrapTicketRequest<'a> {
    /// Profile whose home the ticket admits.
    pub profile_id: &'a str,
    /// Runtime instance id the caller addressed.
    pub instance_id: &'a str,
    /// Ticket purpose (`interactive`, `observe`, or `control`).
    pub purpose: &'a str,
    /// Optional `profile` or `host` scope.
    pub scope: Option<&'a str>,
    /// Signed-in subject the ticket binds to.
    pub subject: Option<&'a str>,
    /// Whether the socket must refuse redemption while a restart wait is open.
    pub refuse_restart_wait: bool,
    /// `dashboard-login` when the dashboard relays a signed-in client's chat.
    pub via: Option<&'a str>,
    /// Canonical browser address for a provider sign-in redirect.
    pub browser_base: Option<&'a str>,
}

/// Validated control-socket ticket binding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BootstrapTicketGrant {
    /// Profile whose home the ticket admits.
    pub profile_id: String,
    /// Runtime instance id the ticket belongs to.
    pub instance_id: String,
    /// Ticket purpose.
    pub purpose: String,
    /// Effective ticket scope.
    pub scope: String,
    /// Signed-in subject the ticket binds to.
    pub subject: String,
    /// Whether redemption is refused while a restart wait is open.
    pub refuse_restart_wait: bool,
    /// Dashboard-login relay marker, when present.
    pub via: Option<String>,
    /// Canonical browser address, when present.
    pub browser_base: Option<String>,
}

/// Normalize a configured public address to its canonical form.
///
/// The result has a lowercase `http` or `https` scheme, no credentials, no
/// query or fragment, no backslash, no dot-segment or percent-encoded
/// traversal, and no trailing path slash. `None` rejects malformed,
/// over-long, or non-http(s) input, and rejects plain `http` for every host
/// except the local machine: a public address is advertised to browsers and
/// must not downgrade their traffic.
#[must_use]
pub fn normalize_public_url(raw: &str) -> Option<String> {
    let value = raw.trim();
    if value.is_empty()
        || value.len() > MAX_PUBLIC_URL_BYTES
        || value.contains('\\')
        || value
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return None;
    }
    let scheme_end = value.find("://")?;
    let scheme = value.get(..scheme_end)?.to_ascii_lowercase();
    if !matches!(scheme.as_str(), "http" | "https") {
        return None;
    }
    let rest = value.get(scheme_end + 3..)?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = rest.get(..authority_end)?;
    if authority.is_empty() || authority.contains(['@', '\\']) {
        return None;
    }
    let after_authority = rest.get(authority_end..).unwrap_or("");
    if after_authority.contains(['?', '#', '\\']) {
        return None;
    }
    let path = after_authority.trim_end_matches('/');
    if path_carries_traversal(path) {
        return None;
    }
    if scheme == "http" && !is_loopback_authority(authority) {
        return None;
    }
    Some(format!("{scheme}://{authority}{path}"))
}

/// Whether a URL path carries a dot segment or an encoded traversal.
///
/// `%2e`, `%2f`, and `%5c` are rejected outright: a router decodes them
/// after this check runs, so an encoded `..` or backslash must never reach
/// one. A literal `.` or `..` segment is rejected in every position,
/// including a trailing one.
fn path_carries_traversal(path: &str) -> bool {
    let lowered = path.to_ascii_lowercase();
    if lowered.contains("%2e") || lowered.contains("%2f") || lowered.contains("%5c") {
        return true;
    }
    lowered
        .split('/')
        .any(|segment| matches!(segment, "." | ".."))
}

/// Whether a URL authority names the local machine.
///
/// Only the exact loopback spellings count: `localhost`, `127.0.0.1`, and
/// `::1` (bracketed when a port follows), each with an optional port. A
/// public name never passes.
#[must_use]
pub fn is_loopback_authority(authority: &str) -> bool {
    let host = if authority.starts_with('[') {
        match authority.split_once(']') {
            Some((literal, tail)) if tail.is_empty() || tail.starts_with(':') => {
                literal.strip_prefix('[').unwrap_or(literal)
            }
            _ => return false,
        }
    } else {
        match authority.rsplit_once(':') {
            Some((head, tail))
                if !tail.is_empty() && tail.chars().all(|ch| ch.is_ascii_digit()) =>
            {
                head
            }
            _ => authority,
        }
    };
    matches!(
        host.to_ascii_lowercase().as_str(),
        "localhost" | "127.0.0.1" | "::1"
    )
}

/// The `scheme://authority` origin of a canonical public URL.
fn url_origin(value: &str) -> Option<String> {
    let (scheme, rest) = value.split_once("://")?;
    let authority_end = rest.find(['/', '?', '#']).unwrap_or(rest.len());
    let authority = rest.get(..authority_end)?;
    if authority.is_empty() {
        return None;
    }
    Some(format!("{scheme}://{authority}"))
}

/// Whether `origin` names an origin the operator explicitly trusted.
fn origin_is_allowed(origin: &str, allowed_origins: &[String]) -> bool {
    let Some(canonical) = normalize_public_url(origin) else {
        return false;
    };
    allowed_origins
        .iter()
        .any(|candidate| normalize_public_url(candidate).as_deref() == Some(canonical.as_str()))
}

/// Whether a canonical browser address is a trusted return origin.
///
/// A Host-derived address is only trusted for the local machine or when the
/// operator explicitly allowed its origin; an arbitrary public origin must
/// never become an OAuth or browser return URL.
fn is_trusted_browser_origin(value: &str, allowed_origins: &[String]) -> bool {
    let Some(origin) = url_origin(value) else {
        return false;
    };
    let authority = origin
        .split_once("://")
        .map_or("", |(_, authority)| authority)
        .to_owned();
    is_loopback_authority(&authority) || origin_is_allowed(&origin, allowed_origins)
}

/// Normalize a reverse-proxy path prefix (`x-forwarded-prefix`).
///
/// An empty or `/` prefix becomes `""`. A valid prefix starts with one slash,
/// has no query, fragment, backslash, empty segment, dot segment, or
/// percent-encoded traversal, and no trailing slash.
#[must_use]
pub fn normalize_forwarded_prefix(raw: Option<&str>) -> String {
    let Some(value) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return String::new();
    };
    if value.len() > MAX_FORWARDED_PREFIX_BYTES
        || !value.starts_with('/')
        || value.starts_with("//")
        || value.contains(['?', '#', '\\'])
        || value
            .chars()
            .any(|ch| ch.is_control() || ch.is_whitespace())
    {
        return String::new();
    }
    let trimmed = value.trim_end_matches('/');
    if trimmed.is_empty() {
        return String::new();
    }
    if path_carries_traversal(trimmed) {
        return String::new();
    }
    trimmed.to_owned()
}

/// Resolve the configured public address, before or after the dashboard mount.
///
/// The environment value wins, then configuration, then the listener's own
/// configured address. Invalid values are skipped. The listener's address is
/// Host-derived, so it is trusted only for the local machine or an origin in
/// `allowed_origins`; an arbitrary listener origin never becomes the public
/// address.
#[must_use]
pub fn resolve_public_url(
    environment: Option<&str>,
    configured: Option<&str>,
    listener: Option<&str>,
    allowed_origins: &[String],
) -> String {
    [environment, configured]
        .into_iter()
        .flatten()
        .find_map(normalize_public_url)
        .or_else(|| {
            listener
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .filter(|value| {
                    normalize_public_url(value).is_some_and(|canonical| {
                        is_trusted_browser_origin(&canonical, allowed_origins)
                    })
                })
                .and_then(normalize_public_url)
        })
        .unwrap_or_default()
}

/// Whether `value` is already the canonical public-address form.
#[must_use]
pub fn is_browser_base(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_PUBLIC_URL_BYTES
        && normalize_public_url(value).as_deref() == Some(value)
}

/// Where a browser on this request or chat socket reaches the server.
///
/// A configured public URL wins. Otherwise the connection's own scheme and
/// host are used, mapping `ws`/`wss` to `http`/`https` and applying the
/// forwarded prefix. A Host-derived connection address is trusted only for
/// the local machine or an origin in `allowed_origins`; an unusable or
/// untrusted base returns `""`.
#[must_use]
pub fn browser_base(
    public_url: Option<&str>,
    connection_base_url: &str,
    forwarded_prefix: Option<&str>,
    allowed_origins: &[String],
) -> String {
    let resolved = resolve_public_url(None, public_url, None, allowed_origins);
    if !resolved.is_empty() {
        return resolved;
    }
    let value = connection_base_url.trim();
    let Some(scheme_end) = value.find("://") else {
        return String::new();
    };
    let Some(scheme) = value.get(..scheme_end) else {
        return String::new();
    };
    let scheme = match scheme.to_ascii_lowercase().as_str() {
        "http" | "ws" => "http",
        "https" | "wss" => "https",
        _ => return String::new(),
    };
    let Some(rest) = value.get(scheme_end + 3..) else {
        return String::new();
    };
    let authority_end = rest.find(['/', '?', '#', ';']).unwrap_or(rest.len());
    let Some(authority) = rest.get(..authority_end) else {
        return String::new();
    };
    if authority.is_empty() || authority.contains('@') || authority.chars().any(char::is_control) {
        return String::new();
    }
    let origin = format!("{scheme}://{authority}");
    if !is_trusted_browser_origin(&origin, allowed_origins) {
        return String::new();
    }
    format!(
        "{scheme}://{authority}{}",
        normalize_forwarded_prefix(forwarded_prefix)
    )
}

/// Validate one control-socket ticket binding.
///
/// A browser address is accepted only on an interactive ticket, only in
/// canonical form, and is dropped when empty. The address is an OAuth or
/// browser return URL, so it must also name the local machine or an origin
/// in `allowed_origins`; an arbitrary untrusted origin is refused. The
/// instance id must be the process the caller reached, so a stale ticket
/// cannot bind elsewhere.
pub fn validate_bootstrap_ticket(
    known_profiles: &BTreeSet<String>,
    expected_instance: &str,
    request: &BootstrapTicketRequest<'_>,
    allowed_origins: &[String],
) -> Result<BootstrapTicketGrant, BootstrapRefusal> {
    if !known_profiles.contains(request.profile_id) {
        return Err(BootstrapRefusal::UnknownProfile);
    }
    if request.instance_id != expected_instance {
        return Err(BootstrapRefusal::InstanceMismatch);
    }
    if !TICKET_PURPOSES.contains(&request.purpose) {
        return Err(BootstrapRefusal::UnknownPurpose);
    }
    let subject = request
        .subject
        .map(str::trim)
        .filter(|subject| !subject.is_empty())
        .ok_or(BootstrapRefusal::MissingSubject)?;
    let scope = request.scope.unwrap_or("profile").trim();
    if !TICKET_SCOPES.contains(&scope) {
        return Err(BootstrapRefusal::InvalidScope);
    }
    if scope == "host" && request.purpose != TICKET_PURPOSE_INTERACTIVE {
        return Err(BootstrapRefusal::HostScopeNotInteractive);
    }
    if request
        .via
        .is_some_and(|via| via != DASHBOARD_LOGIN || request.purpose != TICKET_PURPOSE_INTERACTIVE)
    {
        return Err(BootstrapRefusal::InvalidVia);
    }
    let browser_base = request
        .browser_base
        .map(str::trim)
        .filter(|value| !value.is_empty());
    if browser_base.is_some() && request.purpose != TICKET_PURPOSE_INTERACTIVE {
        return Err(BootstrapRefusal::BrowserBaseNotInteractive);
    }
    if let Some(value) = browser_base
        && (!is_browser_base(value) || !is_trusted_browser_origin(value, allowed_origins))
    {
        return Err(BootstrapRefusal::InvalidBrowserBase);
    }
    Ok(BootstrapTicketGrant {
        profile_id: request.profile_id.to_owned(),
        instance_id: request.instance_id.to_owned(),
        purpose: request.purpose.to_owned(),
        scope: scope.to_owned(),
        subject: subject.to_owned(),
        refuse_restart_wait: request.refuse_restart_wait,
        via: request.via.map(str::to_owned),
        browser_base: browser_base.map(str::to_owned),
    })
}

/// Parse the ordered public-address sources from one environment lookup.
#[must_use]
pub fn configured_public_url(environment: Option<&str>, configured: Option<&str>) -> String {
    resolve_public_url(environment, configured, None, &[])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profiles() -> BTreeSet<String> {
        BTreeSet::from(["alpha".to_owned(), "beta".to_owned()])
    }

    fn request(browser_base: Option<&str>) -> BootstrapTicketRequest<'_> {
        BootstrapTicketRequest {
            profile_id: "alpha",
            instance_id: "instance-1",
            purpose: TICKET_PURPOSE_INTERACTIVE,
            scope: Some("profile"),
            subject: Some("user-1"),
            refuse_restart_wait: true,
            via: Some(DASHBOARD_LOGIN),
            browser_base,
        }
    }

    #[test]
    fn public_urls_and_prefixes_are_canonicalized() {
        assert_eq!(
            normalize_public_url(" HTTPS://chat.example.invalid/ui/ ").as_deref(),
            Some("https://chat.example.invalid/ui")
        );
        assert_eq!(
            normalize_public_url("http://127.0.0.1:8080/ui/").as_deref(),
            Some("http://127.0.0.1:8080/ui")
        );
        assert_eq!(
            normalize_public_url("http://localhost").as_deref(),
            Some("http://localhost")
        );
        assert!(normalize_public_url("ftp://chat.example.invalid").is_none());
        assert!(normalize_public_url("https://user:pass@chat.example.invalid").is_none());
        assert!(normalize_public_url("https://chat.example.invalid?q=1").is_none());
        assert!(normalize_public_url("https://chat.example.invalid/#frag").is_none());
        assert!(!is_browser_base("HTTPS://chat.example.invalid"));
        assert!(is_browser_base("https://chat.example.invalid/ui"));

        assert_eq!(normalize_forwarded_prefix(Some("/hermes/")), "/hermes");
        assert_eq!(normalize_forwarded_prefix(Some("/")), "");
        assert_eq!(normalize_forwarded_prefix(Some("//evil")), "");
        assert_eq!(normalize_forwarded_prefix(Some("/a/../b")), "");
        assert_eq!(normalize_forwarded_prefix(Some("/a?q=1")), "");
    }

    #[test]
    fn public_urls_fail_closed_on_traversal_backslash_and_plain_http() {
        // Dot segments are rejected in every position, including trailing.
        assert!(normalize_public_url("https://host.example.invalid/a/../b").is_none());
        assert!(normalize_public_url("https://host.example.invalid/../b").is_none());
        assert!(normalize_public_url("https://host.example.invalid/a/..").is_none());
        assert!(normalize_public_url("https://host.example.invalid/.").is_none());
        assert!(normalize_public_url("https://host.example.invalid/a/./b").is_none());
        // Percent-encoded separators and dots never reach the router.
        assert!(normalize_public_url("https://host.example.invalid/%2e%2e/b").is_none());
        assert!(normalize_public_url("https://host.example.invalid/a%2fb").is_none());
        assert!(normalize_public_url("https://host.example.invalid/a%5cb").is_none());
        // A backslash anywhere is rejected: Windows treats it as a separator.
        assert!(normalize_public_url(r"https://host.example.invalid\evil").is_none());
        assert!(normalize_public_url(r"https://host.example.invalid/a\b").is_none());
        // Plain http is loopback-only; a public name must be https.
        assert!(normalize_public_url("http://chat.example.invalid").is_none());
        assert!(normalize_public_url("http://chat.example.invalid/ui").is_none());
        assert!(normalize_public_url("http://[::1]:9000").is_some());
        assert!(is_browser_base("https://chat.example.invalid/ui"));
        assert!(!is_browser_base("https://host.example.invalid/a/../b"));
    }

    #[test]
    fn forwarded_prefixes_fail_closed_on_encoded_traversal() {
        // A proxy decodes the prefix before it routes, so an encoded dot
        // segment, separator, or backslash is refused exactly like a literal
        // one, in either hex case and in every position.
        for prefix in [
            "/%2e%2e/admin",
            "/%2E%2E/admin",
            "/%2e%2e",
            "/%2E%2E",
            "/admin/%2e%2e",
            "/%2e/admin",
            "/admin/%2e",
            "/%2f",
            "/%2F",
            "/foo/%2fbar",
            "/foo/%2Fbar",
            "/%5c",
            "/%5C",
            "/foo/%5cbar",
            "/foo/%5Cbar",
        ] {
            assert_eq!(normalize_forwarded_prefix(Some(prefix)), "", "{prefix}");
        }
        // The literal spellings stay refused alongside their encoded forms.
        for prefix in [
            "/../admin",
            "/a/../b",
            "/a/./b",
            "/a/.",
            "/a\\b",
            "/a\u{7}b",
        ] {
            assert_eq!(normalize_forwarded_prefix(Some(prefix)), "", "{prefix:?}");
        }
        // An escape that is neither a dot nor a separator is still a prefix.
        assert_eq!(
            normalize_forwarded_prefix(Some("/hermes%20ui/")),
            "/hermes%20ui"
        );
        // An encoded prefix never reaches the browser address either.
        let trusted = ["https://internal.example.invalid:9000".to_owned()];
        assert_eq!(
            browser_base(
                None,
                "wss://internal.example.invalid:9000/ws",
                Some("/%2e%2e/admin"),
                &trusted
            ),
            "https://internal.example.invalid:9000"
        );
        assert_eq!(
            browser_base(None, "ws://127.0.0.1:8080/chat", Some("/foo/%5cbar"), &[]),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            browser_base(None, "ws://127.0.0.1:8080/chat", Some("/%2f"), &[]),
            "http://127.0.0.1:8080"
        );
    }

    #[test]
    fn browser_base_prefers_configuration_then_a_trusted_socket() {
        let trusted = ["https://internal.example.invalid:9000".to_owned()];
        assert_eq!(
            browser_base(
                Some("https://public.example.invalid/"),
                "wss://internal.example.invalid:9000/ws",
                Some("/hermes/"),
                &trusted
            ),
            "https://public.example.invalid"
        );
        assert_eq!(
            browser_base(
                None,
                "wss://internal.example.invalid:9000/ws",
                Some("/hermes/"),
                &trusted
            ),
            "https://internal.example.invalid:9000/hermes"
        );
        // The loopback socket is trusted without any allowed origin.
        assert_eq!(
            browser_base(None, "ws://127.0.0.1:8080/chat", None, &[]),
            "http://127.0.0.1:8080"
        );
        assert_eq!(
            browser_base(None, "wss://[::1]:9000/ws", None, &[]),
            "https://[::1]:9000"
        );
        // An untrusted Host-derived origin never becomes a return address.
        assert_eq!(
            browser_base(
                None,
                "wss://internal.example.invalid:9000/ws",
                Some("/hermes/"),
                &[]
            ),
            ""
        );
        assert_eq!(
            browser_base(None, "wss://evil.example.invalid/ws", None, &trusted),
            ""
        );
        assert_eq!(browser_base(None, "not a url", None, &[]), "");
    }

    #[test]
    fn resolved_urls_ignore_invalid_and_untrusted_sources_in_order() {
        assert_eq!(
            resolve_public_url(
                Some("not a url"),
                Some("https://config.example.invalid/"),
                Some("https://listener.example.invalid/"),
                &[],
            ),
            "https://config.example.invalid"
        );
        // A loopback listener is trusted without any allowed origin.
        assert_eq!(
            resolve_public_url(None, None, Some("http://127.0.0.1:9000/"), &[]),
            "http://127.0.0.1:9000"
        );
        // A public listener needs an explicit allowed origin.
        assert_eq!(
            resolve_public_url(None, None, Some("https://listener.example.invalid/"), &[]),
            ""
        );
        assert_eq!(
            resolve_public_url(
                None,
                None,
                Some("https://listener.example.invalid/"),
                &["https://listener.example.invalid".to_owned()],
            ),
            "https://listener.example.invalid"
        );
        assert_eq!(resolve_public_url(None, None, None, &[]), "");
        assert_eq!(
            configured_public_url(Some("https://env.example.invalid"), None),
            "https://env.example.invalid"
        );
    }

    #[test]
    fn browser_address_is_an_interactive_only_trusted_value() {
        let allowed = ["https://chat.example.invalid".to_owned()];
        let Ok(accepted) = validate_bootstrap_ticket(
            &profiles(),
            "instance-1",
            &request(Some("https://chat.example.invalid/hermes")),
            &allowed,
        ) else {
            panic!("canonical interactive browser address was refused");
        };
        assert_eq!(
            accepted.browser_base.as_deref(),
            Some("https://chat.example.invalid/hermes")
        );
        assert!(accepted.refuse_restart_wait);
        assert_eq!(accepted.via.as_deref(), Some(DASHBOARD_LOGIN));

        // A loopback address is trusted without any allowed origin.
        let mut loopback = request(None);
        loopback.browser_base = Some("http://127.0.0.1:9000");
        let Ok(accepted) = validate_bootstrap_ticket(&profiles(), "instance-1", &loopback, &[])
        else {
            panic!("a loopback browser address must be accepted");
        };
        assert_eq!(
            accepted.browser_base.as_deref(),
            Some("http://127.0.0.1:9000")
        );

        // An untrusted public origin is refused even in canonical form.
        let mut untrusted = request(None);
        untrusted.browser_base = Some("https://evil.example.invalid/hermes");
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &untrusted, &allowed),
            Err(BootstrapRefusal::InvalidBrowserBase)
        );

        let mut control = request(None);
        control.purpose = "control";
        control.scope = Some("profile");
        control.via = None;
        control.browser_base = Some("https://chat.example.invalid");
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &control, &allowed),
            Err(BootstrapRefusal::BrowserBaseNotInteractive)
        );

        let mut malformed = request(None);
        malformed.browser_base = Some("https://chat.example.invalid/");
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &malformed, &allowed),
            Err(BootstrapRefusal::InvalidBrowserBase)
        );

        let mut traversal = request(None);
        traversal.browser_base = Some("https://chat.example.invalid/a/../b");
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &traversal, &allowed),
            Err(BootstrapRefusal::InvalidBrowserBase)
        );

        let mut empty = request(None);
        empty.browser_base = Some("   ");
        let Ok(accepted) = validate_bootstrap_ticket(&profiles(), "instance-1", &empty, &allowed)
        else {
            panic!("empty browser address must be treated as absent");
        };
        assert_eq!(accepted.browser_base, None);
    }

    #[test]
    fn ticket_binding_checks_instance_scope_and_origin() {
        let allowed = ["https://chat.example.invalid".to_owned()];
        let mut wrong_instance = request(None);
        wrong_instance.instance_id = "instance-2";
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &wrong_instance, &allowed),
            Err(BootstrapRefusal::InstanceMismatch)
        );

        let mut host_observe = request(None);
        host_observe.scope = Some("host");
        host_observe.purpose = "observe";
        host_observe.via = None;
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &host_observe, &allowed),
            Err(BootstrapRefusal::HostScopeNotInteractive)
        );

        let mut wrong_via = request(None);
        wrong_via.via = Some("manual");
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &wrong_via, &allowed),
            Err(BootstrapRefusal::InvalidVia)
        );

        let mut unknown_profile = request(None);
        unknown_profile.profile_id = "gamma";
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &unknown_profile, &allowed),
            Err(BootstrapRefusal::UnknownProfile)
        );

        let mut empty_subject = request(None);
        empty_subject.subject = Some(" ");
        assert_eq!(
            validate_bootstrap_ticket(&profiles(), "instance-1", &empty_subject, &allowed),
            Err(BootstrapRefusal::MissingSubject)
        );
    }
}
