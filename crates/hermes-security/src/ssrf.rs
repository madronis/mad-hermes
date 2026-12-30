//! Server-side request forgery (SSRF) protections.
//!
//! [`SsrfPolicy::validate_url`] only approves `http`/`https` URLs without embedded
//! credentials whose destination host has valid syntax and is a public, non-sensitive
//! address. IDNA-normalized domain names must contain dot-separated `[a-z0-9_-]`
//! labels of 1-63 bytes, with at most 253 bytes in total and one optional trailing
//! dot. Cloud metadata hostnames plus link-local, metadata, unspecified, broadcast,
//! multicast, and NAT64 local-use addresses (and IPv6 representations embedding
//! them) are refused unconditionally, even when `allow_private` is enabled. Loopback,
//! RFC 1918 private, CGNAT, documentation, benchmarking, and other reserved ranges
//! are refused unless the caller explicitly opts into private-address targeting with
//! `allow_private`. Host syntax is enforced even with that opt-in, so malformed names
//! cannot bypass validation. `http://localhost./` is refused just like
//! `http://localhost/`.
//!
//! [`SsrfPolicy::validate_url`] inspects only the *literal* host of the URL. For
//! DNS rebinding protection, pair it with [`SsrfPolicy::resolve_and_validate_url`],
//! which resolves the host and validates every concrete address against
//! [`SsrfPolicy::validate_ip`]; an HTTP client should then pin the connection to the
//! returned addresses.

use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::sync::atomic::{AtomicUsize, Ordering};

use hermes_core::{HermesError, HermesResult};
use url::{Host, Url};

use crate::SecurityViolation;

/// Blocked IPv4 networks as `(network, prefix length, reason)` tuples.
const IPV4_BLOCKS: &[(Ipv4Addr, u8, &str)] = &[
    (Ipv4Addr::new(127, 0, 0, 0), 8, "IPv4 loopback"),
    (Ipv4Addr::new(10, 0, 0, 0), 8, "IPv4 private"),
    (Ipv4Addr::new(172, 16, 0, 0), 12, "IPv4 private"),
    (Ipv4Addr::new(192, 168, 0, 0), 16, "IPv4 private"),
    (Ipv4Addr::new(100, 64, 0, 0), 10, "IPv4 carrier-grade NAT"),
    (Ipv4Addr::new(169, 254, 0, 0), 16, "IPv4 link-local"),
    (
        Ipv4Addr::new(192, 0, 0, 0),
        24,
        "IPv4 IETF protocol assignments",
    ),
    (Ipv4Addr::new(192, 88, 99, 0), 24, "IPv4 6to4 relay"),
    (Ipv4Addr::UNSPECIFIED, 8, "IPv4 unspecified"),
    (Ipv4Addr::BROADCAST, 32, "IPv4 broadcast"),
    (Ipv4Addr::new(224, 0, 0, 0), 4, "IPv4 multicast"),
    (Ipv4Addr::new(198, 18, 0, 0), 15, "IPv4 benchmarking"),
    (Ipv4Addr::new(192, 0, 2, 0), 24, "IPv4 documentation"),
    (Ipv4Addr::new(198, 51, 100, 0), 24, "IPv4 documentation"),
    (Ipv4Addr::new(203, 0, 113, 0), 24, "IPv4 documentation"),
    (Ipv4Addr::new(240, 0, 0, 0), 4, "IPv4 reserved"),
];

/// Blocked IPv6 networks as `(network, prefix length, reason)` tuples.
const IPV6_BLOCKS: &[(Ipv6Addr, u8, &str)] = &[
    (Ipv6Addr::LOCALHOST, 128, "IPv6 loopback"),
    (Ipv6Addr::UNSPECIFIED, 128, "IPv6 unspecified"),
    (Ipv6Addr::UNSPECIFIED, 96, "IPv4-compatible"),
    (
        Ipv6Addr::new(0xfc00, 0, 0, 0, 0, 0, 0, 0),
        7,
        "IPv6 unique-local",
    ),
    (
        Ipv6Addr::new(0xfe80, 0, 0, 0, 0, 0, 0, 0),
        10,
        "IPv6 link-local",
    ),
    (
        Ipv6Addr::new(0xff00, 0, 0, 0, 0, 0, 0, 0),
        8,
        "IPv6 multicast",
    ),
    (
        Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0),
        23,
        "IPv6 IETF protocol assignments",
    ),
    (
        Ipv6Addr::new(0x2001, 0, 0, 0, 0, 0, 0, 0),
        32,
        "IPv6 Teredo",
    ),
    (Ipv6Addr::new(0x2002, 0, 0, 0, 0, 0, 0, 0), 16, "IPv6 6to4"),
    (
        Ipv6Addr::new(0x2001, 0x0002, 0, 0, 0, 0, 0, 0),
        48,
        "IPv6 benchmarking",
    ),
    (
        Ipv6Addr::new(0x2001, 0xdb8, 0, 0, 0, 0, 0, 0),
        32,
        "IPv6 documentation",
    ),
    (
        Ipv6Addr::new(0x3fff, 0, 0, 0, 0, 0, 0, 0),
        20,
        "IPv6 documentation",
    ),
    (
        Ipv6Addr::new(0x5f00, 0, 0, 0, 0, 0, 0, 0),
        16,
        "IPv6 segment-routing",
    ),
    // NAT64 well-known prefix: the embedded IPv4 address is attacker-influenceable.
    (
        Ipv6Addr::new(0x0064, 0xff9b, 0, 0, 0, 0, 0, 0),
        96,
        "IPv6 NAT64",
    ),
    // NAT64 local-use prefix (locally administered translations).
    (
        Ipv6Addr::new(0x0064, 0xff9b, 0x0001, 0, 0, 0, 0, 0),
        48,
        "IPv6 NAT64 local-use",
    ),
    // IPv4-translated addresses (distinct from IPv4-mapped, handled recursively).
    (
        Ipv6Addr::new(0, 0, 0, 0, 0xffff, 0, 0, 0),
        96,
        "IPv4-translated",
    ),
    // Deprecated site-local scope.
    (
        Ipv6Addr::new(0xfec0, 0, 0, 0, 0, 0, 0, 0),
        10,
        "IPv6 site-local",
    ),
    // Discard-only range.
    (
        Ipv6Addr::new(0x0100, 0, 0, 0, 0, 0, 0, 0),
        64,
        "IPv6 discard-only",
    ),
];

/// Exact hostnames that are refused even before DNS resolution.
const BLOCKED_HOSTNAMES: &[&str] = &[
    "localhost",
    "metadata",
    "metadata.goog",
    "metadata.google.internal",
    "instance-data",
    "instance-data.ec2.internal",
    "169.254.169.254",
];

/// Domain suffixes that are refused even before DNS resolution.
const BLOCKED_HOST_SUFFIXES: &[&str] = &[
    ".localhost",
    ".local",
    ".internal",
    ".metadata.goog",
    ".metadata.google.internal",
    ".instance-data.ec2.internal",
];

/// Cloud metadata hostnames (and any subdomains under them) that are refused
/// unconditionally, even when `allow_private` is enabled.
const UNCONDITIONALLY_BLOCKED_HOSTS: &[&str] = &[
    "metadata",
    "metadata.goog",
    "metadata.google.internal",
    "instance-data",
    "instance-data.ec2.internal",
];

/// Return whether `domain` names a cloud metadata endpoint that is refused even
/// when `allow_private` is enabled.
///
/// Trailing dots are stripped and ASCII case is folded before matching exact
/// metadata hostnames or any subdomain underneath them.
#[must_use]
pub fn is_unconditionally_blocked_host(domain: &str) -> bool {
    let normalized = domain.trim_end_matches('.').to_ascii_lowercase();
    UNCONDITIONALLY_BLOCKED_HOSTS.iter().any(|blocked| {
        normalized == *blocked
            || normalized
                .strip_suffix(*blocked)
                .is_some_and(|prefix| prefix.ends_with('.'))
    })
}

/// Decode `%XX` escapes in a host spelling.
///
/// A malformed escape is kept literally, which makes the resulting host fail
/// its address parse rather than decode into something it did not name.
fn percent_decode_host(value: &str) -> String {
    let bytes = value.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0_usize;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && let (Some(high), Some(low)) = (bytes.get(index + 1), bytes.get(index + 2))
            && let (Some(high), Some(low)) = (hex_digit(*high), hex_digit(*low))
        {
            decoded.push(high.saturating_mul(16).saturating_add(low));
            index = index.saturating_add(3);
            continue;
        }
        decoded.push(bytes[index]);
        index = index.saturating_add(1);
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

const fn hex_digit(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Fold the spellings a WHATWG client accepts as dots and drop a trailing dot.
fn dialed_hostname(host: &str) -> String {
    host.chars()
        .map(|character| match character {
            '\u{3002}' | '\u{ff0e}' | '\u{ff61}' => '.',
            other => other,
        })
        .collect::<String>()
        .trim_end_matches('.')
        .to_ascii_lowercase()
}

/// Parse the one-to-four-part IPv4 forms `inet_aton` accepts.
///
/// A one-part value is a whole 32-bit address, a two-part value a 24-bit tail,
/// and a three-part value a 16-bit tail. Decimal, `0x` hexadecimal, and
/// leading-zero octal parts are accepted, matching what a proxy may dial.
fn parse_inet_aton(host: &str) -> Option<Ipv4Addr> {
    let parts: Vec<&str> = host.split('.').collect();
    if parts.is_empty() || parts.len() > 4 {
        return None;
    }
    let mut values = Vec::with_capacity(parts.len());
    for part in parts {
        if part.is_empty() {
            return None;
        }
        let (digits, radix) =
            if let Some(hex) = part.strip_prefix("0x").or_else(|| part.strip_prefix("0X")) {
                (hex, 16)
            } else if part.len() > 1 && part.starts_with('0') {
                (&part[1..], 8)
            } else {
                (part, 10)
            };
        values.push(u32::from_str_radix(digits, radix).ok()?);
    }
    let address = match values.as_slice() {
        [whole] => *whole,
        [first, rest] if *first <= 0xff && *rest <= 0x00ff_ffff => {
            first.saturating_mul(0x0100_0000).saturating_add(*rest)
        }
        [first, second, rest] if *first <= 0xff && *second <= 0xff && *rest <= 0xffff => first
            .saturating_mul(0x0100_0000)
            .saturating_add(second.saturating_mul(0x0001_0000))
            .saturating_add(*rest),
        [first, second, third, fourth]
            if [*first, *second, *third, *fourth]
                .iter()
                .all(|octet| *octet <= 0xff) =>
        {
            first
                .saturating_mul(0x0100_0000)
                .saturating_add(second.saturating_mul(0x0001_0000))
                .saturating_add(third.saturating_mul(0x0000_0100))
                .saturating_add(*fourth)
        }
        _ => return None,
    };
    Some(Ipv4Addr::from(address))
}

/// Whether `ip` is one of the addresses a cloud metadata service answers on.
const fn is_cloud_metadata_ipv4(ip: Ipv4Addr) -> bool {
    matches!(
        ip.octets(),
        [169, 254, 169, 254] | [169, 254, 170, 2] | [100, 100, 100, 200]
    )
}

/// The IPv4 address an IPv6 spelling embeds for a metadata reading.
fn embedded_metadata_ipv4(ip: Ipv6Addr) -> Option<Ipv4Addr> {
    if let Some(mapped) = ip.to_ipv4_mapped() {
        return Some(mapped);
    }
    let segments = ip.segments();
    match segments {
        [0x0064, 0xff9b, 0 | 0x0001, 0, 0, 0, high, low]
        | [0, 0, 0, 0, 0xffff | 0, 0, high, low]
        | [0x2002, high, low, ..] => Some(Ipv4Addr::from(
            u32::from(high).saturating_mul(0x0001_0000) + u32::from(low),
        )),
        _ => None,
    }
}

fn is_cloud_metadata_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ipv4) => is_cloud_metadata_ipv4(ipv4),
        IpAddr::V6(ipv6) => {
            ipv6 == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254)
                || embedded_metadata_ipv4(ipv6).is_some_and(is_cloud_metadata_ipv4)
        }
    }
}

/// Return whether `host` is a cloud metadata name or address.
///
/// This is narrower than [`is_unconditionally_blocked_host`] and performs no
/// DNS lookup: ordinary link-local, loopback, LAN, and Tailscale addresses stay
/// reachable, because local model servers live there (`host.containers.internal`
/// on Podman is `169.254.1.2`). Percent-encoded spellings, fullwidth dots,
/// trailing dots, and the short, hexadecimal, or whole-number IPv4 forms a
/// proxy may read as the address are all recognized.
#[must_use]
pub fn is_cloud_metadata_host(host: &str) -> bool {
    // An IPv6 zone (`%eth0` or `%25eth0`) follows the address; an IPv4 host
    // may instead carry percent escapes, which are decoded first.
    let decoded = (!host.contains(':')).then(|| percent_decode_host(host));
    let candidate = if host.contains(':') {
        host.split('%').next().unwrap_or_default()
    } else {
        decoded.as_deref().unwrap_or(host)
    };
    let normalized = dialed_hostname(candidate);
    if is_unconditionally_blocked_host(&normalized) {
        return true;
    }
    if let Ok(ip) = normalized.parse::<IpAddr>() {
        return is_cloud_metadata_ip(ip);
    }
    parse_inet_aton(&normalized).is_some_and(|ip| is_cloud_metadata_ip(IpAddr::V4(ip)))
}

fn is_unconditionally_blocked_ipv4(ip: Ipv4Addr) -> bool {
    ip.is_link_local()
        || ip == Ipv4Addr::new(100, 100, 100, 200)
        || ip.octets()[0] == 0
        || ip.is_broadcast()
        || ip.is_multicast()
}

/// Return whether `ip` is a cloud metadata, link-local, unspecified, broadcast,
/// multicast, or NAT64 local-use address that is refused even when
/// `allow_private` is enabled.
///
/// Loopback (`127.0.0.0/8`, `::1`) and RFC 1918 / ordinary ULA private addresses
/// return `false` so callers opting into `allow_private` can still reach trusted
/// local or private-network services.
#[must_use]
pub fn is_unconditionally_blocked_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_unconditionally_blocked_ipv4(v4),
        IpAddr::V6(v6) => {
            if v6.is_unicast_link_local()
                || v6.is_unspecified()
                || v6.is_multicast()
                || v6 == Ipv6Addr::new(0xfd00, 0x0ec2, 0, 0, 0, 0, 0, 0x0254)
            {
                return true;
            }
            if let Some(mapped) = v6.to_ipv4_mapped() {
                return is_unconditionally_blocked_ipv4(mapped);
            }
            let segments = v6.segments();
            // RFC 8215 NAT64 local-use prefix (64:ff9b:1::/48): the locally
            // administered translation table can map to metadata or link-local
            // IPv4 destinations, so the entire prefix is unconditionally blocked.
            if segments[0] == 0x0064 && segments[1] == 0xff9b && segments[2] == 0x0001 {
                return true;
            }
            let embedded = match segments {
                // IPv4-translated (::ffff:0:0:0/96) and NAT64 well-known (64:ff9b::/96).
                [0, 0, 0, 0, 0xffff, 0, hi, lo] | [0x0064, 0xff9b, 0, 0, 0, 0, hi, lo] => {
                    Some(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)))
                }
                // Deprecated IPv4-compatible (::a.b.c.d), excluding :: and ::1.
                [0, 0, 0, 0, 0, 0, hi, lo] if (hi, lo) != (0, 0) && (hi, lo) != (0, 1) => {
                    Some(Ipv4Addr::from((u32::from(hi) << 16) | u32::from(lo)))
                }
                _ => None,
            };
            embedded.is_some_and(is_unconditionally_blocked_ipv4)
        }
    }
}

/// SSRF guard for outbound `http`/`https` requests.
///
/// The type is a stateless namespace: every operation is an associated function.
#[derive(Debug, Clone, Copy)]
pub struct SsrfPolicy;

impl SsrfPolicy {
    /// Validate a raw URL for outbound fetching and return the parsed [`Url`].
    ///
    /// Fails closed unless the URL uses the `http` or `https` scheme, carries no
    /// embedded username or password, and has a non-empty host. Cloud metadata
    /// hostnames and link-local, metadata, unspecified, broadcast, multicast, or
    /// NAT64 local-use addresses are always refused, even when `allow_private` is
    /// enabled. Unless `allow_private` is set, the host must also resolve to a
    /// public, non-sensitive address (see [`SsrfPolicy::validate_ip`]).
    pub fn validate_url(raw: &str, allow_private: bool) -> HermesResult<Url> {
        let url = Url::parse(raw).map_err(|err| {
            SecurityViolation::Ssrf(format!(
                "cannot parse URL '{}': {err}",
                sanitize_url_for_error(raw)
            ))
        })?;

        let scheme = url.scheme();
        if scheme != "http" && scheme != "https" {
            return Err(SecurityViolation::Ssrf(format!(
                "scheme '{scheme}' is not allowed (only http and https)"
            ))
            .into());
        }

        if !url.username().is_empty() || url.password().is_some() {
            return Err(SecurityViolation::Ssrf(
                "URL must not embed username or password credentials".to_owned(),
            )
            .into());
        }

        let host = url.host().ok_or_else(|| {
            SecurityViolation::Ssrf(format!(
                "URL '{}' has no host component",
                sanitize_url_origin(&url)
            ))
        })?;

        if let Some(reason) = Self::rejection_for_host_syntax(raw, &host) {
            let safe_url = sanitize_url_origin(&url);
            tracing::warn!(url = %safe_url, %reason, "URL rejected by SSRF policy");
            return Err(SecurityViolation::Ssrf(reason).into());
        }

        if let Some(reason) = Self::unconditional_rejection_for_host(&host) {
            let safe_url = sanitize_url_origin(&url);
            tracing::warn!(url = %safe_url, %reason, "URL rejected by SSRF policy");
            return Err(SecurityViolation::Ssrf(reason).into());
        }

        if allow_private {
            return Ok(url);
        }

        let rejection = match host {
            Host::Ipv4(addr) => Self::rejection_for_ip(IpAddr::V4(addr)),
            Host::Ipv6(addr) => Self::rejection_for_ip(IpAddr::V6(addr)),
            Host::Domain(domain) => {
                // Fully-qualified names carry one optional trailing dot (`localhost.`).
                let lowercase = domain
                    .strip_suffix('.')
                    .unwrap_or(domain)
                    .to_ascii_lowercase();
                let blocked = BLOCKED_HOSTNAMES
                    .iter()
                    .copied()
                    .find(|hostname| lowercase == *hostname)
                    .or_else(|| {
                        BLOCKED_HOST_SUFFIXES
                            .iter()
                            .copied()
                            .find(|suffix| lowercase.ends_with(*suffix))
                    });
                blocked.map(|hostname| {
                    format!("hostname '{domain}' matches blocked entry '{hostname}'")
                })
            }
        };
        match rejection {
            Some(reason) => {
                let safe_url = sanitize_url_origin(&url);
                tracing::warn!(url = %safe_url, %reason, "URL rejected by SSRF policy");
                Err(SecurityViolation::Ssrf(reason).into())
            }
            None => Ok(url),
        }
    }

    fn unconditional_rejection_for_host(host: &Host<&str>) -> Option<String> {
        match host {
            Host::Ipv4(addr) if is_unconditionally_blocked_ip(IpAddr::V4(*addr)) => Some(format!(
                "address {addr} is an unconditionally blocked link-local, metadata, or special-use address"
            )),
            Host::Ipv6(addr) if is_unconditionally_blocked_ip(IpAddr::V6(*addr)) => Some(format!(
                "address {addr} is an unconditionally blocked link-local, metadata, or special-use address"
            )),
            Host::Domain(domain) if is_unconditionally_blocked_host(domain) => Some(format!(
                "hostname '{domain}' is an unconditionally blocked cloud metadata host"
            )),
            Host::Ipv4(_) | Host::Ipv6(_) | Host::Domain(_) => None,
        }
    }

    fn rejection_for_host_syntax(raw: &str, host: &Host<&str>) -> Option<String> {
        let Some((raw_scheme, remainder)) = raw.split_once("://") else {
            return Some("URL authority must be introduced by '//'".to_owned());
        };
        if !raw_scheme.eq_ignore_ascii_case("http") && !raw_scheme.eq_ignore_ascii_case("https") {
            return Some("URL authority must be introduced by '//'".to_owned());
        }
        let authority_end = remainder.find(['/', '?', '#']).unwrap_or(remainder.len());
        let authority = &remainder[..authority_end];
        if authority.is_empty() {
            return Some("URL has no host component".to_owned());
        }
        if authority.contains('@') {
            return Some("URL must not embed username or password credentials".to_owned());
        }
        if authority
            .chars()
            .any(|ch| ch == '\\' || ch == '%' || ch.is_control() || ch.is_whitespace())
        {
            return Some(
                "URL authority must not contain backslashes, percent-escapes, controls, or whitespace"
                    .to_owned(),
            );
        }

        let Host::Domain(domain) = host else {
            return None;
        };
        let domain = domain.strip_suffix('.').unwrap_or(domain);
        if domain.is_empty() || domain.len() > 253 {
            return Some(format!("hostname '{domain}' has an invalid length"));
        }
        if domain.split('.').any(|label| {
            label.is_empty()
                || label.len() > 63
                || !label.bytes().all(|byte| {
                    byte.is_ascii_lowercase()
                        || byte.is_ascii_digit()
                        || matches!(byte, b'-' | b'_')
                })
        }) {
            return Some(format!(
                "hostname '{domain}' must contain only 1-63 byte labels of [a-z0-9_-]"
            ));
        }
        None
    }

    /// Validate a literal IP address for outbound connections.
    ///
    /// Blocks loopback, private, link-local, CGNAT, unspecified, broadcast, multicast,
    /// benchmarking, documentation, and reserved ranges for IPv4; and loopback,
    /// unspecified, unique-local, link-local, multicast, IPv4-mapped (recursively
    /// checked as IPv4), IPv4-translated, NAT64 (well-known and local-use), Teredo,
    /// 6to4, benchmarking, site-local, discard-only, and documentation ranges for
    /// IPv6.
    pub fn validate_ip(ip: IpAddr) -> HermesResult<()> {
        if let Some(reason) = Self::rejection_for_ip(ip) {
            tracing::warn!(%ip, %reason, "address rejected by SSRF policy");
            return Err(SecurityViolation::Ssrf(format!("address {ip} is a {reason}")).into());
        }
        Ok(())
    }

    /// Validate `raw_url` and resolve its host with a ten-second wait bound,
    /// checking every resolved address.
    ///
    /// Combines [`SsrfPolicy::validate_url`] with actual host resolution
    /// (`std::net::ToSocketAddrs`): the URL is parsed and checked as usual, the host
    /// is resolved to concrete [`std::net::SocketAddr`]s, and - unless `allow_private`
    /// is set - every resolved address is passed through [`SsrfPolicy::validate_ip`].
    /// A host that resolves to no address, exceeds the wait bound, or has any
    /// non-public address is rejected.
    pub fn resolve_and_validate_url(
        raw_url: &str,
        allow_private: bool,
    ) -> HermesResult<(Url, Vec<std::net::SocketAddr>)> {
        Self::resolve_and_validate_url_with_timeout(
            raw_url,
            allow_private,
            std::time::Duration::from_secs(10),
        )
    }

    /// [`SsrfPolicy::resolve_and_validate_url`] with a caller-selected wait bound.
    ///
    /// The operating-system resolver cannot be cancelled portably. `timeout`
    /// bounds only how long the caller waits; a worker that is still running
    /// afterwards stays detached and its later result is discarded. Detached
    /// workers are bounded by a process-wide in-flight cap
    /// (`MAX_INFLIGHT_DNS_LOOKUPS`, 32); when the cap is reached the lookup
    /// fails closed with an SSRF/DNS saturation error before a worker starts.
    /// Each worker releases its slot when the resolver returns or unwinds.
    /// Literal IP addresses are validated immediately without starting a
    /// worker.
    pub fn resolve_and_validate_url_with_timeout(
        raw_url: &str,
        allow_private: bool,
        timeout: std::time::Duration,
    ) -> HermesResult<(Url, Vec<std::net::SocketAddr>)> {
        let url = Self::validate_url(raw_url, allow_private)?;
        let port = url.port_or_known_default().ok_or_else(|| {
            SecurityViolation::Ssrf(format!(
                "URL '{}' has no usable default port",
                sanitize_url_origin(&url)
            ))
        })?;
        let addrs: Vec<std::net::SocketAddr> = match url.host() {
            Some(Host::Ipv4(ip)) => vec![std::net::SocketAddr::new(IpAddr::V4(ip), port)],
            Some(Host::Ipv6(ip)) => vec![std::net::SocketAddr::new(IpAddr::V6(ip), port)],
            Some(Host::Domain(domain)) => {
                resolve_domain_with_timeout(domain, port, timeout, |domain, port| {
                    use std::net::ToSocketAddrs as _;

                    (domain, port)
                        .to_socket_addrs()
                        .map(std::iter::Iterator::collect)
                })?
            }
            None => {
                return Err(SecurityViolation::Ssrf(format!(
                    "URL '{}' has no host component",
                    sanitize_url_origin(&url)
                ))
                .into());
            }
        };
        if addrs.is_empty() {
            return Err(SecurityViolation::Ssrf(format!(
                "URL '{}' resolved to no addresses",
                sanitize_url_origin(&url)
            ))
            .into());
        }
        Self::validate_resolved_addrs(&addrs, allow_private)?;
        Ok((url, addrs))
    }

    /// Validate DNS results before a client pins its connection to them.
    ///
    /// Empty results fail closed. Unconditionally blocked link-local, metadata,
    /// unspecified, broadcast, multicast, and NAT64 local-use addresses are always
    /// rejected, even when `allow_private` is enabled. Unless `allow_private` is
    /// set, every address must independently pass [`SsrfPolicy::validate_ip`], so
    /// one loopback or private result rejects the complete set.
    pub fn validate_resolved_addrs(
        addrs: &[std::net::SocketAddr],
        allow_private: bool,
    ) -> HermesResult<()> {
        if addrs.is_empty() {
            return Err(
                SecurityViolation::Ssrf("destination resolved to no addresses".to_owned()).into(),
            );
        }
        for addr in addrs {
            let ip = addr.ip();
            if is_unconditionally_blocked_ip(ip) {
                let reason = "unconditionally blocked link-local, metadata, or special-use address";
                tracing::warn!(%ip, %reason, "address rejected by SSRF policy");
                return Err(SecurityViolation::Ssrf(format!("address {ip} is an {reason}")).into());
            }
        }
        if !allow_private {
            for addr in addrs {
                Self::validate_ip(addr.ip())?;
            }
        }
        Ok(())
    }

    /// Validate the peer address a connection actually dialed.
    ///
    /// This is the connect-time half of the SSRF policy: after a client
    /// connects, the remote address it dialed is checked against the same
    /// policy, so a name that resolved publicly during the pre-flight lookup
    /// but privately at connect time is refused. Unconditionally blocked
    /// link-local, metadata, unspecified, broadcast, multicast, and NAT64
    /// local-use addresses are always rejected, even when `allow_private` is
    /// enabled; unless `allow_private` is set, a loopback or private peer is
    /// refused too.
    ///
    /// The port is not part of the verdict: the function takes only the peer
    /// [`IpAddr`] the connection dialed, and the address alone decides.
    pub fn validate_connected_peer(peer: IpAddr, allow_private: bool) -> HermesResult<()> {
        Self::validate_resolved_addrs(&[std::net::SocketAddr::new(peer, 0)], allow_private)
    }

    /// Human-readable rejection reason when `ip` is not safely reachable.
    fn rejection_for_ip(ip: IpAddr) -> Option<String> {
        match ip {
            IpAddr::V4(addr) => Self::rejection_for_ipv4(addr),
            IpAddr::V6(addr) => Self::rejection_for_ipv6(addr),
        }
    }

    fn rejection_for_ipv4(addr: Ipv4Addr) -> Option<String> {
        let bits = u32::from(addr);
        IPV4_BLOCKS
            .iter()
            .find(|(network, prefix, _)| in_cidr4(bits, u32::from(*network), *prefix))
            .map(|(_, _, reason)| (*reason).to_owned())
    }

    fn rejection_for_ipv6(addr: Ipv6Addr) -> Option<String> {
        let bits = u128::from(addr);
        if let Some((_, _, reason)) = IPV6_BLOCKS
            .iter()
            .find(|(network, prefix, _)| in_cidr6(bits, u128::from(*network), *prefix))
        {
            return Some((*reason).to_owned());
        }
        // IPv4-mapped (::ffff:0:0/96) and IPv4-compatible (::/96) addresses recurse
        // into IPv4 checks; NAT64, 6to4, and Teredo are handled by IPV6_BLOCKS above.
        let embedded = embedded_ipv4(addr);
        if let Some(v4) = embedded
            && let Some(reason) = Self::rejection_for_ipv4(v4)
        {
            return Some(format!("IPv4-mapped {reason}"));
        }
        None
    }
}

/// Maximum number of detached DNS resolution workers allowed in flight.
const MAX_INFLIGHT_DNS_LOOKUPS: usize = 32;

/// Process-wide count of detached DNS resolution workers that are still running.
static INFLIGHT_DNS_LOOKUPS: AtomicUsize = AtomicUsize::new(0);

/// RAII permit for one in-flight DNS resolution worker.
///
/// The permit is acquired before the worker is spawned and moved into the
/// worker closure. Dropping it, including while a worker unwinds from a panic,
/// returns the slot to the process-wide counter.
struct DnsLookupSlot {
    inflight: &'static AtomicUsize,
}

impl DnsLookupSlot {
    fn try_acquire(inflight: &'static AtomicUsize, limit: usize) -> Option<Self> {
        inflight
            .try_update(Ordering::AcqRel, Ordering::Acquire, |active| {
                (active < limit).then_some(active.saturating_add(1))
            })
            .ok()
            .map(|_| Self { inflight })
    }
}

impl Drop for DnsLookupSlot {
    fn drop(&mut self) {
        self.inflight.fetch_sub(1, Ordering::AcqRel);
    }
}

fn resolve_domain_with_timeout<F>(
    domain: &str,
    port: u16,
    timeout: std::time::Duration,
    resolver: F,
) -> HermesResult<Vec<std::net::SocketAddr>>
where
    F: FnOnce(&str, u16) -> std::io::Result<Vec<std::net::SocketAddr>> + Send + 'static,
{
    resolve_domain_with_slots(
        domain,
        port,
        timeout,
        resolver,
        &INFLIGHT_DNS_LOOKUPS,
        MAX_INFLIGHT_DNS_LOOKUPS,
    )
}

fn resolve_domain_with_slots<F>(
    domain: &str,
    port: u16,
    timeout: std::time::Duration,
    resolver: F,
    inflight: &'static AtomicUsize,
    limit: usize,
) -> HermesResult<Vec<std::net::SocketAddr>>
where
    F: FnOnce(&str, u16) -> std::io::Result<Vec<std::net::SocketAddr>> + Send + 'static,
{
    let owned_domain = domain.to_owned();
    let display_domain = owned_domain.clone();
    let Some(slot) = DnsLookupSlot::try_acquire(inflight, limit) else {
        return Err(SecurityViolation::Ssrf(format!(
            "DNS resolution for host '{display_domain}' refused: worker pool saturated at {limit} concurrent in-flight lookups"
        ))
        .into());
    };
    let slot = std::sync::Arc::new(slot);
    let worker_slot = std::sync::Arc::clone(&slot);
    let (sender, receiver) = std::sync::mpsc::sync_channel(1);
    let spawn_result = std::thread::Builder::new()
        .name("ssrf-dns".to_owned())
        .spawn(move || {
            let _slot = worker_slot;
            let result = resolver(&owned_domain, port);
            let _ = sender.send(result);
        });
    // Drop this side of the permit once spawn returns. If the operating system
    // refused the thread, the closure and its permit are dropped too, so this
    // drop releases the slot immediately; if spawn succeeded, the worker keeps
    // the slot until it finishes or unwinds.
    drop(slot);
    let _worker = spawn_result.map_err(|err| {
        SecurityViolation::Ssrf(format!(
            "cannot start DNS resolution for host '{display_domain}': {err}"
        ))
    })?;
    match receiver.recv_timeout(timeout) {
        Ok(Ok(addrs)) => Ok(addrs),
        Ok(Err(err)) => Err(SecurityViolation::Ssrf(format!(
            "cannot resolve host '{display_domain}': {err}"
        ))
        .into()),
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => Err(HermesError::Timeout(format!(
            "DNS resolution for host '{display_domain}' timed out"
        ))),
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => Err(SecurityViolation::Ssrf(
            format!("DNS resolution for host '{display_domain}' ended without a result"),
        )
        .into()),
    }
}

/// Extract the IPv4 address embedded in an IPv4-mapped or IPv4-compatible address.
fn embedded_ipv4(addr: Ipv6Addr) -> Option<Ipv4Addr> {
    let segments = addr.segments();
    if segments[..5] != [0, 0, 0, 0, 0] {
        return None;
    }
    let mapped = segments[5] == 0xffff;
    let compatible = segments[5] == 0 && (segments[6] != 0 || segments[7] != 0);
    if !mapped && !compatible {
        return None;
    }
    let bits = (u32::from(segments[6]) << 16) | u32::from(segments[7]);
    Some(Ipv4Addr::from(bits))
}

/// Check `bits` against a CIDRv4 network.
fn in_cidr4(bits: u32, network: u32, prefix: u8) -> bool {
    if prefix == 0 {
        return true;
    }
    let shift = 32 - u32::from(prefix);
    let mask = u32::MAX << shift;
    (bits & mask) == (network & mask)
}

/// Check `bits` against a CIDRv6 network.
fn in_cidr6(bits: u128, network: u128, prefix: u8) -> bool {
    if prefix == 0 {
        return true;
    }
    let shift = 128 - u32::from(prefix);
    let mask = u128::MAX << shift;
    (bits & mask) == (network & mask)
}

/// Format a parsed [`Url`] as `scheme://host[:port]` without userinfo, path,
/// query, or fragment.
///
/// Opaque (`cannot_be_a_base`), `file`, and hostless URLs are rendered as
/// `<scheme>:<redacted>` so paths and inline payloads are never exposed in
/// logs or error messages.
#[must_use]
pub fn sanitize_url_origin(url: &Url) -> String {
    if url.cannot_be_a_base() || url.scheme() == "file" {
        return format!("{}:<redacted>", url.scheme());
    }
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return format!("{}:<redacted>", url.scheme());
    };
    match url.port() {
        Some(port) => format!("{}://{host}:{port}", url.scheme()),
        None => format!("{}://{host}", url.scheme()),
    }
}

/// Sanitize a raw URL string for safe inclusion in error messages and logs.
///
/// Valid URLs with a host are reduced to `scheme://host[:port]` (omitting
/// userinfo, path, query, and fragment); opaque, `file`, or hostless URLs are
/// reduced to `<scheme>:<redacted>`; unparseable inputs return `"<invalid url>"`.
#[must_use]
pub fn sanitize_url_for_error(raw: &str) -> String {
    Url::parse(raw).map_or_else(
        |_| "<invalid url>".to_owned(),
        |url| sanitize_url_origin(&url),
    )
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::{SsrfPolicy, is_cloud_metadata_host, sanitize_url_for_error};

    #[test]
    fn sanitize_url_for_error_strips_credentials_path_query_and_fragment() {
        assert_eq!(
            sanitize_url_for_error("https://user:pass@127.0.0.1:8443/v1/search?apikey=secret#frag"),
            "https://127.0.0.1:8443"
        );
        assert_eq!(
            sanitize_url_for_error(
                "https://alice:s3cr3t@169.254.169.254/latest/meta-data?token=tok123#frag456"
            ),
            "https://169.254.169.254"
        );
        assert_eq!(
            sanitize_url_for_error("https://[::1]:8080/secret?x=1"),
            "https://[::1]:8080"
        );
        assert_eq!(
            sanitize_url_for_error("http://[::1]:8080/api?token=abc"),
            "http://[::1]:8080"
        );
        assert_eq!(
            sanitize_url_for_error("not a url?apikey=secret"),
            "<invalid url>"
        );
        assert_eq!(
            sanitize_url_for_error("https://alice:s3cr3t@bad host/?k=v"),
            "<invalid url>"
        );
        assert_eq!(
            sanitize_url_for_error("mailto:user@example.com?s=1"),
            "mailto:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("file:///etc/shadow"),
            "file:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("file://share.example/etc/shadow"),
            "file:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("javascript:alert(1)"),
            "javascript:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("data:text/plain;base64,SECRET"),
            "data:<redacted>"
        );
        assert_eq!(
            sanitize_url_for_error("foo://user:s3cr3t@/secret"),
            "<invalid url>"
        );
        assert_eq!(sanitize_url_for_error("foo:///secret"), "foo:<redacted>");
    }

    #[test]
    fn ssrf_errors_omit_credentials_paths_queries_and_fragments() {
        let metadata_err = SsrfPolicy::validate_url(
            "https://alice:s3cr3t@169.254.169.254/latest/meta-data?token=tok123#frag456",
            false,
        )
        .unwrap_err()
        .to_string();
        for secret in ["alice", "s3cr3t", "meta-data", "tok123", "frag456"] {
            assert!(!metadata_err.contains(secret), "{metadata_err}");
        }

        let blocked_ip_err = SsrfPolicy::validate_url(
            "https://169.254.169.254/latest/meta-data?token=tok123#frag456",
            false,
        )
        .unwrap_err()
        .to_string();
        for secret in ["meta-data", "tok123", "frag456"] {
            assert!(!blocked_ip_err.contains(secret), "{blocked_ip_err}");
        }

        let invalid_err = SsrfPolicy::validate_url("https://alice:s3cr3t@bad host/?k=v", false)
            .unwrap_err()
            .to_string();
        assert!(invalid_err.contains("<invalid url>"), "{invalid_err}");
        for secret in ["alice", "s3cr3t", "k=v"] {
            assert!(!invalid_err.contains(secret), "{invalid_err}");
        }

        let file_err = SsrfPolicy::validate_url("file:///etc/shadow", false)
            .unwrap_err()
            .to_string();
        assert!(!file_err.contains("/etc/shadow"), "{file_err}");
        assert!(!file_err.contains("shadow"), "{file_err}");

        let js_err = SsrfPolicy::validate_url("javascript:alert(1)", false)
            .unwrap_err()
            .to_string();
        assert!(!js_err.contains("alert"), "{js_err}");
    }

    #[test]
    fn metadata_and_special_use_destinations_are_blocked_exactly() {
        use std::net::{IpAddr, Ipv4Addr};

        for address in [Ipv4Addr::new(192, 0, 0, 192), Ipv4Addr::new(192, 88, 99, 1)] {
            assert!(
                SsrfPolicy::validate_ip(IpAddr::V4(address)).is_err(),
                "{address}"
            );
        }
        for url in [
            "http://localhost/",
            "http://foo.localhost/",
            "http://metadata.goog/",
            "http://foo.metadata.goog/",
            "http://instance-data/",
            "http://192.0.0.192/",
        ] {
            assert!(SsrfPolicy::validate_url(url, false).is_err(), "{url}");
        }
        assert!(SsrfPolicy::validate_url("http://notlocalhost.example/", false).is_ok());
    }

    #[test]
    fn resolved_addr_sets_require_nonempty_public_results() {
        let public = std::net::SocketAddr::from(([8, 8, 8, 8], 443));
        let loopback = std::net::SocketAddr::from(([127, 0, 0, 1], 443));
        assert!(SsrfPolicy::validate_resolved_addrs(&[public], false).is_ok());
        assert!(
            SsrfPolicy::validate_resolved_addrs(&[public, loopback], false).is_err(),
            "one loopback result must reject the complete DNS result set"
        );
        assert!(SsrfPolicy::validate_resolved_addrs(&[public, loopback], true).is_ok());
        assert!(SsrfPolicy::validate_resolved_addrs(&[], false).is_err());
        assert!(SsrfPolicy::validate_resolved_addrs(&[], true).is_err());
    }

    #[test]
    fn connected_peer_is_checked_at_connect_time() {
        let public = std::net::IpAddr::V4(std::net::Ipv4Addr::new(93, 184, 216, 34));
        let loopback = std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST);
        let link_local = std::net::IpAddr::V4(std::net::Ipv4Addr::new(169, 254, 169, 254));
        assert!(SsrfPolicy::validate_connected_peer(public, false).is_ok());
        assert!(SsrfPolicy::validate_connected_peer(loopback, false).is_err());
        assert!(SsrfPolicy::validate_connected_peer(loopback, true).is_ok());
        assert!(
            SsrfPolicy::validate_connected_peer(link_local, true).is_err(),
            "link-local metadata stays refused even when private targets are allowed"
        );
        let public_v6 = std::net::IpAddr::V6(std::net::Ipv6Addr::new(
            0x2001, 0x4860, 0x4860, 0, 0, 0, 0, 0x8888,
        ));
        assert!(SsrfPolicy::validate_connected_peer(public_v6, false).is_ok());
    }

    #[test]
    fn ipv6_special_purpose_ranges_fail_closed_without_blocking_public_controls() {
        for raw in ["::8.8.8.8", "2001:1::1", "2001:20::1", "5f00::1"] {
            let address = raw.parse::<std::net::IpAddr>().unwrap();
            assert!(SsrfPolicy::validate_ip(address).is_err(), "{address}");
        }
        for raw in ["::ffff:8.8.8.8", "2001:4860:4860::8888"] {
            let address = raw.parse::<std::net::IpAddr>().unwrap();
            assert!(SsrfPolicy::validate_ip(address).is_ok(), "{address}");
        }
    }

    #[test]
    fn dns_lookup_slot_guard_releases_capacity_on_drop() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        static INFLIGHT: AtomicUsize = AtomicUsize::new(0);
        INFLIGHT.store(0, Ordering::Release);

        let first = super::DnsLookupSlot::try_acquire(&INFLIGHT, 2).unwrap();
        assert_eq!(INFLIGHT.load(Ordering::Acquire), 1);
        let second = super::DnsLookupSlot::try_acquire(&INFLIGHT, 2).unwrap();
        assert_eq!(INFLIGHT.load(Ordering::Acquire), 2);
        assert!(super::DnsLookupSlot::try_acquire(&INFLIGHT, 2).is_none());

        std::thread::spawn(move || drop(first)).join().unwrap();
        assert_eq!(INFLIGHT.load(Ordering::Acquire), 1);

        let replacement = super::DnsLookupSlot::try_acquire(&INFLIGHT, 2).unwrap();
        assert_eq!(INFLIGHT.load(Ordering::Acquire), 2);
        drop(second);
        drop(replacement);
        assert_eq!(INFLIGHT.load(Ordering::Acquire), 0);
    }

    #[test]
    fn dns_resolution_fails_closed_when_the_inflight_cap_is_saturated() {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        static INFLIGHT: AtomicUsize = AtomicUsize::new(2);

        let resolver_called = Arc::new(AtomicBool::new(false));
        let called = Arc::clone(&resolver_called);
        let error = super::resolve_domain_with_slots(
            "saturated.invalid",
            443,
            std::time::Duration::from_millis(5),
            move |_, _| {
                called.store(true, Ordering::Release);
                Ok(Vec::new())
            },
            &INFLIGHT,
            2,
        )
        .unwrap_err();
        assert!(!resolver_called.load(Ordering::Acquire));
        assert!(
            matches!(&error, hermes_core::HermesError::Security(_)),
            "{error}"
        );
        let message = error.to_string();
        assert!(message.contains("SSRF policy violation"), "{message}");
        assert!(message.contains("saturated"), "{message}");
        assert_eq!(
            INFLIGHT.load(Ordering::Acquire),
            2,
            "saturation must not consume a slot"
        );
    }

    #[test]
    fn domain_resolution_wait_is_bounded() {
        let error = super::resolve_domain_with_timeout(
            "timeout.invalid",
            443,
            std::time::Duration::from_millis(2),
            |_, _| {
                std::thread::sleep(std::time::Duration::from_millis(25));
                Ok(Vec::new())
            },
        )
        .unwrap_err();
        assert!(
            matches!(error, hermes_core::HermesError::Timeout(_)),
            "{error}"
        );
    }

    #[test]
    fn imds_and_link_local_targets_are_blocked_even_when_allow_private_is_true() {
        let blocked_urls = [
            "http://metadata/",
            "http://metadata./",
            "http://sub.metadata/",
            "http://metadata.goog/",
            "http://sub.metadata.goog/",
            "http://metadata.google.internal/computeMetadata/v1/",
            "http://metadata.google.internal./computeMetadata/v1/",
            "http://instance-data/",
            "http://instance-data.ec2.internal/latest/meta-data/",
            "http://sub.instance-data.ec2.internal/",
            "http://169.254.169.254/latest/meta-data/",
            "https://169.254.0.1/",
            "http://100.100.100.200/latest/meta-data/",
            "http://0.0.0.0/",
            "http://0.1.2.3/",
            "http://255.255.255.255/",
            "http://224.0.0.1/",
            "http://[fe80::1]/",
            "http://[::]/",
            "http://[ff02::1]/",
            "http://[fd00:ec2::254]/latest/meta-data/",
            "http://[64:ff9b:1::1]/",
            "http://[64:ff9b:1::169.254.169.254]/",
            "http://[::ffff:169.254.169.254]/",
            "http://[::ffff:100.100.100.200]/",
            "http://[::ffff:0.0.0.0]/",
            "http://[::ffff:0:169.254.169.254]/",
            "http://[64:ff9b::169.254.169.254]/",
            "http://[::169.254.169.254]/",
        ];
        for allow_private in [false, true] {
            for raw in blocked_urls {
                assert!(
                    SsrfPolicy::validate_url(raw, allow_private).is_err(),
                    "{raw} must be blocked with allow_private={allow_private}"
                );
            }
        }
    }

    #[test]
    fn allow_private_still_permits_loopback_and_rfc1918_while_blocking_resolved_imds() {
        let allowed_private_urls = [
            "http://127.0.0.1:8080/health",
            "http://[::1]:8080/health",
            "http://10.0.0.5:8000/v1",
            "http://172.16.0.5:8000/v1",
            "http://192.168.1.5:8000/v1",
            "http://localhost:8080/health",
            "http://[fd00::1]:8080/v1",
        ];
        for raw in allowed_private_urls {
            assert!(
                SsrfPolicy::validate_url(raw, true).is_ok(),
                "{raw} should remain permitted when allow_private=true"
            );
        }

        let loopback = std::net::SocketAddr::from(([127, 0, 0, 1], 443));
        let rfc1918 = std::net::SocketAddr::from(([10, 0, 0, 5], 443));
        let loopback_v6 =
            std::net::SocketAddr::new(std::net::IpAddr::V6(std::net::Ipv6Addr::LOCALHOST), 443);
        assert!(
            SsrfPolicy::validate_resolved_addrs(&[loopback, rfc1918, loopback_v6], true).is_ok()
        );

        for raw_ip in [
            "169.254.169.254",
            "100.100.100.200",
            "0.0.0.0",
            "255.255.255.255",
            "224.0.0.1",
            "fe80::1",
            "::",
            "ff02::1",
            "fd00:ec2::254",
            "64:ff9b:1::1",
            "::ffff:169.254.169.254",
            "::ffff:0:169.254.169.254",
            "64:ff9b::169.254.169.254",
            "::169.254.169.254",
        ] {
            let ip: std::net::IpAddr = raw_ip.parse().unwrap();
            let blocked = std::net::SocketAddr::new(ip, 443);
            assert!(
                SsrfPolicy::validate_resolved_addrs(&[loopback, blocked], true).is_err(),
                "{raw_ip} must be blocked in resolved addresses even when allow_private=true"
            );
        }
    }

    #[test]
    fn cloud_metadata_host_names_only_metadata_services() {
        for host in [
            "169.254.169.254",
            "169.254.170.2",
            "100.100.100.200",
            "fd00:ec2::254",
            "::ffff:169.254.169.254",
            "64:ff9b::a9fe:a9fe",
            "2002:a9fe:a9fe::1",
            "Metadata.Google.Internal.",
            // Other spellings of the same hosts, which a proxy may accept.
            "169.254.43518",
            "169.254.169%2e254",
            "%31%36%39.254.169.254",
            "0xa9fea9fe",
            "2852039166",
            "metadata%2egoogle.internal",
            "169.254.169%E3%80%82254",
            "fd00:ec2::254%25eth0",
        ] {
            assert!(is_cloud_metadata_host(host), "{host}");
        }
        for host in [
            "169.254.258",
            "169.254.1%2e2",
            "192.168.276",
            "fe80::1%25eth0",
            "api%2eexample.com",
            "a%00b",
            // Podman's host.containers.internal, a direct link between two
            // machines, LAN, loopback, and Tailscale all stay reachable.
            "169.254.1.2",
            "fe80::1",
            "192.168.1.20",
            "127.0.0.1",
            "100.100.1.2",
            "api.example.com",
            "",
        ] {
            assert!(!is_cloud_metadata_host(host), "{host}");
        }
    }
}
