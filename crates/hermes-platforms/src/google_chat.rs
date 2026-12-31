//! Google Chat API v1 adapter.
//!
//! [`GoogleChatAdapter`] accepts native Chat callback envelopes and Workspace
//! Add-on message payloads, verifies a configured ingress token in constant
//! time, and sends text through `spaces/{space}/messages`:
//!
//! - the API base defaults to `https://chat.googleapis.com`, is validated with
//!   [`SsrfPolicy::validate_url`], resolved, and address-pinned for each send
//!   batch;
//! - the bearer credential and optional webhook token live in [`zeroize::Zeroizing`]
//!   buffers and never appear in [`Debug`] output;
//! - optional service-account authentication validates PKCS#8 RSA keys of at
//!   least 2048 bits, signs RS256 OAuth2 assertions, and exchanges them over
//!   a pinned Google OAuth2 token endpoint with a zeroizing, expiry-aware,
//!   single-flight bearer-token cache whose lifetime never outlives the
//!   advertised `expires_in`, refreshing once after an HTTP 401 or 403;
//! - space and thread resource names are validated segment-by-segment, so
//!   traversal, separators, percent-encoding, and control characters cannot
//!   alter the request path;
//! - `MESSAGE` events become [`InboundMessage`] values only after the sender
//!   passes a [`hermes_security::PairingGate`], and long replies are chunked at 4000 characters
//!   with an optional `thread.name` on every outbound body.

use std::fmt;
use std::sync::Arc;
use std::time::{Duration, Instant};

use crate::adapter::{InboundMessage, IntoPairingGate, OutboundMessage, PlatformAdapter};
use async_trait::async_trait;
use base64::Engine as _;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use reqwest::header::HeaderValue;
use ring::rand::SystemRandom;
use ring::signature::{RSA_PKCS1_SHA256, RsaKeyPair};
use serde_json::Value;
use time::OffsetDateTime;
use time::format_description::well_known::Rfc3339;
use url::Url;
use zeroize::Zeroizing;

use crate::delivery::chunk_platform_text;
use crate::{
    MAX_ERROR_BODY_BYTES, PairingAuth, pinned_http_client, read_error_body_bounded,
    resolve_and_validate, sanitize_url_error, scrub_error_preview, scrub_url_for_debug,
    strip_error_control_sequences, validate_identity_field, validate_outbound,
};

/// Stable lowercase platform label.
pub const GOOGLE_CHAT_PLATFORM: &str = "google_chat";

/// Default Google Chat API origin.
pub const DEFAULT_GOOGLE_CHAT_API_BASE: &str = "https://chat.googleapis.com";

/// Maximum UTF-8 characters per outbound message chunk.
pub const GOOGLE_CHAT_MAX_MESSAGE_CHARS: usize = 4_000;

/// Maximum space or thread resource-id segment length in bytes.
pub const GOOGLE_CHAT_MAX_RESOURCE_ID_BYTES: usize = 128;

/// Maximum accepted webhook credential length, in characters.
const MAX_SECRET_CHARS: usize = 1_024;

/// Maximum accepted sender identity length, in characters.
const MAX_SENDER_CHARS: usize = 320;

/// Maximum accepted resource-name length in bytes.
const MAX_RESOURCE_NAME_BYTES: usize = 512;

/// Maximum outbound text length accepted for one message, in bytes.
const MAX_OUTBOUND_BYTES: usize = 256 * 1024;

/// Maximum number of platform chunks produced for one outbound message.
const MAX_OUTBOUND_CHUNKS: usize = 32;

/// Reply fallback query value required when a thread is supplied.
const THREAD_REPLY_OPTION: &str = "REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD";

/// Default OAuth2 token exchange endpoint.
pub const DEFAULT_GOOGLE_CHAT_TOKEN_URI: &str = "https://oauth2.googleapis.com/token";

/// Default service-account scope for Google Chat applications.
pub const DEFAULT_GOOGLE_CHAT_SCOPE: &str = "https://www.googleapis.com/auth/chat.bot";

/// Maximum encoded PKCS#8 private-key size accepted from configuration.
const MAX_PRIVATE_KEY_PEM_BYTES: usize = 64 * 1024;

/// Maximum token endpoint response size.
const MAX_TOKEN_RESPONSE_BYTES: usize = 64 * 1024;

/// Maximum advertised token lifetime accepted from a token response, in
/// seconds; longer values are capped so a hostile endpoint cannot pin a
/// token in the cache beyond the documented maximum.
const MAX_TOKEN_LIFETIME_SECS: i64 = 3_600;

/// Refresh safety margin deducted from the advertised token lifetime.
const TOKEN_EXPIRY_MARGIN_SECS: i64 = 60;

/// Exact hosts accepted for Google OAuth2 token exchanges outside explicit
/// loopback test mode.
const GOOGLE_TOKEN_URI_HOSTS: [&str; 2] = ["oauth2.googleapis.com", "www.googleapis.com"];

/// Validated Google Chat service-account credentials and OAuth2 settings.
///
/// The unencrypted PKCS#8 PEM is checked with [`RsaKeyPair::from_pkcs8`]
/// during construction. Both the original PEM and decoded key are zeroized on
/// drop, and [`Debug`] never exposes either representation.
#[derive(Clone)]
pub struct GoogleChatServiceAccountConfig {
    client_email: String,
    private_key_pem: Zeroizing<String>,
    private_key_der: Zeroizing<Vec<u8>>,
    private_key_id: Option<String>,
    token_uri: String,
    scope: String,
    allow_private: bool,
}

impl GoogleChatServiceAccountConfig {
    /// Construct service-account configuration with the standard token URI and scope.
    pub fn new(
        client_email: impl AsRef<str>,
        private_key_pem: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new_with_private_access(client_email, private_key_pem, false)
    }

    /// Construct configuration with an explicit private-target test policy.
    pub fn new_with_private_access(
        client_email: impl AsRef<str>,
        private_key_pem: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let client_email = client_email.as_ref().trim();
        validate_identity_field(
            "google chat service-account client email",
            client_email,
            320,
        )?;
        let private_key_der = decode_private_key_pem(private_key_pem.as_ref())?;
        parse_service_account_key(private_key_der.as_slice())?;
        let token_uri = normalize_token_uri(DEFAULT_GOOGLE_CHAT_TOKEN_URI, allow_private)?;
        Ok(Self {
            client_email: client_email.to_owned(),
            private_key_pem: Zeroizing::new(private_key_pem.as_ref().to_owned()),
            private_key_der,
            private_key_id: None,
            token_uri,
            scope: DEFAULT_GOOGLE_CHAT_SCOPE.to_owned(),
            allow_private,
        })
    }

    /// Replace the OAuth2 token endpoint after SSRF and scheme validation.
    pub fn with_token_uri(mut self, token_uri: impl AsRef<str>) -> HermesResult<Self> {
        self.token_uri = normalize_token_uri(token_uri.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Attach an optional JWT `kid` header value.
    pub fn with_private_key_id(mut self, private_key_id: impl AsRef<str>) -> HermesResult<Self> {
        let private_key_id = private_key_id.as_ref().trim();
        validate_identity_field(
            "google chat service-account private key id",
            private_key_id,
            MAX_SECRET_CHARS,
        )?;
        self.private_key_id = Some(private_key_id.to_owned());
        Ok(self)
    }

    /// Replace the OAuth2 scope claim with a nonempty, bounded value.
    pub fn with_scope(mut self, scope: impl AsRef<str>) -> HermesResult<Self> {
        let scope = scope.as_ref().trim();
        validate_identity_field("google chat service-account scope", scope, 4_096)?;
        scope.clone_into(&mut self.scope);
        Ok(self)
    }

    /// Set whether loopback HTTP token endpoints are allowed for tests.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated service-account client email.
    pub fn client_email(&self) -> &str {
        &self.client_email
    }

    /// Validated OAuth2 token endpoint.
    pub fn token_uri(&self) -> &str {
        &self.token_uri
    }

    /// OAuth2 scope placed in the JWT claims.
    pub fn scope(&self) -> &str {
        &self.scope
    }

    /// Register private-key material for exact-match redaction without exposing it.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("GOOGLE_CHAT_PRIVATE_KEY_PEM", self.private_key_pem.as_str())?;
        if let Some(key_id) = self.private_key_id.as_deref() {
            scope.set("GOOGLE_CHAT_PRIVATE_KEY_ID", key_id)?;
        }
        Ok(())
    }

    fn validate(&self) -> HermesResult<()> {
        validate_identity_field(
            "google chat service-account client email",
            &self.client_email,
            320,
        )?;
        validate_identity_field("google chat service-account scope", &self.scope, 4_096)?;
        if let Some(key_id) = self.private_key_id.as_deref() {
            validate_identity_field(
                "google chat service-account private key id",
                key_id,
                MAX_SECRET_CHARS,
            )?;
        }
        normalize_token_uri(&self.token_uri, self.allow_private)?;
        parse_service_account_key(self.private_key_der.as_slice())?;
        Ok(())
    }

    /// Build and sign one RS256 OAuth2 service-account assertion.
    ///
    /// The assertion is valid for one hour from `now_unix`, uses the token URI
    /// as its audience, and is returned in zeroizing storage.
    pub fn build_service_account_jwt(&self, now_unix: i64) -> HermesResult<Zeroizing<String>> {
        self.validate()?;
        if now_unix < 0 {
            return Err(HermesError::Validation(
                "google chat service-account issue time must not be negative".to_owned(),
            ));
        }
        let expiry = now_unix.checked_add(3_600).ok_or_else(|| {
            HermesError::Validation("google chat service-account expiry overflows".to_owned())
        })?;
        let mut header = serde_json::Map::new();
        header.insert("alg".to_owned(), Value::String("RS256".to_owned()));
        header.insert("typ".to_owned(), Value::String("JWT".to_owned()));
        if let Some(key_id) = self.private_key_id.as_deref() {
            header.insert("kid".to_owned(), Value::String(key_id.to_owned()));
        }
        let claims = serde_json::json!({
            "iss": self.client_email.as_str(),
            "scope": self.scope.as_str(),
            "aud": self.token_uri.as_str(),
            "iat": now_unix,
            "exp": expiry,
        });
        let encode_part = |value: &Value| -> HermesResult<String> {
            let encoded = serde_json::to_vec(value).map_err(|_| {
                HermesError::Protocol("failed to encode service-account JWT".to_owned())
            })?;
            Ok(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(encoded))
        };
        let signing_input = Zeroizing::new(format!(
            "{}.{}",
            encode_part(&Value::Object(header))?,
            encode_part(&claims)?
        ));
        let key_pair = parse_service_account_key(self.private_key_der.as_slice())?;
        let mut signature = Zeroizing::new(vec![0_u8; key_pair.public().modulus_len()]);
        key_pair
            .sign(
                &RSA_PKCS1_SHA256,
                &SystemRandom::new(),
                signing_input.as_bytes(),
                signature.as_mut_slice(),
            )
            .map_err(|_| HermesError::Provider("failed to sign service-account JWT".to_owned()))?;
        let signature = Zeroizing::new(
            base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(signature.as_slice()),
        );
        Ok(Zeroizing::new(format!(
            "{}.{}",
            signing_input.as_str(),
            signature.as_str()
        )))
    }
}

impl fmt::Debug for GoogleChatServiceAccountConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleChatServiceAccountConfig")
            .field("client_email", &self.client_email)
            .field("private_key_pem", &"[REDACTED]")
            .field("private_key_der", &"[REDACTED]")
            .field(
                "private_key_id",
                &self.private_key_id.as_ref().map(|_| "[REDACTED]"),
            )
            .field("token_uri", &token_uri_origin(&self.token_uri))
            .field("scope", &self.scope)
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

fn decode_private_key_pem(raw: &str) -> HermesResult<Zeroizing<Vec<u8>>> {
    if raw.is_empty() || raw.len() > MAX_PRIVATE_KEY_PEM_BYTES || !raw.is_ascii() {
        return Err(HermesError::Validation(
            "google chat service-account key must be bounded ASCII PKCS#8 PEM".to_owned(),
        ));
    }
    let begin = concat!("-----BEGIN ", "PRIVATE KEY-----");
    let end = concat!("-----END ", "PRIVATE KEY-----");
    let mut encoded = Zeroizing::new(String::new());
    let mut found_begin = false;
    let mut found_end = false;
    for line in raw.lines() {
        let line = line.trim();
        if line == begin {
            if found_begin || found_end {
                return Err(HermesError::Validation(
                    "google chat service-account key has an invalid PEM envelope".to_owned(),
                ));
            }
            found_begin = true;
        } else if line == end {
            if !found_begin || found_end {
                return Err(HermesError::Validation(
                    "google chat service-account key has an invalid PEM envelope".to_owned(),
                ));
            }
            found_end = true;
        } else if !line.is_empty() {
            if !found_begin || found_end {
                return Err(HermesError::Validation(
                    "google chat service-account key has unexpected PEM content".to_owned(),
                ));
            }
            encoded.push_str(line);
        }
    }
    if !found_begin || !found_end || encoded.is_empty() {
        return Err(HermesError::Validation(
            "google chat service-account key must be a complete PKCS#8 PEM".to_owned(),
        ));
    }
    let der = base64::engine::general_purpose::STANDARD
        .decode(encoded.as_bytes())
        .map_err(|_| {
            HermesError::Validation(
                "google chat service-account key has invalid PEM base64".to_owned(),
            )
        })?;
    Ok(Zeroizing::new(der))
}

/// Parse a PKCS#8 service-account key and enforce the minimum modulus size.
///
/// The RSA modulus must be at least 2048 bits: a shorter key signs valid
/// assertions with a strength the platform no longer accepts.
fn parse_service_account_key(private_key_der: &[u8]) -> HermesResult<RsaKeyPair> {
    let key_pair = RsaKeyPair::from_pkcs8(private_key_der).map_err(|_| {
        HermesError::Validation(
            "google chat service-account key is not a supported PKCS#8 RSA key".to_owned(),
        )
    })?;
    if key_pair.public().modulus_len() * 8 < 2048 {
        return Err(HermesError::Security(
            "Google Chat service account RSA key must be at least 2048 bits".to_owned(),
        ));
    }
    Ok(key_pair)
}

fn normalize_token_uri(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "google chat token URI must be nonempty and contain no control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "google chat token URI must not contain a query or fragment".to_owned(),
        ));
    }
    let google_pinned = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => GOOGLE_TOKEN_URI_HOSTS
            .iter()
            .any(|allowed| domain.eq_ignore_ascii_case(allowed)),
        _ => false,
    });
    let strict_loopback = uses_strict_loopback_host(trimmed, &url);
    if allow_private && !google_pinned && !strict_loopback {
        return Err(HermesError::Security(
            "google chat token URI private access requires literal 127.0.0.1 or ::1".to_owned(),
        ));
    }
    if url.scheme() != "https" && !(allow_private && strict_loopback && url.scheme() == "http") {
        return Err(HermesError::Validation(
            "google chat token URI must use HTTPS (or literal-loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    // Outside explicit loopback test mode the token exchange is pinned to the
    // Google OAuth2 origins, so an untrusted service-account document cannot
    // exfiltrate a signed assertion to an arbitrary host.
    if !allow_private && !google_pinned {
        return Err(HermesError::Security(
            "google chat token URI must use a Google OAuth2 origin".to_owned(),
        ));
    }
    Ok(trimmed.to_owned())
}

/// Whether a validated URL spells its peer only as 127.0.0.1, ::1, or [::1].
fn uses_strict_loopback_host(raw: &str, url: &Url) -> bool {
    let parsed_loopback = url.host().is_some_and(|host| match host {
        url::Host::Ipv4(address) => address == std::net::Ipv4Addr::LOCALHOST,
        url::Host::Ipv6(address) => address == std::net::Ipv6Addr::LOCALHOST,
        url::Host::Domain(_) => false,
    });
    if !parsed_loopback {
        return false;
    }
    let Some((_, remainder)) = raw.split_once("://") else {
        return false;
    };
    let authority = remainder
        .split(['/', '?', '#'])
        .next()
        .unwrap_or("")
        .rsplit('@')
        .next()
        .unwrap_or("");
    if let Some(bracketed) = authority.strip_prefix('[') {
        return bracketed
            .split_once(']')
            .is_some_and(|(host, _)| host == "::1");
    }
    authority.split(':').next() == Some("127.0.0.1")
}

/// Render a token URI as its origin (`scheme://host[:port]`) only.
///
/// Omitting the path keeps `Debug` output from echoing any path segment a
/// deployment may have pinned into its token endpoint.
fn token_uri_origin(token_uri: &str) -> String {
    let Ok(url) = Url::parse(token_uri) else {
        return "[REDACTED_URL]".to_owned();
    };
    let Some(host) = url.host_str().filter(|host| !host.is_empty()) else {
        return "[REDACTED_URL]".to_owned();
    };
    match url.port() {
        Some(port) => format!("{}://{host}:{port}", url.scheme()),
        None => format!("{}://{host}", url.scheme()),
    }
}

struct CachedServiceAccountToken {
    token: Zeroizing<String>,
    refresh_at: Instant,
}

/// A bearer token deserialized straight into zeroizing storage.
///
/// The deserialized [`String`] is moved into [`Zeroizing::new`], so the one
/// allocation holding the token is zeroed on drop and no plain copy of it
/// ever exists.
struct ZeroizingAccessToken(Zeroizing<String>);

impl<'de> serde::Deserialize<'de> for ZeroizingAccessToken {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        <String as serde::Deserialize>::deserialize(deserializer)
            .map(|token| ZeroizingAccessToken(Zeroizing::new(token)))
    }
}

/// One parsed OAuth2 token response.
#[derive(serde::Deserialize)]
struct ServiceAccountTokenResponse {
    /// Bearer token held in zeroizing storage, when supplied.
    access_token: Option<ZeroizingAccessToken>,
    /// Advertised token lifetime in seconds, when supplied.
    expires_in: Option<Value>,
    /// Token type, when supplied.
    token_type: Option<String>,
}

/// Parse the advertised `expires_in` seconds of a token response.
///
/// Missing, non-integer, and non-positive values fail closed instead of
/// defaulting to a fabricated lifetime, and the value is capped at
/// [`MAX_TOKEN_LIFETIME_SECS`].
fn parse_advertised_lifetime(expires_in: Option<&Value>) -> HermesResult<i64> {
    let Some(value) = expires_in else {
        return Err(HermesError::Provider(
            "google chat service-account token response omitted expires_in".to_owned(),
        ));
    };
    let seconds = value
        .as_i64()
        .filter(|seconds| *seconds > 0)
        .ok_or_else(|| {
            HermesError::Provider(
                "google chat service-account token response carried an invalid expires_in"
                    .to_owned(),
            )
        })?;
    Ok(seconds.min(MAX_TOKEN_LIFETIME_SECS))
}

/// Thread-safe OAuth2 bearer-token exchanger for a Google Chat service account.
///
/// Clones share one mutex-protected cache. Refresh work is serialized, cached
/// and returned tokens use zeroizing storage, and all token endpoint errors are
/// scrubbed of assertions and private-key material. A token whose advertised
/// lifetime falls inside the refresh margin is used once without caching, so
/// the cache never extends a token beyond its advertised expiry.
#[derive(Clone)]
pub struct GoogleChatServiceAccountAuth {
    config: Arc<GoogleChatServiceAccountConfig>,
    cache: Arc<tokio::sync::Mutex<Option<CachedServiceAccountToken>>>,
    /// Serializes token exchanges so one refresh serves every waiting caller.
    exchange_lock: Arc<tokio::sync::Mutex<()>>,
}

impl GoogleChatServiceAccountAuth {
    /// Construct an exchanger after revalidating all sensitive configuration.
    pub fn new(config: GoogleChatServiceAccountConfig) -> HermesResult<Self> {
        config.validate()?;
        Ok(Self {
            config: Arc::new(config),
            cache: Arc::new(tokio::sync::Mutex::new(None)),
            exchange_lock: Arc::new(tokio::sync::Mutex::new(())),
        })
    }

    /// The cached token while it is still current.
    ///
    /// The cache lock is taken only for this read, so an exchange running for
    /// another caller never holds it and [`Self::invalidate_cached_token`]
    /// stays available meanwhile.
    async fn cached_token(&self) -> Option<Zeroizing<String>> {
        let cache = self.cache.lock().await;
        cache
            .as_ref()
            .filter(|cached| Instant::now() < cached.refresh_at)
            .map(|cached| Zeroizing::new(cached.token.as_str().to_owned()))
    }

    /// Return a cached bearer token or perform one serialized token exchange.
    ///
    /// Exchanges are serialized, but the network call runs with no lock on the
    /// cache held: a caller that waited for another's exchange re-checks the
    /// cache instead of starting one of its own.
    pub async fn access_token(&self) -> HermesResult<Zeroizing<String>> {
        if let Some(cached) = self.cached_token().await {
            return Ok(cached);
        }
        let _exchange = self.exchange_lock.lock().await;
        if let Some(cached) = self.cached_token().await {
            return Ok(cached);
        }
        let (token, lifetime) = self.exchange_assertion().await?;
        // A lifetime inside the refresh margin is honored exactly as
        // advertised: the token is used once and never cached past its
        // expiry.
        if lifetime > 0 {
            *self.cache.lock().await = Some(CachedServiceAccountToken {
                token: token.clone(),
                refresh_at: Instant::now()
                    + Duration::from_secs(u64::try_from(lifetime).unwrap_or(0)),
            });
        }
        Ok(token)
    }

    /// Drop the cached token so the next access fetches a fresh one.
    ///
    /// Called after an authenticated request is rejected with HTTP 401 or 403,
    /// so a revoked or rotated token is replaced exactly once before the
    /// failure surfaces.
    pub async fn invalidate_cached_token(&self) {
        *self.cache.lock().await = None;
    }

    async fn exchange_assertion(&self) -> HermesResult<(Zeroizing<String>, i64)> {
        self.config.validate()?;
        let assertion = self
            .config
            .build_service_account_jwt(OffsetDateTime::now_utc().unix_timestamp())?;
        let endpoint = normalize_token_uri(&self.config.token_uri, self.config.allow_private)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        let form = [
            ("grant_type", "urn:ietf:params:oauth:grant-type:jwt-bearer"),
            ("assertion", assertion.as_str()),
        ];
        let response = client
            .post(url.as_str())
            .form(&form)
            .send()
            .await
            .map_err(|error| {
                service_account_transport_error(
                    "google chat service-account token transport failure",
                    error,
                    &self.config,
                    assertion.as_str(),
                )
            })?;
        let status = response.status();
        if !status.is_success() {
            let body =
                Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
            let preview = scrub_service_account_error(&body, &self.config, assertion.as_str());
            return Err(HermesError::Provider(format!(
                "google chat service-account token returned HTTP {status}: {preview}"
            )));
        }
        let body =
            read_service_account_response(response, &self.config, assertion.as_str()).await?;
        let parsed = serde_json::from_slice::<ServiceAccountTokenResponse>(body.as_slice())
            .map_err(|_| {
                HermesError::Provider(
                    "google chat service-account token response was not valid JSON".to_owned(),
                )
            })?;
        if let Some(token_type) = parsed.token_type.as_deref()
            && !token_type.eq_ignore_ascii_case("bearer")
        {
            return Err(HermesError::Provider(
                "google chat service-account token response returned unsupported token_type"
                    .to_owned(),
            ));
        }
        let access_token = parsed
            .access_token
            .ok_or_else(|| {
                HermesError::Provider(
                    "google chat service-account token response omitted access_token".to_owned(),
                )
            })?
            .0;
        let access_token = Zeroizing::new(
            validate_header_secret(
                "google chat service-account access token",
                access_token.as_str(),
            )
            .map_err(|_| {
                HermesError::Provider(
                    "google chat service-account token response contained an invalid token"
                        .to_owned(),
                )
            })?,
        );
        let advertised = parse_advertised_lifetime(parsed.expires_in.as_ref())?;
        Ok((access_token, advertised - TOKEN_EXPIRY_MARGIN_SECS))
    }
}

impl fmt::Debug for GoogleChatServiceAccountAuth {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleChatServiceAccountAuth")
            .field("config", &self.config)
            .field("cached_token", &"[REDACTED]")
            .finish_non_exhaustive()
    }
}

async fn read_service_account_response(
    mut response: reqwest::Response,
    config: &GoogleChatServiceAccountConfig,
    assertion: &str,
) -> HermesResult<Zeroizing<Vec<u8>>> {
    if response
        .content_length()
        .is_some_and(|length| length > u64::try_from(MAX_TOKEN_RESPONSE_BYTES).unwrap_or(u64::MAX))
    {
        return Err(HermesError::Validation(format!(
            "google chat service-account token response exceeds {MAX_TOKEN_RESPONSE_BYTES} bytes"
        )));
    }
    let mut body = Zeroizing::new(Vec::new());
    while let Some(chunk) = response.chunk().await.map_err(|error| {
        service_account_transport_error(
            "google chat service-account token read failure",
            error,
            config,
            assertion,
        )
    })? {
        if body.len().saturating_add(chunk.len()) > MAX_TOKEN_RESPONSE_BYTES {
            return Err(HermesError::Validation(format!(
                "google chat service-account token response exceeds {MAX_TOKEN_RESPONSE_BYTES} bytes"
            )));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

fn service_account_transport_error(
    operation: &str,
    error: reqwest::Error,
    config: &GoogleChatServiceAccountConfig,
    assertion: &str,
) -> HermesError {
    let detail = scrub_service_account_error(&error.without_url().to_string(), config, assertion);
    HermesError::Provider(format!("{operation}: {detail}"))
}

fn scrub_service_account_error(
    raw: &str,
    config: &GoogleChatServiceAccountConfig,
    assertion: &str,
) -> String {
    let encoded_der = Zeroizing::new(
        base64::engine::general_purpose::STANDARD.encode(config.private_key_der.as_slice()),
    );
    let mut scrubbed = Redactor::redact_text(raw, None);
    for secret in [
        config.private_key_pem.as_str(),
        encoded_der.as_str(),
        assertion,
    ] {
        if !secret.is_empty() {
            scrubbed = scrubbed.replace(secret, "[REDACTED]");
        }
    }
    let stripped = strip_error_control_sequences(&scrubbed);
    let redacted = Redactor::redact_text(&stripped, None);
    redacted.chars().take(crate::MAX_ERROR_BODY_CHARS).collect()
}

/// Configuration for the Google Chat adapter.
///
/// The API bearer credential is required unless the configuration is built
/// with [`GoogleChatConfig::new_service_account_only`] and attached through
/// [`GoogleChatAdapter::from_service_account`], which supplies every outbound
/// token from a service account. The ingress verification token is optional,
/// but verification fails closed when it is absent. Both credentials use
/// [`Zeroizing`] storage and are redacted from [`Debug`] output.
#[derive(Clone)]
pub struct GoogleChatConfig {
    /// Validated API base URL without a trailing slash.
    api_base: String,
    /// Chat API bearer credential.
    bearer_token: Zeroizing<String>,
    /// Optional callback verification credential.
    webhook_token: Option<Zeroizing<String>>,
    /// Whether private/loopback destinations are allowed (tests only).
    allow_private: bool,
}

impl GoogleChatConfig {
    /// Construct a configuration with the default Chat API base.
    pub fn new(bearer_token: impl AsRef<str>) -> HermesResult<Self> {
        Self::new_with_private_access(DEFAULT_GOOGLE_CHAT_API_BASE, bearer_token, false)
    }

    /// Construct a configuration with an ingress verification token.
    pub fn new_with_webhook_token(
        bearer_token: impl AsRef<str>,
        webhook_token: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::new(bearer_token)?.with_webhook_token(webhook_token)
    }

    /// Construct a configuration with an explicit private-target policy.
    pub fn new_with_private_access(
        api_base: impl Into<String>,
        bearer_token: impl AsRef<str>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let api_base = normalize_api_base(&api_base.into(), allow_private)?;
        let bearer_token = Zeroizing::new(validate_header_secret(
            "google chat bearer token",
            bearer_token.as_ref(),
        )?);
        Ok(Self {
            api_base,
            bearer_token,
            webhook_token: None,
            allow_private,
        })
    }

    /// Construct a configuration without a static bearer credential.
    ///
    /// The resulting configuration can only send through
    /// [`GoogleChatAdapter::from_service_account`], which draws every
    /// outbound bearer token from a service account;
    /// [`GoogleChatAdapter::new`] still rejects it, because a static token
    /// remains required whenever no service account is attached.
    pub fn new_service_account_only(api_base: impl Into<String>) -> HermesResult<Self> {
        Self::new_service_account_only_with_private_access(api_base, false)
    }

    /// Construct a service-account-only configuration with an explicit
    /// private-target policy.
    pub fn new_service_account_only_with_private_access(
        api_base: impl Into<String>,
        allow_private: bool,
    ) -> HermesResult<Self> {
        Ok(Self {
            api_base: normalize_api_base(&api_base.into(), allow_private)?,
            bearer_token: Zeroizing::new(String::new()),
            webhook_token: None,
            allow_private,
        })
    }

    /// Attach or replace the API bearer credential.
    pub fn with_bearer_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        self.bearer_token = Zeroizing::new(validate_header_secret(
            "google chat bearer token",
            token.as_ref(),
        )?);
        Ok(self)
    }

    /// Attach or replace the callback verification token.
    pub fn with_webhook_token(mut self, token: impl AsRef<str>) -> HermesResult<Self> {
        validate_identity_field(
            "google chat webhook token",
            token.as_ref(),
            MAX_SECRET_CHARS,
        )?;
        self.webhook_token = Some(Zeroizing::new(token.as_ref().trim().to_owned()));
        Ok(self)
    }

    /// Replace the API base URL, preserving the current private-target policy.
    pub fn with_api_base(mut self, api_base: impl AsRef<str>) -> HermesResult<Self> {
        self.api_base = normalize_api_base(api_base.as_ref(), self.allow_private)?;
        Ok(self)
    }

    /// Set whether private/loopback destinations are allowed.
    ///
    /// Adapter construction and every send re-validate the base URL, so
    /// clearing the flag fails closed.
    #[must_use]
    pub fn with_private_access(mut self, allow_private: bool) -> Self {
        self.allow_private = allow_private;
        self
    }

    /// Validated API base URL.
    pub fn api_base(&self) -> &str {
        &self.api_base
    }

    /// Whether a callback verification token is configured.
    pub fn has_webhook_token(&self) -> bool {
        self.webhook_token.is_some()
    }

    /// Register credentials for exact-match redaction without exposing their values.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        if !self.bearer_token.is_empty() {
            scope.set("GOOGLE_CHAT_BEARER_TOKEN", self.bearer_token.as_str())?;
        }
        if let Some(token) = self.webhook_token.as_ref() {
            scope.set("GOOGLE_CHAT_WEBHOOK_TOKEN", token.as_str())?;
        }
        Ok(())
    }

    /// Whether private/loopback destinations are allowed.
    pub fn allows_private_targets(&self) -> bool {
        self.allow_private
    }
}

impl fmt::Debug for GoogleChatConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleChatConfig")
            .field("api_base", &scrub_url_for_debug(&self.api_base))
            .field("bearer_token", &"[REDACTED]")
            .field(
                "webhook_token",
                &self.webhook_token.as_ref().map(|_| "[REDACTED]"),
            )
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Normalize and SSRF-validate the Google Chat API base URL.
fn normalize_api_base(raw: &str, allow_private: bool) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "google chat API base URL must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "google chat API base URL must not contain control characters".to_owned(),
        ));
    }
    let url = SsrfPolicy::validate_url(trimmed, allow_private)
        .map_err(|error| sanitize_url_error(error, trimmed))?;
    if url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "google chat API base URL must not contain a query or fragment".to_owned(),
        ));
    }
    let google_pinned = url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("chat.googleapis.com"),
        _ => false,
    });
    let strict_loopback = uses_strict_loopback_host(trimmed, &url);
    if allow_private && !google_pinned && !strict_loopback {
        return Err(HermesError::Security(
            "google chat API base private access requires literal 127.0.0.1 or ::1".to_owned(),
        ));
    }
    let valid_scheme =
        url.scheme() == "https" || (allow_private && strict_loopback && url.scheme() == "http");
    if !valid_scheme {
        return Err(HermesError::Validation(
            "google chat API base URL must use HTTPS (or literal-loopback HTTP when private access is allowed)"
                .to_owned(),
        ));
    }
    Ok(trimmed.trim_end_matches('/').to_owned())
}

/// Validate a non-empty, bounded, header-safe bearer credential.
fn validate_header_secret(kind: &str, raw: &str) -> HermesResult<String> {
    validate_identity_field(kind, raw, MAX_SECRET_CHARS)?;
    let trimmed = raw.trim();
    let header = Zeroizing::new(format!("Bearer {trimmed}"));
    let valid_header = HeaderValue::from_str(header.as_str()).is_ok();
    drop(header);
    if !valid_header {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only valid HTTP header characters"
        )));
    }
    Ok(trimmed.to_owned())
}

/// Validate one resource-id segment.
fn validate_resource_id<'a>(kind: &str, raw: &'a str) -> HermesResult<&'a str> {
    if raw.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if raw.len() > GOOGLE_CHAT_MAX_RESOURCE_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {GOOGLE_CHAT_MAX_RESOURCE_ID_BYTES} bytes"
        )));
    }
    if !raw
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(HermesError::Validation(format!(
            "{kind} must contain only ASCII letters, digits, '-', '_'"
        )));
    }
    Ok(raw)
}

/// Validate a `spaces/<id>` resource name.
pub fn validate_google_chat_space_name(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_RESOURCE_NAME_BYTES {
        return Err(HermesError::Validation(
            "google chat space name must be non-empty and bounded".to_owned(),
        ));
    }
    let mut parts = trimmed.split('/');
    let Some(collection) = parts.next() else {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    };
    let Some(space_id) = parts.next() else {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    };
    if collection != "spaces" || parts.next().is_some() {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    }
    validate_resource_id("google chat space id", space_id)?;
    Ok(trimmed)
}

/// Validate a `spaces/<id>/threads/<id>` resource name.
pub fn validate_google_chat_thread_name(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > MAX_RESOURCE_NAME_BYTES {
        return Err(HermesError::Validation(
            "google chat thread name must be non-empty and bounded".to_owned(),
        ));
    }
    let mut parts = trimmed.split('/');
    let collection = parts.next();
    let space_id = parts.next();
    let thread_collection = parts.next();
    let thread_id = parts.next();
    if collection != Some("spaces")
        || thread_collection != Some("threads")
        || parts.next().is_some()
    {
        return Err(HermesError::Validation(
            "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
        ));
    }
    let Some(space_id) = space_id else {
        return Err(HermesError::Validation(
            "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
        ));
    };
    let Some(thread_id) = thread_id else {
        return Err(HermesError::Validation(
            "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
        ));
    };
    validate_resource_id("google chat space id", space_id)?;
    validate_resource_id("google chat thread id", thread_id)?;
    Ok(trimmed)
}

/// Return the space portion of a validated thread resource name.
fn thread_space_name(thread_name: &str) -> HermesResult<&str> {
    let validated = validate_google_chat_thread_name(thread_name)?;
    validated.split_once("/threads/").map_or_else(
        || {
            Err(HermesError::Validation(
                "google chat thread name must match 'spaces/<id>/threads/<id>'".to_owned(),
            ))
        },
        |(space, _)| Ok(space),
    )
}

/// Google Chat API v1 adapter implementing [`PlatformAdapter`].
#[derive(Clone)]
pub struct GoogleChatAdapter {
    /// Validated configuration.
    config: GoogleChatConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Optional service-account token source for outbound requests.
    service_account: Option<GoogleChatServiceAccountAuth>,
}

impl GoogleChatAdapter {
    /// Construct an adapter from validated configuration and pairing material.
    pub fn new(mut config: GoogleChatConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        config.bearer_token = Zeroizing::new(validate_header_secret(
            "google chat bearer token",
            config.bearer_token.as_str(),
        )?);
        if let Some(token) = config.webhook_token.as_ref() {
            validate_identity_field(
                "google chat webhook token",
                token.as_str(),
                MAX_SECRET_CHARS,
            )?;
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            service_account: None,
        })
    }

    /// Construct an adapter whose outbound bearer tokens come from a service
    /// account while a static bearer credential is also configured.
    ///
    /// Static bearer behavior remains available through [`GoogleChatAdapter::new`].
    pub fn with_service_account(
        config: GoogleChatConfig,
        service_account: GoogleChatServiceAccountConfig,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        let service_account = GoogleChatServiceAccountAuth::new(service_account)?;
        let mut adapter = Self::new(config, pairing)?;
        adapter.service_account = Some(service_account);
        Ok(adapter)
    }

    /// Construct an adapter whose outbound bearer tokens come from a service
    /// account, without a static bearer credential.
    ///
    /// Unlike [`GoogleChatAdapter::new`] and
    /// [`GoogleChatAdapter::with_service_account`], the configuration must
    /// carry an empty static bearer token, because every authenticated
    /// request draws its credential from the service account. Conflicting
    /// static and service-account credentials fail closed.
    pub fn from_service_account(
        mut config: GoogleChatConfig,
        service_account: GoogleChatServiceAccountConfig,
        pairing: impl IntoPairingGate,
    ) -> HermesResult<Self> {
        if !config.bearer_token.as_str().trim().is_empty() {
            return Err(HermesError::Config(
                "GOOGLE_CHAT_BEARER_TOKEN cannot be combined with service-account authentication"
                    .to_owned(),
            ));
        }
        let service_account = GoogleChatServiceAccountAuth::new(service_account)?;
        config.api_base = normalize_api_base(&config.api_base, config.allow_private)?;
        if let Some(token) = config.webhook_token.as_ref() {
            validate_identity_field(
                "google chat webhook token",
                token.as_str(),
                MAX_SECRET_CHARS,
            )?;
        }
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            service_account: Some(service_account),
        })
    }

    /// Validated adapter configuration.
    pub fn config(&self) -> &GoogleChatConfig {
        &self.config
    }

    /// Verify a callback credential in constant time.
    ///
    /// A `Bearer ` prefix is accepted for convenience. An absent configured
    /// token, an empty value, or any mismatch returns `false`.
    pub fn verify_webhook_token(&self, supplied: &str) -> bool {
        let Some(expected) = self.config.webhook_token.as_ref() else {
            return false;
        };
        let supplied = supplied.trim();
        let supplied = supplied
            .strip_prefix("Bearer ")
            .or_else(|| supplied.strip_prefix("bearer "))
            .unwrap_or(supplied);
        !expected.as_str().is_empty()
            && !supplied.is_empty()
            && Redactor::constant_time_eq(supplied.as_bytes(), expected.as_str().as_bytes())
    }

    /// Alias for [`GoogleChatAdapter::verify_webhook_token`].
    pub fn verify_webhook_authorization(&self, supplied: &str) -> bool {
        self.verify_webhook_token(supplied)
    }

    /// Alias for [`GoogleChatAdapter::verify_webhook_token`].
    pub fn verify_webhook(&self, supplied: &str) -> bool {
        self.verify_webhook_token(supplied)
    }

    /// Parse native Chat callbacks and Workspace Add-on message payloads.
    ///
    /// Only `MESSAGE` events with a nonempty text body, a valid space resource
    /// name, and a human sender are returned. Bot senders, malformed resource
    /// names, non-message events, and attachment-only messages are skipped.
    pub fn parse_webhook_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        let mut messages = Vec::new();
        let Some((message, space)) = google_message_and_space(payload) else {
            return Ok(messages);
        };
        let Some(space) = space else {
            return Ok(messages);
        };
        if payload.get("type").and_then(Value::as_str) != Some("MESSAGE")
            && payload.pointer("/chat/messagePayload").is_none()
            && payload.get("type").is_some()
        {
            return Ok(messages);
        }
        let Some(sender) = message.get("sender").filter(|value| value.is_object()) else {
            return Ok(messages);
        };
        if sender.get("type").and_then(Value::as_str) == Some("BOT") {
            return Ok(messages);
        }
        let Some(space_name) = space.get("name").and_then(Value::as_str) else {
            return Ok(messages);
        };
        let Ok(space_name) = validate_google_chat_space_name(space_name) else {
            return Ok(messages);
        };
        if let Some(thread_name) = message.pointer("/thread/name").and_then(Value::as_str)
            && validate_google_chat_thread_name(thread_name).is_err()
        {
            return Ok(messages);
        }
        let email = sender
            .get("email")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty())
            .map(str::to_ascii_lowercase);
        let resource_name = sender
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|value| !value.is_empty());
        let Some(sender_id) = email.as_deref().or(resource_name) else {
            return Ok(messages);
        };
        if validate_identity_field("google chat sender", sender_id, MAX_SENDER_CHARS).is_err() {
            return Ok(messages);
        }
        let text = inbound_text(message);
        if text.is_empty() {
            return Ok(messages);
        }
        messages.push(InboundMessage {
            platform: GOOGLE_CHAT_PLATFORM.to_owned(),
            channel_id: space_name.to_owned(),
            sender_id: sender_id.to_owned(),
            text,
            timestamp: google_chat_timestamp(message.get("createTime")),
        });
        Ok(messages)
    }

    /// Alias for [`GoogleChatAdapter::parse_webhook_events`].
    pub fn parse_inbound_events(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`GoogleChatAdapter::parse_webhook_events`].
    pub fn parse_webhook_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Alias for [`GoogleChatAdapter::parse_webhook_events`].
    pub fn parse_inbound_messages(&self, payload: &Value) -> HermesResult<Vec<InboundMessage>> {
        self.parse_webhook_events(payload)
    }

    /// Authorize an inbound Google Chat message through the pairing gate.
    pub fn authorize_inbound(&self, msg: &InboundMessage) -> HermesResult<()> {
        if !msg.platform.eq_ignore_ascii_case(GOOGLE_CHAT_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{GOOGLE_CHAT_PLATFORM}', got '{}'",
                msg.platform
            )));
        }
        self.auth.authorize(GOOGLE_CHAT_PLATFORM, &msg.sender_id)
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.auth.is_authorized(GOOGLE_CHAT_PLATFORM, sender_id)
    }

    /// Authorize a sender or return a security refusal.
    pub fn authorize(&self, sender_id: &str) -> HermesResult<()> {
        self.auth.authorize(GOOGLE_CHAT_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for `sender_id`.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(GOOGLE_CHAT_PLATFORM, sender_id, code)
    }

    /// Send text to a validated `spaces/<id>` resource.
    ///
    /// Long bodies are split at [`GOOGLE_CHAT_MAX_MESSAGE_CHARS`] characters
    /// (at most 32 chunks). When `thread_name` is present it must belong to the
    /// same space; every chunk carries `thread.name` and the required reply
    /// fallback query option.
    pub async fn send_message(
        &self,
        space_name: &str,
        text: &str,
        thread_name: Option<&str>,
    ) -> HermesResult<()> {
        let space_name = validate_google_chat_space_name(space_name)?;
        let thread_name = thread_name
            .map(validate_google_chat_thread_name)
            .transpose()?;
        if let Some(thread_name) = thread_name
            && thread_space_name(thread_name)? != space_name
        {
            return Err(HermesError::Validation(
                "google chat thread name must belong to the target space".to_owned(),
            ));
        }
        let base = normalize_api_base(&self.config.api_base, self.config.allow_private)?;
        if text.len() > MAX_OUTBOUND_BYTES {
            return Err(HermesError::Validation(format!(
                "google chat outbound text must be at most {MAX_OUTBOUND_BYTES} bytes"
            )));
        }
        if text.trim().is_empty() {
            return Ok(());
        }
        let chunks = chunk_platform_text(text, GOOGLE_CHAT_MAX_MESSAGE_CHARS);
        if chunks.len() > MAX_OUTBOUND_CHUNKS {
            return Err(HermesError::Validation(format!(
                "google chat outbound text must be at most {MAX_OUTBOUND_CHUNKS} chunks"
            )));
        }
        if chunks.is_empty() {
            return Ok(());
        }
        let access_token = if let Some(service_account) = self.service_account.as_ref() {
            service_account.access_token().await?
        } else {
            Zeroizing::new(validate_header_secret(
                "google chat bearer token",
                self.config.bearer_token.as_str(),
            )?)
        };
        let endpoint = build_messages_url(&base, space_name, thread_name)?;
        let (url, addrs) =
            resolve_and_validate(endpoint.as_str(), self.config.allow_private).await?;
        let client = pinned_http_client(url.domain(), &addrs)?;
        for chunk in &chunks {
            let payload = if let Some(thread_name) = thread_name {
                serde_json::json!({
                    "text": chunk.as_str(),
                    "thread": { "name": thread_name },
                })
            } else {
                serde_json::json!({ "text": chunk.as_str() })
            };
            post_chat_message(
                &client,
                url.as_str(),
                &payload,
                access_token.as_str(),
                self.service_account.as_ref(),
            )
            .await?;
        }
        Ok(())
    }

    /// Alias for [`GoogleChatAdapter::send_message`] without a thread target.
    pub async fn send_text(&self, space_name: &str, text: &str) -> HermesResult<()> {
        self.send_message(space_name, text, None).await
    }
}

impl fmt::Debug for GoogleChatAdapter {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GoogleChatAdapter")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .field("service_account", &self.service_account)
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl PlatformAdapter for GoogleChatAdapter {
    fn platform(&self) -> &str {
        GOOGLE_CHAT_PLATFORM
    }

    async fn send(&self, msg: OutboundMessage) -> HermesResult<()> {
        validate_outbound(&msg, GOOGLE_CHAT_PLATFORM)?;
        validate_google_chat_space_name(&msg.channel_id)?;
        self.send_message(&msg.channel_id, &msg.text, None).await
    }
}

/// Extract a native or Workspace Add-on message and its optional space object.
fn google_message_and_space(payload: &Value) -> Option<(&Value, Option<&Value>)> {
    if let Some(wrapper) = payload.pointer("/chat/messagePayload") {
        let message = wrapper.get("message")?;
        let space = wrapper.get("space").or_else(|| message.get("space"));
        return Some((message, space));
    }
    let message = payload.get("message")?;
    let space = payload.get("space").or_else(|| message.get("space"));
    Some((message, space))
}

/// Send one authenticated Chat message POST.
async fn send_chat_message_post(
    client: &reqwest::Client,
    url: &str,
    payload: &Value,
    bearer_token: &str,
) -> HermesResult<reqwest::Response> {
    client
        .post(url)
        .bearer_auth(bearer_token)
        .json(payload)
        .send()
        .await
        .map_err(|error| {
            HermesError::Provider(format!(
                "google chat messages POST transport failure: {}",
                scrub_error_preview(&error.without_url().to_string(), bearer_token)
            ))
        })
}

/// POST one Chat message body with a bearer token.
///
/// When a service account supplies the token and the endpoint answers the
/// request with HTTP 401 or 403, the cached token is invalidated, one fresh
/// token is fetched, and the request is retried exactly once; the retry is
/// never itself retried, so a persistent challenge surfaces as an error.
async fn post_chat_message(
    client: &reqwest::Client,
    url: &str,
    payload: &Value,
    bearer_token: &str,
    service_account: Option<&GoogleChatServiceAccountAuth>,
) -> HermesResult<()> {
    let response = send_chat_message_post(client, url, payload, bearer_token).await?;
    let status = response.status();
    if status.is_success() {
        return Ok(());
    }
    if matches!(status.as_u16(), 401 | 403)
        && let Some(service_account) = service_account
    {
        // Drain the challenge body into zeroized storage, replace the cached
        // token, and retry the request exactly once with the fresh credential.
        let _challenge =
            Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
        service_account.invalidate_cached_token().await;
        let fresh = service_account.access_token().await?;
        let response = send_chat_message_post(client, url, payload, fresh.as_str()).await?;
        let status = response.status();
        if status.is_success() {
            return Ok(());
        }
        let body = Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
        let preview = scrub_error_preview(body.as_str(), fresh.as_str());
        return Err(HermesError::Provider(format!(
            "google chat messages POST returned HTTP {status}: {preview}"
        )));
    }
    let body = Zeroizing::new(read_error_body_bounded(response, MAX_ERROR_BODY_BYTES).await);
    let preview = scrub_error_preview(body.as_str(), bearer_token);
    Err(HermesError::Provider(format!(
        "google chat messages POST returned HTTP {status}: {preview}"
    )))
}

/// Build the `v1/spaces/{space}/messages` endpoint below a validated base.
fn build_messages_url(
    api_base: &str,
    space_name: &str,
    thread_name: Option<&str>,
) -> HermesResult<Url> {
    let space_name = validate_google_chat_space_name(space_name)?;
    let Some(space_id) = space_name.strip_prefix("spaces/") else {
        return Err(HermesError::Validation(
            "google chat space name must match 'spaces/<id>'".to_owned(),
        ));
    };
    let Ok(mut url) = Url::parse(api_base) else {
        return Err(HermesError::Validation(
            "google chat API base URL is invalid".to_owned(),
        ));
    };
    let Ok(mut segments) = url.path_segments_mut() else {
        return Err(HermesError::Validation(
            "google chat API base URL cannot be a base".to_owned(),
        ));
    };
    segments
        .pop_if_empty()
        .extend(["v1", "spaces", space_id, "messages"]);
    drop(segments);
    if thread_name.is_some() {
        url.query_pairs_mut()
            .append_pair("messageReplyOption", THREAD_REPLY_OPTION);
    }
    Ok(url)
}

/// Parse a Chat `createTime` timestamp.
fn google_chat_timestamp(raw: Option<&Value>) -> OffsetDateTime {
    raw.and_then(Value::as_str)
        .and_then(|value| OffsetDateTime::parse(value, &Rfc3339).ok())
        .unwrap_or_else(OffsetDateTime::now_utc)
}

/// Parse one authenticated native callback for gateway dispatch.
///
/// Native IDs must be present and are scoped by space for replay protection.
/// Invalid timestamps, identities, resource names, and text are rejected.
///
/// # Errors
/// Returns `TooManyItems` if an unsupported batch exceeds the inspection cap.
pub fn parse_gateway_webhook(payload: &Value) -> crate::webhook::WebhookParseResult {
    if payload
        .as_array()
        .is_some_and(|items| items.len() > crate::webhook::MAX_WEBHOOK_INSPECTED_ITEMS)
    {
        return Err(crate::webhook::WebhookParseError::TooManyItems);
    }
    Ok(parse_gateway_message(payload).into_iter().collect())
}

fn parse_gateway_message(payload: &Value) -> Option<crate::webhook::InboundWebhook> {
    let (message, space) = google_message_and_space(payload)?;
    if (payload.get("type").and_then(Value::as_str) != Some("MESSAGE")
        && payload.pointer("/chat/messagePayload").is_none()
        && payload.get("type").is_some())
        || message.pointer("/sender/type").and_then(Value::as_str) == Some("BOT")
    {
        return None;
    }
    let space_name = validate_google_chat_space_name(space?.get("name")?.as_str()?).ok()?;
    if let Some(thread_name) = message.pointer("/thread/name").and_then(Value::as_str) {
        validate_google_chat_thread_name(thread_name).ok()?;
    }
    let sender = message.get("sender")?;
    let email = sender
        .get("email")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(str::to_ascii_lowercase);
    let sender_id = email.as_deref().or_else(|| sender.get("name")?.as_str())?;
    validate_identity_field("google chat sender", sender_id, MAX_SENDER_CHARS).ok()?;
    let _bounded_text = ["argumentText", "text"]
        .iter()
        .find_map(|key| crate::webhook::bounded_text(message.get(*key)))?;
    let text = inbound_text(message);
    if text.is_empty() {
        return None;
    }
    let created = OffsetDateTime::parse(message.get("createTime")?.as_str()?, &Rfc3339).ok()?;
    let timestamp = OffsetDateTime::from_unix_timestamp(created.unix_timestamp()).ok()?;
    let event_id = crate::webhook::scoped_event_id(space_name, message.get("name"))?;
    let chat_type = if space?.get("type").and_then(Value::as_str) == Some("DIRECT_MESSAGE") {
        "dm"
    } else {
        "group"
    };
    Some(crate::webhook::InboundWebhook {
        sender_id: Some(sender_id.to_owned()),
        channel_id: Some(space_name.to_owned()),
        chat_type: Some(chat_type.to_owned()),
        reported_chat_type: crate::webhook::reported_chat_type(Some(chat_type)),
        event_id: Some(event_id),
        text,
        timestamp,
    })
}

/// Restore labelled links that Google Chat omits from a message's plain text.
///
/// Chat keeps the URL only in `formattedText`, whose `<https://host|label>`
/// annotations are matched to label occurrences by position. If mention
/// stripping makes the plain and formatted occurrence counts differ, the link
/// is appended instead of being attached to an ordinary word. All offsets are
/// UTF-8 byte offsets, so overlapping labels and non-ASCII text cannot corrupt
/// neighbouring text. Only HTTP(S) URLs without control characters survive;
/// every other scheme is dropped fail-closed.
#[must_use]
pub fn restore_link_urls(text: &str, formatted: Option<&str>) -> String {
    let Some(formatted) = formatted else {
        return text.to_owned();
    };
    let mut rendered = String::with_capacity(formatted.len());
    let mut found = Vec::new();
    let mut cursor = 0;
    while let Some(relative_start) = formatted[cursor..].find('<') {
        let start = cursor + relative_start;
        rendered.push_str(&formatted[cursor..start]);
        let Some(relative_end) = formatted[start..].find('>') else {
            rendered.push_str(&formatted[start..]);
            cursor = formatted.len();
            break;
        };
        let end = start + relative_end + 1;
        let markup = &formatted[start..end];
        let body = &formatted[start + 1..end - 1];
        if body.starts_with("users/") && !body.chars().any(char::is_whitespace) {
            cursor = end;
            continue;
        }
        let link = body.split_once('|').and_then(|(url, label)| {
            (!label.is_empty() && safe_inbound_link_url(url)).then_some((url, label))
        });
        if let Some((url, label)) = link {
            if label != url {
                found.push((rendered.len(), label.to_owned(), url.to_owned()));
            }
            rendered.push_str(label);
        } else {
            rendered.push_str(markup);
        }
        cursor = end;
    }
    if cursor < formatted.len() {
        rendered.push_str(&formatted[cursor..]);
    }

    let mut placed = Vec::new();
    let mut unplaced = Vec::new();
    let mut first_free = 0;
    for (offset, label, url) in found {
        let formatted_spots = overlapping_occurrences(&rendered, &label);
        let plain_spots = overlapping_occurrences(text, &label);
        let position = formatted_spots
            .iter()
            .position(|candidate| *candidate == offset)
            .and_then(|index| {
                (formatted_spots.len() == plain_spots.len()).then(|| plain_spots[index])
            });
        if let Some(at) = position.filter(|at| *at >= first_free) {
            first_free = at + label.len();
            placed.push((at, label, url));
        } else {
            unplaced.push(format!("[{label}]({url})"));
        }
    }

    let mut restored = text.to_owned();
    for (at, label, url) in placed.into_iter().rev() {
        restored.replace_range(at..at + label.len(), &format!("[{label}]({url})"));
    }
    if unplaced.is_empty() {
        restored
    } else {
        format!("{restored}\n{}", unplaced.join(" "))
            .trim()
            .to_owned()
    }
}

fn safe_inbound_link_url(raw: &str) -> bool {
    if raw.is_empty() || raw.chars().any(char::is_control) {
        return false;
    }
    Url::parse(raw).is_ok_and(|url| matches!(url.scheme(), "http" | "https"))
}

fn overlapping_occurrences(text: &str, needle: &str) -> Vec<usize> {
    if needle.is_empty() {
        return Vec::new();
    }
    let mut spots = Vec::new();
    let mut start = 0;
    while start + needle.len() <= text.len() {
        let Some(relative) = text[start..].find(needle) else {
            break;
        };
        let at = start + relative;
        spots.push(at);
        let character_len = text[at..].chars().next().map_or(1, char::len_utf8);
        start = at + character_len;
    }
    spots
}

fn message_has_slash_command(message: &Value) -> bool {
    message
        .get("slashCommand")
        .is_some_and(|value| match value {
            Value::Null | Value::Bool(false) => false,
            Value::String(text) => !text.is_empty(),
            Value::Array(items) => !items.is_empty(),
            Value::Object(fields) => !fields.is_empty(),
            Value::Bool(true) | Value::Number(_) => true,
        })
}

fn looks_like_slash_command(text: &str) -> bool {
    let Some(first) = text.split_whitespace().next() else {
        return false;
    };
    first.starts_with('/')
        && !first[1..]
            .split('@')
            .next()
            .is_some_and(|name| name.contains('/'))
}

/// Read inbound text and restore links in one place, leaving slash-command
/// arguments exactly as Chat delivered them.
#[must_use]
pub fn inbound_text(message: &Value) -> String {
    let text = message
        .get("argumentText")
        .and_then(Value::as_str)
        .filter(|value| !value.is_empty())
        .or_else(|| message.get("text").and_then(Value::as_str))
        .unwrap_or_default()
        .trim();
    if message_has_slash_command(message) || looks_like_slash_command(text) {
        text.to_owned()
    } else {
        restore_link_urls(text, message.get("formattedText").and_then(Value::as_str))
    }
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::{Arc, Mutex, MutexGuard};

    use axum::Router;
    use axum::body::Bytes;
    use axum::http::{StatusCode, Uri};
    use axum::routing::post;
    use serde_json::Value;
    use tokio::net::TcpListener;

    use super::*;
    use crate::testutil::MockServer;

    /// Lock a shared mock log, recovering from lock poisoning.
    fn lock_log<T>(lock: &Mutex<T>) -> MutexGuard<'_, T> {
        match lock.lock() {
            Ok(guard) => guard,
            Err(poisoned) => poisoned.into_inner(),
        }
    }

    /// Build a synthetic credential without a production-shaped literal.
    fn test_secret(label: &str) -> String {
        let mut value = String::from("test");
        value.push('-');
        value.push_str(label);
        value.push('-');
        value.push_str("placeholder");
        value
    }

    struct TestRsaKey {
        pem: String,
        public_key_der: Vec<u8>,
        encoded_key_body: String,
    }

    fn der_element(tag: u8, content: &[u8]) -> Vec<u8> {
        let mut length = Vec::new();
        if content.len() < 128 {
            length.push(u8::try_from(content.len()).unwrap_or(0));
        } else {
            let encoded = content.len().to_be_bytes();
            let first = encoded
                .iter()
                .position(|byte| *byte != 0)
                .unwrap_or(encoded.len() - 1);
            let count = encoded.len() - first;
            length.push(0x80 | u8::try_from(count).unwrap_or(1));
            length.extend_from_slice(&encoded[first..]);
        }
        let mut element = vec![tag];
        element.extend(length);
        element.extend(content);
        element
    }

    fn der_integer(content: &[u8]) -> Vec<u8> {
        let mut positive = if content.is_empty() {
            vec![0]
        } else {
            content.to_vec()
        };
        if positive.first().is_some_and(|byte| *byte & 0x80 != 0) {
            positive.insert(0, 0);
        }
        der_element(0x02, &positive)
    }

    const TEST_RSA_PARAMETERS: [&str; 8] = [
        concat!(
            "ofgWCuLjybRlzo0tZWJjNiuSfb4p4fAkd_wWJcyQoTbji9k0l8W26mPddx",
            "HmfHQp-Vaw-4qPCJrcS2mJPMEzP1Pt0Bm4d4QlL-yRT-SFd2lZS-pCgNMs",
            "D1W_YpRPEwOWvG6b32690r2jZ47soMZo9wGzjb_7OMg0LOL-bSf63kpaSH",
            "SXndS5z5rexMdbBYUsLA9e-KXBdQOS-UTo7WTBEMa2R2CapHg665xsmtdV",
            "MTBQY4uDZlxvb3qCo5ZwKh9kG4LT6_I5IhlJH7aGhyxXFvUK-DWNmoudF8",
            "NAco9_h9iaGNj8q2ethFkMLs91kzk2PAcDTW9gb54h4FRWyuXpoQ"
        ),
        "AQAB",
        concat!(
            "Eq5xpGnNCivDflJsRQBXHx1hdR1k6Ulwe2JZD50LpXyWPEAeP88vLNO97I",
            "jlA7_GQ5sLKMgvfTeXZx9SE-7YwVol2NXOoAJe46sui395IW_GO-pWJ1O0",
            "BkTGoVEn2bKVRUCgu-GjBVaYLU6f3l9kJfFNS3E0QbVdxzubSu3Mkqzjkn",
            "439X0M_V51gfpRLI9JYanrC4D4qAdGcopV_0ZHHzQlBjudU2QvXt4ehNYT",
            "CBr6XCLQUShb1juUO1ZdiYoFaFQT5Tw8bGUl_x_jTj3ccPDVZFD9pIuhLh",
            "BOneufuBiB4cS98l2SR_RQyGWSeWjnczT0QU91p1DhOVRuOopznQ"
        ),
        concat!(
            "4BzEEOtIpmVdVEZNCqS7baC4crd0pqnRH_5IB3jw3bcxGn6QLvnEtfdUdi",
            "YrqBdss1l58BQ3KhooKeQTa9AB0Hw_Py5PJdTJNPY8cQn7ouZ2KKDcmnPG",
            "BY5t7yLc1QlQ5xHdwW1VhvKn-nXqhJTBgIPgtldC-KDV5z-y2XDwGUc"
        ),
        concat!(
            "uQPEfgmVtjL0Uyyx88GZFF1fOunH3-7cepKmtH4pxhtCoHqpWmT8YAmZxa",
            "ewHgHAjLYsp1ZSe7zFYHj7C6ul7TjeLQeZD_YwD66t62wDmpe_HlB-TnBA",
            "-njbglfIsRLtXlnDzQkv5dTltRJ11BKBBypeeF6689rjcJIDEz9RWdc"
        ),
        concat!(
            "BwKfV3Akq5_MFZDFZCnW-wzl-CCo83WoZvnLQwCTeDv8uzluRSnm71I3Q",
            "CLdhrqE2e9YkxvuxdBfpT_PI7Yz-FOKnu1R6HsJeDCjn12Sk3vmAktV2zb",
            "34MCdy7cpdTh_YVr7tss2u6vneTwrA86rZtu5Mbr1C1XsmvkxHQAdYo0"
        ),
        concat!(
            "h_96-mK1R_7glhsum81dZxjTnYynPbZpHziZjeeHcXYsXaaMwkOlODsWa",
            "7I9xXDoRwbKgB719rrmI2oKr6N3Do9U0ajaHF-NKJnwgjMd2w9cjz3_-ky",
            "NlxAr2v4IKhGNpmM5iIgOS1VZnOZ68m6_pbLBSp3nssTdlqvd0tIiTHU"
        ),
        concat!(
            "IYd7DHOhrWvxkwPQsRM2tOgrjbcrfvtQJipd-DlcxyVuuM9sQLdgjVk2o",
            "y26F0EmpScGLq2MowX7fhd_QJQ3ydy5cY7YIBi87w93IKLEdfnbJtoOPLU",
            "W0ITrJReOgo1cq9SbsxYawBgfp_gh6A5603k2-ZQwVK0JKSHuLFkuQ3U"
        ),
    ];

    /// Wrap eight big-endian RSA integers in a PKCS#8 DER document.
    fn pkcs8_der(parameters: [&[u8]; 8]) -> Vec<u8> {
        let mut rsa_body = der_integer(&[0]);
        for parameter in parameters {
            rsa_body.extend(der_integer(parameter));
        }
        let rsa_private = der_element(0x30, &rsa_body);
        let algorithm = der_element(
            0x30,
            &[
                der_element(
                    0x06,
                    &[0x2a, 0x86, 0x48, 0x86, 0xf7, 0x0d, 0x01, 0x01, 0x01],
                ),
                der_element(0x05, &[]),
            ]
            .concat(),
        );
        der_element(
            0x30,
            &[
                der_integer(&[0]),
                algorithm,
                der_element(0x04, &rsa_private),
            ]
            .concat(),
        )
    }

    /// Render PKCS#8 DER as a PEM document.
    fn pkcs8_pem(der: &[u8]) -> String {
        let encoded_key_body = base64::engine::general_purpose::STANDARD.encode(der);
        let mut pem = ["-----BEGIN ", "PRIVATE KEY-----\n"].concat();
        for line in encoded_key_body.as_bytes().chunks(64) {
            pem.push_str(std::str::from_utf8(line).unwrap_or(""));
            pem.push('\n');
        }
        pem.push_str(&["-----END ", "PRIVATE KEY-----\n"].concat());
        pem
    }

    fn test_rsa_key() -> Result<TestRsaKey, Box<dyn std::error::Error>> {
        let mut decoded = Vec::new();
        for parameter in TEST_RSA_PARAMETERS {
            decoded.push(base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(parameter)?);
        }
        let parts: [Vec<u8>; 8] = decoded
            .try_into()
            .map_err(|_| "expected eight RSA parameters")?;
        let [modulus, exponent, private_exp, prime_p, prime_q, dp, dq, qi] = parts;
        let der = pkcs8_der([
            &modulus,
            &exponent,
            &private_exp,
            &prime_p,
            &prime_q,
            &dp,
            &dq,
            &qi,
        ]);
        let pem = pkcs8_pem(&der);
        let mut public_body = der_integer(&modulus);
        public_body.extend(der_integer(&exponent));
        Ok(TestRsaKey {
            pem,
            public_key_der: der_element(0x30, &public_body),
            encoded_key_body: base64::engine::general_purpose::STANDARD.encode(&der),
        })
    }

    fn service_account_config(
        token_uri: &str,
    ) -> Result<GoogleChatServiceAccountConfig, Box<dyn std::error::Error>> {
        Ok(GoogleChatServiceAccountConfig::new_with_private_access(
            ["chat-bot", "example.org"].join("@"),
            test_rsa_key()?.pem,
            true,
        )?
        .with_token_uri(token_uri)?
        .with_private_key_id("test-key-id")?)
    }

    /// Adapter with valid public defaults for parsing and pairing tests.
    fn default_adapter() -> Result<GoogleChatAdapter, Box<dyn std::error::Error>> {
        let config = GoogleChatConfig::new_with_webhook_token(
            test_secret("bearer"),
            test_secret("webhook"),
        )?;
        Ok(GoogleChatAdapter::new(config, test_secret("pairing"))?)
    }

    /// Loopback adapter wired to a local mock.
    fn loopback_adapter(
        server: &MockServer,
    ) -> Result<GoogleChatAdapter, Box<dyn std::error::Error>> {
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", server.address.port()),
            test_secret("bearer"),
            true,
        )?
        .with_webhook_token(test_secret("webhook"))?;
        Ok(GoogleChatAdapter::new(config, test_secret("pairing"))?)
    }

    /// Spawn a mock returning a fixed error body.
    async fn spawn_error_mock(
        status: StatusCode,
        body: &'static str,
    ) -> Result<SocketAddr, Box<dyn std::error::Error>> {
        let app = Router::new().route(
            "/{*path}",
            post(move |_uri: Uri| async move { (status, body) }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok(address)
    }

    /// One captured request including its query.
    #[derive(Debug, Clone)]
    struct CapturedPost {
        path: String,
        query: Option<String>,
        authorization: Option<String>,
        body: Value,
    }

    /// Spawn a mock that records paths, queries, authorization, and bodies.
    async fn spawn_capture_mock(
        status: StatusCode,
    ) -> Result<(SocketAddr, Arc<Mutex<Vec<CapturedPost>>>), Box<dyn std::error::Error>> {
        let captured: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_for_handler = captured.clone();
        let app = Router::new().route(
            "/{*path}",
            post(
                move |uri: Uri, headers: axum::http::HeaderMap, bytes: Bytes| {
                    let log = captured_for_handler.clone();
                    async move {
                        log.lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner)
                            .push(CapturedPost {
                                path: uri.path().to_owned(),
                                query: uri.query().map(str::to_owned),
                                authorization: headers
                                    .get("authorization")
                                    .and_then(|value| value.to_str().ok())
                                    .map(str::to_owned),
                                body: serde_json::from_slice::<Value>(&bytes)
                                    .unwrap_or(Value::Null),
                            });
                        (status, "{}")
                    }
                },
            ),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok((address, captured))
    }

    #[test]
    fn space_and_thread_names_accept_and_reject() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(
            validate_google_chat_space_name("spaces/AAAA_bb-12")?,
            "spaces/AAAA_bb-12"
        );
        assert_eq!(
            validate_google_chat_thread_name("spaces/AAAA/threads/BBBB-1")?,
            "spaces/AAAA/threads/BBBB-1"
        );
        for bad in [
            "",
            "spaces",
            "spaces/",
            "spaces//messages",
            "spaces/../admin",
            "spaces/a/b",
            "spaces/AAAA?x=1",
            "spaces/AAAA#fragment",
            "spaces/AAAA%2fBBBB",
            "spaces/AAAA BBB",
            "spaces/AAAA\nBBBB",
            "rooms/AAAA",
        ] {
            assert!(
                validate_google_chat_space_name(bad).is_err(),
                "space accepted: {bad:?}"
            );
        }
        for bad in [
            "",
            "spaces/AAAA",
            "spaces/AAAA/threads/",
            "spaces/AAAA/threads/BBBB/extra",
            "spaces/../threads/BBBB",
            "spaces/AAAA/threads/../BBBB",
            "spaces/AAAA/threads/BB%2FBB",
            "spaces/AAAA/threads/BB BB",
            "spaces/AAAA/threads/BB\nBB",
        ] {
            assert!(
                validate_google_chat_thread_name(bad).is_err(),
                "thread accepted: {bad:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn config_refuses_private_targets_and_control_characters()
    -> Result<(), Box<dyn std::error::Error>> {
        let userinfo_url = format!("https://{}", ["user:secret", "chat.example.org"].join("@"));
        for bad in [
            "",
            "   ",
            "http://chat.example.org",
            "http://127.0.0.1:8080",
            "https://10.0.0.5",
            "https://169.254.169.254",
            "ftp://chat.example.org",
            userinfo_url.as_str(),
            "https://chat.example.org?key=1",
            "https://chat.example.org#fragment",
        ] {
            assert!(
                GoogleChatConfig::new_with_private_access(bad, test_secret("bearer"), false)
                    .is_err(),
                "URL accepted: {bad}"
            );
        }
        let error = GoogleChatConfig::new_with_private_access(
            "https://chat.example.org/\u{1}path",
            test_secret("bearer"),
            false,
        )
        .err()
        .map_or_default(|error| error.to_string());
        assert!(error.contains("control characters"), "{error}");
        assert!(!error.contains("chat.example.org"), "{error}");

        let config = GoogleChatConfig::new_with_private_access(
            "http://127.0.0.1:8080/",
            test_secret("bearer"),
            true,
        )?;
        assert_eq!(config.api_base(), "http://127.0.0.1:8080");
        assert!(config.allows_private_targets());
        let adapter = GoogleChatAdapter::new(config.clone(), test_secret("pairing"))?;
        assert!(
            GoogleChatAdapter::new(
                adapter.config().clone().with_private_access(false),
                test_secret("pairing")
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn debug_output_redacts_credentials() -> Result<(), Box<dyn std::error::Error>> {
        let bearer = test_secret("bearer");
        let webhook = test_secret("webhook");
        let config = GoogleChatConfig::new_with_webhook_token(&bearer, &webhook)?;
        let rendered = format!("{config:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        assert!(
            rendered.contains(DEFAULT_GOOGLE_CHAT_API_BASE),
            "{rendered}"
        );

        let adapter = GoogleChatAdapter::new(config, test_secret("pairing"))?;
        let rendered = format!("{adapter:?}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(!rendered.contains(&webhook), "{rendered}");
        assert!(
            GoogleChatConfig::new("bad\r\ncredential").is_err(),
            "header-invalid bearer accepted"
        );
        assert!(
            GoogleChatConfig::new(test_secret("bearer"))?
                .with_webhook_token("bad\ncredential")
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn service_account_only_config_requires_from_service_account()
    -> Result<(), Box<dyn std::error::Error>> {
        // A service-account-only configuration has no static credential and
        // fails every adapter construction that would need one.
        let empty = GoogleChatConfig::new_service_account_only("https://chat.example.org")?;
        assert_eq!(empty.api_base(), "https://chat.example.org");
        assert!(
            GoogleChatAdapter::new(empty.clone(), test_secret("pairing")).is_err(),
            "empty static bearer accepted without a service account"
        );
        let key = test_rsa_key()?;
        assert!(
            GoogleChatAdapter::with_service_account(
                empty.clone(),
                GoogleChatServiceAccountConfig::new(
                    ["chat-bot", "example.org"].join("@"),
                    key.pem
                )?,
                test_secret("pairing"),
            )
            .is_err(),
            "empty static bearer accepted through with_service_account"
        );
        // An explicitly empty static bearer is still rejected by the plain
        // constructors that validate it.
        assert!(GoogleChatConfig::new("").is_err());
        Ok(())
    }

    #[test]
    fn service_account_token_uri_allows_only_google_origins()
    -> Result<(), Box<dyn std::error::Error>> {
        let key = test_rsa_key()?;
        let base = GoogleChatServiceAccountConfig::new(
            ["chat-bot", "example.org"].join("@"),
            key.pem.clone(),
        )?;
        // The documented Google origins are accepted outside test mode.
        assert!(
            base.clone()
                .with_token_uri("https://oauth2.googleapis.com/token")
                .is_ok()
        );
        assert!(
            base.clone()
                .with_token_uri("https://www.googleapis.com/token")
                .is_ok()
        );
        // Arbitrary third-party HTTPS hosts fail closed, so an untrusted
        // service-account document cannot exfiltrate signed assertions.
        for hostile in [
            "https://example.com/token",
            "https://tokens.example.net/token",
            "https://oauth2.googleapis.com.evil.example/token",
        ] {
            let Err(error) = base.clone().with_token_uri(hostile) else {
                panic!("hostile token URI accepted: {hostile}");
            };
            assert!(matches!(error, HermesError::Security(_)), "{error}");
        }
        // A plain HTTP exchange is rejected regardless of the host.
        assert!(
            base.with_token_uri("http://oauth2.googleapis.com/token")
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn service_account_debug_hides_token_uri_path() -> Result<(), Box<dyn std::error::Error>> {
        let key = test_rsa_key()?;
        let config = GoogleChatServiceAccountConfig::new_with_private_access(
            ["chat-bot", "example.org"].join("@"),
            key.pem,
            true,
        )?
        .with_token_uri("https://oauth2.googleapis.com/very-secret-path")?;
        for rendered in [
            format!("{config:?}"),
            format!("{:?}", GoogleChatServiceAccountAuth::new(config)?),
        ] {
            assert!(
                rendered.contains("https://oauth2.googleapis.com"),
                "{rendered}"
            );
            assert!(!rendered.contains("very-secret-path"), "{rendered}");
        }
        Ok(())
    }

    #[test]
    fn service_account_rejects_short_rsa_moduli() {
        // A tiny but internally consistent RSA key (a 12-bit modulus) is
        // rejected fail-closed: the signing key must be at least 2048 bits.
        let tiny_pem = pkcs8_pem(&pkcs8_der([
            &[0x0C, 0xA9], // n = 3233 = 61 * 53
            &[0x11],       // e = 17
            &[0x0A, 0xC1], // d = 2753
            &[0x3D],       // p = 61
            &[0x35],       // q = 53
            &[0x35],       // dP = 53
            &[0x31],       // dQ = 49
            &[0x26],       // qInv = 38
        ]));
        let error =
            GoogleChatServiceAccountConfig::new(["chat-bot", "example.org"].join("@"), &tiny_pem)
                .err()
                .map_or_default(|error| error.to_string());
        assert_ne!(error, String::new(), "short modulus accepted");
        assert!(
            error.contains("RSA key") || error.contains("PKCS#8"),
            "wrong rejection: {error}"
        );
        assert!(!error.contains(&tiny_pem), "{error}");
    }

    #[test]
    fn webhook_token_comparison_is_constant_time_and_fail_closed()
    -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        assert!(adapter.verify_webhook_token(&test_secret("webhook")));
        assert!(adapter.verify_webhook_token(&format!("Bearer {}", test_secret("webhook"))));
        assert!(!adapter.verify_webhook_token(&test_secret("different")));
        assert!(!adapter.verify_webhook_token(""));
        assert!(!adapter.verify_webhook_token("Bearer "));
        assert!(!adapter.verify_webhook_authorization("test"));

        let no_token = GoogleChatAdapter::new(
            GoogleChatConfig::new(test_secret("bearer"))?,
            test_secret("pairing"),
        )?;
        assert!(!no_token.verify_webhook_token(&test_secret("webhook")));
        Ok(())
    }

    #[test]
    fn register_redaction_covers_bearer_and_webhook_credentials()
    -> Result<(), Box<dyn std::error::Error>> {
        let config = GoogleChatConfig::new_with_webhook_token(
            test_secret("bearer"),
            test_secret("webhook"),
        )?;
        let mut scope = hermes_core::SecretScope::in_memory();
        config.register_redaction(&mut scope)?;
        let redacted = scope.redact(&format!(
            "{} {}",
            test_secret("bearer"),
            test_secret("webhook")
        ));
        assert!(!redacted.contains(&test_secret("bearer")), "{redacted}");
        assert!(!redacted.contains(&test_secret("webhook")), "{redacted}");

        let bare = GoogleChatConfig::new(test_secret("bearer"))?;
        let mut scope = hermes_core::SecretScope::in_memory();
        bare.register_redaction(&mut scope)?;
        assert!(scope.get("GOOGLE_CHAT_BEARER_TOKEN").is_some());
        assert!(scope.get("GOOGLE_CHAT_WEBHOOK_TOKEN").is_none());
        Ok(())
    }

    #[test]
    fn service_account_conflicts_fail_closed_without_erasing_bearer_redaction()
    -> Result<(), Box<dyn std::error::Error>> {
        let bearer = test_secret("bearer");
        let config = GoogleChatConfig::new(&bearer)?;
        let service_account = GoogleChatServiceAccountConfig::new(
            ["chat-bot", "example.org"].join("@"),
            test_rsa_key()?.pem,
        )?;
        let Err(error) = GoogleChatAdapter::from_service_account(
            config,
            service_account,
            test_secret("pairing"),
        ) else {
            panic!("static bearer and service-account conflict was accepted");
        };
        assert!(matches!(error, HermesError::Config(_)), "{error}");
        assert!(!error.to_string().contains(&bearer));

        let mut scope = hermes_core::SecretScope::in_memory();
        scope.set("GOOGLE_CHAT_BEARER_TOKEN", &bearer)?;
        let empty = GoogleChatConfig::new_service_account_only(DEFAULT_GOOGLE_CHAT_API_BASE)?;
        empty.register_redaction(&mut scope)?;
        assert!(scope.get("GOOGLE_CHAT_BEARER_TOKEN").is_some());
        assert!(!scope.redact(&bearer).contains(&bearer));
        Ok(())
    }

    #[test]
    fn private_access_accepts_only_exact_loopback_literals() {
        for hostile in [
            "https://10.0.0.5/token",
            "https://192.168.1.1/token",
            "https://localhost/token",
            "https://127.0.0.2/token",
            "https://127.1/token",
            "https://[0:0:0:0:0:0:0:1]/token",
        ] {
            assert!(
                normalize_token_uri(hostile, true).is_err(),
                "token URI accepted: {hostile}"
            );
            assert!(
                normalize_api_base(hostile, true).is_err(),
                "API base accepted: {hostile}"
            );
        }
        assert!(
            GoogleChatConfig::new_with_private_access(
                "https://10.0.0.5/token",
                test_secret("bearer"),
                true,
            )
            .is_err()
        );
        for loopback in ["http://127.0.0.1:8080/token", "http://[::1]:8080/token"] {
            assert!(normalize_token_uri(loopback, true).is_ok());
            assert!(normalize_api_base(loopback, true).is_ok());
        }
    }

    #[test]
    fn inbound_parser_extracts_native_and_addon_messages() -> Result<(), Box<dyn std::error::Error>>
    {
        let adapter = default_adapter()?;
        let sender_email = ["USER", "Example.org"].join("@");
        let native = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAAA", "type": "ROOM" },
            "message": {
                "name": "spaces/AAAA/messages/CCCC",
                "createTime": "2024-01-01T00:00:00Z",
                "argumentText": " hello ",
                "text": "ignored when argument text is present",
                "thread": { "name": "spaces/AAAA/threads/BBBB" },
                "sender": {
                    "name": "users/123",
                    "email": sender_email.as_str(),
                    "type": "HUMAN"
                }
            }
        });
        let addon = serde_json::json!({
            "chat": {
                "messagePayload": {
                    "space": { "name": "spaces/DDDD", "type": "DIRECT_MESSAGE" },
                    "message": {
                        "text": "addon hello",
                        "sender": { "name": "users/456", "type": "HUMAN" }
                    }
                }
            }
        });
        let bot = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAAA" },
            "message": {
                "text": "bot echo",
                "sender": { "name": "users/999", "type": "BOT" }
            }
        });
        let malformed_space = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/../escape" },
            "message": {
                "text": "bad",
                "sender": { "name": "users/1", "type": "HUMAN" }
            }
        });
        let malformed_thread = serde_json::json!({
            "type": "MESSAGE",
            "space": { "name": "spaces/AAAA" },
            "message": {
                "text": "bad thread",
                "thread": { "name": "spaces/AAAA/threads/../BBBB" },
                "sender": { "name": "users/1", "type": "HUMAN" }
            }
        });
        for payload in [&bot, &malformed_space, &malformed_thread] {
            assert_eq!(
                adapter.parse_webhook_events(payload)?.len(),
                0,
                "payload accepted: {payload}"
            );
        }
        assert_eq!(
            adapter
                .parse_webhook_messages(&serde_json::json!({
                    "type": "ADDED_TO_SPACE"
                }))?
                .len(),
            0
        );

        let native_messages = adapter.parse_webhook_events(&native)?;
        assert_eq!(native_messages.len(), 1);
        assert_eq!(native_messages[0].platform, GOOGLE_CHAT_PLATFORM);
        assert_eq!(native_messages[0].channel_id, "spaces/AAAA");
        assert_eq!(
            native_messages[0].sender_id,
            ["user", "example.org"].join("@")
        );
        assert_eq!(native_messages[0].text, "hello");
        assert_eq!(native_messages[0].timestamp.unix_timestamp(), 1_704_067_200);

        let addon_messages = adapter.parse_inbound_messages(&addon)?;
        assert_eq!(addon_messages.len(), 1);
        assert_eq!(addon_messages[0].channel_id, "spaces/DDDD");
        assert_eq!(addon_messages[0].sender_id, "users/456");
        assert_eq!(addon_messages[0].text, "addon hello");
        Ok(())
    }

    #[test]
    fn pairing_gate_rejects_and_admits_senders() -> Result<(), Box<dyn std::error::Error>> {
        let adapter = default_adapter()?;
        let sender_id = ["user", "example.org"].join("@");
        let other_sender = ["other", "example.org"].join("@");
        let message = InboundMessage::new(
            GOOGLE_CHAT_PLATFORM,
            "spaces/AAAA",
            sender_id.as_str(),
            "hello",
        );
        assert!(adapter.authorize_inbound(&message).is_err());
        assert!(!adapter.is_authorized(&sender_id));
        let code = adapter.issue_pairing_code()?;
        adapter.pair(&sender_id, &code)?;
        assert!(adapter.is_authorized(&sender_id));
        adapter.authorize_inbound(&message)?;
        assert!(adapter.pair(&other_sender, &code).is_err());
        let foreign = InboundMessage::new("telegram", "chat", "sender", "hi");
        assert!(adapter.authorize_inbound(&foreign).is_err());
        Ok(())
    }

    #[tokio::test]
    async fn send_rejects_bad_resources_and_media_without_network_io()
    -> Result<(), Box<dyn std::error::Error>> {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await?;
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_secret("bearer"),
            true,
        )?;
        let adapter = GoogleChatAdapter::new(config, test_secret("pairing"))?;

        for space in ["", "spaces/", "spaces/../x", "spaces/AAAA/extra"] {
            assert!(
                adapter.send_message(space, "hello", None).await.is_err(),
                "space accepted: {space:?}"
            );
        }
        assert!(
            adapter
                .send_message("spaces/AAAA", "hello", Some("spaces/BBBB/threads/CCCC"))
                .await
                .is_err()
        );
        assert!(
            adapter
                .send_message("spaces/AAAA", "hello", Some("spaces/AAAA/threads/../x"))
                .await
                .is_err()
        );

        let mut text_and_media =
            OutboundMessage::new(GOOGLE_CHAT_PLATFORM, "spaces/AAAA", "summary text");
        text_and_media
            .media
            .push("https://example.com/chart.png".to_owned());
        let mut media_only = OutboundMessage::new(GOOGLE_CHAT_PLATFORM, "spaces/AAAA", "");
        media_only.media.push("/tmp/secret-chart.png".to_owned());
        for message in [text_and_media, media_only] {
            let Err(error) = adapter.send(message).await else {
                panic!("media send unexpectedly succeeded");
            };
            assert!(matches!(error, HermesError::Validation(_)), "{error}");
            assert!(
                error
                    .to_string()
                    .contains("does not support outbound media attachments"),
                "{error}"
            );
        }
        assert_eq!(lock_log(&captured).len(), 0);
        Ok(())
    }

    #[tokio::test]
    async fn send_chunks_messages_and_attaches_thread_metadata()
    -> Result<(), Box<dyn std::error::Error>> {
        let server = MockServer::spawn(StatusCode::OK).await;
        let adapter = loopback_adapter(&server)?;
        let text = "a".repeat(9_000);

        adapter
            .send(OutboundMessage::new(
                GOOGLE_CHAT_PLATFORM,
                "spaces/AAAA",
                &text,
            ))
            .await?;

        let calls = server.captured();
        assert_eq!(calls.len(), 3);
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        for call in &calls {
            assert_eq!(call.method, "POST");
            assert_eq!(call.path, "/v1/spaces/AAAA/messages");
            assert_eq!(
                call.authorization.as_deref(),
                Some(expected_authorization.as_str())
            );
            assert!(call.body.get("thread").is_none());
        }
        assert_eq!(
            calls[0].body["text"].as_str().unwrap_or("").chars().count(),
            GOOGLE_CHAT_MAX_MESSAGE_CHARS
        );
        let joined: String = calls
            .iter()
            .map(|call| call.body["text"].as_str().unwrap_or(""))
            .collect();
        assert_eq!(joined, text);
        Ok(())
    }

    #[tokio::test]
    async fn threaded_send_uses_reply_fallback_query_and_body()
    -> Result<(), Box<dyn std::error::Error>> {
        let (address, captured) = spawn_capture_mock(StatusCode::OK).await?;
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            test_secret("bearer"),
            true,
        )?;
        let adapter = GoogleChatAdapter::new(config, test_secret("pairing"))?;

        adapter
            .send_message(
                "spaces/AAAA",
                "thread reply",
                Some("spaces/AAAA/threads/BBBB"),
            )
            .await?;

        let calls = lock_log(&captured).clone();
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].path,
            "/v1/spaces/AAAA/messages".to_owned(),
            "{calls:?}"
        );
        let expected_authorization = format!("Bearer {}", test_secret("bearer"));
        assert_eq!(
            calls[0].authorization.as_deref(),
            Some(expected_authorization.as_str())
        );
        assert_eq!(
            calls[0].query.as_deref(),
            Some("messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD")
        );
        assert_eq!(calls[0].body["thread"]["name"], "spaces/AAAA/threads/BBBB");
        assert_eq!(calls[0].body["text"], "thread reply");
        Ok(())
    }

    #[tokio::test]
    async fn send_surfaces_bounded_redacted_error_bodies() -> Result<(), Box<dyn std::error::Error>>
    {
        let bearer = test_secret("bearer");
        let body: &'static str = Box::leak(
            format!(
                "upstream echoed {bearer} with \"password\": \"unconfigured-value\" {}",
                "Z".repeat(65_536)
            )
            .into_boxed_str(),
        );
        let address = spawn_error_mock(StatusCode::FORBIDDEN, body).await?;
        let config = GoogleChatConfig::new_with_private_access(
            format!("http://127.0.0.1:{}", address.port()),
            &bearer,
            true,
        )?;
        let adapter = GoogleChatAdapter::new(config, test_secret("pairing"))?;

        let Err(error) = adapter.send_message("spaces/AAAA", "hello", None).await else {
            panic!("upstream failure unexpectedly succeeded");
        };
        assert!(matches!(error, HermesError::Provider(_)), "{error}");
        let rendered = error.to_string();
        assert!(rendered.contains("403"), "{rendered}");
        assert!(!rendered.contains(&bearer), "{rendered}");
        assert!(
            !rendered.contains("unconfigured-value"),
            "password field leaked: {rendered}"
        );
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
        Ok(())
    }

    #[test]
    fn service_account_jwt_has_verifiable_rs256_signature_and_claims()
    -> Result<(), Box<dyn std::error::Error>> {
        let key = test_rsa_key()?;
        let config = GoogleChatServiceAccountConfig::new(
            ["chat-bot", "example.org"].join("@"),
            key.pem.clone(),
        )?
        .with_private_key_id("test-key-id")?;
        let assertion = config.build_service_account_jwt(1_700_000_000)?;
        let parts: Vec<&str> = assertion.split('.').collect();
        assert_eq!(parts.len(), 3);
        let decode = |part: &str| -> Result<Value, Box<dyn std::error::Error>> {
            let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(part)?;
            Ok(serde_json::from_slice::<Value>(&bytes)?)
        };
        let header = decode(parts[0])?;
        assert_eq!(header["alg"], "RS256");
        assert_eq!(header["typ"], "JWT");
        assert_eq!(header["kid"], "test-key-id");
        let claims = decode(parts[1])?;
        assert_eq!(claims["iss"], ["chat-bot", "example.org"].join("@"));
        assert_eq!(claims["scope"], DEFAULT_GOOGLE_CHAT_SCOPE);
        assert_eq!(claims["aud"], DEFAULT_GOOGLE_CHAT_TOKEN_URI);
        assert_eq!(claims["iat"], 1_700_000_000_i64);
        assert_eq!(claims["exp"], 1_700_003_600_i64);

        let signing_input = format!("{}.{}", parts[0], parts[1]);
        let signature = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(parts[2])?;
        assert_eq!(signature.len(), 256);
        if let Err(_unspecified) = ring::signature::UnparsedPublicKey::new(
            &ring::signature::RSA_PKCS1_2048_8192_SHA256,
            &key.public_key_der,
        )
        .verify(signing_input.as_bytes(), &signature)
        {
            panic!("service-account JWT signature did not verify");
        }
        assert!(config.build_service_account_jwt(-1).is_err());
        assert!(config.build_service_account_jwt(i64::MAX).is_err());
        Ok(())
    }

    #[test]
    fn service_account_config_fails_closed_and_redacts_debug_and_errors()
    -> Result<(), Box<dyn std::error::Error>> {
        let key = test_rsa_key()?;
        let config = GoogleChatServiceAccountConfig::new(
            ["chat-bot", "example.org"].join("@"),
            key.pem.clone(),
        )?
        .with_private_key_id("test-key-id")?;
        let assertion = config.build_service_account_jwt(1_700_000_000)?;
        let auth = GoogleChatServiceAccountAuth::new(config.clone())?;
        for rendered in [format!("{config:?}"), format!("{auth:?}")] {
            assert!(!rendered.contains(&key.pem), "{rendered}");
            assert!(
                !rendered.contains(&key.encoded_key_body[..64]),
                "{rendered}"
            );
            assert!(!rendered.contains("test-key-id"), "{rendered}");
            assert!(!rendered.contains(assertion.as_str()), "{rendered}");
        }

        let invalid_pem = format!(
            "{}not-base64-marker\n{}",
            ["-----BEGIN ", "PRIVATE KEY-----\n"].concat(),
            ["-----END ", "PRIVATE KEY-----\n"].concat()
        );
        let error = GoogleChatServiceAccountConfig::new(
            ["chat-bot", "example.org"].join("@"),
            &invalid_pem,
        )
        .err()
        .map_or_default(|error| error.to_string());
        assert!(!error.contains("not-base64-marker"), "{error}");
        assert!(
            config
                .clone()
                .with_token_uri("http://127.0.0.1:8080/token")
                .is_err()
        );
        assert!(GoogleChatServiceAccountConfig::new("bad\nemail", key.pem.clone()).is_err());

        let sensitive = format!("assertion={} key={}", assertion.as_str(), key.pem);
        let scrubbed = scrub_service_account_error(&sensitive, &config, assertion.as_str());
        assert!(!scrubbed.contains(assertion.as_str()), "{scrubbed}");
        assert!(!scrubbed.contains(&key.pem), "{scrubbed}");
        assert!(
            !scrubbed.contains(&key.encoded_key_body[..64]),
            "{scrubbed}"
        );
        assert!(scrubbed.chars().count() <= crate::MAX_ERROR_BODY_CHARS);
        Ok(())
    }

    type CapturedFormRequest = (Option<String>, Vec<(String, String)>);

    type TokenFormLog = Arc<Mutex<Vec<(Option<String>, Vec<(String, String)>)>>>;

    struct ServiceAccountMock {
        address: SocketAddr,
        token_calls: Arc<std::sync::atomic::AtomicUsize>,
        token_forms: TokenFormLog,
        message_calls: Arc<Mutex<Vec<CapturedPost>>>,
        _task: tokio::task::JoinHandle<()>,
    }

    /// Spawn a token endpoint advertising `expires_in` and a messages route.
    async fn spawn_service_account_mock(
        expires_in: i64,
    ) -> Result<ServiceAccountMock, Box<dyn std::error::Error>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let token_calls = Arc::new(AtomicUsize::new(0));
        let token_forms: Arc<Mutex<Vec<CapturedFormRequest>>> = Arc::new(Mutex::new(Vec::new()));
        let message_calls: Arc<Mutex<Vec<CapturedPost>>> = Arc::new(Mutex::new(Vec::new()));

        let calls_for_token = token_calls.clone();
        let forms_for_token = token_forms.clone();
        let expires_for_token = expires_in;
        let token_route = post(move |headers: axum::http::HeaderMap, bytes: Bytes| {
            let calls = calls_for_token.clone();
            let forms = forms_for_token.clone();
            async move {
                let fields: Vec<(String, String)> =
                    url::form_urlencoded::parse(&bytes).into_owned().collect();
                forms
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner)
                    .push((
                        headers
                            .get("content-type")
                            .and_then(|value| value.to_str().ok())
                            .map(str::to_owned),
                        fields,
                    ));
                let call = calls.fetch_add(1, Ordering::SeqCst) + 1;
                let access_token = format!("{}-{call}", test_secret("access"));
                (
                    StatusCode::OK,
                    axum::Json(serde_json::json!({
                        "access_token": access_token,
                        "expires_in": expires_for_token,
                        "token_type": "Bearer"
                    })),
                )
            }
        });
        let messages_for_route = message_calls.clone();
        let message_route = post(
            move |uri: Uri, headers: axum::http::HeaderMap, bytes: Bytes| {
                let calls = messages_for_route.clone();
                async move {
                    calls
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(CapturedPost {
                            path: uri.path().to_owned(),
                            query: uri.query().map(str::to_owned),
                            authorization: headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                            body: serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null),
                        });
                    (StatusCode::OK, "{}")
                }
            },
        );
        let app = Router::new()
            .route("/token", token_route)
            .route("/v1/spaces/AAAA/messages", message_route);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let task = tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok(ServiceAccountMock {
            address,
            token_calls,
            token_forms,
            message_calls,
            _task: task,
        })
    }

    #[tokio::test]
    async fn service_account_exchange_caches_refreshes_and_delivers_messages()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;

        let server = spawn_service_account_mock(3_600).await?;
        let address = server.address;
        let token_calls = &server.token_calls;
        let token_forms = &server.token_forms;
        let message_calls = &server.message_calls;
        let token_uri = format!("http://{address}/token");
        // An advertised 3600-second lifetime is cached with the full refresh
        // margin subtracted, never extended past what the endpoint granted.
        let chat_config = GoogleChatConfig::new_with_private_access(
            format!("http://{address}"),
            test_secret("static-unused"),
            true,
        )?;
        let adapter = GoogleChatAdapter::with_service_account(
            chat_config,
            service_account_config(&token_uri)?,
            test_secret("pairing"),
        )?;
        for text in ["first", "second"] {
            adapter
                .send(OutboundMessage::new(
                    GOOGLE_CHAT_PLATFORM,
                    "spaces/AAAA",
                    text,
                ))
                .await?;
        }
        assert_eq!(token_calls.load(Ordering::SeqCst), 1);
        {
            let forms = lock_log(token_forms);
            assert_eq!(forms.len(), 1);
            assert!(
                forms[0]
                    .0
                    .as_deref()
                    .is_some_and(|value| value.starts_with("application/x-www-form-urlencoded")),
                "{forms:?}"
            );
            assert!(forms[0].1.iter().any(|(key, value)| {
                key == "grant_type" && value == "urn:ietf:params:oauth:grant-type:jwt-bearer"
            }));
            let Some((_, assertion)) = forms[0]
                .1
                .iter()
                .find(|(key, _)| key == "assertion")
                .map(|(key, value)| (key.clone(), value.clone()))
            else {
                panic!("token exchange omitted the assertion");
            };
            assert_eq!(assertion.split('.').count(), 3);
        }

        let Some(service_account) = adapter.service_account.as_ref() else {
            panic!("service account missing from adapter");
        };
        {
            let mut cache = service_account.cache.lock().await;
            let Some(cached) = cache.as_mut() else {
                panic!("token exchange was not cached");
            };
            cached.refresh_at = Instant::now();
        }
        adapter
            .send(OutboundMessage::new(
                GOOGLE_CHAT_PLATFORM,
                "spaces/AAAA",
                "after refresh",
            ))
            .await?;

        assert_eq!(token_calls.load(Ordering::SeqCst), 2);
        let messages = lock_log(message_calls).clone();
        assert_eq!(messages.len(), 3);
        let expected_first = format!("Bearer {}-1", test_secret("access"));
        assert_eq!(
            messages[0].authorization.as_deref(),
            Some(expected_first.as_str())
        );
        assert_eq!(
            messages[1].authorization.as_deref(),
            Some(expected_first.as_str())
        );
        let expected_refreshed = format!("Bearer {}-2", test_secret("access"));
        assert_eq!(
            messages[2].authorization.as_deref(),
            Some(expected_refreshed.as_str())
        );
        assert_eq!(messages[2].body["text"], "after refresh");
        assert!(!format!("{adapter:?}").contains(&test_secret("access")));
        Ok(())
    }

    #[tokio::test]
    async fn service_account_token_lifetimes_fail_closed() -> Result<(), Box<dyn std::error::Error>>
    {
        // A missing, non-integer, zero, or negative `expires_in` fails closed
        // instead of defaulting to a fabricated lifetime.
        let access_token = test_secret("access");
        for body in [
            format!("{{\"access_token\": \"{access_token}\"}}"),
            format!("{{\"access_token\": \"{access_token}\", \"expires_in\": \"thirty\"}}"),
            format!("{{\"access_token\": \"{access_token}\", \"expires_in\": 0}}"),
            format!("{{\"access_token\": \"{access_token}\", \"expires_in\": -5}}"),
            format!("{{\"access_token\": \"{access_token}\", \"expires_in\": 3600.5}}"),
        ] {
            let leaked: &'static str = Box::leak(body.into_boxed_str());
            let address = spawn_error_mock(StatusCode::OK, leaked).await?;
            let auth = GoogleChatServiceAccountAuth::new(service_account_config(&format!(
                "http://{address}/token"
            ))?)?;
            let Err(error) = auth.access_token().await else {
                panic!("invalid expires_in accepted: {leaked}");
            };
            let rendered = error.to_string();
            assert!(rendered.contains("expires_in"), "{rendered}");
            assert!(matches!(error, HermesError::Provider(_)), "{rendered}");
        }
        Ok(())
    }

    #[tokio::test]
    async fn short_advertised_lifetimes_are_used_once_without_caching()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;

        // A lifetime inside the refresh margin is honored exactly as
        // advertised: every access fetches a fresh token instead of caching
        // past the granted expiry.
        let server = spawn_service_account_mock(30).await?;
        let token_uri = format!("http://{}/token", server.address);
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&token_uri)?)?;
        let first = auth.access_token().await?;
        let second = auth.access_token().await?;
        assert_eq!(server.token_calls.load(Ordering::SeqCst), 2);
        assert_ne!(first.as_str(), second.as_str());
        Ok(())
    }

    #[tokio::test]
    async fn concurrent_token_refresh_is_single_flight() -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;

        let server = spawn_service_account_mock(3_600).await?;
        let token_uri = format!("http://{}/token", server.address);
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&token_uri)?)?;
        let (first, second, third) = tokio::join!(
            auth.access_token(),
            auth.access_token(),
            auth.access_token()
        );
        let first = first?;
        let second = second?;
        let third = third?;
        // One serialized exchange serves every concurrent caller.
        assert_eq!(server.token_calls.load(Ordering::SeqCst), 1);
        assert_eq!(first.as_str(), second.as_str());
        assert_eq!(second.as_str(), third.as_str());
        Ok(())
    }

    #[tokio::test]
    async fn cache_stays_reachable_while_an_exchange_is_in_flight()
    -> Result<(), Box<dyn std::error::Error>> {
        // The token endpoint answers slowly, so the exchange is still waiting
        // on the network while the cache is read and cleared.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let app = axum::Router::new().route(
            "/token",
            axum::routing::post(|| async {
                tokio::time::sleep(Duration::from_millis(600)).await;
                axum::Json(serde_json::json!({
                    "access_token": "slow-token",
                    "token_type": "Bearer",
                    "expires_in": 3_600,
                }))
            }),
        );
        tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&format!(
            "http://{address}/token"
        ))?)?;

        let exchange = tokio::spawn({
            let auth = auth.clone();
            async move { auth.access_token().await }
        });
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(
            !exchange.is_finished(),
            "the exchange should still be waiting on the token endpoint"
        );
        // The running exchange holds no lock on the cache.
        tokio::time::timeout(Duration::from_millis(300), auth.invalidate_cached_token()).await?;
        let exchanged = tokio::time::timeout(Duration::from_secs(10), exchange).await?;
        assert_eq!(exchanged??.as_str(), "slow-token");
        Ok(())
    }

    struct AuthChallengeMock {
        address: SocketAddr,
        token_calls: Arc<std::sync::atomic::AtomicUsize>,
        message_calls: Arc<std::sync::atomic::AtomicUsize>,
        authorizations: Arc<Mutex<Vec<Option<String>>>>,
    }

    /// Spawn a token endpoint and a messages endpoint that answers the first
    /// request (or every request, when `always`) with HTTP 401.
    async fn spawn_auth_challenge_mock(
        always: bool,
    ) -> Result<AuthChallengeMock, Box<dyn std::error::Error>> {
        use std::sync::atomic::{AtomicUsize, Ordering};

        let token_calls = Arc::new(AtomicUsize::new(0));
        let message_calls = Arc::new(AtomicUsize::new(0));
        let authorizations: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));

        let calls_for_token = token_calls.clone();
        let token_route = post(move |_headers: axum::http::HeaderMap, _bytes: Bytes| {
            let calls = calls_for_token.clone();
            async move {
                let call = calls.fetch_add(1, Ordering::SeqCst) + 1;
                (
                    StatusCode::OK,
                    axum::Json(serde_json::json!({
                        "access_token": format!("{}-{call}", test_secret("access")),
                        "expires_in": 3_600,
                        "token_type": "Bearer"
                    })),
                )
            }
        });
        let calls_for_route = message_calls.clone();
        let authorizations_for_route = authorizations.clone();
        let message_route = post(
            move |_uri: Uri, headers: axum::http::HeaderMap, _bytes: Bytes| {
                let calls = calls_for_route.clone();
                let log = authorizations_for_route.clone();
                async move {
                    let call = calls.fetch_add(1, Ordering::SeqCst) + 1;
                    log.lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .push(
                            headers
                                .get("authorization")
                                .and_then(|value| value.to_str().ok())
                                .map(str::to_owned),
                        );
                    let status = if always || call == 1 {
                        StatusCode::UNAUTHORIZED
                    } else {
                        StatusCode::OK
                    };
                    (status, "{}")
                }
            },
        );
        let app = Router::new()
            .route("/token", token_route)
            .route("/v1/spaces/AAAA/messages", message_route);
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        Ok(AuthChallengeMock {
            address,
            token_calls,
            message_calls,
            authorizations,
        })
    }

    #[tokio::test]
    async fn service_account_send_retries_once_after_auth_challenge()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;

        let server = spawn_auth_challenge_mock(false).await?;
        let address = server.address;
        // A service-account-only configuration carries no static bearer
        // token at all.
        let chat_config = GoogleChatConfig::new_service_account_only_with_private_access(
            format!("http://{address}"),
            true,
        )?;
        let adapter = GoogleChatAdapter::from_service_account(
            chat_config,
            service_account_config(&format!("http://{address}/token"))?,
            test_secret("pairing"),
        )?;

        adapter
            .send(OutboundMessage::new(
                GOOGLE_CHAT_PLATFORM,
                "spaces/AAAA",
                "retry me",
            ))
            .await?;

        // The challenged token was invalidated and exactly one fresh token
        // was fetched for exactly one retry of the request.
        assert_eq!(server.token_calls.load(Ordering::SeqCst), 2);
        assert_eq!(server.message_calls.load(Ordering::SeqCst), 2);
        let authorizations = lock_log(&server.authorizations).clone();
        assert_eq!(authorizations.len(), 2);
        assert_eq!(
            authorizations[0].as_deref(),
            Some(format!("Bearer {}-1", test_secret("access")).as_str())
        );
        assert_eq!(
            authorizations[1].as_deref(),
            Some(format!("Bearer {}-2", test_secret("access")).as_str())
        );
        Ok(())
    }

    #[tokio::test]
    async fn persistent_auth_challenges_fail_after_one_retry()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::sync::atomic::Ordering;

        let server = spawn_auth_challenge_mock(true).await?;
        let address = server.address;
        let chat_config = GoogleChatConfig::new_with_private_access(
            format!("http://{address}"),
            test_secret("static-unused"),
            true,
        )?;
        let adapter = GoogleChatAdapter::with_service_account(
            chat_config,
            service_account_config(&format!("http://{address}/token"))?,
            test_secret("pairing"),
        )?;

        let Err(error) = adapter
            .send(OutboundMessage::new(
                GOOGLE_CHAT_PLATFORM,
                "spaces/AAAA",
                "never accepted",
            ))
            .await
        else {
            panic!("persistent challenge unexpectedly succeeded");
        };
        let rendered = error.to_string();
        assert!(rendered.contains("401"), "{rendered}");
        assert!(matches!(error, HermesError::Provider(_)), "{rendered}");
        // The retry happens exactly once; it is never retried again.
        assert_eq!(server.token_calls.load(Ordering::SeqCst), 2);
        assert_eq!(server.message_calls.load(Ordering::SeqCst), 2);
        Ok(())
    }

    #[tokio::test]
    async fn service_account_token_failures_are_bounded_and_redacted()
    -> Result<(), Box<dyn std::error::Error>> {
        let missing = spawn_error_mock(StatusCode::OK, "{}").await?;
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&format!(
            "http://{missing}/token"
        ))?)?;
        let Err(error) = auth.access_token().await else {
            panic!("token response without access_token accepted");
        };
        assert!(
            error.to_string().contains("omitted access_token"),
            "{error}"
        );

        let malformed = spawn_error_mock(StatusCode::OK, "not-json").await?;
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&format!(
            "http://{malformed}/token"
        ))?)?;
        let Err(error) = auth.access_token().await else {
            panic!("malformed token response accepted");
        };
        assert!(error.to_string().contains("not valid JSON"), "{error}");

        let oversized: &'static str =
            Box::leak("x".repeat(MAX_TOKEN_RESPONSE_BYTES + 1).into_boxed_str());
        let oversized_server = spawn_error_mock(StatusCode::OK, oversized).await?;
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&format!(
            "http://{oversized_server}/token"
        ))?)?;
        let Err(error) = auth.access_token().await else {
            panic!("oversized token response accepted");
        };
        assert!(error.to_string().contains("response exceeds"), "{error}");

        let key = test_rsa_key()?;
        let pem_for_route = key.pem.clone();
        let assertion_for_test = Arc::new(Mutex::new(String::new()));
        let assertion_for_route = assertion_for_test.clone();
        let app = Router::new().route(
            "/token",
            post(move |bytes: Bytes| {
                let pem = pem_for_route.clone();
                let seen = assertion_for_route.clone();
                async move {
                    let assertion = url::form_urlencoded::parse(&bytes)
                        .into_owned()
                        .find(|(key, _)| key == "assertion")
                        .map_or(String::new(), |(_, value)| value);
                    *lock_log(&seen) = assertion.clone();
                    (
                        StatusCode::BAD_REQUEST,
                        format!("upstream echoed assertion={assertion} and key={pem}"),
                    )
                }
            }),
        );
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let _server = tokio::spawn(async move {
            let Ok(_served) = axum::serve(listener, app).await else {
                panic!("mock server failed to serve");
            };
        });
        let auth = GoogleChatServiceAccountAuth::new(service_account_config(&format!(
            "http://{address}/token"
        ))?)?;
        let Err(error) = auth.access_token().await else {
            panic!("token failure unexpectedly succeeded");
        };
        let rendered = error.to_string();
        let assertion = lock_log(&assertion_for_test).clone();
        assert_ne!(assertion, String::new());
        assert!(rendered.contains("400"), "{rendered}");
        assert!(!rendered.contains(&assertion), "{rendered}");
        assert!(!rendered.contains(&key.pem), "{rendered}");
        assert!(
            !rendered.contains(&key.encoded_key_body[..64]),
            "{rendered}"
        );
        assert!(rendered.chars().count() <= crate::MAX_ERROR_BODY_CHARS + 128);
        Ok(())
    }

    #[test]
    fn messages_url_preserves_base_path_and_thread_option() -> Result<(), Box<dyn std::error::Error>>
    {
        let url = build_messages_url(
            "https://chat.example.org/proxy/",
            "spaces/AAAA",
            Some("spaces/AAAA/threads/BBBB"),
        )?;
        assert_eq!(url.path(), "/proxy/v1/spaces/AAAA/messages");
        assert_eq!(
            url.query(),
            Some("messageReplyOption=REPLY_MESSAGE_FALLBACK_TO_NEW_THREAD")
        );
        let plain = build_messages_url("https://chat.example.org", "spaces/AAAA", None)?;
        assert_eq!(plain.query(), None);
        Ok(())
    }

    #[test]
    fn inbound_links_use_annotation_position_not_an_ordinary_duplicate_word() {
        assert_eq!(
            restore_link_urls(
                "not Docs, use Docs",
                Some("not Docs, use <https://docs.example.test/guide|Docs>"),
            ),
            "not Docs, use [Docs](https://docs.example.test/guide)"
        );
        assert_eq!(
            restore_link_urls(
                "banana ana",
                Some("banana <https://example.test/second|ana>"),
            ),
            "banana [ana](https://example.test/second)"
        );
        assert_eq!(
            restore_link_urls(
                "voir café café",
                Some("voir café <https://example.test/cafe|café>"),
            ),
            "voir café [café](https://example.test/cafe)"
        );
        assert_eq!(
            restore_link_urls("a é é", Some("a é <https://example.test/accent|é>")),
            "a é [é](https://example.test/accent)"
        );
    }

    #[test]
    fn inbound_links_survive_mentions_and_append_when_positions_are_ambiguous() {
        assert_eq!(
            restore_link_urls(
                "read Docs then API",
                Some(
                    "<users/123> read <https://example.test/docs|Docs> then <https://example.test/api|API>"
                ),
            ),
            "read [Docs](https://example.test/docs) then [API](https://example.test/api)"
        );
        assert_eq!(
            restore_link_urls(
                "Docs are useful",
                Some("<https://example.test/docs|Docs> and Docs"),
            ),
            "Docs are useful\n[Docs](https://example.test/docs)"
        );
        assert_eq!(
            restore_link_urls(
                "https://example.test/a",
                Some("<https://example.test/a|https://example.test/a>")
            ),
            "https://example.test/a"
        );
    }

    #[test]
    fn inbound_links_reject_unsafe_schemes_and_never_rewrite_commands_or_paths() {
        for formatted in [
            "<javascript:alert(1)|click>",
            "<data:text/html;base64,AAAA|click>",
            "<https://example.test/\nsecret|click>",
        ] {
            let restored = restore_link_urls("click", Some(formatted));
            assert_eq!(restored, "click", "{formatted}");
            assert!(!restored.contains("javascript:"));
            assert!(!restored.contains("data:"));
        }
        let command = serde_json::json!({
            "argumentText": "/search Docs --exact  two spaces",
            "formattedText": "/search <https://example.test|Docs> --exact  two spaces",
            "slashCommand": {"commandId": "1"}
        });
        assert_eq!(inbound_text(&command), "/search Docs --exact  two spaces");
        // A file path is no command: the link lands on the linked word, not the path segment.
        let path = serde_json::json!({
            "text": "/tmp/Docs/report is full, see Docs",
            "formattedText": "/tmp/Docs/report is full, see <https://example.test|Docs>"
        });
        assert_eq!(
            inbound_text(&path),
            "/tmp/Docs/report is full, see [Docs](https://example.test)"
        );
        let bare_command = serde_json::json!({
            "text": "/search@hermes Docs",
            "formattedText": "/search@hermes <https://example.test|Docs>"
        });
        assert_eq!(inbound_text(&bare_command), "/search@hermes Docs");
    }
}
