//! Pure-Rust TLS SMTP delivery and IMAP4rev1 mailbox polling.
//!
//! [`SmtpClient`] sends plain-text RFC 5322 mail over implicit TLS or a
//! mandatory STARTTLS upgrade. [`ImapClient`] polls unseen messages over
//! implicit TLS, enforces RFC 3501 literal bounds before allocation, parses
//! messages through [`parse_rfc5322_message`], and admits senders only through
//! a [`hermes_security::PairingGate`].
//!
//! Both clients validate a host before DNS resolution, resolve and pin every
//! address through [`SsrfPolicy`], reject non-public destinations outside the
//! explicit loopback test path, validate WebPKI certificates with
//! `tokio-rustls`, bound every complete transaction with one absolute deadline,
//! and scrub credentials from every error path. The IMAP poller remembers
//! malformed, unauthenticated, or still-unpaired UIDs so one bad message cannot
//! wedge the inbox, and it never marks rejected mail as seen.

use std::cmp::Reverse;
use std::collections::VecDeque;
use std::fmt;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, SocketAddr};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

use base64::Engine as _;
use base64::engine::general_purpose::STANDARD;
use hermes_core::{HermesError, HermesResult};
use hermes_security::{Redactor, SsrfPolicy};
use rustls_pki_types::ServerName;
use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::time::{Instant, timeout_at};
use tokio_rustls::TlsConnector;
use tokio_rustls::client::TlsStream;
use tokio_rustls::rustls::{ClientConfig, RootCertStore};
use zeroize::Zeroizing;

use super::{
    EMAIL_MAX_RAW_MESSAGE_BYTES, EMAIL_MAX_REFERENCES, EMAIL_MAX_SUBJECT_CHARS, EMAIL_PLATFORM,
    EMAIL_TRUST_FROM_HEADER_ENV, EmailRfc5322Message, parse_rfc5322_message,
    validate_email_address, validate_header_value, validate_message_id_header,
};
use crate::PairingAuth;
use crate::adapter::{InboundMessage, IntoPairingGate};

/// Default SMTP port for implicit TLS.
pub const SMTP_DEFAULT_IMPLICIT_TLS_PORT: u16 = 465;

/// Default SMTP port for a mandatory STARTTLS upgrade.
pub const SMTP_DEFAULT_STARTTLS_PORT: u16 = 587;

/// Default IMAP port for implicit TLS.
pub const IMAP_DEFAULT_IMPLICIT_TLS_PORT: u16 = 993;

/// Default SMTP and IMAP complete-transaction timeout.
pub const MAILBOX_DEFAULT_TIMEOUT: Duration = Duration::from_secs(15);

/// Minimum accepted SMTP and IMAP complete-transaction timeout.
pub const MAILBOX_MIN_TIMEOUT: Duration = Duration::from_secs(1);

/// Maximum accepted SMTP and IMAP complete-transaction timeout.
pub const MAILBOX_MAX_TIMEOUT: Duration = Duration::from_secs(60);

/// Maximum SMTP reply line length, excluding CRLF.
const SMTP_MAX_REPLY_LINE_BYTES: usize = 4 * 1024;

/// Maximum number of lines accepted in one SMTP multiline reply.
const SMTP_MAX_REPLY_LINES: usize = 32;

/// Maximum SMTP DATA body length, in bytes.
const SMTP_MAX_BODY_BYTES: usize = 256 * 1024;

/// Maximum IMAP response line length, excluding CRLF.
const IMAP_MAX_LINE_BYTES: usize = 8 * 1024;

/// Maximum IMAP greeting line length, excluding CRLF.
const IMAP_MAX_GREETING_BYTES: usize = 8 * 1024;

/// Maximum mailbox name length, in Unicode scalar values.
const IMAP_MAX_MAILBOX_CHARS: usize = 128;

/// Default number of unseen messages fetched in one IMAP poll.
pub const IMAP_DEFAULT_MAX_MESSAGES_PER_POLL: usize = 16;

/// Maximum number of unseen messages fetched in one IMAP poll.
pub const IMAP_MAX_MESSAGES_PER_POLL: usize = 64;

/// Maximum number of skipped IMAP UIDs remembered across polls.
const IMAP_MAX_SKIPPED_UIDS: usize = 1_024;

/// Maximum accepted authentication service identifier length, in bytes.
const IMAP_MAX_AUTH_SERV_ID_BYTES: usize = 255;

/// Maximum unfolded `Authentication-Results` field length, in bytes.
const EMAIL_MAX_AUTHENTICATION_RESULTS_BYTES: usize = 8 * 1024;

/// Maximum command or credential length, in bytes.
const MAILBOX_MAX_SECRET_BYTES: usize = 1_024;

/// Maximum command line length, in bytes.
const MAILBOX_MAX_COMMAND_BYTES: usize = 8 * 1024;

/// Maximum control lines inspected while waiting for an IMAP continuation.
const IMAP_MAX_CONTINUATION_LINES: usize = 16;

/// Maximum response lines inspected for one tagged IMAP command.
const IMAP_MAX_TAGGED_LINES: usize = 64;

/// Maximum SEARCH UID tokens inspected across one bounded response.
///
/// The budget covers the complete skipped-UID window plus the largest allowed
/// poll batch, so remembered UIDs cannot hide newer candidates from the cap.
const IMAP_MAX_SEARCH_TOKENS_INSPECTED: usize = 2_048;

/// Maximum characters retained from a scrubbed server detail.
const MAILBOX_MAX_ERROR_DETAIL_CHARS: usize = 512;

/// Transport security policy for an SMTP or IMAP connection.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MailboxTlsMode {
    /// Establish TLS before reading the protocol greeting.
    ImplicitTls,
    /// Start in plaintext, require `STARTTLS`, then establish TLS.
    StartTls,
    /// Plaintext transport restricted to literal `127.0.0.1` or `::1` test peers.
    PlaintextForTest,
}

/// Alias naming the SMTP transport-security policy explicitly.
pub type SmtpTlsMode = MailboxTlsMode;

/// Validated SMTP submission configuration.
///
/// Credentials are held in [`Zeroizing`] buffers and redacted from [`Debug`].
#[derive(Clone)]
pub struct SmtpConfig {
    /// Validated hostname or IP literal.
    host: String,
    /// Non-zero SMTP port.
    port: u16,
    /// Implicit TLS or mandatory STARTTLS.
    tls_mode: MailboxTlsMode,
    /// Authentication username.
    username: Zeroizing<String>,
    /// Authentication password.
    password: Zeroizing<String>,
    /// Validated bare RFC 5322 sender address.
    from_address: String,
    /// Validated EHLO domain derived from the sender address.
    ehlo_domain: String,
    /// Complete-transaction timeout.
    timeout: Duration,
    /// Whether strict loopback test access is permitted.
    allow_private: bool,
}

impl SmtpConfig {
    /// Build an implicit-TLS SMTP configuration on port 465.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe host, credential, sender, or
    /// timeout value.
    pub fn new(
        host: impl AsRef<str>,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
        from_address: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::build(
            host.as_ref(),
            SMTP_DEFAULT_IMPLICIT_TLS_PORT,
            MailboxTlsMode::ImplicitTls,
            username.as_ref(),
            password.as_ref(),
            from_address.as_ref(),
            MAILBOX_DEFAULT_TIMEOUT,
            false,
        )
    }

    /// Build a mandatory-STARTTLS SMTP configuration on port 587.
    ///
    /// # Errors
    /// Returns the same errors as [`SmtpConfig::new`].
    pub fn new_starttls(
        host: impl AsRef<str>,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
        from_address: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Self::build(
            host.as_ref(),
            SMTP_DEFAULT_STARTTLS_PORT,
            MailboxTlsMode::StartTls,
            username.as_ref(),
            password.as_ref(),
            from_address.as_ref(),
            MAILBOX_DEFAULT_TIMEOUT,
            false,
        )
    }

    /// Build a plaintext SMTP configuration for a literal loopback test peer.
    ///
    /// `host` must be exactly `127.0.0.1`, `::1`, or `[::1]` after trimming.
    /// No hostname or other loopback address can select this transport.
    ///
    /// # Errors
    /// Returns a security refusal for a non-literal-loopback host and the same
    /// validation errors as [`SmtpConfig::new`].
    pub fn new_plaintext_for_test(
        host: impl AsRef<str>,
        port: u16,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
        from_address: impl AsRef<str>,
    ) -> HermesResult<Self> {
        if !is_strict_loopback_host_literal(host.as_ref()) {
            return Err(HermesError::Security(
                "SMTP plaintext test transport requires literal 127.0.0.1 or ::1".to_owned(),
            ));
        }
        Self::build(
            host.as_ref(),
            port,
            MailboxTlsMode::PlaintextForTest,
            username.as_ref(),
            password.as_ref(),
            from_address.as_ref(),
            MAILBOX_DEFAULT_TIMEOUT,
            true,
        )
    }

    /// Validate and construct an SMTP configuration.
    fn build(
        host: &str,
        port: u16,
        tls_mode: MailboxTlsMode,
        username: &str,
        password: &str,
        from_address: &str,
        timeout: Duration,
        allow_private: bool,
    ) -> HermesResult<Self> {
        let host = normalize_mailbox_host(host)?;
        if port == 0 {
            return Err(HermesError::Validation(
                "SMTP port must be non-zero".to_owned(),
            ));
        }
        validate_mailbox_timeout(timeout)?;
        let username = validate_mailbox_secret("SMTP username", username)?;
        let password = validate_mailbox_secret("SMTP password", password)?;
        let from_address = validate_email_address(from_address)?.to_owned();
        let Some((_, domain)) = from_address.split_once('@') else {
            return Err(HermesError::Validation(
                "SMTP sender address must contain a domain".to_owned(),
            ));
        };
        let ehlo_domain = normalize_mailbox_host(domain)?;
        Ok(Self {
            host,
            port,
            tls_mode,
            username,
            password,
            from_address,
            ehlo_domain,
            timeout,
            allow_private,
        })
    }

    /// Replace the SMTP port.
    ///
    /// # Errors
    /// Returns a validation error when the port is zero.
    pub fn with_port(mut self, port: u16) -> HermesResult<Self> {
        if port == 0 {
            return Err(HermesError::Validation(
                "SMTP port must be non-zero".to_owned(),
            ));
        }
        self.port = port;
        Ok(self)
    }

    /// Replace the complete-transaction timeout.
    ///
    /// # Errors
    /// Returns a validation error unless the timeout is between
    /// [`MAILBOX_MIN_TIMEOUT`] and [`MAILBOX_MAX_TIMEOUT`].
    pub fn with_timeout(mut self, timeout: Duration) -> HermesResult<Self> {
        validate_mailbox_timeout(timeout)?;
        self.timeout = timeout;
        Ok(self)
    }

    /// Validated SMTP hostname.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// SMTP port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Configured transport-security mode.
    pub fn tls_mode(&self) -> MailboxTlsMode {
        self.tls_mode
    }

    /// Validated sender address.
    pub fn from_address(&self) -> &str {
        &self.from_address
    }

    /// Complete-transaction timeout.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Whether both credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.username.is_empty() && !self.password.is_empty()
    }

    /// Register SMTP credentials for exact-match redaction without exposing them.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("EMAIL_SMTP_USER", self.username.as_str())?;
        scope.set("EMAIL_SMTP_PASSWORD", self.password.as_str())?;
        Ok(())
    }

    /// Revalidate the stored configuration.
    fn revalidate(&self) -> HermesResult<()> {
        normalize_mailbox_host(&self.host)?;
        if self.port == 0 {
            return Err(HermesError::Validation(
                "SMTP port must be non-zero".to_owned(),
            ));
        }
        validate_mailbox_timeout(self.timeout)?;
        validate_mailbox_secret("SMTP username", self.username.as_str())?;
        validate_mailbox_secret("SMTP password", self.password.as_str())?;
        let from_address = validate_email_address(&self.from_address)?;
        let Some((_, domain)) = from_address.split_once('@') else {
            return Err(HermesError::Validation(
                "SMTP sender address must contain a domain".to_owned(),
            ));
        };
        normalize_mailbox_host(domain)?;
        normalize_mailbox_host(&self.ehlo_domain)?;
        if self.tls_mode == MailboxTlsMode::PlaintextForTest
            && (!self.allow_private || !is_strict_loopback_host_literal(&self.host))
        {
            return Err(HermesError::Security(
                "SMTP plaintext test transport requires literal 127.0.0.1 or ::1".to_owned(),
            ));
        }
        Ok(())
    }

    /// Scrub credentials and control characters from server response text.
    fn scrub_detail(&self, raw: &str) -> String {
        scrub_mailbox_detail(raw, self.username.as_str(), self.password.as_str())
    }
}

impl fmt::Debug for SmtpConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SmtpConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("tls_mode", &self.tls_mode)
            .field("username", &"[REDACTED]")
            .field("password", &"[REDACTED]")
            .field("from_address", &self.from_address)
            .field("ehlo_domain", &self.ehlo_domain)
            .field("timeout", &self.timeout)
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// Validated IMAP4rev1 polling configuration.
///
/// Credentials are held in [`Zeroizing`] buffers and redacted from [`Debug`].
#[derive(Clone)]
pub struct ImapConfig {
    /// Validated hostname or IP literal.
    host: String,
    /// Non-zero IMAP port.
    port: u16,
    /// Implicit TLS, mandatory STARTTLS, or literal-loopback plaintext tests.
    tls_mode: MailboxTlsMode,
    /// Authentication username.
    username: Zeroizing<String>,
    /// Authentication password.
    password: Zeroizing<String>,
    /// Validated mailbox name.
    mailbox: String,
    /// Maximum UIDs fetched in one poll.
    max_messages_per_poll: usize,
    /// Whether the RFC 5322 From header is trusted.
    trust_from_header: bool,
    /// Trusted RFC 8601 authentication service identifier, when required.
    authserv_id: Option<String>,
    /// Whether isolated internal MTAs or tests may skip MTA authentication.
    allow_unauthenticated_from: bool,
    /// Complete-transaction timeout.
    timeout: Duration,
    /// Whether strict loopback test access is permitted.
    allow_private: bool,
}

impl ImapConfig {
    /// Build an implicit-TLS IMAP configuration for `INBOX` on port 993.
    ///
    /// The `From` header remains untrusted by default, preserving the
    /// fail-closed `EMAIL_TRUST_FROM_HEADER` semantics.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe host or credential.
    pub fn new(
        host: impl AsRef<str>,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        Ok(Self {
            host: normalize_mailbox_host(host.as_ref())?,
            port: IMAP_DEFAULT_IMPLICIT_TLS_PORT,
            tls_mode: MailboxTlsMode::ImplicitTls,
            username: validate_mailbox_secret("IMAP username", username.as_ref())?,
            password: validate_mailbox_secret("IMAP password", password.as_ref())?,
            mailbox: "INBOX".to_owned(),
            max_messages_per_poll: IMAP_DEFAULT_MAX_MESSAGES_PER_POLL,
            trust_from_header: false,
            authserv_id: None,
            allow_unauthenticated_from: false,
            timeout: MAILBOX_DEFAULT_TIMEOUT,
            allow_private: false,
        })
    }

    /// Build a plaintext IMAP configuration for a literal loopback test peer.
    ///
    /// `host` must be exactly `127.0.0.1`, `::1`, or `[::1]` after trimming.
    /// The RFC 5322 `From` header remains untrusted until explicitly enabled.
    ///
    /// # Errors
    /// Returns a security refusal for a non-literal-loopback host and the same
    /// validation errors as [`ImapConfig::new`].
    pub fn new_plaintext_for_test(
        host: impl AsRef<str>,
        port: u16,
        username: impl AsRef<str>,
        password: impl AsRef<str>,
    ) -> HermesResult<Self> {
        if !is_strict_loopback_host_literal(host.as_ref()) {
            return Err(HermesError::Security(
                "IMAP plaintext test transport requires literal 127.0.0.1 or ::1".to_owned(),
            ));
        }
        if port == 0 {
            return Err(HermesError::Validation(
                "IMAP port must be non-zero".to_owned(),
            ));
        }
        Ok(Self {
            host: normalize_mailbox_host(host.as_ref())?,
            port,
            tls_mode: MailboxTlsMode::PlaintextForTest,
            username: validate_mailbox_secret("IMAP username", username.as_ref())?,
            password: validate_mailbox_secret("IMAP password", password.as_ref())?,
            mailbox: "INBOX".to_owned(),
            max_messages_per_poll: IMAP_DEFAULT_MAX_MESSAGES_PER_POLL,
            trust_from_header: false,
            authserv_id: None,
            allow_unauthenticated_from: false,
            timeout: MAILBOX_DEFAULT_TIMEOUT,
            allow_private: true,
        })
    }

    /// Replace the IMAP port.
    ///
    /// # Errors
    /// Returns a validation error when the port is zero.
    pub fn with_port(mut self, port: u16) -> HermesResult<Self> {
        if port == 0 {
            return Err(HermesError::Validation(
                "IMAP port must be non-zero".to_owned(),
            ));
        }
        self.port = port;
        Ok(self)
    }

    /// Replace and validate the mailbox name.
    ///
    /// # Errors
    /// Returns a validation error for controls, CR, LF, NUL, quotes, an empty
    /// name, or a name longer than 128 characters.
    pub fn with_mailbox(mut self, mailbox: impl AsRef<str>) -> HermesResult<Self> {
        let mailbox = validate_mailbox_name(mailbox.as_ref())?;
        mailbox.clone_into(&mut self.mailbox);
        Ok(self)
    }

    /// Set the maximum number of messages fetched in one poll.
    ///
    /// # Errors
    /// Returns a validation error unless the value is between 1 and
    /// [`IMAP_MAX_MESSAGES_PER_POLL`].
    pub fn with_max_messages_per_poll(mut self, maximum: usize) -> HermesResult<Self> {
        if !(1..=IMAP_MAX_MESSAGES_PER_POLL).contains(&maximum) {
            return Err(HermesError::Validation(format!(
                "IMAP max messages per poll must be between 1 and {IMAP_MAX_MESSAGES_PER_POLL}"
            )));
        }
        self.max_messages_per_poll = maximum;
        Ok(self)
    }

    /// Set whether the RFC 5322 `From` header is trusted.
    pub fn with_trust_from_header(mut self, trust: bool) -> Self {
        self.trust_from_header = trust;
        self
    }

    /// Require per-message DMARC verification from one trusted MTA.
    ///
    /// # Errors
    /// Returns a validation error for an empty, oversized, whitespace-bearing,
    /// control-bearing, or semicolon-bearing authentication service identifier.
    pub fn with_authserv_id(mut self, authserv_id: impl AsRef<str>) -> HermesResult<Self> {
        self.authserv_id = Some(validate_authserv_id(authserv_id.as_ref())?.to_owned());
        Ok(self)
    }

    /// Allow an isolated internal MTA or test to use `From` without DMARC proof.
    ///
    /// This mode is unsafe on public internet mailboxes because senders can forge
    /// `From`. Enable it only where an isolated trusted MTA controls every message.
    #[must_use]
    pub fn with_allow_unauthenticated_from(mut self, allow: bool) -> Self {
        self.allow_unauthenticated_from = allow;
        self
    }

    /// Replace the complete-transaction timeout.
    ///
    /// # Errors
    /// Returns a validation error unless the timeout is between
    /// [`MAILBOX_MIN_TIMEOUT`] and [`MAILBOX_MAX_TIMEOUT`].
    pub fn with_timeout(mut self, timeout: Duration) -> HermesResult<Self> {
        validate_mailbox_timeout(timeout)?;
        self.timeout = timeout;
        Ok(self)
    }

    /// Validated IMAP hostname.
    pub fn host(&self) -> &str {
        &self.host
    }

    /// IMAP port.
    pub fn port(&self) -> u16 {
        self.port
    }

    /// Configured transport-security mode.
    pub fn tls_mode(&self) -> MailboxTlsMode {
        self.tls_mode
    }

    /// Validated mailbox name.
    pub fn mailbox(&self) -> &str {
        &self.mailbox
    }

    /// Maximum UIDs fetched in one poll.
    pub fn max_messages_per_poll(&self) -> usize {
        self.max_messages_per_poll
    }

    /// Whether the RFC 5322 `From` header is trusted.
    pub fn trust_from_header(&self) -> bool {
        self.trust_from_header
    }

    /// Trusted MTA authentication service identifier, when configured.
    pub fn authserv_id(&self) -> Option<&str> {
        self.authserv_id.as_deref()
    }

    /// Whether this isolated configuration permits unauthenticated `From` use.
    pub fn allows_unauthenticated_from(&self) -> bool {
        self.allow_unauthenticated_from
    }

    /// Complete-transaction timeout.
    pub fn timeout(&self) -> Duration {
        self.timeout
    }

    /// Whether both credentials are populated.
    pub fn has_credentials(&self) -> bool {
        !self.username.is_empty() && !self.password.is_empty()
    }

    /// Register IMAP credentials for exact-match redaction without exposing them.
    pub fn register_redaction(&self, scope: &mut hermes_core::SecretScope) -> HermesResult<()> {
        scope.set("EMAIL_IMAP_USER", self.username.as_str())?;
        scope.set("EMAIL_IMAP_PASSWORD", self.password.as_str())?;
        Ok(())
    }

    /// Revalidate the stored configuration.
    fn revalidate(&self) -> HermesResult<()> {
        normalize_mailbox_host(&self.host)?;
        if self.port == 0 {
            return Err(HermesError::Validation(
                "IMAP port must be non-zero".to_owned(),
            ));
        }
        validate_mailbox_timeout(self.timeout)?;
        validate_mailbox_secret("IMAP username", self.username.as_str())?;
        validate_mailbox_secret("IMAP password", self.password.as_str())?;
        validate_mailbox_name(&self.mailbox)?;
        if !(1..=IMAP_MAX_MESSAGES_PER_POLL).contains(&self.max_messages_per_poll) {
            return Err(HermesError::Validation(format!(
                "IMAP max messages per poll must be between 1 and {IMAP_MAX_MESSAGES_PER_POLL}"
            )));
        }
        if let Some(authserv_id) = self.authserv_id.as_deref() {
            validate_authserv_id(authserv_id)?;
        }
        if self.authserv_id.is_some() && self.allow_unauthenticated_from {
            return Err(HermesError::Config(
                "authenticated and unauthenticated Email mailbox From modes are mutually exclusive"
                    .to_owned(),
            ));
        }
        if self.trust_from_header && self.authserv_id.is_none() && !self.allow_unauthenticated_from
        {
            return Err(HermesError::Config(
                "trusted Email mailbox From requires EMAIL_IMAP_AUTH_SERV_ID or the explicitly unsafe EMAIL_TRUST_UNAUTHENTICATED_MAILBOX_FROM=true"
                    .to_owned(),
            ));
        }
        if self.tls_mode == MailboxTlsMode::PlaintextForTest
            && (!self.allow_private || !is_strict_loopback_host_literal(&self.host))
        {
            return Err(HermesError::Security(
                "IMAP plaintext test transport requires literal 127.0.0.1 or ::1".to_owned(),
            ));
        }
        Ok(())
    }

    /// Scrub credentials and control characters from server response text.
    fn scrub_detail(&self, raw: &str) -> String {
        scrub_mailbox_detail(raw, self.username.as_str(), self.password.as_str())
    }
}

impl fmt::Debug for ImapConfig {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ImapConfig")
            .field("host", &self.host)
            .field("port", &self.port)
            .field("tls_mode", &self.tls_mode)
            .field("username", &"[REDACTED]")
            .field("password", &"[REDACTED]")
            .field("mailbox", &self.mailbox)
            .field("max_messages_per_poll", &self.max_messages_per_poll)
            .field("trust_from_header", &self.trust_from_header)
            .field("authserv_id", &self.authserv_id)
            .field(
                "allow_unauthenticated_from",
                &self.allow_unauthenticated_from,
            )
            .field("timeout", &self.timeout)
            .field("allow_private", &self.allow_private)
            .finish()
    }
}

/// One validated plain-text SMTP message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SmtpMessage {
    /// Validated recipient address.
    to: String,
    /// Optional validated subject.
    subject: Option<String>,
    /// Plain-text message body.
    body: String,
    /// Optional validated reply message identifier.
    in_reply_to: Option<String>,
    /// Validated thread references.
    references: Vec<String>,
}

impl SmtpMessage {
    /// Build a message without optional headers.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe recipient or body.
    pub fn new(to: impl AsRef<str>, body: impl Into<String>) -> HermesResult<Self> {
        let to = validate_email_address(to.as_ref())?.to_owned();
        let body = body.into();
        validate_smtp_body(&body)?;
        Ok(Self {
            to,
            subject: None,
            body,
            in_reply_to: None,
            references: Vec::new(),
        })
    }

    /// Set and validate the subject header.
    ///
    /// # Errors
    /// Returns a validation error for controls, line breaks, bidi/format
    /// characters, an empty subject, or an overlong subject.
    pub fn with_subject(mut self, subject: impl AsRef<str>) -> HermesResult<Self> {
        self.subject = Some(
            validate_header_value("email subject", subject.as_ref(), EMAIL_MAX_SUBJECT_CHARS)?
                .to_owned(),
        );
        Ok(self)
    }

    /// Set and validate the `In-Reply-To` header.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe message identifier.
    pub fn with_in_reply_to(mut self, in_reply_to: impl AsRef<str>) -> HermesResult<Self> {
        self.in_reply_to =
            Some(validate_message_id_header("email in_reply_to", in_reply_to.as_ref())?.to_owned());
        Ok(self)
    }

    /// Append one validated `References` identifier.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe identifier or when the
    /// reference bound is reached.
    pub fn with_reference(mut self, reference: impl AsRef<str>) -> HermesResult<Self> {
        if self.references.len() >= EMAIL_MAX_REFERENCES {
            return Err(HermesError::Validation(format!(
                "email references must contain at most {EMAIL_MAX_REFERENCES} identifiers"
            )));
        }
        self.references
            .push(validate_message_id_header("email reference", reference.as_ref())?.to_owned());
        Ok(self)
    }

    /// Replace all validated `References` identifiers.
    ///
    /// # Errors
    /// Returns a validation error for an unsafe or oversized reference list.
    pub fn with_references<I, S>(mut self, references: I) -> HermesResult<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut validated = Vec::new();
        for reference in references {
            if validated.len() >= EMAIL_MAX_REFERENCES {
                return Err(HermesError::Validation(format!(
                    "email references must contain at most {EMAIL_MAX_REFERENCES} identifiers"
                )));
            }
            validated.push(
                validate_message_id_header("email reference", reference.as_ref())?.to_owned(),
            );
        }
        self.references = validated;
        Ok(self)
    }

    /// Validated recipient address.
    pub fn to(&self) -> &str {
        &self.to
    }

    /// Optional validated subject.
    pub fn subject(&self) -> Option<&str> {
        self.subject.as_deref()
    }

    /// Plain-text message body.
    pub fn body(&self) -> &str {
        &self.body
    }

    /// Optional validated reply identifier.
    pub fn in_reply_to(&self) -> Option<&str> {
        self.in_reply_to.as_deref()
    }

    /// Validated thread references.
    pub fn references(&self) -> &[String] {
        &self.references
    }
}

/// Pure-Rust SMTP submission client.
#[derive(Clone)]
pub struct SmtpClient {
    /// Validated configuration.
    config: SmtpConfig,
}

impl SmtpClient {
    /// Build a client from validated configuration.
    ///
    /// # Errors
    /// Returns a validation or security error when the stored configuration is
    /// no longer usable.
    pub fn new(config: SmtpConfig) -> HermesResult<Self> {
        config.revalidate()?;
        Ok(Self { config })
    }

    /// Validated client configuration.
    pub fn config(&self) -> &SmtpConfig {
        &self.config
    }

    /// Connect to the configured server, establish the required TLS layer, and
    /// send one message.
    ///
    /// # Errors
    /// Returns validation errors before network I/O, a security refusal for an
    /// unsafe destination or downgrade attempt, a timeout when the
    /// complete-transaction deadline expires, and protocol or I/O errors for
    /// malformed or failed exchanges.
    pub async fn send(&self, message: &SmtpMessage) -> HermesResult<()> {
        let deadline = mailbox_transaction_deadline(self.config.timeout);
        build_smtp_data(&self.config, message)?;
        let stream = connect_pinned_tcp(
            self.config.host.as_str(),
            self.config.port,
            deadline,
            self.config.allow_private,
        )
        .await?;
        match self.config.tls_mode {
            MailboxTlsMode::ImplicitTls => {
                let tls = mailbox_tls_connect(stream, self.config.host.as_str(), deadline).await?;
                self.send_prepared(tls, message, deadline).await
            }
            MailboxTlsMode::StartTls | MailboxTlsMode::PlaintextForTest => {
                self.send_prepared(stream, message, deadline).await
            }
        }
    }

    /// Send one message over an already connected asynchronous stream.
    ///
    /// For implicit TLS the stream must already be a validated TLS transport,
    /// such as `TlsStream<TcpStream>`. For STARTTLS the stream is plaintext and
    /// is upgraded after the first `EHLO`; the literal-loopback test transport
    /// stays plaintext. This permits deterministic `tokio::io::duplex`
    /// exchanges and real TLS over `TlsStream<TcpStream>`. This method is
    /// compiled only under unit tests so production code cannot
    /// supply an arbitrary transport that bypasses TLS or SSRF validation.
    ///
    /// # Errors
    /// Returns the same errors as [`SmtpClient::send`].
    #[cfg(test)]
    async fn send_over_stream<S>(&self, stream: S, message: &SmtpMessage) -> HermesResult<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let deadline = mailbox_transaction_deadline(self.config.timeout);
        self.send_prepared(stream, message, deadline).await
    }

    /// Run the SMTP state machine over one connected transport.
    async fn send_prepared<S>(
        &self,
        stream: S,
        message: &SmtpMessage,
        deadline: Instant,
    ) -> HermesResult<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let data = build_smtp_data(&self.config, message)?;
        let mut reader = MailboxReader::new(stream, deadline);

        let greeting = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if greeting.code != 220 {
            return Err(smtp_response_error(
                "SMTP greeting",
                &greeting,
                &self.config,
            ));
        }

        let mut capabilities = self.send_ehlo(&mut reader).await?;
        if self.config.tls_mode == MailboxTlsMode::StartTls {
            if !capabilities.starttls {
                return Err(HermesError::Security(
                    "SMTP server did not advertise STARTTLS; refusing plaintext downgrade"
                        .to_owned(),
                ));
            }
            reader.write_line("STARTTLS").await?;
            let response = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
            if response.code != 220 {
                return Err(HermesError::Security(format!(
                    "SMTP STARTTLS was refused with reply {}: {}",
                    response.code,
                    self.config.scrub_detail(&response.detail())
                )));
            }
            reader.upgrade_to_tls(self.config.host.as_str()).await?;
            capabilities = self.send_ehlo(&mut reader).await?;
        }

        self.authenticate(&mut reader, &capabilities).await?;

        let from = validate_email_address(&self.config.from_address)?;
        let to = validate_email_address(message.to())?;
        reader.write_line(&format!("MAIL FROM:<{from}>")).await?;
        let response = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if response.code != 250 {
            return Err(smtp_response_error(
                "SMTP MAIL FROM",
                &response,
                &self.config,
            ));
        }

        reader.write_line(&format!("RCPT TO:<{to}>")).await?;
        let response = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if !matches!(response.code, 250 | 251) {
            return Err(smtp_response_error("SMTP RCPT TO", &response, &self.config));
        }

        reader.write_line("DATA").await?;
        let response = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if response.code != 354 {
            return Err(smtp_response_error("SMTP DATA", &response, &self.config));
        }

        reader.write_bytes(data.as_bytes()).await?;
        let response = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if response.code != 250 {
            return Err(smtp_response_error(
                "SMTP DATA completion",
                &response,
                &self.config,
            ));
        }

        reader.write_line("QUIT").await?;
        let response = read_smtp_response(&mut reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if response.code != 221 {
            return Err(smtp_response_error("SMTP QUIT", &response, &self.config));
        }
        Ok(())
    }

    /// Send `EHLO` and parse the advertised capabilities.
    async fn send_ehlo<S>(&self, reader: &mut MailboxReader<S>) -> HermesResult<SmtpCapabilities>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        reader
            .write_line(&format!("EHLO {}", self.config.ehlo_domain))
            .await?;
        let response = read_smtp_response(reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
        if response.code != 250 {
            return Err(smtp_response_error("SMTP EHLO", &response, &self.config));
        }
        Ok(SmtpCapabilities::parse(&response))
    }

    /// Authenticate with `AUTH PLAIN` or the advertised `AUTH LOGIN` fallback.
    async fn authenticate<S>(
        &self,
        reader: &mut MailboxReader<S>,
        capabilities: &SmtpCapabilities,
    ) -> HermesResult<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        if capabilities.auth_plain {
            let plain = smtp_plain_credentials(
                self.config.username.as_str(),
                self.config.password.as_str(),
            );
            let payload = Zeroizing::new(STANDARD.encode(plain.as_str().as_bytes()));
            let command = Zeroizing::new(format!("AUTH PLAIN {}", payload.as_str()));
            reader.write_line(command.as_str()).await?;
            let response = read_smtp_response(reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
            if response.code != 235 {
                return Err(self.authentication_error(&response));
            }
            return Ok(());
        }

        if capabilities.auth_login {
            reader.write_line("AUTH LOGIN").await?;
            let response = read_smtp_response(reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
            if response.code != 334 {
                return Err(self.authentication_error(&response));
            }

            let username =
                Zeroizing::new(STANDARD.encode(self.config.username.as_str().as_bytes()));
            reader.write_line(username.as_str()).await?;
            let response = read_smtp_response(reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
            if response.code != 334 {
                return Err(self.authentication_error(&response));
            }

            let password =
                Zeroizing::new(STANDARD.encode(self.config.password.as_str().as_bytes()));
            reader.write_line(password.as_str()).await?;
            let response = read_smtp_response(reader, SMTP_MAX_REPLY_LINE_BYTES).await?;
            if response.code != 235 {
                return Err(self.authentication_error(&response));
            }
            return Ok(());
        }

        Err(HermesError::Security(
            "SMTP server did not advertise a supported AUTH mechanism".to_owned(),
        ))
    }

    /// Build a credential-scrubbed authentication failure.
    fn authentication_error(&self, response: &SmtpResponse) -> HermesError {
        HermesError::Security(format!(
            "SMTP authentication failed with reply {}: {}",
            response.code,
            self.config.scrub_detail(&response.detail())
        ))
    }
}

impl fmt::Debug for SmtpClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("SmtpClient")
            .field("config", &self.config)
            .finish_non_exhaustive()
    }
}

/// One authorized unseen IMAP message with its threading and replay metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmailMailboxMessage {
    /// Generic inbound message used by gateway dispatch.
    pub inbound: InboundMessage,
    /// Parsed RFC 5322 fields used to construct a threaded reply.
    pub rfc5322: EmailRfc5322Message,
    /// Sender-scoped provider id, or a mailbox-scoped UID fallback.
    pub event_id: String,
    /// IMAP UID that supplied this message.
    pub uid: u32,
    /// UID validity generation from the mailbox selection that supplied this message.
    pub uidvalidity: Option<u32>,
}

impl EmailMailboxMessage {
    /// Consume the metadata and return the generic inbound message.
    #[must_use]
    pub fn into_inbound(self) -> InboundMessage {
        self.inbound
    }
}

type SkippedUidCache = Arc<Mutex<VecDeque<(Option<u32>, u32)>>>;

/// Pure-Rust IMAP4rev1 unseen-mailbox poller.
#[derive(Clone)]
pub struct ImapClient {
    /// Validated configuration.
    config: ImapConfig,
    /// Inbound sender authorization.
    auth: PairingAuth,
    /// Whether the gateway owns sender authorization and durable replay claims.
    gateway_managed_pairing: bool,
    /// Bounded FIFO of generation-scoped UIDs that were rejected or unpaired.
    ///
    /// The queue is shared by every clone so pairing a sender reopens the mail
    /// that was skipped while that sender was still unpaired.
    skipped_uids: SkippedUidCache,
}

impl ImapClient {
    /// Build a client from validated configuration and pairing material.
    ///
    /// # Errors
    /// Returns a validation or security error when the configuration is no
    /// longer usable or the pairing secret is invalid.
    pub fn new(config: ImapConfig, pairing: impl IntoPairingGate) -> HermesResult<Self> {
        Self::build(config, pairing, false)
    }

    /// Build a client whose sender authorization and durable replay claims are
    /// enforced by the supervising gateway.
    ///
    /// Every structurally valid message is returned so the gateway can process
    /// pairing commands and apply `allow_from` before running a turn.
    ///
    /// # Errors
    /// Returns a validation or security error when the configuration is not usable.
    pub fn new_with_gateway_managed_pairing(config: ImapConfig) -> HermesResult<Self> {
        Self::build(config, "gateway-managed-email-pairing", true)
    }

    fn build(
        config: ImapConfig,
        pairing: impl IntoPairingGate,
        gateway_managed_pairing: bool,
    ) -> HermesResult<Self> {
        config.revalidate()?;
        Ok(Self {
            config,
            auth: PairingAuth::new(pairing)?,
            gateway_managed_pairing,
            skipped_uids: Arc::new(Mutex::new(VecDeque::new())),
        })
    }

    /// Validated client configuration.
    pub fn config(&self) -> &ImapConfig {
        &self.config
    }

    /// Refuse to poll unless the RFC 5322 `From` header is explicitly trusted.
    fn ensure_trusted_from_header(&self) -> HermesResult<()> {
        if self.config.trust_from_header {
            return Ok(());
        }
        Err(HermesError::Security(format!(
            "email RFC 5322 ingress requires {EMAIL_TRUST_FROM_HEADER_ENV}=true to trust the From header"
        )))
    }

    /// Borrow the skipped-UID queue, recovering a poisoned lock.
    fn skipped_uid_guard(&self) -> MutexGuard<'_, VecDeque<(Option<u32>, u32)>> {
        self.skipped_uids
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }

    /// Remember one UID as skipped, evicting the oldest entry at the bound.
    fn skip_uid(&self, uidvalidity: Option<u32>, uid: u32) {
        let key = (uidvalidity, uid);
        let mut skipped = self.skipped_uid_guard();
        if skipped.contains(&key) {
            return;
        }
        while skipped.len() >= IMAP_MAX_SKIPPED_UIDS {
            skipped.pop_front();
        }
        skipped.push_back(key);
    }

    /// Whether a UID was skipped by an earlier poll in the same generation.
    fn uid_is_skipped(&self, uidvalidity: Option<u32>, uid: u32) -> bool {
        self.skipped_uid_guard().contains(&(uidvalidity, uid))
    }

    /// Forget every skipped UID after a successful pairing.
    fn clear_skipped_uids(&self) {
        self.skipped_uid_guard().clear();
    }

    /// Connect to the configured mailbox, poll unseen messages, and log out.
    ///
    /// # Errors
    /// Returns validation errors, a security refusal for an unsafe destination,
    /// downgrade, untrusted sender, or oversized literal, a timeout when the
    /// complete-transaction deadline expires, and protocol or I/O errors for
    /// malformed exchanges.
    pub async fn poll_unseen(&self) -> HermesResult<Vec<InboundMessage>> {
        Ok(self
            .poll_unseen_with_metadata()
            .await?
            .into_iter()
            .map(EmailMailboxMessage::into_inbound)
            .collect())
    }

    /// Connect to the configured mailbox, poll unseen messages, preserve
    /// threading metadata, and retain the legacy immediate `\Seen` behavior.
    ///
    /// # Errors
    /// Returns the same errors as [`ImapClient::poll_unseen`].
    pub async fn poll_unseen_with_metadata(&self) -> HermesResult<Vec<EmailMailboxMessage>> {
        self.poll_unseen_with_metadata_mode(true).await
    }

    /// Fetch unseen messages without changing their IMAP flags.
    ///
    /// The gateway uses this mode so only accepted or duplicate messages are
    /// later acknowledged through [`ImapClient::mark_seen_for_uidvalidity`].
    ///
    /// # Errors
    /// Returns the same errors as [`ImapClient::poll_unseen`].
    pub async fn poll_unseen_without_marking_seen(&self) -> HermesResult<Vec<EmailMailboxMessage>> {
        self.poll_unseen_with_metadata_mode(false).await
    }

    async fn poll_unseen_with_metadata_mode(
        &self,
        mark_seen: bool,
    ) -> HermesResult<Vec<EmailMailboxMessage>> {
        self.ensure_trusted_from_header()?;
        if self.config.tls_mode == MailboxTlsMode::StartTls {
            return Err(HermesError::Security(
                "IMAP STARTTLS is not configured; implicit TLS is required".to_owned(),
            ));
        }
        let deadline = mailbox_transaction_deadline(self.config.timeout);
        let stream = connect_pinned_tcp(
            self.config.host.as_str(),
            self.config.port,
            deadline,
            self.config.allow_private,
        )
        .await?;
        match self.config.tls_mode {
            MailboxTlsMode::ImplicitTls => {
                let tls = mailbox_tls_connect(stream, self.config.host.as_str(), deadline).await?;
                self.poll_prepared(tls, deadline, mark_seen).await
            }
            MailboxTlsMode::StartTls => Err(HermesError::Security(
                "IMAP STARTTLS is not configured; implicit TLS is required".to_owned(),
            )),
            MailboxTlsMode::PlaintextForTest => {
                self.poll_prepared(stream, deadline, mark_seen).await
            }
        }
    }

    /// Mark accepted or duplicate UIDs when no UID validity generation is advertised.
    ///
    /// # Errors
    /// Returns the same errors as [`ImapClient::mark_seen_for_uidvalidity`].
    pub async fn mark_seen(&self, uids: &[u32]) -> HermesResult<()> {
        let _ = self.mark_seen_for_uidvalidity(None, uids).await?;
        Ok(())
    }

    /// Mark UIDs only when the selected mailbox has the expected UID validity generation.
    ///
    /// Returns `false` without sending `UID STORE` when the generations differ.
    ///
    /// # Errors
    /// An empty batch is a no-op. Returns a validation error for zero, duplicate,
    /// or over-batch UIDs, and transport, protocol, timeout, or server errors.
    pub async fn mark_seen_for_uidvalidity(
        &self,
        expected_uidvalidity: Option<u32>,
        uids: &[u32],
    ) -> HermesResult<bool> {
        if uids.is_empty() {
            return Ok(true);
        }
        if uids.len() > self.config.max_messages_per_poll
            || uids.contains(&0)
            || uids
                .iter()
                .enumerate()
                .any(|(index, uid)| uids[..index].contains(uid))
        {
            return Err(HermesError::Validation(
                "IMAP seen update requires unique nonzero UIDs within one poll batch".to_owned(),
            ));
        }
        self.ensure_trusted_from_header()?;
        if self.config.tls_mode == MailboxTlsMode::StartTls {
            return Err(HermesError::Security(
                "IMAP STARTTLS is not configured; implicit TLS is required".to_owned(),
            ));
        }
        let deadline = mailbox_transaction_deadline(self.config.timeout);
        let stream = connect_pinned_tcp(
            self.config.host.as_str(),
            self.config.port,
            deadline,
            self.config.allow_private,
        )
        .await?;
        match self.config.tls_mode {
            MailboxTlsMode::ImplicitTls => {
                let tls = mailbox_tls_connect(stream, self.config.host.as_str(), deadline).await?;
                self.mark_seen_prepared(tls, expected_uidvalidity, uids, deadline)
                    .await
            }
            MailboxTlsMode::StartTls => Err(HermesError::Security(
                "IMAP STARTTLS is not configured; implicit TLS is required".to_owned(),
            )),
            MailboxTlsMode::PlaintextForTest => {
                self.mark_seen_prepared(stream, expected_uidvalidity, uids, deadline)
                    .await
            }
        }
    }

    /// Poll unseen messages over an already connected asynchronous stream.
    ///
    /// For implicit TLS the stream must already be a validated TLS transport,
    /// such as `TlsStream<TcpStream>`. The literal-loopback test transport stays
    /// plaintext. This allows deterministic `tokio::io::duplex` exchanges and
    /// real TLS over `TlsStream<TcpStream>`. This method is compiled only under
    /// unit tests so production code cannot
    /// supply an arbitrary transport that bypasses TLS or SSRF validation.
    ///
    /// # Errors
    /// Returns the same errors as [`ImapClient::poll_unseen`].
    #[cfg(test)]
    async fn poll_unseen_over_stream<S>(&self, stream: S) -> HermesResult<Vec<InboundMessage>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        self.ensure_trusted_from_header()?;
        if self.config.tls_mode == MailboxTlsMode::StartTls {
            return Err(HermesError::Security(
                "IMAP STARTTLS is not configured; implicit TLS is required".to_owned(),
            ));
        }
        let deadline = mailbox_transaction_deadline(self.config.timeout);
        Ok(self
            .poll_prepared(stream, deadline, true)
            .await?
            .into_iter()
            .map(EmailMailboxMessage::into_inbound)
            .collect())
    }

    /// Log in and select the configured mailbox over one connected transport.
    async fn open_session<S>(
        &self,
        stream: S,
        deadline: Instant,
    ) -> HermesResult<(ImapSession<'_, S>, Option<u32>)>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut reader = MailboxReader::new(stream, deadline);
        let greeting = reader.read_line(IMAP_MAX_GREETING_BYTES).await?;
        if !imap_literal_prefix(&greeting, b"* OK") {
            return Err(HermesError::Security(format!(
                "IMAP server greeting was not an untagged OK: {}",
                self.config.scrub_detail(&imap_line_detail(&greeting))
            )));
        }
        let mut session = ImapSession {
            reader,
            config: &self.config,
            next_tag: 1,
        };
        session.login().await?;
        let uidvalidity = session.select().await?;
        Ok((session, uidvalidity))
    }

    /// Run the IMAP polling state machine over one connected transport.
    async fn poll_prepared<S>(
        &self,
        stream: S,
        deadline: Instant,
        mark_seen: bool,
    ) -> HermesResult<Vec<EmailMailboxMessage>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        self.ensure_trusted_from_header()?;
        let (mut session, uidvalidity) = self.open_session(stream, deadline).await?;
        let skipped_uids: Vec<u32> = self
            .skipped_uid_guard()
            .iter()
            .filter_map(|(generation, uid)| (*generation == uidvalidity).then_some(*uid))
            .collect();
        let uids = session.search_unseen(&skipped_uids).await?;
        let mut messages = Vec::new();
        for uid in uids {
            if self.uid_is_skipped(uidvalidity, uid) {
                continue;
            }
            let raw = match session.fetch_message(uid).await {
                Ok(raw) => raw,
                Err(ImapFetchFailure::PerMessage(error)) => {
                    self.skip_uid(uidvalidity, uid);
                    if messages.is_empty() {
                        return Err(error);
                    }
                    break;
                }
                Err(ImapFetchFailure::Fatal(error)) => {
                    if messages.is_empty() {
                        return Err(error);
                    }
                    break;
                }
            };
            let Ok((authentication_results, raw)) = prepare_authentication_results(&raw) else {
                self.skip_uid(uidvalidity, uid);
                continue;
            };
            let Ok(parsed) = parse_rfc5322_message(&raw, self.config.trust_from_header) else {
                self.skip_uid(uidvalidity, uid);
                continue;
            };
            if let Some(trusted_authserv_id) = self.config.authserv_id.as_deref()
                && verify_authentication_results(
                    authentication_results.as_deref(),
                    &parsed.from,
                    trusted_authserv_id,
                )
                .is_err()
            {
                self.skip_uid(uidvalidity, uid);
                continue;
            }
            let inbound = InboundMessage::new(
                EMAIL_PLATFORM,
                parsed.from.as_str(),
                parsed.from.as_str(),
                parsed.text.clone(),
            );
            if !self.gateway_managed_pairing
                && self
                    .auth
                    .authorize(EMAIL_PLATFORM, &inbound.sender_id)
                    .is_err()
            {
                self.skip_uid(uidvalidity, uid);
                continue;
            }
            let event_id = parsed
                .message_id
                .as_ref()
                .and_then(|message_id| {
                    crate::webhook::scoped_event_id(
                        &parsed.from,
                        Some(&serde_json::Value::String(message_id.clone())),
                    )
                })
                .unwrap_or_else(|| {
                    imap_fallback_event_id(&self.config, uidvalidity.unwrap_or(0), uid)
                });
            let acknowledged = if mark_seen {
                session.mark_seen(uid).await
            } else {
                Ok(())
            };
            match acknowledged {
                Ok(()) => messages.push(EmailMailboxMessage {
                    inbound,
                    rfc5322: parsed,
                    event_id,
                    uid,
                    uidvalidity,
                }),
                Err(error) => {
                    if messages.is_empty() {
                        return Err(error);
                    }
                    break;
                }
            }
        }
        if messages.is_empty() {
            session.logout().await?;
        } else {
            let _ = session.logout().await;
        }
        Ok(messages)
    }

    /// Mark a bounded UID list after gateway acceptance.
    async fn mark_seen_prepared<S>(
        &self,
        stream: S,
        expected_uidvalidity: Option<u32>,
        uids: &[u32],
        deadline: Instant,
    ) -> HermesResult<bool>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let (mut session, current_uidvalidity) = self.open_session(stream, deadline).await?;
        if current_uidvalidity != expected_uidvalidity {
            session.logout().await?;
            return Ok(false);
        }
        for uid in uids {
            session.mark_seen(*uid).await?;
        }
        session.logout().await?;
        Ok(true)
    }

    /// Authorize an inbound message through the pairing gate.
    ///
    /// # Errors
    /// Returns a validation refusal for a foreign platform label or a security
    /// refusal when the sender has not completed pairing.
    pub fn authorize_inbound(&self, message: &InboundMessage) -> HermesResult<()> {
        if !message.platform.eq_ignore_ascii_case(EMAIL_PLATFORM) {
            return Err(HermesError::Validation(format!(
                "expected platform '{EMAIL_PLATFORM}', got '{}'",
                message.platform
            )));
        }
        if self.gateway_managed_pairing {
            Ok(())
        } else {
            self.auth.authorize(EMAIL_PLATFORM, &message.sender_id)
        }
    }

    /// Whether a sender has completed pairing.
    pub fn is_authorized(&self, sender_id: &str) -> bool {
        self.gateway_managed_pairing || self.auth.is_authorized(EMAIL_PLATFORM, sender_id)
    }

    /// Issue a fresh single-use pairing code.
    ///
    /// # Errors
    /// Returns an error when the gate's outstanding-code bound is reached.
    pub fn issue_pairing_code(&self) -> HermesResult<String> {
        self.auth.issue_code()
    }

    /// Redeem a pairing code for a sender address.
    ///
    /// A successful pairing forgets every skipped UID so mail that arrived
    /// while the sender was unpaired is fetched and delivered on the next poll.
    ///
    /// # Errors
    /// Returns a pairing error for an invalid, expired, or locked-out code.
    pub fn pair(&self, sender_id: &str, code: &str) -> HermesResult<()> {
        self.auth.pair(EMAIL_PLATFORM, sender_id, code)?;
        self.clear_skipped_uids();
        Ok(())
    }
}

impl fmt::Debug for ImapClient {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("ImapClient")
            .field("config", &self.config)
            .field("auth", &self.auth)
            .field("skipped_uids", &self.skipped_uid_guard().len())
            .finish_non_exhaustive()
    }
}

/// One bounded SMTP reply.
struct SmtpResponse {
    /// Three-digit status code.
    code: u16,
    /// Reply text lines without the status prefix.
    lines: Vec<String>,
}

impl SmtpResponse {
    /// Join reply lines for bounded, credential-scrubbed errors.
    fn detail(&self) -> String {
        self.lines.join(" | ")
    }
}

/// SMTP extension capabilities relevant to submission.
#[derive(Debug, Default)]
struct SmtpCapabilities {
    /// `STARTTLS` was advertised.
    starttls: bool,
    /// `AUTH PLAIN` was advertised.
    auth_plain: bool,
    /// `AUTH LOGIN` was advertised.
    auth_login: bool,
}

impl SmtpCapabilities {
    /// Parse capabilities from one `EHLO` reply.
    fn parse(response: &SmtpResponse) -> Self {
        let mut capabilities = Self::default();
        for line in &response.lines {
            let mut tokens = line.split_ascii_whitespace();
            let Some(keyword) = tokens.next() else {
                continue;
            };
            if keyword.eq_ignore_ascii_case("STARTTLS") {
                capabilities.starttls = true;
                continue;
            }
            let mut mechanisms = Vec::new();
            if keyword.eq_ignore_ascii_case("AUTH") {
                mechanisms.extend(tokens);
            } else if let Some((name, first)) = keyword.split_once('=')
                && name.eq_ignore_ascii_case("AUTH")
            {
                mechanisms.push(first);
                mechanisms.extend(tokens);
            }
            for mechanism in mechanisms {
                if mechanism.eq_ignore_ascii_case("PLAIN") {
                    capabilities.auth_plain = true;
                } else if mechanism.eq_ignore_ascii_case("LOGIN") {
                    capabilities.auth_login = true;
                }
            }
        }
        capabilities
    }
}

/// IMAP session state over one bounded reader.
struct ImapSession<'a, S> {
    /// Bounded protocol reader.
    reader: MailboxReader<S>,
    /// Polling configuration.
    config: &'a ImapConfig,
    /// Next numeric tag.
    next_tag: u16,
}

impl<S> ImapSession<'_, S>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    /// Allocate the next command tag.
    fn next_tag(&mut self) -> String {
        let tag = format!("A{:03}", self.next_tag);
        self.next_tag = self.next_tag.saturating_add(1);
        tag
    }

    /// Authenticate with synchronizing IMAP literals.
    async fn login(&mut self) -> HermesResult<()> {
        let tag = self.next_tag();
        let username = Zeroizing::new(self.config.username.as_str().to_owned());
        let password = Zeroizing::new(self.config.password.as_str().to_owned());
        self.reader
            .write_line(&format!("{tag} LOGIN {{{}}}", username.len()))
            .await?;
        self.expect_continuation(&tag, "IMAP LOGIN").await?;

        let mut first = Zeroizing::new(Vec::with_capacity(
            username
                .len()
                .saturating_add(password.len())
                .saturating_add(32),
        ));
        first.extend_from_slice(username.as_str().as_bytes());
        first.push(b' ');
        first.extend_from_slice(format!("{{{}}}\r\n", password.len()).as_bytes());
        self.reader.write_bytes(first.as_slice()).await?;
        self.expect_continuation(&tag, "IMAP LOGIN").await?;

        let mut second = Zeroizing::new(Vec::with_capacity(password.len().saturating_add(2)));
        second.extend_from_slice(password.as_str().as_bytes());
        second.extend_from_slice(b"\r\n");
        self.reader.write_bytes(second.as_slice()).await?;
        self.read_tagged_ok(&tag, "IMAP LOGIN").await?;
        Ok(())
    }

    /// Select the configured mailbox and capture its UID validity generation.
    async fn select(&mut self) -> HermesResult<Option<u32>> {
        let tag = self.next_tag();
        let mailbox = quote_imap_mailbox(&self.config.mailbox)?;
        self.reader
            .write_line(&format!("{tag} SELECT {mailbox}"))
            .await?;
        let lines = self.read_tagged_lines(&tag, "IMAP SELECT").await?;
        parse_imap_uidvalidity(&lines)
    }

    /// Search for unseen UIDs, filtering remembered UIDs before applying the
    /// configured maximum and bounding the number of inspected tokens.
    async fn search_unseen(&mut self, skipped_uids: &[u32]) -> HermesResult<Vec<u32>> {
        let tag = self.next_tag();
        self.reader
            .write_line(&format!("{tag} UID SEARCH UNSEEN"))
            .await?;
        let lines = self.read_tagged_lines(&tag, "IMAP UID SEARCH").await?;
        let maximum = self.config.max_messages_per_poll;
        let is_skipped = |uid: u32| skipped_uids.contains(&uid);
        let mut uids = Vec::new();
        let mut inspected = 0_usize;
        for line in lines {
            if uids.len() >= maximum || inspected >= IMAP_MAX_SEARCH_TOKENS_INSPECTED {
                break;
            }
            let remaining = maximum.saturating_sub(uids.len());
            let inspection_limit = IMAP_MAX_SEARCH_TOKENS_INSPECTED.saturating_sub(inspected);
            let Some(page) =
                parse_imap_search_line(&line, remaining, inspection_limit, &is_skipped)?
            else {
                continue;
            };
            inspected = inspected.saturating_add(page.inspected);
            uids.extend(page.uids);
        }
        Ok(uids)
    }

    /// Fetch one UID with `BODY.PEEK[]`, rejecting oversized literals before
    /// allocating their contents.
    ///
    /// A deterministic rejection of this one message is reported as
    /// [`ImapFetchFailure::PerMessage`] so the caller can remember the UID.
    /// Transport and protocol failures stay fatal so transient problems never
    /// hide mail permanently.
    async fn fetch_message(&mut self, uid: u32) -> Result<Vec<u8>, ImapFetchFailure> {
        let tag = self.next_tag();
        self.reader
            .write_line(&format!("{tag} UID FETCH {uid} (BODY.PEEK[])"))
            .await?;
        let mut literal = None;
        for _ in 0..IMAP_MAX_TAGGED_LINES {
            let line = self.reader.read_line(IMAP_MAX_LINE_BYTES).await?;
            if let Some(status) = parse_imap_tagged_status(&line, tag.as_str()) {
                return match status {
                    ImapTaggedStatus::Ok => literal.ok_or_else(|| {
                        ImapFetchFailure::Fatal(HermesError::Protocol(
                            "IMAP UID FETCH returned no message literal".to_owned(),
                        ))
                    }),
                    ImapTaggedStatus::No(detail) => {
                        Err(ImapFetchFailure::Fatal(HermesError::Protocol(format!(
                            "IMAP UID FETCH failed: {}",
                            self.config.scrub_detail(&detail)
                        ))))
                    }
                    ImapTaggedStatus::Bad(detail) => {
                        Err(ImapFetchFailure::Fatal(HermesError::Protocol(format!(
                            "IMAP UID FETCH was rejected: {}",
                            self.config.scrub_detail(&detail)
                        ))))
                    }
                };
            }
            if imap_literal_prefix(&line, b"* BYE") {
                return Err(ImapFetchFailure::Fatal(HermesError::Security(
                    "IMAP server closed the session during UID FETCH".to_owned(),
                )));
            }
            if line.starts_with(b"+") {
                return Err(ImapFetchFailure::Fatal(HermesError::Protocol(
                    "IMAP server sent an unexpected continuation during UID FETCH".to_owned(),
                )));
            }
            if !line.starts_with(b"*") {
                return Err(ImapFetchFailure::Fatal(HermesError::Protocol(
                    "IMAP UID FETCH received an unexpected response line".to_owned(),
                )));
            }
            let Some(length) = parse_imap_literal_marker(&line)? else {
                continue;
            };
            if length > EMAIL_MAX_RAW_MESSAGE_BYTES {
                return Err(ImapFetchFailure::PerMessage(HermesError::Security(
                    format!(
                        "IMAP message literal length {length} exceeds {EMAIL_MAX_RAW_MESSAGE_BYTES} bytes"
                    ),
                )));
            }
            if literal.is_some() {
                return Err(ImapFetchFailure::Fatal(HermesError::Protocol(
                    "IMAP UID FETCH returned more than one literal".to_owned(),
                )));
            }
            let raw = self
                .reader
                .read_exact_limited(length, EMAIL_MAX_RAW_MESSAGE_BYTES)
                .await?;
            let continuation = self.reader.read_line(IMAP_MAX_LINE_BYTES).await?;
            if let Some(status) = parse_imap_tagged_status(&continuation, tag.as_str()) {
                return match status {
                    ImapTaggedStatus::Ok => Ok(raw),
                    ImapTaggedStatus::No(detail) => {
                        Err(ImapFetchFailure::Fatal(HermesError::Protocol(format!(
                            "IMAP UID FETCH failed: {}",
                            self.config.scrub_detail(&detail)
                        ))))
                    }
                    ImapTaggedStatus::Bad(detail) => {
                        Err(ImapFetchFailure::Fatal(HermesError::Protocol(format!(
                            "IMAP UID FETCH was rejected: {}",
                            self.config.scrub_detail(&detail)
                        ))))
                    }
                };
            }
            if continuation.as_slice() != b")" {
                return Err(ImapFetchFailure::Fatal(HermesError::Protocol(
                    "IMAP UID FETCH literal was not closed by a response boundary".to_owned(),
                )));
            }
            literal = Some(raw);
        }
        Err(ImapFetchFailure::Fatal(HermesError::Protocol(format!(
            "IMAP UID FETCH exceeded {IMAP_MAX_TAGGED_LINES} response lines"
        ))))
    }

    /// Mark one UID as seen after the selected acceptance policy approves it.
    async fn mark_seen(&mut self, uid: u32) -> HermesResult<()> {
        let tag = self.next_tag();
        self.reader
            .write_line(&format!("{tag} UID STORE {uid} +FLAGS (\\Seen)"))
            .await?;
        self.read_tagged_ok(&tag, "IMAP UID STORE").await?;
        Ok(())
    }

    /// Log out cleanly.
    async fn logout(&mut self) -> HermesResult<()> {
        let tag = self.next_tag();
        self.reader.write_line(&format!("{tag} LOGOUT")).await?;
        self.read_tagged_ok(&tag, "IMAP LOGOUT").await?;
        Ok(())
    }

    /// Wait for a synchronizing literal continuation.
    async fn expect_continuation(&mut self, tag: &str, stage: &str) -> HermesResult<()> {
        for _ in 0..IMAP_MAX_CONTINUATION_LINES {
            let line = self.reader.read_line(IMAP_MAX_LINE_BYTES).await?;
            if line.starts_with(b"+") {
                return Ok(());
            }
            if let Some(status) = parse_imap_tagged_status(&line, tag) {
                return Err(imap_tagged_error(
                    stage,
                    &status,
                    &self.config.scrub_detail(&imap_line_detail(&line)),
                ));
            }
            if imap_literal_prefix(&line, b"* BYE") {
                return Err(HermesError::Security(format!(
                    "{stage} was interrupted by an untagged BYE"
                )));
            }
            if !line.starts_with(b"*") {
                return Err(HermesError::Protocol(format!(
                    "{stage} received an unexpected response line"
                )));
            }
        }
        Err(HermesError::Protocol(format!(
            "{stage} did not receive a literal continuation"
        )))
    }

    /// Read untagged lines until the tagged command completes with `OK`.
    async fn read_tagged_ok(&mut self, tag: &str, stage: &str) -> HermesResult<()> {
        self.read_tagged_lines(tag, stage).await?;
        Ok(())
    }

    /// Read bounded untagged lines and require a tagged `OK`.
    async fn read_tagged_lines(&mut self, tag: &str, stage: &str) -> HermesResult<Vec<Vec<u8>>> {
        let mut untagged = Vec::new();
        for _ in 0..IMAP_MAX_TAGGED_LINES {
            let line = self.reader.read_line(IMAP_MAX_LINE_BYTES).await?;
            if let Some(status) = parse_imap_tagged_status(&line, tag) {
                return match status {
                    ImapTaggedStatus::Ok => Ok(untagged),
                    ImapTaggedStatus::No(detail) => Err(HermesError::Security(format!(
                        "{stage} was refused by the server: {}",
                        self.config.scrub_detail(&detail)
                    ))),
                    ImapTaggedStatus::Bad(detail) => Err(HermesError::Protocol(format!(
                        "{stage} was rejected by the server: {}",
                        self.config.scrub_detail(&detail)
                    ))),
                };
            }
            if line.starts_with(b"+") {
                return Err(HermesError::Protocol(format!(
                    "{stage} received an unexpected continuation"
                )));
            }
            if imap_literal_prefix(&line, b"* BYE") {
                if stage == "IMAP LOGOUT" {
                    untagged.push(line);
                    continue;
                }
                return Err(HermesError::Security(format!(
                    "{stage} was interrupted by an untagged BYE"
                )));
            }
            if !line.starts_with(b"*") {
                return Err(HermesError::Protocol(format!(
                    "{stage} received an unexpected response line"
                )));
            }
            untagged.push(line);
        }
        Err(HermesError::Protocol(format!(
            "{stage} exceeded {IMAP_MAX_TAGGED_LINES} response lines"
        )))
    }
}

/// Failure from one bounded IMAP FETCH.
enum ImapFetchFailure {
    /// Deterministic rejection of this UID, such as an oversized literal.
    PerMessage(HermesError),
    /// Transport or protocol failure that must not skip the UID.
    Fatal(HermesError),
}

impl From<HermesError> for ImapFetchFailure {
    fn from(error: HermesError) -> Self {
        if matches!(&error, HermesError::Validation(_)) {
            Self::PerMessage(error)
        } else {
            Self::Fatal(error)
        }
    }
}

/// Parsed tagged IMAP response status.
enum ImapTaggedStatus {
    /// Tagged `OK`.
    Ok,
    /// Tagged `NO` with bounded detail.
    No(String),
    /// Tagged `BAD` with bounded detail.
    Bad(String),
}

/// Map a tagged failure to a bounded, credential-scrubbed error.
fn imap_tagged_error(stage: &str, status: &ImapTaggedStatus, scrubbed_detail: &str) -> HermesError {
    match status {
        ImapTaggedStatus::Ok => HermesError::Protocol(format!("{stage} failed unexpectedly")),
        ImapTaggedStatus::No(_) => HermesError::Security(format!(
            "{stage} was refused by the server: {scrubbed_detail}"
        )),
        ImapTaggedStatus::Bad(_) => HermesError::Protocol(format!(
            "{stage} was rejected by the server: {scrubbed_detail}"
        )),
    }
}

/// Parse the UID validity generation advertised by bounded SELECT responses.
fn parse_imap_uidvalidity(lines: &[Vec<u8>]) -> HermesResult<Option<u32>> {
    let mut uidvalidity = None;
    for line in lines {
        let text = std::str::from_utf8(line)
            .map_err(|_| HermesError::Protocol("IMAP SELECT response must be UTF-8".to_owned()))?;
        let uppercase = text.to_ascii_uppercase();
        let Some(start) = uppercase.find("[UIDVALIDITY") else {
            continue;
        };
        let remainder = &text[start + "[UIDVALIDITY".len()..];
        let Some((raw_value, _)) = remainder.split_once(']') else {
            return Err(HermesError::Protocol(
                "IMAP UIDVALIDITY response is not closed".to_owned(),
            ));
        };
        let raw_value = raw_value.trim();
        if raw_value.is_empty() || !raw_value.bytes().all(|byte| byte.is_ascii_digit()) {
            return Err(HermesError::Protocol(
                "IMAP UIDVALIDITY response is not a decimal generation".to_owned(),
            ));
        }
        let parsed = raw_value.parse::<u32>().map_err(|_| {
            HermesError::Protocol("IMAP UIDVALIDITY generation is out of range".to_owned())
        })?;
        if parsed == 0 {
            return Err(HermesError::Protocol(
                "IMAP UIDVALIDITY generation must be nonzero".to_owned(),
            ));
        }
        if uidvalidity.is_some_and(|existing| existing != parsed) {
            return Err(HermesError::Protocol(
                "IMAP SELECT returned conflicting UIDVALIDITY generations".to_owned(),
            ));
        }
        uidvalidity = Some(parsed);
    }
    Ok(uidvalidity)
}

/// Build a stable replay fallback across IMAP UID validity generations.
fn imap_fallback_event_id(config: &ImapConfig, uidvalidity: u32, uid: u32) -> String {
    format!(
        "imap:{}:{}:{uidvalidity}:{uid}",
        config.host, config.mailbox
    )
}

/// Validate a configured RFC 8601 authentication service identifier.
fn validate_authserv_id(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > IMAP_MAX_AUTH_SERV_ID_BYTES {
        return Err(HermesError::Validation(format!(
            "EMAIL_IMAP_AUTH_SERV_ID must contain 1 to {IMAP_MAX_AUTH_SERV_ID_BYTES} bytes"
        )));
    }
    if !trimmed.is_ascii()
        || trimmed
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace() || byte == b';')
    {
        return Err(HermesError::Validation(
            "EMAIL_IMAP_AUTH_SERV_ID must be one printable ASCII token without whitespace or semicolons"
                .to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Extract the topmost Authentication-Results field and remove every such
/// field before the legacy folded-free RFC 5322 parser validates the message.
fn prepare_authentication_results(raw: &[u8]) -> HermesResult<(Option<String>, Vec<u8>)> {
    if raw.len() > EMAIL_MAX_RAW_MESSAGE_BYTES {
        return Err(HermesError::Validation(format!(
            "email raw message must be at most {EMAIL_MAX_RAW_MESSAGE_BYTES} bytes"
        )));
    }
    let text = std::str::from_utf8(raw)
        .map_err(|_| HermesError::Validation("email raw message must be valid UTF-8".to_owned()))?;
    let (header_end, body_start, separator_line_len) = if let Some(index) = text.find("\r\n\r\n") {
        (index, index.saturating_add(4), 2)
    } else if let Some(index) = text.find("\n\n") {
        (index, index.saturating_add(2), 1)
    } else {
        return Err(HermesError::Validation(
            "email raw message must contain a header/body separator".to_owned(),
        ));
    };
    let mut topmost = None;
    let mut in_authentication_results = false;
    let mut collect_topmost = false;
    let mut stripped_trailing_field = false;
    let mut sanitized = String::with_capacity(text.len());
    for raw_line in text[..header_end].split_inclusive('\n') {
        let without_lf = raw_line.strip_suffix('\n').unwrap_or(raw_line);
        let line = without_lf.strip_suffix('\r').unwrap_or(without_lf);
        let continuation = line.starts_with(' ') || line.starts_with('\t');
        if !continuation {
            in_authentication_results = line
                .split_once(':')
                .is_some_and(|(name, _)| name.eq_ignore_ascii_case("authentication-results"));
            collect_topmost = in_authentication_results && topmost.is_none();
            if collect_topmost {
                let (_, value) = line.split_once(':').ok_or_else(|| {
                    HermesError::Validation(
                        "email Authentication-Results field is malformed".to_owned(),
                    )
                })?;
                topmost = Some(value.trim().to_owned());
            }
        }
        if in_authentication_results {
            if continuation
                && collect_topmost
                && let Some(value) = topmost.as_mut()
            {
                value.push(' ');
                value.push_str(line.trim());
            }
            if topmost
                .as_ref()
                .is_some_and(|value| value.len() > EMAIL_MAX_AUTHENTICATION_RESULTS_BYTES)
            {
                return Err(HermesError::Validation(format!(
                    "email Authentication-Results field exceeds {EMAIL_MAX_AUTHENTICATION_RESULTS_BYTES} bytes"
                )));
            }
        } else {
            sanitized.push_str(raw_line);
        }
        stripped_trailing_field = in_authentication_results && !raw_line.ends_with('\n');
    }
    let separator_start = if stripped_trailing_field {
        header_end.saturating_add(separator_line_len)
    } else {
        header_end
    };
    sanitized.push_str(&text[separator_start..body_start]);
    sanitized.push_str(&text[body_start..]);
    Ok((topmost, sanitized.into_bytes()))
}

fn normalize_authentication_results_clause(clause: &str) -> String {
    let mut normalized = String::with_capacity(clause.len());
    let mut chars = clause.chars().peekable();
    while let Some(character) = chars.next() {
        if character == '=' {
            let trimmed_len = normalized.trim_end().len();
            normalized.truncate(trimmed_len);
            normalized.push('=');
            while chars.next_if(char::is_ascii_whitespace).is_some() {}
        } else {
            normalized.push(character);
        }
    }
    normalized
}

/// Require a matching topmost authserv-id and one matching DMARC pass result.
fn verify_authentication_results(
    header: Option<&str>,
    from_address: &str,
    trusted_authserv_id: &str,
) -> HermesResult<()> {
    let header = header.ok_or_else(|| {
        HermesError::Security("email topmost Authentication-Results field is missing".to_owned())
    })?;
    let mut clauses = header.split(';');
    let authserv_id = clauses.next().unwrap_or("").trim();
    if !authserv_id.eq_ignore_ascii_case(trusted_authserv_id) {
        return Err(HermesError::Security(
            "email topmost Authentication-Results authserv-id is not trusted".to_owned(),
        ));
    }
    let mut dmarc = None;
    for clause in clauses {
        let clause = normalize_authentication_results_clause(clause);
        let Some((method, remainder)) = clause.split_once('=') else {
            continue;
        };
        if !method.trim().eq_ignore_ascii_case("dmarc") {
            continue;
        }
        if dmarc.is_some() {
            return Err(HermesError::Security(
                "email Authentication-Results contains multiple DMARC results".to_owned(),
            ));
        }
        let mut tokens = remainder.split_ascii_whitespace();
        let result = tokens
            .next()
            .ok_or_else(|| HermesError::Security("email DMARC result is missing".to_owned()))?
            .to_owned();
        let mut header_from = None;
        for token in tokens {
            if token.to_ascii_lowercase().starts_with("dmarc=") {
                return Err(HermesError::Security(
                    "email Authentication-Results contains multiple DMARC results".to_owned(),
                ));
            }
            let Some((name, value)) = token.split_once('=') else {
                continue;
            };
            if name.eq_ignore_ascii_case("header.from") {
                if header_from.is_some() || value.is_empty() {
                    return Err(HermesError::Security(
                        "email DMARC header.from is conflicting or empty".to_owned(),
                    ));
                }
                header_from = Some(value.to_owned());
            }
        }
        dmarc = Some((result, header_from));
    }
    let Some((result, header_from)) = dmarc else {
        return Err(HermesError::Security(
            "email Authentication-Results does not contain a DMARC result".to_owned(),
        ));
    };
    if !result.eq_ignore_ascii_case("pass") {
        return Err(HermesError::Security(
            "email DMARC verification did not pass".to_owned(),
        ));
    }
    let header_from = header_from.ok_or_else(|| {
        HermesError::Security("email DMARC header.from domain is missing".to_owned())
    })?;
    let from_domain = from_address.rsplit_once('@').map(|(_, domain)| domain);
    if !from_domain.is_some_and(|domain| domain.eq_ignore_ascii_case(&header_from)) {
        return Err(HermesError::Security(
            "email DMARC header.from domain does not match the From address".to_owned(),
        ));
    }
    Ok(())
}

/// Return a tagged status when `line` starts with `tag` and a status word.
fn parse_imap_tagged_status(line: &[u8], tag: &str) -> Option<ImapTaggedStatus> {
    let text = std::str::from_utf8(line).ok()?;
    let remainder = text.strip_prefix(tag)?;
    let remainder = remainder.strip_prefix(' ')?;
    let (status, detail) = remainder.split_once(' ').unwrap_or((remainder, ""));
    if status.eq_ignore_ascii_case("OK") {
        Some(ImapTaggedStatus::Ok)
    } else if status.eq_ignore_ascii_case("NO") {
        Some(ImapTaggedStatus::No(detail.to_owned()))
    } else if status.eq_ignore_ascii_case("BAD") {
        Some(ImapTaggedStatus::Bad(detail.to_owned()))
    } else {
        None
    }
}

/// Return the detail text of one IMAP line after its first token.
fn imap_line_detail(line: &[u8]) -> String {
    std::str::from_utf8(line)
        .unwrap_or("")
        .split_once(' ')
        .map_or_default(|(_, detail)| detail.to_owned())
}

/// One bounded page of fresh UIDs parsed from an IMAP SEARCH response line.
struct ImapSearchPage {
    /// Fresh UIDs retained for fetching.
    uids: Vec<u32>,
    /// Number of SEARCH UID tokens inspected from this line.
    inspected: usize,
}

/// Parse one untagged `* SEARCH` response, filtering remembered UIDs before
/// retaining up to `maximum` fresh candidates and inspecting at most
/// `inspection_limit` tokens.
fn parse_imap_search_line(
    line: &[u8],
    maximum: usize,
    inspection_limit: usize,
    is_skipped: &dyn Fn(u32) -> bool,
) -> HermesResult<Option<ImapSearchPage>> {
    let text = std::str::from_utf8(line)
        .map_err(|_| HermesError::Protocol("IMAP SEARCH line must be UTF-8".to_owned()))?;
    let mut fields = text.splitn(3, ' ');
    if fields.next() != Some("*")
        || !fields
            .next()
            .is_some_and(|keyword| keyword.eq_ignore_ascii_case("SEARCH"))
    {
        return Ok(None);
    }
    let tokens = fields.next().unwrap_or("");
    let mut uids = Vec::new();
    let mut inspected = 0_usize;
    for token in tokens.split_ascii_whitespace() {
        if inspected >= inspection_limit || uids.len() >= maximum {
            break;
        }
        if token.is_empty() || token.len() > 10 || !token.bytes().all(|byte| byte.is_ascii_digit())
        {
            return Err(HermesError::Protocol(
                "IMAP SEARCH returned a malformed UID".to_owned(),
            ));
        }
        let uid = token.parse::<u32>().map_err(|_| {
            HermesError::Protocol("IMAP SEARCH returned an out-of-range UID".to_owned())
        })?;
        if uid == 0 {
            return Err(HermesError::Protocol(
                "IMAP SEARCH returned UID zero".to_owned(),
            ));
        }
        inspected = inspected.saturating_add(1);
        if is_skipped(uid) {
            continue;
        }
        uids.push(uid);
    }
    Ok(Some(ImapSearchPage { uids, inspected }))
}

/// Parse a strict synchronizing IMAP literal marker at the end of a line.
fn parse_imap_literal_marker(line: &[u8]) -> HermesResult<Option<usize>> {
    let text = std::str::from_utf8(line)
        .map_err(|_| HermesError::Protocol("IMAP literal marker must be UTF-8".to_owned()))?;
    if !text.ends_with('}') {
        return Ok(None);
    }
    let Some(open) = text.rfind('{') else {
        return Err(HermesError::Protocol(
            "IMAP literal marker is missing an opening brace".to_owned(),
        ));
    };
    let digits = &text[open + 1..text.len().saturating_sub(1)];
    if digits.is_empty() || digits.len() > 10 || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(HermesError::Protocol(
            "IMAP literal marker must be a synchronizing decimal octet count".to_owned(),
        ));
    }
    let length = digits.parse::<usize>().map_err(|_| {
        HermesError::Protocol("IMAP literal marker length is out of range".to_owned())
    })?;
    Ok(Some(length))
}

/// Bounded asynchronous reader and writer for one SMTP or IMAP transport.
struct MailboxReader<S> {
    /// Current protocol transport.
    stream: MailboxIo<S>,
    /// Absolute deadline shared by every operation in the transaction.
    deadline: Instant,
    /// Bytes read ahead from the transport.
    buffer: Vec<u8>,
}

impl<S> MailboxReader<S>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    /// Wrap one raw stream under a single transaction deadline.
    fn new(stream: S, deadline: Instant) -> Self {
        Self {
            stream: MailboxIo::Plain(stream),
            deadline,
            buffer: Vec::new(),
        }
    }

    /// Return an immediate timeout error once the transaction deadline elapsed.
    fn ensure_deadline(&self) -> HermesResult<()> {
        ensure_mailbox_deadline(self.deadline)
    }

    /// Read one CRLF-terminated line without its terminator.
    async fn read_line(&mut self, maximum: usize) -> HermesResult<Vec<u8>> {
        loop {
            if let Some(position) = self.buffer.iter().position(|byte| *byte == b'\n') {
                if position > maximum.saturating_add(1) {
                    return Err(HermesError::Protocol(format!(
                        "mailbox response line exceeds {maximum} bytes"
                    )));
                }
                let mut drained: Vec<u8> = self.buffer.drain(..=position).collect();
                drained.pop();
                if drained.last() != Some(&b'\r') {
                    return Err(HermesError::Protocol(
                        "mailbox response uses a bare line feed".to_owned(),
                    ));
                }
                drained.pop();
                if drained.len() > maximum {
                    return Err(HermesError::Protocol(format!(
                        "mailbox response line exceeds {maximum} bytes"
                    )));
                }
                if drained.iter().any(|byte| {
                    *byte == b'\r'
                        || *byte == 0
                        || (*byte < 0x20 && *byte != b'\t')
                        || *byte == 0x7f
                }) {
                    return Err(HermesError::Protocol(
                        "mailbox response line contains a bare carriage return or control"
                            .to_owned(),
                    ));
                }
                return Ok(drained);
            }
            if self.buffer.len() > maximum.saturating_add(1) {
                return Err(HermesError::Protocol(format!(
                    "mailbox response line exceeds {maximum} bytes"
                )));
            }
            self.ensure_deadline()?;
            let mut chunk = [0_u8; 2_048];
            let read = timeout_at(self.deadline, self.stream.read(&mut chunk))
                .await
                .map_err(|_| {
                    HermesError::Timeout("mailbox transport read timed out".to_owned())
                })??;
            if read == 0 {
                return Err(HermesError::Protocol(
                    "mailbox peer closed the connection".to_owned(),
                ));
            }
            let bytes = chunk.get(..read).ok_or_else(|| {
                HermesError::Protocol("mailbox transport returned an invalid length".to_owned())
            })?;
            self.buffer.extend_from_slice(bytes);
        }
    }

    /// Read exactly `length` literal bytes, rejecting over-limit values before
    /// allocating the destination buffer.
    async fn read_exact_limited(&mut self, length: usize, limit: usize) -> HermesResult<Vec<u8>> {
        if length > limit {
            return Err(HermesError::Security(format!(
                "mailbox literal length {length} exceeds {limit} bytes"
            )));
        }
        let mut output = Vec::with_capacity(length);
        while output.len() < length {
            if !self.buffer.is_empty() {
                let take = length.saturating_sub(output.len()).min(self.buffer.len());
                output.extend(self.buffer.drain(..take));
                continue;
            }
            self.ensure_deadline()?;
            let remaining = length.saturating_sub(output.len());
            let mut chunk = [0_u8; 4_096];
            let want = remaining.min(chunk.len());
            let read = timeout_at(
                self.deadline,
                self.stream.read(chunk.get_mut(..want).ok_or_else(|| {
                    HermesError::Protocol("mailbox read length is invalid".to_owned())
                })?),
            )
            .await
            .map_err(|_| HermesError::Timeout("mailbox literal read timed out".to_owned()))??;
            if read == 0 {
                return Err(HermesError::Protocol(
                    "mailbox peer closed during a literal read".to_owned(),
                ));
            }
            output.extend_from_slice(&chunk[..read]);
        }
        Ok(output)
    }

    /// Write one validated command line with CRLF and flush.
    async fn write_line(&mut self, line: &str) -> HermesResult<()> {
        validate_mailbox_command(line)?;
        let mut frame = Zeroizing::new(String::with_capacity(line.len().saturating_add(2)));
        frame.push_str(line);
        frame.push_str("\r\n");
        self.write_bytes(frame.as_str().as_bytes()).await
    }

    /// Write bytes and flush under the transaction deadline.
    async fn write_bytes(&mut self, bytes: &[u8]) -> HermesResult<()> {
        self.ensure_deadline()?;
        timeout_at(self.deadline, self.stream.write_all(bytes))
            .await
            .map_err(|_| HermesError::Timeout("mailbox transport write timed out".to_owned()))??;
        self.ensure_deadline()?;
        timeout_at(self.deadline, self.stream.flush())
            .await
            .map_err(|_| HermesError::Timeout("mailbox transport flush timed out".to_owned()))??;
        Ok(())
    }

    /// Upgrade the current plaintext stream to TLS without discarding parser
    /// state or permitting plaintext read-ahead.
    async fn upgrade_to_tls(&mut self, host: &str) -> HermesResult<()> {
        if !self.buffer.is_empty() {
            return Err(HermesError::Security(
                "mailbox transport had plaintext read-ahead at the TLS boundary".to_owned(),
            ));
        }
        let current = std::mem::replace(&mut self.stream, MailboxIo::Empty);
        match current {
            MailboxIo::Plain(stream) => {
                let tls = mailbox_tls_connect(stream, host, self.deadline).await?;
                self.stream = MailboxIo::Tls(Box::new(tls));
                Ok(())
            }
            MailboxIo::Tls(_) => Err(HermesError::Security(
                "mailbox transport is already TLS protected".to_owned(),
            )),
            MailboxIo::Empty => Err(HermesError::Protocol(
                "mailbox transport is unavailable".to_owned(),
            )),
        }
    }
}

/// Either plaintext, TLS, or a consumed transport placeholder.
enum MailboxIo<S> {
    /// Raw stream before a TLS upgrade.
    Plain(S),
    /// TLS-wrapped stream.
    Tls(Box<TlsStream<S>>),
    /// Consumed placeholder used only while replacing the transport.
    Empty,
}

impl<S> MailboxIo<S>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    /// Read bytes from the selected transport.
    async fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(stream) => stream.read(buffer).await,
            Self::Tls(stream) => stream.read(buffer).await,
            Self::Empty => Err(std::io::Error::other("mailbox transport is unavailable")),
        }
    }

    /// Write all bytes to the selected transport.
    async fn write_all(&mut self, buffer: &[u8]) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.write_all(buffer).await,
            Self::Tls(stream) => stream.write_all(buffer).await,
            Self::Empty => Err(std::io::Error::other("mailbox transport is unavailable")),
        }
    }

    /// Flush the selected transport.
    async fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(stream) => stream.flush().await,
            Self::Tls(stream) => stream.flush().await,
            Self::Empty => Err(std::io::Error::other("mailbox transport is unavailable")),
        }
    }
}

/// Read one bounded SMTP response, including at most 32 multiline members.
async fn read_smtp_response<S>(
    reader: &mut MailboxReader<S>,
    line_limit: usize,
) -> HermesResult<SmtpResponse>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    let first = reader.read_line(line_limit).await?;
    let (code, continued, text) = parse_smtp_line(&first)?;
    let mut lines = vec![text];
    if !continued {
        return Ok(SmtpResponse { code, lines });
    }
    for _ in 1..SMTP_MAX_REPLY_LINES {
        let line = reader.read_line(line_limit).await?;
        let (next_code, continued, text) = parse_smtp_line(&line)?;
        if next_code != code {
            return Err(HermesError::Protocol(
                "SMTP multiline reply changed status code".to_owned(),
            ));
        }
        lines.push(text);
        if !continued {
            return Ok(SmtpResponse { code, lines });
        }
    }
    Err(HermesError::Protocol(format!(
        "SMTP reply exceeded {SMTP_MAX_REPLY_LINES} lines"
    )))
}

/// Parse one SMTP reply line into status, continuation flag, and text.
fn parse_smtp_line(line: &[u8]) -> HermesResult<(u16, bool, String)> {
    if line.len() < 3
        || !line
            .get(..3)
            .is_some_and(|code| code.iter().all(u8::is_ascii_digit))
    {
        return Err(HermesError::Protocol(
            "SMTP reply does not begin with a three-digit status".to_owned(),
        ));
    }
    let code_text = std::str::from_utf8(
        line.get(..3)
            .ok_or_else(|| HermesError::Protocol("SMTP status is missing".to_owned()))?,
    )
    .map_err(|_| HermesError::Protocol("SMTP status is not ASCII".to_owned()))?;
    let code = code_text
        .parse::<u16>()
        .map_err(|_| HermesError::Protocol("SMTP status is invalid".to_owned()))?;
    if line.len() == 3 {
        return Ok((code, false, String::new()));
    }
    let separator = line
        .get(3)
        .copied()
        .ok_or_else(|| HermesError::Protocol("SMTP reply separator is missing".to_owned()))?;
    let continued = match separator {
        b'-' => true,
        b' ' => false,
        _ => {
            return Err(HermesError::Protocol(
                "SMTP reply uses an invalid status separator".to_owned(),
            ));
        }
    };
    let text = std::str::from_utf8(
        line.get(4..)
            .ok_or_else(|| HermesError::Protocol("SMTP reply text is missing".to_owned()))?,
    )
    .map_err(|_| HermesError::Protocol("SMTP reply text is not UTF-8".to_owned()))?;
    Ok((code, continued, text.to_owned()))
}

/// Build one credential-scrubbed SMTP status error.
fn smtp_response_error(stage: &str, response: &SmtpResponse, config: &SmtpConfig) -> HermesError {
    HermesError::Protocol(format!(
        "{stage} returned reply {}: {}",
        response.code,
        config.scrub_detail(&response.detail())
    ))
}

/// Build the NUL-delimited `AUTH PLAIN` credential value.
fn smtp_plain_credentials(username: &str, password: &str) -> Zeroizing<String> {
    let mut credentials = Zeroizing::new(String::with_capacity(
        username
            .len()
            .saturating_add(password.len())
            .saturating_add(2),
    ));
    credentials.push('\0');
    credentials.push_str(username);
    credentials.push('\0');
    credentials.push_str(password);
    credentials
}

/// Validate references with the same rules as the HTTP email adapter.
fn validate_smtp_references(references: &[String]) -> HermesResult<Vec<String>> {
    if references.len() > EMAIL_MAX_REFERENCES {
        return Err(HermesError::Validation(format!(
            "email references must contain at most {EMAIL_MAX_REFERENCES} identifiers"
        )));
    }
    references
        .iter()
        .map(|reference| {
            validate_message_id_header("email reference", reference.as_str()).map(str::to_owned)
        })
        .collect()
}

/// Validate the entire outbound SMTP message before network I/O.
fn validate_smtp_outbound(config: &SmtpConfig, message: &SmtpMessage) -> HermesResult<()> {
    validate_email_address(&config.from_address)?;
    validate_email_address(message.to())?;
    if let Some(subject) = message.subject() {
        validate_header_value("email subject", subject, EMAIL_MAX_SUBJECT_CHARS)?;
    }
    if let Some(in_reply_to) = message.in_reply_to() {
        validate_message_id_header("email in_reply_to", in_reply_to)?;
    }
    validate_smtp_references(message.references())?;
    validate_smtp_body(message.body())?;
    validate_mailbox_secret("SMTP username", config.username.as_str())?;
    validate_mailbox_secret("SMTP password", config.password.as_str())?;
    Ok(())
}

/// Build headers plus an RFC 5321 dot-stuffed body and terminator.
fn build_smtp_data(config: &SmtpConfig, message: &SmtpMessage) -> HermesResult<String> {
    validate_smtp_outbound(config, message)?;
    let normalized = normalize_smtp_body(message.body())?;
    let mut payload = String::with_capacity(normalized.len().saturating_add(512));
    payload.push_str("From: ");
    payload.push_str(&config.from_address);
    payload.push_str("\r\nTo: ");
    payload.push_str(message.to());
    payload.push_str("\r\n");
    if let Some(subject) = message.subject() {
        payload.push_str("Subject: ");
        payload.push_str(subject);
        payload.push_str("\r\n");
    }
    if let Some(in_reply_to) = message.in_reply_to() {
        payload.push_str("In-Reply-To: ");
        payload.push_str(in_reply_to);
        payload.push_str("\r\n");
    }
    if !message.references().is_empty() {
        payload.push_str("References: ");
        payload.push_str(&message.references().join(" "));
        payload.push_str("\r\n");
    }
    payload.push_str("MIME-Version: 1.0\r\n");
    payload.push_str("Content-Type: text/plain; charset=utf-8\r\n");
    payload.push_str("Content-Transfer-Encoding: 8bit\r\n");
    payload.push_str("\r\n");

    for (index, line) in normalized.split("\r\n").enumerate() {
        if index > 0 {
            payload.push_str("\r\n");
        }
        if line.starts_with('.') {
            payload.push('.');
        }
        payload.push_str(line);
    }
    if !payload.ends_with("\r\n") {
        payload.push_str("\r\n");
    }
    payload.push_str(".\r\n");
    Ok(payload)
}

/// Reject unsafe or oversized SMTP bodies before normalization.
fn validate_smtp_body(raw: &str) -> HermesResult<()> {
    if raw.trim().is_empty() {
        return Err(HermesError::Validation(
            "SMTP body must not be empty".to_owned(),
        ));
    }
    if raw.len() > SMTP_MAX_BODY_BYTES {
        return Err(HermesError::Validation(format!(
            "SMTP body must be at most {SMTP_MAX_BODY_BYTES} bytes"
        )));
    }
    if raw.chars().any(|character| {
        character == '\0' || (character.is_control() && !matches!(character, '\r' | '\n' | '\t'))
    }) {
        return Err(HermesError::Validation(
            "SMTP body must not contain NUL or unsupported control characters".to_owned(),
        ));
    }
    Ok(())
}

/// Normalize every line ending to CRLF while preserving the body text.
fn normalize_smtp_body(raw: &str) -> HermesResult<String> {
    let mut normalized = String::with_capacity(raw.len());
    let mut characters = raw.chars().peekable();
    while let Some(character) = characters.next() {
        match character {
            '\r' => {
                if characters.peek() == Some(&'\n') {
                    characters.next();
                }
                normalized.push_str("\r\n");
            }
            '\n' => normalized.push_str("\r\n"),
            '\0' => {
                return Err(HermesError::Validation(
                    "SMTP body must not contain NUL".to_owned(),
                ));
            }
            control if control.is_control() && control != '\t' => {
                return Err(HermesError::Validation(
                    "SMTP body must not contain control characters".to_owned(),
                ));
            }
            other => normalized.push(other),
        }
    }
    Ok(normalized)
}

/// Validate a mailbox command line before framing it with CRLF.
fn validate_mailbox_command(line: &str) -> HermesResult<()> {
    if line.trim().is_empty() {
        return Err(HermesError::Validation(
            "mailbox command must not be empty".to_owned(),
        ));
    }
    if line.len() > MAILBOX_MAX_COMMAND_BYTES {
        return Err(HermesError::Validation(format!(
            "mailbox command must be at most {MAILBOX_MAX_COMMAND_BYTES} bytes"
        )));
    }
    if line
        .chars()
        .any(|character| character.is_control() || character == '\u{7f}')
    {
        return Err(HermesError::Validation(
            "mailbox command must not contain controls or line breaks".to_owned(),
        ));
    }
    Ok(())
}

/// Validate and normalize a hostname or IP literal used for DNS and TLS SNI.
fn normalize_mailbox_host(raw: &str) -> HermesResult<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "mailbox host must not be empty".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| character.is_control() || character.is_whitespace())
    {
        return Err(HermesError::Validation(
            "mailbox host must not contain controls or whitespace".to_owned(),
        ));
    }
    if trimmed
        .chars()
        .any(|character| matches!(character, '/' | '\\' | '@' | '#' | '?'))
    {
        return Err(HermesError::Validation(
            "mailbox host must be a bare hostname or IP address".to_owned(),
        ));
    }
    let unbracketed = trimmed
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(trimmed);
    if unbracketed.parse::<IpAddr>().is_ok() {
        return Ok(unbracketed.to_owned());
    }
    let host = unbracketed.strip_suffix('.').unwrap_or(unbracketed);
    if host.is_empty() || host.len() > 253 {
        return Err(HermesError::Validation(
            "mailbox hostname must be 1 to 253 bytes".to_owned(),
        ));
    }
    if host.split('.').any(|label| {
        label.is_empty()
            || label.len() > 63
            || label.starts_with('-')
            || label.ends_with('-')
            || !label
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || byte == b'-')
    }) {
        return Err(HermesError::Validation(
            "mailbox hostname contains an invalid label".to_owned(),
        ));
    }
    Ok(host.to_ascii_lowercase())
}

/// Validate a non-empty printable credential without trimming it.
fn validate_mailbox_secret(kind: &str, raw: &str) -> HermesResult<Zeroizing<String>> {
    if raw.is_empty() {
        return Err(HermesError::Validation(format!("{kind} must not be empty")));
    }
    if raw.len() > MAILBOX_MAX_SECRET_BYTES {
        return Err(HermesError::Validation(format!(
            "{kind} must be at most {MAILBOX_MAX_SECRET_BYTES} bytes"
        )));
    }
    if raw.chars().any(char::is_control) {
        return Err(HermesError::Validation(format!(
            "{kind} must not contain control characters"
        )));
    }
    Ok(Zeroizing::new(raw.to_owned()))
}

/// Validate the configured complete-transaction timeout.
fn validate_mailbox_timeout(timeout: Duration) -> HermesResult<()> {
    if !(MAILBOX_MIN_TIMEOUT..=MAILBOX_MAX_TIMEOUT).contains(&timeout) {
        return Err(HermesError::Validation(format!(
            "mailbox timeout must be between {} and {} seconds",
            MAILBOX_MIN_TIMEOUT.as_secs(),
            MAILBOX_MAX_TIMEOUT.as_secs()
        )));
    }
    Ok(())
}

/// Validate an IMAP mailbox name and reject command-injection characters.
fn validate_mailbox_name(raw: &str) -> HermesResult<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(HermesError::Validation(
            "IMAP mailbox must not be empty".to_owned(),
        ));
    }
    if trimmed.chars().count() > IMAP_MAX_MAILBOX_CHARS {
        return Err(HermesError::Validation(format!(
            "IMAP mailbox must be at most {IMAP_MAX_MAILBOX_CHARS} characters"
        )));
    }
    if trimmed.chars().any(|character| {
        character == '\0'
            || character == '"'
            || character.is_control()
            || matches!(character, '\r' | '\n')
    }) {
        return Err(HermesError::Validation(
            "IMAP mailbox must not contain controls, NUL, CR, LF, or quotes".to_owned(),
        ));
    }
    Ok(trimmed)
}

/// Quote a validated IMAP mailbox, escaping backslashes defensively.
fn quote_imap_mailbox(mailbox: &str) -> HermesResult<String> {
    let mailbox = validate_mailbox_name(mailbox)?;
    if mailbox.contains('"') || mailbox.chars().any(char::is_control) {
        return Err(HermesError::Validation(
            "IMAP mailbox contains an unsafe quote or control".to_owned(),
        ));
    }
    Ok(format!("\"{}\"", mailbox.replace('\\', "\\\\")))
}

/// Return whether `line` starts with an ASCII case-insensitive token.
fn imap_literal_prefix(line: &[u8], prefix: &[u8]) -> bool {
    let Some(candidate) = line.get(..prefix.len()) else {
        return false;
    };
    if !candidate.eq_ignore_ascii_case(prefix) {
        return false;
    }
    line.get(prefix.len()).is_none_or(|byte| *byte == b' ')
}

/// Scrub credentials, encodings, controls, and excess text from server detail.
fn scrub_mailbox_detail(raw: &str, username: &str, password: &str) -> String {
    let plain = smtp_plain_credentials(username, password);
    let plain_encoded = STANDARD.encode(plain.as_str().as_bytes());
    let mut secrets = vec![
        Zeroizing::new(username.to_owned()),
        Zeroizing::new(password.to_owned()),
        plain,
        Zeroizing::new(STANDARD.encode(username.as_bytes())),
        Zeroizing::new(STANDARD.encode(password.as_bytes())),
        Zeroizing::new(plain_encoded),
    ];
    secrets.retain(|secret| !secret.is_empty());
    secrets.sort_by_key(|secret| Reverse(secret.len()));

    let mut scrubbed = Redactor::redact_text(raw, None);
    for secret in &secrets {
        scrubbed = scrubbed.replace(secret.as_str(), "[REDACTED]");
    }
    let mut bounded = String::new();
    let mut retained = 0;
    for character in scrubbed.chars() {
        if retained >= MAILBOX_MAX_ERROR_DETAIL_CHARS {
            break;
        }
        if character.is_control() {
            bounded.push(' ');
        } else {
            bounded.push(character);
        }
        retained = retained.saturating_add(1);
    }
    bounded
}

/// Compute the single absolute deadline for one complete mailbox transaction.
fn mailbox_transaction_deadline(timeout: Duration) -> Instant {
    Instant::now() + timeout
}

/// Fail closed with a timeout once a mailbox transaction deadline elapsed.
fn ensure_mailbox_deadline(deadline: Instant) -> HermesResult<()> {
    if Instant::now() >= deadline {
        return Err(HermesError::Timeout(
            "mailbox transaction deadline elapsed".to_owned(),
        ));
    }
    Ok(())
}

/// Refuse blocked hostnames and suffixes before any DNS resolution occurs.
///
/// The host is revalidated through the same [`SsrfPolicy`] hostname and suffix
/// list used by outbound HTTP, so `localhost`, `.localhost`, `.local`,
/// `.internal`, and cloud metadata names are rejected even when the resolver
/// would return a public address.
fn validate_mailbox_host_policy(host: &str, port: u16, allow_private: bool) -> HermesResult<()> {
    if allow_private {
        return Ok(());
    }
    let bracketed = if host.contains(':') {
        format!("[{host}]")
    } else {
        host.to_owned()
    };
    let candidate = format!("https://{bracketed}:{port}");
    if let Err(error) = SsrfPolicy::validate_url(&candidate, false) {
        return Err(HermesError::Security(format!(
            "mailbox host is refused before DNS resolution: {error}"
        )));
    }
    Ok(())
}

/// Resolve, SSRF-validate, and pin a mailbox peer before connection.
async fn connect_pinned_tcp(
    host: &str,
    port: u16,
    deadline: Instant,
    allow_private: bool,
) -> HermesResult<TcpStream> {
    ensure_mailbox_deadline(deadline)?;
    validate_mailbox_host_policy(host, port, allow_private)?;
    let lookup = timeout_at(deadline, tokio::net::lookup_host((host, port)))
        .await
        .map_err(|_| HermesError::Timeout("mailbox DNS resolution timed out".to_owned()))??;
    let addresses: Vec<SocketAddr> = lookup.collect();
    if addresses.is_empty() {
        return Err(HermesError::Security(
            "mailbox host resolved to no addresses".to_owned(),
        ));
    }
    for address in &addresses {
        validate_mailbox_peer(*address, allow_private)?;
    }

    let mut last_error = None;
    for address in addresses {
        ensure_mailbox_deadline(deadline)?;
        match timeout_at(deadline, TcpStream::connect(address)).await {
            Ok(Ok(stream)) => {
                let peer = stream.peer_addr().map_err(|_| {
                    HermesError::Protocol("mailbox peer address is unavailable".to_owned())
                })?;
                validate_mailbox_peer(peer, allow_private)?;
                return Ok(stream);
            }
            Ok(Err(error)) => last_error = Some(HermesError::Io(error)),
            Err(_) => {
                last_error = Some(HermesError::Timeout(
                    "mailbox connect attempt timed out".to_owned(),
                ));
            }
        }
    }
    Err(last_error
        .unwrap_or_else(|| HermesError::Io(std::io::Error::other("mailbox connection failed"))))
}

/// Apply the public-address or strict-loopback peer policy.
fn validate_mailbox_peer(address: SocketAddr, allow_private: bool) -> HermesResult<()> {
    if allow_private {
        if !is_strict_loopback(address.ip()) {
            return Err(HermesError::Security(
                "mailbox test transport is restricted to strict loopback peers".to_owned(),
            ));
        }
    } else {
        SsrfPolicy::validate_ip(address.ip())?;
    }
    Ok(())
}

/// Return whether an IP is strictly `127.0.0.1` or `::1`.
fn is_strict_loopback(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(address) => address == Ipv4Addr::LOCALHOST,
        IpAddr::V6(address) => address == Ipv6Addr::LOCALHOST,
    }
}

/// Return whether a host is exactly one of the two permitted loopback literals.
fn is_strict_loopback_host_literal(host: &str) -> bool {
    let host = host.trim();
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|rest| rest.strip_suffix(']'))
        .unwrap_or(host);
    is_strict_loopback_literal(unbracketed)
}

fn is_strict_loopback_literal(host: &str) -> bool {
    match host.parse::<IpAddr>() {
        Ok(ip) => is_strict_loopback(ip),
        Err(_) => false,
    }
}

/// Establish a WebPKI-validated TLS client over an arbitrary async stream.
async fn mailbox_tls_connect<S>(
    stream: S,
    host: &str,
    deadline: Instant,
) -> HermesResult<TlsStream<S>>
where
    S: AsyncRead + AsyncWrite + Unpin,
{
    ensure_mailbox_deadline(deadline)?;
    let server_name = ServerName::try_from(host.to_owned())
        .map_err(|_| HermesError::Security("mailbox TLS server name is invalid".to_owned()))?;
    let connector = TlsConnector::from(mailbox_tls_config()?);
    timeout_at(deadline, connector.connect(server_name, stream))
        .await
        .map_err(|_| HermesError::Timeout("mailbox TLS handshake timed out".to_owned()))?
        .map_err(|_| HermesError::Security("mailbox TLS handshake failed".to_owned()))
}

/// Build a rustls client with Mozilla WebPKI roots and the ring provider.
fn mailbox_tls_config() -> HermesResult<Arc<ClientConfig>> {
    let mut roots = RootCertStore::empty();
    roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
    #[expect(
        deprecated,
        reason = "Workspace intentionally pins rustls to the ring backend without aws-lc-rs"
    )]
    let provider = tokio_rustls::rustls::crypto::ring::default_provider();
    let config = ClientConfig::builder_with_provider(Arc::new(provider))
        .with_safe_default_protocol_versions()
        .map_err(|_| HermesError::Security("mailbox TLS protocol configuration failed".to_owned()))?
        .with_root_certificates(roots)
        .with_no_client_auth();
    Ok(Arc::new(config))
}

#[cfg(test)]
mod tests {
    use std::error::Error;
    use std::io;
    use std::time::Duration;

    use base64::engine::general_purpose::STANDARD;
    use tokio::io::{AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt, duplex};
    use tokio::net::TcpListener;

    use super::*;

    /// Synthetic SMTP and IMAP username.
    const TEST_USER: &str = "alice";

    /// Synthetic SMTP and IMAP password.
    const TEST_PASSWORD: &str = "fixture-credential-value";

    /// Synthetic envelope sender and IMAP sender.
    const TEST_SENDER: &str = "sender@example.org";

    /// Synthetic SMTP recipient.
    const TEST_RECIPIENT: &str = "recipient@example.org";

    /// Build a validated SMTP message with a subject.
    fn smtp_message(body: &str) -> SmtpMessage {
        let Ok(message) = SmtpMessage::new(TEST_RECIPIENT, body) else {
            panic!("test SMTP message must be valid");
        };
        let Ok(message) = message.with_subject("Status") else {
            panic!("test SMTP subject must be valid");
        };
        message
    }

    /// Build the plaintext test configuration used by deterministic duplexes.
    fn smtp_plaintext_config() -> SmtpConfig {
        let Ok(mut config) = SmtpConfig::new("127.0.0.1", TEST_USER, TEST_PASSWORD, TEST_SENDER)
        else {
            panic!("plaintext SMTP fixture must be valid");
        };
        config.tls_mode = MailboxTlsMode::PlaintextForTest;
        config.allow_private = true;
        config
    }

    /// Build the mandatory STARTTLS configuration.
    fn smtp_starttls_config() -> SmtpConfig {
        let Ok(config) =
            SmtpConfig::new_starttls("localhost", TEST_USER, TEST_PASSWORD, TEST_SENDER)
        else {
            panic!("STARTTLS SMTP fixture must be valid");
        };
        config
    }

    /// Build the plaintext IMAP test configuration.
    fn imap_plaintext_config() -> ImapConfig {
        let Ok(mut config) = ImapConfig::new("127.0.0.1", TEST_USER, TEST_PASSWORD) else {
            panic!("plaintext IMAP fixture must be valid");
        };
        config.tls_mode = MailboxTlsMode::PlaintextForTest;
        config.allow_private = true;
        let Ok(config) = config
            .with_trust_from_header(true)
            .with_allow_unauthenticated_from(true)
            .with_max_messages_per_poll(8)
        else {
            panic!("IMAP fixture poll bound must be valid");
        };
        config
    }

    /// Build one bounded raw RFC 5322 test message.
    fn raw_message(sender: &str) -> Vec<u8> {
        let mut message = String::new();
        message.push_str("From: ");
        message.push_str(sender);
        message.push_str("\r\nTo: ");
        message.push_str("mailbox@example.org");
        message.push_str("\r\nSubject: IMAP integration\r\n");
        message.push_str("Message-ID: <message@example.org>\r\n\r\n");
        message.push_str("hello from imap\r\n");
        message.into_bytes()
    }

    /// Read one CRLF-terminated test line without losing its terminator.
    async fn read_test_line<S>(stream: &mut S) -> io::Result<String>
    where
        S: AsyncRead + Unpin,
    {
        let mut bytes = Vec::new();
        loop {
            let mut byte = [0_u8; 1];
            stream.read_exact(&mut byte).await?;
            bytes.push(byte[0]);
            if byte[0] == b'\n' {
                break;
            }
            if bytes.len() > 128 * 1024 {
                return Err(io::Error::other("test protocol line is too long"));
            }
        }
        String::from_utf8(bytes).map_err(|_| io::Error::other("test protocol line is not UTF-8"))
    }

    /// Read one test command and remove its line terminator.
    async fn read_test_command<S>(stream: &mut S) -> io::Result<String>
    where
        S: AsyncRead + Unpin,
    {
        let mut line = read_test_line(stream).await?;
        if line.ends_with('\n') {
            line.pop();
        }
        if line.ends_with('\r') {
            line.pop();
        }
        Ok(line)
    }

    /// Write bytes to a test peer and flush.
    async fn write_test_bytes<S>(stream: &mut S, bytes: &[u8]) -> io::Result<()>
    where
        S: AsyncWrite + Unpin,
    {
        stream.write_all(bytes).await?;
        stream.flush().await
    }

    /// Trickle one byte at a time faster than any per-operation timeout.
    async fn trickle_test_bytes<S>(mut stream: S) -> io::Result<()>
    where
        S: AsyncWrite + Unpin,
    {
        loop {
            stream.write_all(b"A").await?;
            stream.flush().await?;
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }

    /// Serve the common SMTP envelope and DATA exchange after authentication.
    async fn serve_smtp_tail<S>(stream: &mut S) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        assert_eq!(
            read_test_command(stream).await?,
            format!("MAIL FROM:<{TEST_SENDER}>")
        );
        write_test_bytes(stream, b"250 2.1.0 sender accepted\r\n").await?;
        assert_eq!(
            read_test_command(stream).await?,
            format!("RCPT TO:<{TEST_RECIPIENT}>")
        );
        write_test_bytes(stream, b"250 2.1.5 recipient accepted\r\n").await?;
        assert_eq!(read_test_command(stream).await?, "DATA");
        write_test_bytes(stream, b"354 end with dot\r\n").await?;

        let mut data = Vec::new();
        loop {
            let line = read_test_line(stream).await?;
            if line == ".\r\n" {
                break;
            }
            data.push(line);
        }
        write_test_bytes(stream, b"250 2.0.0 queued\r\n").await?;
        assert_eq!(read_test_command(stream).await?, "QUIT");
        write_test_bytes(stream, b"221 2.0.0 closing\r\n").await?;
        Ok(data)
    }

    /// Serve a complete `AUTH PLAIN` SMTP transaction.
    async fn serve_smtp_plain<S>(
        mut stream: S,
        username: String,
        password: String,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        write_test_bytes(&mut stream, b"220 smtp.example.org ESMTP\r\n").await?;
        assert_eq!(read_test_command(&mut stream).await?, "EHLO example.org");
        write_test_bytes(
            &mut stream,
            b"250-smtp.example.org\r\n250-AUTH PLAIN LOGIN\r\n250 OK\r\n",
        )
        .await?;
        let plain = smtp_plain_credentials(username.as_str(), password.as_str());
        let expected = STANDARD.encode(plain.as_str().as_bytes());
        assert_eq!(
            read_test_command(&mut stream).await?,
            format!("AUTH PLAIN {expected}")
        );
        write_test_bytes(&mut stream, b"235 2.7.0 authenticated\r\n").await?;
        serve_smtp_tail(&mut stream).await
    }

    /// Serve a complete `AUTH LOGIN` SMTP transaction.
    async fn serve_smtp_login<S>(
        mut stream: S,
        username: String,
        password: String,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        write_test_bytes(&mut stream, b"220 smtp.example.org ESMTP\r\n").await?;
        assert_eq!(read_test_command(&mut stream).await?, "EHLO example.org");
        write_test_bytes(
            &mut stream,
            b"250-smtp.example.org\r\n250-AUTH LOGIN\r\n250 OK\r\n",
        )
        .await?;
        assert_eq!(read_test_command(&mut stream).await?, "AUTH LOGIN");
        write_test_bytes(&mut stream, b"334 VXNlcm5hbWU6\r\n").await?;
        assert_eq!(
            read_test_command(&mut stream).await?,
            STANDARD.encode(username.as_bytes())
        );
        write_test_bytes(&mut stream, b"334 UGFzc3dvcmQ6\r\n").await?;
        assert_eq!(
            read_test_command(&mut stream).await?,
            STANDARD.encode(password.as_bytes())
        );
        write_test_bytes(&mut stream, b"235 2.7.0 authenticated\r\n").await?;
        serve_smtp_tail(&mut stream).await
    }

    /// Serve an authentication failure that echoes both credentials.
    async fn serve_smtp_auth_failure<S>(
        mut stream: S,
        username: String,
        password: String,
    ) -> io::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        write_test_bytes(&mut stream, b"220 smtp.example.org ESMTP\r\n").await?;
        assert_eq!(read_test_command(&mut stream).await?, "EHLO example.org");
        write_test_bytes(
            &mut stream,
            b"250-smtp.example.org\r\n250-AUTH PLAIN\r\n250 OK\r\n",
        )
        .await?;
        assert!(
            read_test_command(&mut stream)
                .await?
                .starts_with("AUTH PLAIN ")
        );
        write_test_bytes(
            &mut stream,
            format!("535 authentication failed for {username} and {password}\r\n").as_bytes(),
        )
        .await
    }

    /// Serve an EHLO reply without STARTTLS.
    async fn serve_smtp_without_starttls<S>(mut stream: S) -> io::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        write_test_bytes(&mut stream, b"220 smtp.example.org ESMTP\r\n").await?;
        assert_eq!(read_test_command(&mut stream).await?, "EHLO example.org");
        write_test_bytes(
            &mut stream,
            b"250-smtp.example.org\r\n250-AUTH PLAIN\r\n250 OK\r\n",
        )
        .await
    }

    /// Advertise STARTTLS and refuse the upgrade.
    async fn serve_smtp_rejected_starttls<S>(mut stream: S) -> io::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        write_test_bytes(&mut stream, b"220 smtp.example.org ESMTP\r\n").await?;
        assert_eq!(read_test_command(&mut stream).await?, "EHLO example.org");
        write_test_bytes(
            &mut stream,
            b"250-smtp.example.org\r\n250-STARTTLS\r\n250-AUTH PLAIN\r\n250 OK\r\n",
        )
        .await?;
        assert_eq!(read_test_command(&mut stream).await?, "STARTTLS");
        write_test_bytes(&mut stream, b"454 4.7.0 TLS unavailable\r\n").await
    }

    /// Post-parse logout behavior for the scripted IMAP server.
    #[derive(Clone, Copy)]
    enum ImapTestLogout {
        /// Complete the logout with a tagged OK.
        Ok,
        /// Refuse the logout with a tagged NO.
        Refused,
    }

    /// Fetch reply mode for the scripted IMAP server.
    enum ImapTestReply {
        /// Send one bounded literal and optionally finish with STORE and LOGOUT.
        Literal {
            /// Raw RFC 5322 message bytes.
            raw: Vec<u8>,
            /// Whether the client is expected to send a `\Seen` store.
            mark_seen: bool,
            /// How the scripted server answers the final `LOGOUT`.
            logout: ImapTestLogout,
        },
        /// Send a literal marker larger than the accepted message bound.
        Oversized,
    }

    /// Complete IMAP login and SELECT for one scripted session.
    async fn serve_imap_login_select<S>(
        stream: &mut S,
        username: &str,
        password: &str,
        uidvalidity: Option<u32>,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = Vec::new();
        write_test_bytes(stream, b"* OK IMAP4rev1 ready\r\n").await?;

        let login_command = read_test_command(stream).await?;
        assert_eq!(login_command, format!("A001 LOGIN {{{}}}", username.len()));
        commands.push(login_command);
        write_test_bytes(stream, b"+ continue\r\n").await?;

        let first_literal = read_test_line(stream).await?;
        assert_eq!(
            first_literal,
            format!("{username} {{{}}}\r\n", password.len())
        );
        commands.push(first_literal.trim_end().to_owned());
        write_test_bytes(stream, b"+ continue\r\n").await?;

        let second_literal = read_test_line(stream).await?;
        assert_eq!(second_literal, format!("{password}\r\n"));
        commands.push(second_literal.trim_end().to_owned());
        write_test_bytes(stream, b"A001 OK LOGIN completed\r\n").await?;

        let select = read_test_command(stream).await?;
        assert_eq!(select, "A002 SELECT \"INBOX\"");
        commands.push(select);
        let select_response = match uidvalidity {
            Some(generation) => format!(
                "* 1 EXISTS\r\n* OK [UIDVALIDITY {generation}] UIDs valid\r\nA002 OK [READ-WRITE] SELECT completed\r\n"
            ),
            None => "* 1 EXISTS\r\nA002 OK [READ-WRITE] SELECT completed\r\n".to_owned(),
        };
        write_test_bytes(stream, select_response.as_bytes()).await?;
        Ok(commands)
    }

    /// Complete IMAP login, SELECT, and UID SEARCH for one scripted session.
    async fn serve_imap_login_select_search<S>(
        stream: &mut S,
        username: &str,
        password: &str,
        search_response: &str,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select(stream, username, password, None).await?;
        let search = read_test_command(stream).await?;
        assert_eq!(search, "A003 UID SEARCH UNSEEN");
        commands.push(search);
        write_test_bytes(stream, search_response.as_bytes()).await?;
        Ok(commands)
    }

    /// Send one scripted FETCH literal followed by its tagged completion.
    async fn serve_imap_literal<S>(
        stream: &mut S,
        uid: u32,
        tag: &str,
        raw: &[u8],
    ) -> io::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let prefix = format!("* 1 FETCH (UID {uid} BODY[] {{{}}}\r\n", raw.len());
        write_test_bytes(stream, prefix.as_bytes()).await?;
        write_test_bytes(stream, raw).await?;
        write_test_bytes(
            stream,
            format!(")\r\n{tag} OK FETCH completed\r\n").as_bytes(),
        )
        .await
    }

    /// Complete one scripted IMAP LOGOUT, optionally refusing it.
    async fn serve_imap_logout<S>(
        stream: &mut S,
        tag: &str,
        logout: ImapTestLogout,
    ) -> io::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let status = match logout {
            ImapTestLogout::Ok => "OK LOGOUT completed",
            ImapTestLogout::Refused => "NO LOGOUT refused",
        };
        write_test_bytes(
            stream,
            format!("* BYE logging out\r\n{tag} {status}\r\n").as_bytes(),
        )
        .await
    }

    /// Serve a selected generation followed by a seen-update logout.
    async fn serve_imap_seen_generation_mismatch<S>(
        mut stream: S,
        username: String,
        password: String,
        generation: u32,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select(
            &mut stream,
            username.as_str(),
            password.as_str(),
            Some(generation),
        )
        .await?;
        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, "A003 LOGOUT");
        commands.push(logout);
        serve_imap_logout(&mut stream, "A003", ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve one UID 42 poll in an explicit UID validity generation.
    async fn serve_imap_uidvalidity_poll<S>(
        mut stream: S,
        username: String,
        password: String,
        generation: u32,
        raw: Vec<u8>,
        mark_seen: bool,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select(
            &mut stream,
            username.as_str(),
            password.as_str(),
            Some(generation),
        )
        .await?;
        let search = read_test_command(&mut stream).await?;
        assert_eq!(search, "A003 UID SEARCH UNSEEN");
        commands.push(search);
        write_test_bytes(&mut stream, b"* SEARCH 42\r\nA003 OK SEARCH completed\r\n").await?;

        let fetch = read_test_command(&mut stream).await?;
        assert_eq!(fetch, "A004 UID FETCH 42 (BODY.PEEK[])");
        commands.push(fetch);
        serve_imap_literal(&mut stream, 42, "A004", raw.as_slice()).await?;

        let logout_tag = if mark_seen {
            let store = read_test_command(&mut stream).await?;
            assert_eq!(store, "A005 UID STORE 42 +FLAGS (\\Seen)");
            commands.push(store);
            write_test_bytes(&mut stream, b"A005 OK STORE completed\r\n").await?;
            "A006"
        } else {
            "A005"
        };
        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, format!("{logout_tag} LOGOUT"));
        commands.push(logout);
        serve_imap_logout(&mut stream, logout_tag, ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve a scripted IMAP login, SELECT, SEARCH, and FETCH exchange.
    async fn serve_imap_script<S>(
        mut stream: S,
        username: String,
        password: String,
        reply: ImapTestReply,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 42\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;

        let fetch = read_test_command(&mut stream).await?;
        assert_eq!(fetch, "A004 UID FETCH 42 (BODY.PEEK[])");
        commands.push(fetch);

        match reply {
            ImapTestReply::Literal {
                raw,
                mark_seen,
                logout,
            } => {
                serve_imap_literal(&mut stream, 42, "A004", raw.as_slice()).await?;
                let logout_tag = if mark_seen {
                    let store = read_test_command(&mut stream).await?;
                    assert!(store.starts_with("A005 UID STORE 42 "));
                    assert!(store.contains("+FLAGS"));
                    assert!(store.contains("\\Seen"));
                    commands.push(store);
                    write_test_bytes(&mut stream, b"A005 OK STORE completed\r\n").await?;
                    "A006"
                } else {
                    "A005"
                };
                let logout_command = read_test_command(&mut stream).await?;
                assert_eq!(logout_command, format!("{logout_tag} LOGOUT"));
                commands.push(logout_command);
                serve_imap_logout(&mut stream, logout_tag, logout).await?;
            }
            ImapTestReply::Oversized => {
                write_test_bytes(&mut stream, b"* 1 FETCH (BODY[] {999999}\r\n").await?;
            }
        }
        Ok(commands)
    }

    /// Serve one poll with a poison-pill UID followed by a valid paired UID.
    async fn serve_imap_poison_pill<S>(
        mut stream: S,
        username: String,
        password: String,
        poison: Vec<u8>,
        valid: Vec<u8>,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 42 43\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;

        let poison_fetch = read_test_command(&mut stream).await?;
        assert_eq!(poison_fetch, "A004 UID FETCH 42 (BODY.PEEK[])");
        commands.push(poison_fetch);
        serve_imap_literal(&mut stream, 42, "A004", poison.as_slice()).await?;

        let valid_fetch = read_test_command(&mut stream).await?;
        assert_eq!(valid_fetch, "A005 UID FETCH 43 (BODY.PEEK[])");
        commands.push(valid_fetch);
        serve_imap_literal(&mut stream, 43, "A005", valid.as_slice()).await?;

        let store = read_test_command(&mut stream).await?;
        assert_eq!(store, "A006 UID STORE 43 +FLAGS (\\Seen)");
        commands.push(store);
        write_test_bytes(&mut stream, b"A006 OK STORE completed\r\n").await?;

        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, "A007 LOGOUT");
        commands.push(logout);
        serve_imap_logout(&mut stream, "A007", ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve a poll whose only unseen UID was skipped by an earlier poll.
    async fn serve_imap_skipped_uid<S>(
        mut stream: S,
        username: String,
        password: String,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 42\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;
        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, "A004 LOGOUT");
        commands.push(logout);
        serve_imap_logout(&mut stream, "A004", ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve one poll whose first unseen UID advertises an oversized literal.
    async fn serve_imap_oversized_literal_poll<S>(
        mut stream: S,
        username: String,
        password: String,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 10 11\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;
        let fetch = read_test_command(&mut stream).await?;
        assert_eq!(fetch, "A004 UID FETCH 10 (BODY.PEEK[])");
        commands.push(fetch);
        write_test_bytes(&mut stream, b"* 1 FETCH (BODY[] {999999}\r\n").await?;
        Ok(commands)
    }

    /// Serve one poll where UID 10 is remembered and UID 11 carries valid mail.
    async fn serve_imap_poll_after_oversized_literal<S>(
        mut stream: S,
        username: String,
        password: String,
        raw: Vec<u8>,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 10 11\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;
        let fetch = read_test_command(&mut stream).await?;
        assert_eq!(fetch, "A004 UID FETCH 11 (BODY.PEEK[])");
        commands.push(fetch);
        serve_imap_literal(&mut stream, 11, "A004", raw.as_slice()).await?;

        let store = read_test_command(&mut stream).await?;
        assert_eq!(store, r"A005 UID STORE 11 +FLAGS (\Seen)");
        commands.push(store);
        write_test_bytes(&mut stream, b"A005 OK STORE completed\r\n").await?;

        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, "A006 LOGOUT");
        commands.push(logout);
        serve_imap_logout(&mut stream, "A006", ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve one poll with two malformed UIDs so both become remembered.
    async fn serve_imap_malformed_uid_pair<S>(
        mut stream: S,
        username: String,
        password: String,
        poison: Vec<u8>,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 1 2\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;

        let first_fetch = read_test_command(&mut stream).await?;
        assert_eq!(first_fetch, "A004 UID FETCH 1 (BODY.PEEK[])");
        commands.push(first_fetch);
        serve_imap_literal(&mut stream, 1, "A004", poison.as_slice()).await?;

        let second_fetch = read_test_command(&mut stream).await?;
        assert_eq!(second_fetch, "A005 UID FETCH 2 (BODY.PEEK[])");
        commands.push(second_fetch);
        serve_imap_literal(&mut stream, 2, "A005", poison.as_slice()).await?;

        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, "A006 LOGOUT");
        commands.push(logout);
        serve_imap_logout(&mut stream, "A006", ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve one poll that prefixes a fresh UID with two remembered UIDs.
    async fn serve_imap_poll_after_skipped_pair<S>(
        mut stream: S,
        username: String,
        password: String,
        raw: Vec<u8>,
    ) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = serve_imap_login_select_search(
            &mut stream,
            username.as_str(),
            password.as_str(),
            "* SEARCH 1 2 3\r\nA003 OK SEARCH completed\r\n",
        )
        .await?;
        let fetch = read_test_command(&mut stream).await?;
        assert_eq!(fetch, "A004 UID FETCH 3 (BODY.PEEK[])");
        commands.push(fetch);
        serve_imap_literal(&mut stream, 3, "A004", raw.as_slice()).await?;

        let store = read_test_command(&mut stream).await?;
        assert_eq!(store, r"A005 UID STORE 3 +FLAGS (\Seen)");
        commands.push(store);
        write_test_bytes(&mut stream, b"A005 OK STORE completed\r\n").await?;

        let logout = read_test_command(&mut stream).await?;
        assert_eq!(logout, "A006 LOGOUT");
        commands.push(logout);
        serve_imap_logout(&mut stream, "A006", ImapTestLogout::Ok).await?;
        Ok(commands)
    }

    /// Serve an IMAP peer that accepts an immediately closed session.
    async fn serve_imap_closed_session<S>(mut stream: S) -> io::Result<Vec<String>>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        let mut commands = Vec::new();
        let _ = write_test_bytes(&mut stream, b"* OK IMAP4rev1 ready\r\n").await;
        loop {
            match read_test_command(&mut stream).await {
                Ok(command) => commands.push(command),
                Err(error) if error.kind() == io::ErrorKind::UnexpectedEof => break,
                Err(error) => return Err(error),
            }
        }
        Ok(commands)
    }

    /// Serve an IMAP login failure that echoes both credentials.
    async fn serve_imap_login_failure<S>(
        mut stream: S,
        username: String,
        password: String,
    ) -> io::Result<()>
    where
        S: AsyncRead + AsyncWrite + Unpin,
    {
        write_test_bytes(&mut stream, b"* OK IMAP4rev1 ready\r\n").await?;
        assert_eq!(
            read_test_command(&mut stream).await?,
            format!("A001 LOGIN {{{}}}", username.len())
        );
        write_test_bytes(&mut stream, b"+ continue\r\n").await?;
        assert_eq!(
            read_test_line(&mut stream).await?,
            format!("{username} {{{}}}\r\n", password.len())
        );
        write_test_bytes(&mut stream, b"+ continue\r\n").await?;
        assert_eq!(
            read_test_line(&mut stream).await?,
            format!("{password}\r\n")
        );
        write_test_bytes(
            &mut stream,
            format!("A001 NO authentication failed for {username} and {password}\r\n").as_bytes(),
        )
        .await
    }

    #[test]
    fn configs_reject_injection_bounds_and_redact_credentials() -> Result<(), Box<dyn Error>> {
        let smtp = SmtpConfig::new("smtp.example.org", TEST_USER, TEST_PASSWORD, TEST_SENDER)?;
        assert_eq!(smtp.port(), SMTP_DEFAULT_IMPLICIT_TLS_PORT);
        assert_eq!(smtp.tls_mode(), MailboxTlsMode::ImplicitTls);
        assert_eq!(smtp.timeout(), MAILBOX_DEFAULT_TIMEOUT);
        let starttls =
            SmtpConfig::new_starttls("smtp.example.org", TEST_USER, TEST_PASSWORD, TEST_SENDER)?;
        assert_eq!(starttls.port(), SMTP_DEFAULT_STARTTLS_PORT);
        assert!(smtp.has_credentials());
        assert!(
            SmtpConfig::new(
                "smtp.example.org",
                TEST_USER,
                TEST_PASSWORD,
                "sender@example.org\r\nBcc: other@example.org",
            )
            .is_err()
        );
        assert!(SmtpConfig::new("bad\r\nhost", TEST_USER, TEST_PASSWORD, TEST_SENDER,).is_err());
        assert!(
            smtp.clone()
                .with_timeout(Duration::from_millis(999))
                .is_err()
        );
        assert!(smtp.clone().with_timeout(Duration::from_secs(61)).is_err());
        assert!(smtp.clone().with_port(0).is_err());

        assert!(
            SmtpMessage::new(
                "recipient@example.org\r\nRCPT TO:<other@example.org>",
                "hello"
            )
            .is_err()
        );
        let message = SmtpMessage::new(TEST_RECIPIENT, "hello")?;
        assert!(
            message
                .with_subject("Status\r\nBcc: other@example.org")
                .is_err()
        );

        let imap = ImapConfig::new("imap.example.org", TEST_USER, TEST_PASSWORD)?;
        assert_eq!(imap.port(), IMAP_DEFAULT_IMPLICIT_TLS_PORT);
        assert_eq!(imap.tls_mode(), MailboxTlsMode::ImplicitTls);
        assert_eq!(imap.mailbox(), "INBOX");
        assert_eq!(
            imap.max_messages_per_poll(),
            IMAP_DEFAULT_MAX_MESSAGES_PER_POLL
        );
        assert_eq!(imap.timeout(), MAILBOX_DEFAULT_TIMEOUT);
        assert!(!imap.trust_from_header());
        assert!(imap.has_credentials());
        assert!(imap.clone().with_mailbox("").is_err());
        assert!(
            imap.clone()
                .with_mailbox("INBOX\r\nA999 DELETE \"INBOX\"")
                .is_err()
        );
        assert!(imap.clone().with_mailbox("INBOX\"").is_err());
        assert!(imap.clone().with_max_messages_per_poll(0).is_err());
        assert!(
            imap.clone()
                .with_max_messages_per_poll(IMAP_MAX_MESSAGES_PER_POLL + 1)
                .is_err()
        );
        assert!(
            imap.clone()
                .with_timeout(Duration::from_millis(999))
                .is_err()
        );

        let smtp_debug = format!("{smtp:?}");
        assert!(!smtp_debug.contains(TEST_USER));
        assert!(!smtp_debug.contains(TEST_PASSWORD));
        assert!(smtp_debug.contains("[REDACTED]"));
        let imap_debug = format!("{imap:?}");
        assert!(!imap_debug.contains(TEST_USER));
        assert!(!imap_debug.contains(TEST_PASSWORD));
        assert!(imap_debug.contains("[REDACTED]"));
        Ok(())
    }

    #[test]
    fn imap_from_mode_requires_trusted_mta_or_explicit_isolated_opt_in()
    -> Result<(), Box<dyn Error>> {
        let base = ImapConfig::new("imap.example.org", TEST_USER, TEST_PASSWORD)?
            .with_trust_from_header(true);
        assert!(ImapClient::new(base.clone(), "pairing-placeholder").is_err());
        assert!(
            ImapClient::new(
                base.clone().with_allow_unauthenticated_from(true),
                "pairing-placeholder",
            )
            .is_ok()
        );
        let authenticated = base.with_authserv_id("mx.example.test")?;
        assert!(ImapClient::new(authenticated.clone(), "pairing-placeholder").is_ok());
        assert!(
            ImapClient::new(
                authenticated.with_allow_unauthenticated_from(true),
                "pairing-placeholder",
            )
            .is_err()
        );
        assert!(
            ImapConfig::new("imap.example.org", TEST_USER, TEST_PASSWORD)?
                .with_authserv_id("mx.example.test; injected")
                .is_err()
        );
        Ok(())
    }

    #[test]
    fn authentication_results_verifies_only_topmost_matching_dmarc_pass()
    -> Result<(), Box<dyn Error>> {
        for header in [
            "mx.example.test; dmarc=pass header.from=example.org",
            "MX.EXAMPLE.TEST; spf=pass; dmarc=pass header.from=EXAMPLE.ORG",
        ] {
            verify_authentication_results(Some(header), TEST_SENDER, "mx.example.test")?;
        }
        assert!(verify_authentication_results(None, TEST_SENDER, "mx.example.test").is_err());
        for header in [
            "other.example.test; dmarc=pass header.from=example.org",
            "mx.example.test; dmarc=fail header.from=example.org",
            "mx.example.test; dmarc=pass header.from=attacker.example",
            "mx.example.test; dmarc=pass",
            "mx.example.test; dmarc=pass header.from=example.org; dmarc=fail header.from=example.org",
            "mx.example.test; dmarc=pass header.from=example.org header.from=attacker.example",
            "mx.example.test; dmarc=pass header.from=example.org dmarc = fail",
            "mx.example.test; dmarc=pass header.from = attacker.example",
        ] {
            assert!(
                verify_authentication_results(Some(header), TEST_SENDER, "mx.example.test")
                    .is_err(),
                "accepted Authentication-Results: {header}"
            );
        }

        let raw = concat!(
            "Authentication-Results: mx.example.test;\r\n",
            " dmarc=pass\r\n",
            " header.from=example.org\r\n",
            "From: sender@example.org\r\n",
            "Authentication-Results: attacker.example;\r\n",
            " dmarc=fail header.from=attacker.example\r\n",
            "\r\n",
            "hello\r\n"
        )
        .as_bytes();
        let (header, sanitized) = prepare_authentication_results(raw)?;
        verify_authentication_results(header.as_deref(), TEST_SENDER, "mx.example.test")?;
        assert!(!std::str::from_utf8(&sanitized)?.contains("Authentication-Results"));
        let parsed = parse_rfc5322_message(&sanitized, true)?;
        assert_eq!(parsed.from, TEST_SENDER);
        Ok(())
    }

    #[test]
    fn trailing_authentication_results_preserves_body_start() -> Result<(), Box<dyn Error>> {
        let raw = concat!(
            "From: alice@example.org\r\n",
            "Authentication-Results: mx.example.org; dmarc=pass header.from=example.org\r\n",
            "\r\n",
            "hello\r\n"
        )
        .as_bytes();
        let (_, sanitized) = prepare_authentication_results(raw)?;
        let parsed = parse_rfc5322_message(&sanitized, true)?;
        assert_eq!(parsed.from, "alice@example.org");
        assert_eq!(parsed.text, "hello\n");
        Ok(())
    }

    #[test]
    fn imap_uidvalidity_scopes_fallback_replay_ids() -> Result<(), Box<dyn Error>> {
        let lines = vec![b"* OK [UIDVALIDITY 4242] UIDs valid".to_vec()];
        assert_eq!(parse_imap_uidvalidity(&lines)?, Some(4242));
        assert_eq!(parse_imap_uidvalidity(&[])?, None);
        let config = ImapConfig::new("imap.example.org", TEST_USER, TEST_PASSWORD)?;
        assert_eq!(
            imap_fallback_event_id(&config, 4242, 42),
            "imap:imap.example.org:INBOX:4242:42"
        );
        assert_eq!(
            imap_fallback_event_id(&config, 0, 42),
            "imap:imap.example.org:INBOX:0:42"
        );
        Ok(())
    }

    #[test]
    fn smtp_data_normalizes_line_endings_and_dot_stuffs_every_body_line()
    -> Result<(), Box<dyn Error>> {
        let config = smtp_plaintext_config();
        let message = smtp_message("line\n.foo\n.\n");
        let data = build_smtp_data(&config, &message)?;
        assert!(data.contains("\r\n..foo\r\n"));
        assert!(data.contains("\r\n..\r\n"));
        assert!(data.ends_with("\r\n.\r\n"));
        assert!(!data.contains("\n.foo"));
        assert!(!data.as_bytes().windows(3).any(|window| window == b"\n.\n"));

        let bytes = data.as_bytes();
        for (index, byte) in bytes.iter().enumerate() {
            if *byte == b'\n' {
                assert!(index > 0 && bytes[index - 1] == b'\r');
            }
            if *byte == b'\r' {
                assert_eq!(bytes.get(index + 1), Some(&b'\n'));
            }
        }

        let carriage_return_data = build_smtp_data(&config, &smtp_message("line\r.foo\r.\r"))?;
        assert!(carriage_return_data.contains("\r\n..foo\r\n"));
        assert!(
            !carriage_return_data
                .as_bytes()
                .windows(3)
                .any(|window| window == b"\n.\n")
        );
        Ok(())
    }

    #[tokio::test]
    async fn smtp_auth_plain_frames_message_over_duplex() -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_smtp_plain(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
        ));
        let client = SmtpClient::new(smtp_plaintext_config())?;
        let message = smtp_message("line\n.foo\n.\n");
        client.send_over_stream(client_stream, &message).await?;
        let data = server.await??;
        assert!(
            data.iter()
                .any(|line| line.as_str() == "From: sender@example.org\r\n")
        );
        assert!(
            data.iter()
                .any(|line| line.as_str() == "To: recipient@example.org\r\n")
        );
        assert!(
            data.iter()
                .any(|line| line.as_str() == "Subject: Status\r\n")
        );
        assert_eq!(
            data.iter().map(String::as_str).collect::<Vec<_>>(),
            vec![
                "From: sender@example.org\r\n",
                "To: recipient@example.org\r\n",
                "Subject: Status\r\n",
                "MIME-Version: 1.0\r\n",
                "Content-Type: text/plain; charset=utf-8\r\n",
                "Content-Transfer-Encoding: 8bit\r\n",
                "\r\n",
                "line\r\n",
                "..foo\r\n",
                "..\r\n",
            ]
        );
        Ok(())
    }

    #[tokio::test]
    async fn smtp_auth_login_falls_back_when_only_login_is_advertised() -> Result<(), Box<dyn Error>>
    {
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_smtp_login(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
        ));
        let client = SmtpClient::new(smtp_plaintext_config())?;
        let message = smtp_message("login fallback");
        client.send_over_stream(client_stream, &message).await?;
        let data = server.await??;
        assert!(
            data.iter()
                .any(|line| line.as_str() == "login fallback\r\n")
        );
        Ok(())
    }

    #[tokio::test]
    async fn smtp_auth_failure_is_credential_scrubbed() -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(16 * 1024);
        let server = tokio::spawn(serve_smtp_auth_failure(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
        ));
        let client = SmtpClient::new(smtp_plaintext_config())?;
        let Err(error) = client
            .send_over_stream(client_stream, &smtp_message("never sent"))
            .await
        else {
            panic!("SMTP authentication failure was expected");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains(TEST_USER), "{rendered}");
        assert!(!rendered.contains(TEST_PASSWORD), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn smtp_starttls_refuses_missing_and_rejected_upgrades() -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(16 * 1024);
        let server = tokio::spawn(serve_smtp_without_starttls(server_stream));
        let client = SmtpClient::new(smtp_starttls_config())?;
        let Err(error) = client
            .send_over_stream(client_stream, &smtp_message("downgrade"))
            .await
        else {
            panic!("SMTP delivery without STARTTLS was expected to fail");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("STARTTLS"), "{error}");
        server.await??;

        let (client_stream, server_stream) = duplex(16 * 1024);
        let server = tokio::spawn(serve_smtp_rejected_starttls(server_stream));
        let Err(error) = client
            .send_over_stream(client_stream, &smtp_message("rejected"))
            .await
        else {
            panic!("SMTP delivery after rejected STARTTLS was expected to fail");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains("STARTTLS"), "{error}");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn smtp_loopback_tcp_frames_real_network_exchange() -> Result<(), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await?;
            serve_smtp_plain(stream, TEST_USER.to_owned(), TEST_PASSWORD.to_owned()).await
        });
        let mut config = smtp_plaintext_config();
        config.host = "127.0.0.1".to_owned();
        config.port = address.port();
        let client = SmtpClient::new(config)?;
        client.send(&smtp_message("loopback smtp")).await?;
        let data = server.await??;
        assert!(data.iter().any(|line| line.as_str() == "loopback smtp\r\n"));
        Ok(())
    }

    #[tokio::test]
    async fn smtp_loopback_timeout_is_enforced() -> Result<(), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _connection = listener.accept().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let mut config = smtp_plaintext_config();
        config.host = "127.0.0.1".to_owned();
        config.port = address.port();
        let mut client = SmtpClient::new(config)?;
        client.config.timeout = Duration::from_millis(100);
        let Ok(result) = tokio::time::timeout(
            Duration::from_secs(2),
            client.send(&smtp_message("timeout smtp")),
        )
        .await
        else {
            panic!("SMTP timeout was not enforced");
        };
        match result {
            Err(HermesError::Timeout(_)) => {}
            other => panic!("unexpected SMTP timeout result: {other:?}"),
        }
        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn smtp_slow_loris_trickle_is_bounded_by_the_overall_deadline()
    -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(trickle_test_bytes(server_stream));
        let mut client = SmtpClient::new(smtp_plaintext_config())?;
        client.config.timeout = Duration::from_millis(150);
        let result = tokio::time::timeout(
            Duration::from_secs(3),
            client.send_over_stream(client_stream, &smtp_message("slow loris smtp")),
        )
        .await;
        let Ok(result) = result else {
            panic!("SMTP slow-loris transaction deadline was not enforced");
        };
        match result {
            Err(HermesError::Timeout(_)) => {}
            other => panic!("unexpected SMTP slow-loris result: {other:?}"),
        }
        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn imap_fetch_parses_and_admits_authorized_sender() -> Result<(), Box<dyn Error>> {
        let raw = raw_message(TEST_SENDER);
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_script(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            ImapTestReply::Literal {
                raw: raw.clone(),
                mark_seen: true,
                logout: ImapTestLogout::Ok,
            },
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;

        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let commands = server.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].platform, EMAIL_PLATFORM);
        assert_eq!(messages[0].channel_id, TEST_SENDER);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(messages[0].text.contains("hello from imap"));
        assert!(
            commands
                .iter()
                .any(|line| line.as_str() == "A002 SELECT \"INBOX\"")
        );
        assert!(
            commands
                .iter()
                .any(|line| line.as_str() == "A003 UID SEARCH UNSEEN")
        );
        assert!(
            commands
                .iter()
                .any(|line| line.as_str() == "A004 UID FETCH 42 (BODY.PEEK[])")
        );
        assert!(commands.iter().any(|line| line.as_str() == "A006 LOGOUT"));
        Ok(())
    }

    #[tokio::test]
    async fn imap_filters_unpaired_sender_after_parsing() -> Result<(), Box<dyn Error>> {
        let raw = raw_message(TEST_SENDER);
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_script(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            ImapTestReply::Literal {
                raw: raw.clone(),
                mark_seen: false,
                logout: ImapTestLogout::Ok,
            },
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let commands = server.await??;
        assert_eq!(messages, Vec::<InboundMessage>::new());
        assert!(!commands.iter().any(|command| command.contains("STORE")));
        assert!(client.uid_is_skipped(None, 42));

        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;
        assert!(!client.uid_is_skipped(None, 42));

        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_script(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            ImapTestReply::Literal {
                raw,
                mark_seen: true,
                logout: ImapTestLogout::Ok,
            },
        ));
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let commands = server.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(commands.iter().any(|command| command.contains("STORE")));
        Ok(())
    }

    #[tokio::test]
    async fn imap_skips_poison_pill_and_delivers_paired_message() -> Result<(), Box<dyn Error>> {
        let mut poison =
            String::from("From: sender@example.org\r\nSubject: poison\r\n\r\n").into_bytes();
        poison.push(0xff);
        poison.extend_from_slice(b"\r\n");
        let valid = raw_message(TEST_SENDER);

        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_poison_pill(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            poison,
            valid,
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;

        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let commands = server.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(client.uid_is_skipped(None, 42));
        assert!(!client.uid_is_skipped(None, 43));
        let stores: Vec<&str> = commands
            .iter()
            .filter(|command| command.contains("STORE"))
            .map(String::as_str)
            .collect();
        assert_eq!(stores, vec!["A006 UID STORE 43 +FLAGS (\\Seen)"]);

        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_skipped_uid(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
        ));
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let commands = server.await??;
        assert_eq!(messages, Vec::<InboundMessage>::new());
        assert!(!commands.iter().any(|command| command.contains("FETCH")));
        Ok(())
    }

    #[tokio::test]
    async fn imap_logout_failure_keeps_admitted_message() -> Result<(), Box<dyn Error>> {
        let raw = raw_message(TEST_SENDER);
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_script(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            ImapTestReply::Literal {
                raw,
                mark_seen: true,
                logout: ImapTestLogout::Refused,
            },
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let commands = server.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(commands.iter().any(|command| command.contains("STORE")));
        assert!(
            commands
                .iter()
                .any(|command| command.as_str() == "A006 LOGOUT")
        );
        Ok(())
    }

    #[tokio::test]
    async fn imap_rejects_oversized_literal_before_reading_it() -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(16 * 1024);
        let server = tokio::spawn(serve_imap_script(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            ImapTestReply::Oversized,
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let Err(error) = client.poll_unseen_over_stream(client_stream).await else {
            panic!("IMAP oversized literal rejection was expected");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains(&EMAIL_MAX_RAW_MESSAGE_BYTES.to_string()),
            "{error}"
        );
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn imap_oversized_literal_does_not_wedge_subsequent_poll() -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(16 * 1024);
        let first = tokio::spawn(serve_imap_oversized_literal_poll(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;

        let Err(error) = client.poll_unseen_over_stream(client_stream).await else {
            panic!("IMAP oversized literal rejection was expected");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        assert!(
            error
                .to_string()
                .contains(&EMAIL_MAX_RAW_MESSAGE_BYTES.to_string()),
            "{error}"
        );
        let first_commands = first.await??;
        assert!(
            first_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 10 (BODY.PEEK[])")
        );
        assert!(
            !first_commands
                .iter()
                .any(|command| command.contains("STORE"))
        );
        assert!(client.uid_is_skipped(None, 10));

        let raw = raw_message(TEST_SENDER);
        let (client_stream, server_stream) = duplex(64 * 1024);
        let second = tokio::spawn(serve_imap_poll_after_oversized_literal(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            raw,
        ));
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let second_commands = second.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(
            second_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 11 (BODY.PEEK[])")
        );
        assert!(
            !second_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 10 (BODY.PEEK[])")
        );
        assert!(
            second_commands
                .iter()
                .any(|command| command.as_str() == r"A005 UID STORE 11 +FLAGS (\Seen)")
        );
        Ok(())
    }

    #[tokio::test]
    async fn imap_skipped_uids_do_not_starve_newer_authorized_mail() -> Result<(), Box<dyn Error>> {
        let client = ImapClient::new(
            imap_plaintext_config().with_max_messages_per_poll(2)?,
            "pairing-placeholder",
        )?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;

        let mut poison =
            String::from("From: sender@example.org\r\nSubject: poison\r\n\r\n").into_bytes();
        poison.push(0xff);
        poison.extend_from_slice(b"\r\n");

        let (client_stream, server_stream) = duplex(64 * 1024);
        let first = tokio::spawn(serve_imap_malformed_uid_pair(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            poison,
        ));
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let first_commands = first.await??;
        assert_eq!(messages, Vec::<InboundMessage>::new());
        assert!(
            !first_commands
                .iter()
                .any(|command| command.contains("STORE"))
        );
        assert!(client.uid_is_skipped(None, 1));
        assert!(client.uid_is_skipped(None, 2));

        let raw = raw_message(TEST_SENDER);
        let (client_stream, server_stream) = duplex(64 * 1024);
        let second = tokio::spawn(serve_imap_poll_after_skipped_pair(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            raw,
        ));
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let second_commands = second.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(
            second_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 3 (BODY.PEEK[])")
        );
        assert!(
            !second_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 1 (BODY.PEEK[])")
        );
        assert!(
            !second_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 2 (BODY.PEEK[])")
        );
        assert!(
            second_commands
                .iter()
                .any(|command| command.as_str() == r"A005 UID STORE 3 +FLAGS (\Seen)")
        );
        Ok(())
    }

    #[tokio::test]
    async fn imap_seen_update_skips_a_different_uidvalidity_generation()
    -> Result<(), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await?;
            serve_imap_seen_generation_mismatch(
                stream,
                TEST_USER.to_owned(),
                TEST_PASSWORD.to_owned(),
                200,
            )
            .await
        });
        let mut config = imap_plaintext_config();
        config.host = "127.0.0.1".to_owned();
        config.port = address.port();
        let client = ImapClient::new(config, "pairing-placeholder")?;

        let marked = client.mark_seen_for_uidvalidity(Some(100), &[42]).await?;
        let commands = server.await??;
        assert!(!marked);
        assert!(
            !commands
                .iter()
                .any(|command| command.contains(" UID STORE "))
        );
        Ok(())
    }

    #[tokio::test]
    async fn imap_skipped_uids_do_not_cross_uidvalidity_generations() -> Result<(), Box<dyn Error>>
    {
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;
        let mut poison =
            String::from("From: sender@example.org\r\nSubject: poison\r\n\r\n").into_bytes();
        poison.push(0xff);
        poison.extend_from_slice(b"\r\n");
        let (client_stream, server_stream) = duplex(64 * 1024);
        let first = tokio::spawn(serve_imap_uidvalidity_poll(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            100,
            poison,
            false,
        ));

        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let first_commands = first.await??;
        assert_eq!(messages, Vec::<InboundMessage>::new());
        assert!(client.uid_is_skipped(Some(100), 42));
        assert!(!client.uid_is_skipped(Some(200), 42));
        assert!(
            !first_commands
                .iter()
                .any(|command| command.contains(" UID STORE "))
        );

        let (client_stream, server_stream) = duplex(64 * 1024);
        let second = tokio::spawn(serve_imap_uidvalidity_poll(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
            200,
            raw_message(TEST_SENDER),
            true,
        ));
        let messages = client.poll_unseen_over_stream(client_stream).await?;
        let second_commands = second.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        assert!(
            second_commands
                .iter()
                .any(|command| command.as_str() == "A004 UID FETCH 42 (BODY.PEEK[])")
        );
        assert!(
            second_commands
                .iter()
                .any(|command| command.as_str() == r"A005 UID STORE 42 +FLAGS (\Seen)")
        );
        Ok(())
    }

    #[tokio::test]
    async fn imap_trust_from_header_false_fails_closed_without_store() -> Result<(), Box<dyn Error>>
    {
        let (client_stream, server_stream) = duplex(64 * 1024);
        let server = tokio::spawn(serve_imap_closed_session(server_stream));
        let mut config = imap_plaintext_config();
        config.trust_from_header = false;
        let client = ImapClient::new(config, "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;
        let Err(error) = client.poll_unseen_over_stream(client_stream).await else {
            panic!("IMAP untrusted header failure was expected");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        assert!(error.to_string().contains(EMAIL_TRUST_FROM_HEADER_ENV));
        let commands = server.await??;
        assert_eq!(commands, Vec::<String>::new());
        Ok(())
    }

    #[tokio::test]
    async fn imap_login_failure_is_credential_scrubbed() -> Result<(), Box<dyn Error>> {
        let (client_stream, server_stream) = duplex(16 * 1024);
        let server = tokio::spawn(serve_imap_login_failure(
            server_stream,
            TEST_USER.to_owned(),
            TEST_PASSWORD.to_owned(),
        ));
        let client = ImapClient::new(imap_plaintext_config(), "pairing-placeholder")?;
        let Err(error) = client.poll_unseen_over_stream(client_stream).await else {
            panic!("IMAP login failure was expected");
        };
        assert!(matches!(&error, HermesError::Security(_)), "{error}");
        let rendered = error.to_string();
        assert!(!rendered.contains(TEST_USER), "{rendered}");
        assert!(!rendered.contains(TEST_PASSWORD), "{rendered}");
        assert!(rendered.contains("[REDACTED]"), "{rendered}");
        server.await??;
        Ok(())
    }

    #[test]
    fn imap_search_and_literal_parsers_reject_malformed_input() -> Result<(), Box<dyn Error>> {
        let page = parse_imap_search_line(b"* SEARCH 7 8 9", 2, 16, &|_| false)?;
        assert_eq!(page.map(|page| page.uids), Some(vec![7, 8]));
        let page = parse_imap_search_line(b"* SEARCH 7 8 9", 2, 16, &|uid| uid == 7)?;
        assert_eq!(page.map(|page| page.uids), Some(vec![8, 9]));
        let page = parse_imap_search_line(b"* SEARCH 7 8 9", 8, 2, &|_| false)?;
        assert_eq!(
            page.map(|page| (page.uids, page.inspected)),
            Some((vec![7, 8], 2))
        );
        assert!(parse_imap_search_line(b"* SEARCH 7 nope", 8, 16, &|_| false).is_err());
        assert!(parse_imap_search_line(b"* SEARCH 0", 8, 16, &|_| false).is_err());
        assert!(parse_imap_search_line(b"* SEARCH 999999999999", 8, 16, &|_| false).is_err());
        assert_eq!(
            parse_imap_literal_marker(b"* 1 FETCH (BODY[] {12}")?,
            Some(12)
        );
        assert!(parse_imap_literal_marker(b"* 1 FETCH (BODY[] {12+}").is_err());
        assert!(parse_imap_literal_marker(b"* 1 FETCH (BODY[] {abc}").is_err());
        assert!(parse_imap_literal_marker(b"* 1 FETCH (BODY[])")?.is_none());
        Ok(())
    }

    #[tokio::test]
    async fn imap_loopback_tcp_frames_real_network_exchange() -> Result<(), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let raw = raw_message(TEST_SENDER);
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await?;
            serve_imap_script(
                stream,
                TEST_USER.to_owned(),
                TEST_PASSWORD.to_owned(),
                ImapTestReply::Literal {
                    raw,
                    mark_seen: true,
                    logout: ImapTestLogout::Ok,
                },
            )
            .await
        });
        let mut config = imap_plaintext_config();
        config.host = "127.0.0.1".to_owned();
        config.port = address.port();
        let client = ImapClient::new(config, "pairing-placeholder")?;
        let code = client.issue_pairing_code()?;
        client.pair(TEST_SENDER, &code)?;
        let messages = client.poll_unseen().await?;
        server.await??;
        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].sender_id, TEST_SENDER);
        Ok(())
    }

    #[tokio::test]
    async fn imap_loopback_timeout_is_enforced() -> Result<(), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let _connection = listener.accept().await;
            tokio::time::sleep(Duration::from_secs(5)).await;
        });
        let mut config = imap_plaintext_config();
        config.host = "127.0.0.1".to_owned();
        config.port = address.port();
        let mut client = ImapClient::new(config, "pairing-placeholder")?;
        client.config.timeout = Duration::from_millis(100);
        let result = tokio::time::timeout(Duration::from_secs(2), client.poll_unseen()).await;
        let Ok(result) = result else {
            panic!("IMAP timeout was not enforced");
        };
        match result {
            Err(HermesError::Timeout(_)) => {}
            other => panic!("unexpected IMAP timeout result: {other:?}"),
        }
        server.abort();
        Ok(())
    }

    #[tokio::test]
    async fn imap_loopback_slow_loris_trickle_is_bounded_by_the_overall_deadline()
    -> Result<(), Box<dyn Error>> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let address = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (stream, _) = listener.accept().await?;
            trickle_test_bytes(stream).await
        });
        let mut config = imap_plaintext_config();
        config.host = "127.0.0.1".to_owned();
        config.port = address.port();
        let mut client = ImapClient::new(config, "pairing-placeholder")?;
        client.config.timeout = Duration::from_millis(150);
        let result = tokio::time::timeout(Duration::from_secs(3), client.poll_unseen()).await;
        let Ok(result) = result else {
            panic!("IMAP slow-loris transaction deadline was not enforced");
        };
        match result {
            Err(HermesError::Timeout(_)) => {}
            other => panic!("unexpected IMAP slow-loris result: {other:?}"),
        }
        server.abort();
        Ok(())
    }

    #[test]
    fn mailbox_host_policy_rejects_internal_names_before_dns() {
        for host in [
            "localhost",
            "printer.internal",
            "metadata.google.internal",
            "cache.local",
            "svc.localhost",
        ] {
            let Err(error) =
                validate_mailbox_host_policy(host, IMAP_DEFAULT_IMPLICIT_TLS_PORT, false)
            else {
                panic!("mailbox host {host} must be refused before DNS resolution");
            };
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
        }
        assert!(
            validate_mailbox_host_policy("imap.example.org", IMAP_DEFAULT_IMPLICIT_TLS_PORT, false)
                .is_ok()
        );
        assert!(
            validate_mailbox_host_policy("127.0.0.1", IMAP_DEFAULT_IMPLICIT_TLS_PORT, false)
                .is_err()
        );
        assert!(
            validate_mailbox_host_policy("127.0.0.1", IMAP_DEFAULT_IMPLICIT_TLS_PORT, true).is_ok()
        );
    }

    #[test]
    fn plaintext_configs_require_literal_loopback_hosts() -> Result<(), Box<dyn Error>> {
        for host in ["localhost", "127.0.0.2", "10.0.0.8", "::2"] {
            assert!(
                ImapConfig::new_plaintext_for_test(host, 1_143, TEST_USER, TEST_PASSWORD).is_err()
            );
            assert!(
                SmtpConfig::new_plaintext_for_test(
                    host,
                    1_025,
                    TEST_USER,
                    TEST_PASSWORD,
                    TEST_SENDER,
                )
                .is_err()
            );
        }
        for host in ["127.0.0.1", "::1", "[::1]"] {
            let imap = ImapConfig::new_plaintext_for_test(host, 1_143, TEST_USER, TEST_PASSWORD)?
                .with_trust_from_header(true)
                .with_allow_unauthenticated_from(true);
            let smtp = SmtpConfig::new_plaintext_for_test(
                host,
                1_025,
                TEST_USER,
                TEST_PASSWORD,
                TEST_SENDER,
            )?;
            let _ = ImapClient::new(imap, "pairing-placeholder")?;
            let _ = SmtpClient::new(smtp)?;
        }
        Ok(())
    }
}
