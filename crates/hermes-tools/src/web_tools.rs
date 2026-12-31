//! SSRF-guarded web fetching (single or batch, text or markdown) and configured
//! or secret-backed web search tools.

use std::net::SocketAddr;
use std::sync::{Arc, LazyLock};
use std::time::Duration;

use async_trait::async_trait;
use hermes_core::{HermesError, HermesResult, SecretScope};
use hermes_security::{Redactor, SsrfPolicy};
use regex::Regex;
use reqwest::{Client, RequestBuilder, Response, redirect::Policy};
use serde_json::{Value, json};
use url::Url;

use crate::bounded_compact_json;
use crate::trait_def::{Tool, ToolContext, ToolResult};

/// Maximum response body retained by either web tool.
pub const MAX_WEB_BODY_BYTES: usize = 256 * 1024;

/// HTTP request deadline used by the web tools.
pub const WEB_REQUEST_TIMEOUT_SECS: u64 = 30;

const DNS_LOOKUP_CONCURRENCY: usize = 16;
const DNS_LOOKUP_TIMEOUT: Duration = Duration::from_secs(10);
const SEARCH_QUERY_PLACEHOLDER_SENTINEL: &str = "hermes-query-placeholder";

/// Maximum number of URLs accepted by one `web_fetch` batch call.
pub const MAX_FETCH_URLS: usize = 5;

/// Maximum length in bytes accepted for a single URL argument to `web_fetch`.
pub const MAX_WEB_URL_BYTES: usize = 8192;

/// Maximum number of results returned by one `web_search` call.
pub const MAX_SEARCH_RESULTS: usize = 10;

const DEFAULT_SEARCH_RESULTS: usize = 5;
const SECRET_CUSTOM_ENDPOINT: &str = "HERMES_WEB_SEARCH_ENDPOINT";
const SECRET_CUSTOM_API_KEY: &str = "HERMES_WEB_SEARCH_API_KEY";
const SECRET_SEARXNG_URL: &str = "SEARXNG_URL";
const SECRET_SEARXNG_API_KEY: &str = "SEARXNG_API_KEY";
const SECRET_BRAVE_API_KEY: &str = "BRAVE_API_KEY";
const SECRET_TAVILY_API_KEY: &str = "TAVILY_API_KEY";
const SECRET_EXA_API_KEY: &str = "EXA_API_KEY";
const SECRET_XAI_API_KEY: &str = "XAI_API_KEY";
const SECRET_XAI_BASE_URL: &str = "XAI_BASE_URL";
const XAI_API_BASE_URL: &str = "https://api.x.ai/v1";
const XAI_RESPONSES_SEGMENT: &str = "responses";
/// Default xAI Grok web-search model when no saved override is configured.
const DEFAULT_XAI_SEARCH_MODEL: &str = "grok-4.7";
const XAI_SEARCH_MODEL_ENV_KEYS: [&str; 3] = [
    "XAI_WEB_SEARCH_MODEL",
    "XAI_SEARCH_MODEL",
    "HERMES_XAI_WEB_SEARCH_MODEL",
];
const BRAVE_SEARCH_URL: &str = "https://api.search.brave.com/res/v1/web/search";
const TAVILY_SEARCH_URL: &str = "https://api.tavily.com/search";
const EXA_SEARCH_URL: &str = "https://api.exa.ai/search";
const SEARXNG_SEARCH_SEGMENT: &str = "search";
const EXA_TEXT_MAX_CHARACTERS: u32 = 500;
const MAX_RESULT_TITLE_CHARS: usize = 512;
const MAX_RESULT_SNIPPET_CHARS: usize = 2048;
const MAX_RESULT_URL_CHARS: usize = 2048;

static DNS_SEMAPHORE: LazyLock<Arc<tokio::sync::Semaphore>> =
    LazyLock::new(|| Arc::new(tokio::sync::Semaphore::new(DNS_LOOKUP_CONCURRENCY)));

pub(crate) async fn resolve_and_validate_url_bounded(
    raw_url: String,
    allow_private: bool,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    resolve_and_validate_url_bounded_with_secrets(raw_url, allow_private, None).await
}

async fn resolve_and_validate_url_bounded_with_secrets(
    raw_url: String,
    allow_private: bool,
    secrets: Option<&SecretScope>,
) -> HermesResult<(Url, Vec<SocketAddr>)> {
    let permit = tokio::time::timeout(
        DNS_LOOKUP_TIMEOUT,
        Arc::clone(&DNS_SEMAPHORE).acquire_owned(),
    )
    .await
    .map_err(|_| HermesError::Timeout("timed out waiting for a DNS lookup slot".to_owned()))?
    .map_err(|error| HermesError::Tool(format!("DNS lookup semaphore failed: {error}")))?;
    let lookup_url = raw_url.clone();
    let lookup = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        SsrfPolicy::resolve_and_validate_url(&lookup_url, allow_private)
    });
    tokio::time::timeout(DNS_LOOKUP_TIMEOUT, lookup)
        .await
        .map_err(|_| HermesError::Timeout("DNS lookup timed out".to_owned()))?
        .map_err(|error| HermesError::Tool(format!("URL resolution task failed: {error}")))?
        .map_err(|error| sanitize_url_error(error, &raw_url, secrets))
}

fn sanitize_url_error(
    error: HermesError,
    raw_url: &str,
    secrets: Option<&SecretScope>,
) -> HermesError {
    let parsed = Url::parse(raw_url).ok();
    let replacement = if raw_url.is_empty() {
        None
    } else {
        Some(parsed.as_ref().map_or_else(
            || "[REDACTED_URL]".to_owned(),
            |url| {
                if url.cannot_be_a_base() || url.host_str().is_none() {
                    "[REDACTED_URL]".to_owned()
                } else {
                    sanitized_endpoint_for_output(url)
                }
            },
        ))
    };
    let scrub_message = |message: String| {
        let mut scrubbed = message;
        if let Some(replacement) = replacement.as_ref() {
            scrubbed = scrubbed.replace(raw_url, replacement.as_str());
            if let Some(url) = parsed.as_ref() {
                scrubbed = scrubbed.replace(url.as_str(), replacement.as_str());
            }
        }
        Redactor::redact_text(&scrubbed, secrets)
    };
    match error {
        HermesError::Security(message) => HermesError::Security(scrub_message(message)),
        HermesError::Validation(message) => HermesError::Validation(scrub_message(message)),
        HermesError::Tool(message) => HermesError::Tool(scrub_message(message)),
        other => other,
    }
}

// Downloads no page extractor can read: model weights, archives, disk images, installers.
// A web backend spends its whole page timeout on one while the turn waits. Documents, images
// and media are not here: some backends do read those. Nor is .so: manual pages (/man/ld.so)
// and domain lookups end in it.
const BINARY_DOWNLOAD_SUFFIXES: &[&str] = &[
    ".safetensors",
    ".gguf",
    ".ggml",
    ".bin",
    ".pt",
    ".pth",
    ".ckpt",
    ".onnx",
    ".npz",
    ".npy",
    ".pkl",
    ".h5",
    ".tflite",
    ".mlmodel",
    ".parquet",
    ".zip",
    ".7z",
    ".rar",
    ".tar",
    ".gz",
    ".tgz",
    ".bz2",
    ".tbz2",
    ".xz",
    ".txz",
    ".zst",
    ".lz4",
    ".iso",
    ".img",
    ".dmg",
    ".pkg",
    ".deb",
    ".rpm",
    ".msi",
    ".exe",
    ".apk",
    ".appimage",
    ".whl",
    ".jar",
    ".dll",
    ".dylib",
];

const BINARY_DOWNLOAD_NOTE: &str = "binary download, not fetched as a web page. Use other tools to download or inspect it if the task needs its contents.";

/// Binary suffixes that may still be served as a readable page, so they are
/// only refused after the response `Content-Type` is known instead of being
/// refused before any network work.
const AMBIGUOUS_BINARY_DOWNLOAD_SUFFIXES: &[&str] = &[".bin"];

/// Code hosts whose `/blob/` viewer renders a stored file as a page.
const RECOGNIZED_CODE_VIEWER_HOSTS: &[&str] = &[
    "github.com",
    "gitlab.com",
    "codeberg.org",
    "bitbucket.org",
    "huggingface.co",
    "sourcehut.org",
    "notabug.org",
    "savannah.nongnu.org",
];

/// Wiki hosts whose `/wiki/` article is a page.
const RECOGNIZED_WIKI_VIEWER_HOSTS: &[&str] = &[
    "wikipedia.org",
    "wikimedia.org",
    "wiktionary.org",
    "wikibooks.org",
    "wikidata.org",
    "wikisource.org",
    "mediawiki.org",
];

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn percent_decode_path(path: &str) -> String {
    let bytes = path.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%'
            && index + 2 < bytes.len()
            && let (Some(high), Some(low)) =
                (hex_nibble(bytes[index + 1]), hex_nibble(bytes[index + 2]))
        {
            decoded.push((high << 4) | low);
            index += 3;
            continue;
        }
        decoded.push(bytes[index]);
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

fn url_path_without_query_or_fragment(raw_url: &str) -> String {
    if let Ok(url) = Url::parse(raw_url) {
        return url.path().to_owned();
    }
    raw_url
        .split(['?', '#'])
        .next()
        .unwrap_or(raw_url)
        .to_owned()
}

/// Whether `host` equals `domain` or is a subdomain of it (case-insensitive).
fn host_matches_domain(host: &str, domain: &str) -> bool {
    let host = host.trim().trim_end_matches('.').to_ascii_lowercase();
    host == domain
        || host
            .strip_suffix(domain)
            .is_some_and(|prefix| prefix.ends_with('.'))
}

/// Whether `host` is listed in `domains` or is a subdomain of one of them.
fn host_is_recognized(host: &str, domains: &[&str]) -> bool {
    domains
        .iter()
        .any(|domain| host_matches_domain(host, domain))
}

/// The lowercased host of `raw_url` when it parses as an absolute URL.
fn url_host(raw_url: &str) -> Option<String> {
    Url::parse(raw_url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
}

/// Whether a decoded URL path is a `/blob/` file on a recognized code host or a
/// `/wiki/` article on a recognized wiki host. Such a viewer page is a page
/// whatever its file name ends in, so it is never treated as a binary download.
/// The exemption is restricted to recognized hosts so an arbitrary domain
/// cannot dodge binary detection by inserting `/blob/` or `/wiki/` in its path.
fn recognized_viewer_path(raw_url: &str, path: &str) -> bool {
    let Some(host) = url_host(raw_url) else {
        return false;
    };
    (path.contains("/blob/") && host_is_recognized(&host, RECOGNIZED_CODE_VIEWER_HOSTS))
        || (path.contains("/wiki/") && host_is_recognized(&host, RECOGNIZED_WIKI_VIEWER_HOSTS))
}

/// The lowercased dot-suffix of a URL's final path segment, or `None` when the
/// path has no suffix or names a recognized code or wiki viewer page.
fn binary_download_candidate_suffix(raw_url: &str) -> Option<String> {
    let encoded_path = url_path_without_query_or_fragment(raw_url);
    let path = percent_decode_path(&encoded_path);
    if recognized_viewer_path(raw_url, &path) {
        return None;
    }
    let file_name = path.trim_end_matches('/').rsplit('/').next().unwrap_or("");
    let dot = file_name.rfind('.')?;
    Some(file_name[dot..].to_ascii_lowercase())
}

/// Whether `raw_url` names a file of a kind that is never a readable page.
#[must_use]
pub fn is_binary_download_url(raw_url: &str) -> bool {
    binary_download_candidate_suffix(raw_url)
        .is_some_and(|suffix| BINARY_DOWNLOAD_SUFFIXES.contains(&suffix.as_str()))
}

/// Whether `raw_url` names an unambiguous archive, disk image, installer, or
/// other binary that is never a readable page and can be refused before any
/// DNS or HTTP work. Ambiguous suffixes such as `.bin` are excluded: they may
/// still be served as a readable page and are judged by the response
/// `Content-Type` after headers arrive.
fn is_unambiguous_binary_download_url(raw_url: &str) -> bool {
    let Some(suffix) = binary_download_candidate_suffix(raw_url) else {
        return false;
    };
    BINARY_DOWNLOAD_SUFFIXES.contains(&suffix.as_str())
        && !AMBIGUOUS_BINARY_DOWNLOAD_SUFFIXES.contains(&suffix.as_str())
}

/// The note shown instead of waiting on a page fetch that cannot yield readable content.
#[must_use]
pub fn binary_download_url_note(raw_url: &str) -> Option<&'static str> {
    is_binary_download_url(raw_url).then_some(BINARY_DOWNLOAD_NOTE)
}

/// Fetch one web page (or a small batch) and return readable text or markdown.
#[derive(Debug, Clone, Default)]
pub struct WebFetchTool {
    allow_private: bool,
}

impl WebFetchTool {
    /// Construct a fetcher that refuses private and local destinations.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            allow_private: false,
        }
    }

    /// Construct a fetcher that also permits private destinations.
    ///
    /// This is intended for loopback unit tests and explicitly trusted local tools.
    #[must_use]
    pub const fn new_allow_private() -> Self {
        Self {
            allow_private: true,
        }
    }

    /// Whether this fetcher permits private and loopback destinations.
    #[must_use]
    pub const fn allow_private(&self) -> bool {
        self.allow_private
    }
}

/// Output text format requested for a `web_fetch` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum OutputFormat {
    /// Plain readable text extracted from the markup.
    Text,
    /// Lightweight markdown preserving headings, lists, code, and safe links.
    Markdown,
}

/// One successfully fetched page rendered for tool output.
struct FetchedPage {
    url: String,
    status: u16,
    content_type: Option<String>,
    text: String,
    title: Option<String>,
    bytes_read: usize,
    truncated: bool,
}

/// Which URLs a single `web_fetch` invocation should retrieve.
#[derive(Debug)]
enum FetchTarget {
    /// One URL, keeping the historical single-result response shape.
    Single(String),
    /// Between one and [`MAX_FETCH_URLS`] URLs returned as one batch.
    Batch(Vec<String>),
}

#[async_trait]
impl Tool for WebFetchTool {
    fn name(&self) -> &str {
        "web_fetch"
    }

    fn description(&self) -> &str {
        "Fetch up to 5 public HTTP(S) URLs and return at most 256 KiB of response converted to readable text or lightweight markdown."
    }

    fn toolset(&self) -> &str {
        "web"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Absolute HTTP(S) URL to fetch"},
                "urls": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": MAX_FETCH_URLS,
                    "description": "Between 1 and 5 absolute HTTP(S) URLs fetched as one batch"
                },
                "format": {
                    "type": "string",
                    "enum": ["text", "markdown"],
                    "description": "Output format: readable text (default) or lightweight markdown"
                }
            },
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let format = output_format_from_args(&args)?;
        let secrets = Some(ctx.secrets.as_ref());
        match fetch_target_from_args(&args)? {
            FetchTarget::Single(raw_url) => {
                let page = self.fetch_page(&raw_url, format, secrets).await?;
                bounded_fetch_output(
                    &page.url,
                    page.status,
                    page.content_type.as_deref(),
                    page.title.as_deref(),
                    &page.text,
                    page.bytes_read,
                    page.truncated,
                )
            }
            FetchTarget::Batch(url_list) => self.execute_batch(&url_list, format, secrets).await,
        }
    }
}

impl WebFetchTool {
    async fn fetch_page(
        &self,
        raw_url: &str,
        format: OutputFormat,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<FetchedPage> {
        // Refuse unambiguous archive and installer downloads before any DNS or
        // HTTP work: these are never readable pages, and a hostile endpoint
        // could otherwise stall the turn waiting on response headers. Ambiguous
        // binary suffixes stay hint-based and are judged by Content-Type after
        // headers arrive.
        if is_unambiguous_binary_download_url(raw_url)
            && let Some(note) = binary_download_url_note(raw_url)
        {
            return Err(HermesError::Validation(note.to_owned()));
        }
        let (validated_url, pinned_addrs) = resolve_and_validate_url_bounded_with_secrets(
            raw_url.to_owned(),
            self.allow_private,
            secrets,
        )
        .await?;
        let client = web_client(&validated_url, &pinned_addrs, secrets)?;
        let response = client
            .get(validated_url.clone())
            .send()
            .await
            .map_err(|error| request_error(error, secrets))?
            .error_for_status()
            .map_err(|error| request_error(error, secrets))?;
        let status = response.status().as_u16();
        let content_type = response_content_type(response.headers())?;
        let media_type = content_type.as_deref().and_then(|value| {
            value
                .split(';')
                .next()
                .map(|part| part.trim().to_ascii_lowercase())
        });
        if let Some(note) = binary_download_response_note(raw_url, media_type.as_deref()) {
            return Err(HermesError::Validation(note.to_owned()));
        }
        if let Some(ref media) = media_type
            && !is_supported_fetch_media_type(media)
        {
            let safe_media: String = media
                .chars()
                .filter(|character| !character.is_control())
                .take(128)
                .collect();
            return Err(HermesError::Validation(format!(
                "unsupported web fetch Content-Type '{safe_media}'"
            )));
        }
        let body = read_bounded_response(response, secrets).await?;
        let decoded = String::from_utf8_lossy(&body.bytes);
        // Capture the document title from the raw markup before `html_to_text`
        // rewrites it, so challenge-page detection can match on the title too.
        // Only HTML bodies carry a meaningful `<title>`: a literal tag inside a
        // plain-text, JSON, or markdown body must not be misclassified as one.
        let title = if is_html_media_type(media_type.as_deref()) {
            extract_html_title(&decoded).and_then(|title| sanitize_page_title(&title, secrets))
        } else {
            None
        };
        let text = if is_html_media_type(media_type.as_deref()) {
            match format {
                OutputFormat::Text => sanitize_payload_text(&html_to_text(&decoded)?),
                OutputFormat::Markdown => html_to_markdown(&decoded)?,
            }
        } else {
            sanitize_payload_text(&decoded)
        };
        let text = convert_base64_images_to_links(&text);
        Ok(FetchedPage {
            url: Redactor::redact_text(
                &redact_url_userinfo_for_output(validated_url.as_str()),
                secrets,
            ),
            status,
            content_type,
            text: Redactor::redact_text(&text, secrets),
            title,
            bytes_read: body.bytes.len(),
            truncated: body.truncated,
        })
    }

    async fn execute_batch(
        &self,
        url_list: &[String],
        format: OutputFormat,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<ToolResult> {
        // Running shared budget: every URL gets an equal slice of whatever is left,
        // so a batch of 5 cannot multiply the single-URL output ceiling.
        let mut remaining_bytes = MAX_WEB_BODY_BYTES;
        let mut entries = Vec::with_capacity(url_list.len());
        for (index, raw_url) in url_list.iter().enumerate() {
            let budget = remaining_bytes / (url_list.len() - index);
            match self.fetch_page(raw_url, format, secrets).await {
                Ok(page) => {
                    let (text, truncated) =
                        truncate_text_to_budget(&page.text, budget, page.truncated);
                    remaining_bytes = remaining_bytes.saturating_sub(text.len());
                    entries.push(fetched_page_batch_entry(&page, &text, truncated));
                }
                Err(error) => entries.push(json!({
                    "url": Redactor::redact_text(&redact_url_userinfo_for_output(raw_url), secrets),
                    "ok": false,
                    "error": Redactor::redact_text(&error.to_string(), secrets),
                })),
            }
        }
        bounded_batch_output(entries)
    }
}

/// One batch entry for a fetched page, shaped exactly like the live
/// `execute_batch` result so tests exercise the real pipeline.
fn fetched_page_batch_entry(page: &FetchedPage, text: &str, truncated: bool) -> Value {
    let mut entry = json!({
        "url": page.url,
        "ok": true,
        "status": page.status,
        "content_type": page.content_type,
        "text": text,
        "bytes_read": page.bytes_read,
        "truncated": truncated,
    });
    if let Some(title) = &page.title {
        entry["title"] = Value::String(title.clone());
    }
    entry
}

/// Whether `scheme` is a valid RFC 3986 scheme name.
fn is_valid_url_scheme(scheme: &str) -> bool {
    !scheme.is_empty()
        && scheme.as_bytes()[0].is_ascii_alphabetic()
        && scheme
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'+' | b'-' | b'.'))
}

fn redact_url_userinfo_for_output(raw: &str) -> String {
    if let Ok(mut url) = Url::parse(raw) {
        if url.cannot_be_a_base() || url.host_str().is_none() {
            return "[REDACTED_URL]".to_owned();
        }
        let has_userinfo = !url.username().is_empty() || url.password().is_some();
        let has_credential_query = url
            .query_pairs()
            .any(|(key, value)| is_credential_query_pair(&key, &value));
        if !has_userinfo && !has_credential_query && url.fragment().is_none() {
            return raw.to_owned();
        }
        let _ = url.set_username("");
        let _ = url.set_password(None);
        url.set_fragment(None);
        if has_credential_query {
            let kept: Vec<(String, String)> = url
                .query_pairs()
                .filter(|(key, value)| !is_credential_query_pair(key, value))
                .map(|(key, value)| (key.into_owned(), value.into_owned()))
                .collect();
            if kept.is_empty() {
                url.set_query(None);
            } else {
                url.query_pairs_mut().clear().extend_pairs(kept);
            }
        }
        return url.to_string();
    }

    let Some((scheme, remainder)) = raw.split_once("://") else {
        // No scheme separator (scheme-relative or relative input): never
        // return the input byte-for-byte. The query is still scrubbed, and
        // userinfo before the path is still dropped.
        let leading = if raw.starts_with("//") { "//" } else { "" };
        let after_slashes = raw.strip_prefix("//").unwrap_or(raw);
        let authority_end = after_slashes
            .find(['/', '\\', '?', '#'])
            .unwrap_or(after_slashes.len());
        let (authority, tail) = after_slashes.split_at(authority_end);
        let scrubbed_tail = scrub_fallback_query(tail);
        if let Some(at) = authority.rfind('@') {
            let host = &authority[at + 1..];
            if host.is_empty() {
                return "[REDACTED_URL]".to_owned();
            }
            return format!("{leading}{host}{scrubbed_tail}");
        }
        if raw.contains('@') {
            return "[REDACTED_URL]".to_owned();
        }
        return format!("{leading}{authority}{scrubbed_tail}");
    };
    if !is_valid_url_scheme(scheme) {
        return "[REDACTED_URL]".to_owned();
    }
    let authority_end = remainder
        .find(['/', '\\', '?', '#'])
        .unwrap_or(remainder.len());
    let (authority, tail) = remainder.split_at(authority_end);
    let scrubbed_tail = scrub_fallback_query(tail);
    let Some(at) = authority.rfind('@') else {
        if raw.contains('@') {
            return format!("{scheme}://[REDACTED_URL]");
        }
        return format!("{scheme}://{authority}{scrubbed_tail}");
    };
    let Some(host) = authority.get(at + 1..) else {
        return format!("{scheme}://[REDACTED_URL]");
    };
    if host.is_empty() {
        return format!("{scheme}://[REDACTED_URL]");
    }
    format!("{scheme}://{host}{scrubbed_tail}")
}

/// Drop credential query pairs from the query portion of an unparsable URL tail.
fn scrub_fallback_query(tail: &str) -> String {
    let Some((path, rest)) = tail.split_once('?') else {
        return tail.to_owned();
    };
    let (query, fragment) = match rest.split_once('#') {
        Some((query, fragment)) => (query, format!("#{fragment}")),
        None => (rest, String::new()),
    };
    let scrubbed = query
        .split('&')
        .filter(|pair| {
            let (key, value) = pair.split_once('=').unwrap_or((pair, ""));
            // Compare both the raw and the percent-decoded key so encoded
            // names like `app%5fkey` cannot dodge the credential scrub.
            let decoded_key = percent_decode_query_component(key);
            !is_credential_query_pair(key, value) && !is_credential_query_pair(&decoded_key, value)
        })
        .collect::<Vec<_>>()
        .join("&");
    if scrubbed.is_empty() {
        return format!("{path}{fragment}");
    }
    format!("{path}?{scrubbed}{fragment}")
}

/// Percent-decode a query key for credential inspection.
///
/// Decodes `%XX` hex escapes (case-insensitive digits) and `+` as a space;
/// malformed escapes are kept as-is. Keys are short, so this bounded copy is
/// enough without a separate decoding dependency.
fn percent_decode_query_component(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut decoded = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        let byte = bytes[index];
        if byte == b'%' && index + 2 < bytes.len() {
            let hi = hex_digit_value(bytes[index + 1]);
            let lo = hex_digit_value(bytes[index + 2]);
            if let (Some(hi), Some(lo)) = (hi, lo) {
                decoded.push(hi * 16 + lo);
                index += 3;
                continue;
            }
        }
        decoded.push(if byte == b'+' { b' ' } else { byte });
        index += 1;
    }
    String::from_utf8_lossy(&decoded).into_owned()
}

/// Numeric value of one ASCII hex digit.
fn hex_digit_value(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

fn output_format_from_args(args: &Value) -> HermesResult<OutputFormat> {
    let Some(value) = args.get("format").filter(|value| !value.is_null()) else {
        return Ok(OutputFormat::Text);
    };
    let Some(text) = value.as_str() else {
        return Err(HermesError::Validation(
            "'format' must be one of 'text' or 'markdown'".to_owned(),
        ));
    };
    match text.trim().to_ascii_lowercase().as_str() {
        "text" => Ok(OutputFormat::Text),
        "markdown" => Ok(OutputFormat::Markdown),
        _ => Err(HermesError::Validation(
            "'format' must be one of 'text' or 'markdown'".to_owned(),
        )),
    }
}

fn fetch_target_from_args(args: &Value) -> HermesResult<FetchTarget> {
    let single = args.get("url").filter(|value| !value.is_null());
    let batch = args.get("urls").filter(|value| !value.is_null());
    match (single, batch) {
        (Some(_), Some(_)) => Err(HermesError::Validation(
            "'url' and 'urls' are mutually exclusive".to_owned(),
        )),
        (None, None) => Err(HermesError::Validation(
            "one of 'url' or 'urls' is required".to_owned(),
        )),
        (Some(_), None) => {
            let url = required_string(args, "url")?.to_owned();
            ensure_url_length(&url, "'url'")?;
            Ok(FetchTarget::Single(url))
        }
        (None, Some(_)) => Ok(FetchTarget::Batch(urls_from_args(args)?)),
    }
}

fn urls_from_args(args: &Value) -> HermesResult<Vec<String>> {
    let raw = args.get("urls").and_then(Value::as_array).ok_or_else(|| {
        HermesError::Validation("'urls' must be an array of URL strings".to_owned())
    })?;
    if raw.is_empty() {
        return Err(HermesError::Validation(
            "'urls' must contain at least one URL".to_owned(),
        ));
    }
    if raw.len() > MAX_FETCH_URLS {
        return Err(HermesError::Validation(format!(
            "'urls' must contain at most {MAX_FETCH_URLS} URLs"
        )));
    }
    raw.iter()
        .map(|item| {
            let url = item
                .as_str()
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
                .ok_or_else(|| {
                    HermesError::Validation(
                        "'urls' must contain only non-empty string URLs".to_owned(),
                    )
                })?;
            ensure_url_length(&url, "'urls' entries")?;
            Ok(url)
        })
        .collect()
}

/// Reject a `web_fetch` URL argument longer than [`MAX_WEB_URL_BYTES`].
///
/// `label` names the argument in the error message, for example `'url'` or
/// `'urls' entries`.
fn ensure_url_length(url: &str, label: &str) -> HermesResult<()> {
    if url.len() > MAX_WEB_URL_BYTES {
        return Err(HermesError::Validation(format!(
            "{label} must be at most {MAX_WEB_URL_BYTES} bytes"
        )));
    }
    Ok(())
}

/// Replace inline base64 images in page text with a short marker.
///
/// Page text is arbitrary and `regex` holds the GIL for a whole scan, so every
/// pattern stops early: alt text ends at the next bracket, and the subtype has
/// only the characters of an RFC 6838 name, so it can never consume a second
/// `data:` URI.
fn convert_base64_images_to_links(text: &str) -> String {
    const DATA_URI: &str = r"data:image/[A-Za-z0-9!#$&^_.+-]+;base64,";
    static MARKDOWN_IMAGE: LazyLock<Option<Regex>> = LazyLock::new(|| {
        Regex::new(&format!(
            r"!\[(?P<alt>[^\[\]]*)\]\(\s*{DATA_URI}[A-Za-z0-9+/=\s]+\)"
        ))
        .ok()
    });
    static PARENTHESIZED_IMAGE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(&format!(r"\(\s*{DATA_URI}[A-Za-z0-9+/=\s]+\)")).ok());
    static BARE_IMAGE: LazyLock<Option<Regex>> =
        LazyLock::new(|| Regex::new(&format!(r"{DATA_URI}[A-Za-z0-9+/=]+")).ok());

    let Some(markdown) = MARKDOWN_IMAGE.as_ref() else {
        return text.to_owned();
    };
    let out = markdown.replace_all(text, |captures: &regex::Captures<'_>| {
        captures.name("alt").map_or_else(
            || "[IMAGE]".to_owned(),
            |alt| {
                let alt = alt.as_str().trim();
                if alt.is_empty() {
                    "[IMAGE]".to_owned()
                } else {
                    format!("[IMAGE: {alt}]")
                }
            },
        )
    });
    let out = if let Some(regex) = PARENTHESIZED_IMAGE.as_ref() {
        regex.replace_all(&out, "[IMAGE]").into_owned()
    } else {
        out.into_owned()
    };
    if let Some(regex) = BARE_IMAGE.as_ref() {
        regex.replace_all(&out, "[IMAGE]").into_owned()
    } else {
        out
    }
}

fn truncate_text_to_budget(
    text: &str,
    budget_bytes: usize,
    already_truncated: bool,
) -> (String, bool) {
    if text.len() <= budget_bytes {
        return (text.to_owned(), already_truncated);
    }
    let cutoff = text.floor_char_boundary(budget_bytes);
    (text[..cutoff].to_owned(), true)
}

fn bounded_batch_output(entries: Vec<Value>) -> HermesResult<ToolResult> {
    let mut candidate = json!({"results": Value::Array(entries)});
    loop {
        if let Ok(output) =
            bounded_compact_json(&candidate, MAX_WEB_BODY_BYTES, "web fetch batch output")
        {
            return Ok(ToolResult {
                output,
                is_error: false,
                metadata: candidate,
            });
        }
        let shrunk = candidate
            .get_mut("results")
            .and_then(Value::as_array_mut)
            .is_some_and(|results| shrink_longest_batch_text(results.as_mut_slice()));
        if !shrunk {
            return Err(HermesError::Serialization(format!(
                "web fetch batch output exceeds the {MAX_WEB_BODY_BYTES}-byte compact JSON limit"
            )));
        }
    }
}

fn shrink_longest_batch_text(entries: &mut [Value]) -> bool {
    let mut longest = None;
    let mut longest_len = 0_usize;
    for (index, entry) in entries.iter().enumerate() {
        let Some(field) = batch_entry_text_field(entry) else {
            continue;
        };
        let Some(text) = entry.get(field).and_then(Value::as_str) else {
            continue;
        };
        if text.len() > longest_len {
            longest_len = text.len();
            longest = Some((index, field));
        }
    }
    let Some((index, field)) = longest else {
        return false;
    };
    let Some(object) = entries[index].as_object_mut() else {
        return false;
    };
    let Some(kept) = object.get(field).and_then(Value::as_str).map(|text| {
        let kept = &text[..text.floor_char_boundary(longest_len / 2)];
        kept.to_owned()
    }) else {
        return false;
    };
    if kept.len() >= longest_len {
        return false;
    }
    object.insert(field.to_owned(), Value::String(kept));
    object.insert("truncated".to_owned(), Value::Bool(true));
    true
}

/// Name of the shrinkable text field of a batch entry: `text` for successful
/// fetches and `error` for failures, so oversize error payloads get trimmed
/// instead of failing batch serialization.
fn batch_entry_text_field(entry: &Value) -> Option<&'static str> {
    let field = if entry.get("ok").and_then(Value::as_bool) == Some(true) {
        "text"
    } else {
        "error"
    };
    entry.get(field).and_then(Value::as_str)?;
    Some(field)
}

fn response_content_type(headers: &reqwest::header::HeaderMap) -> HermesResult<Option<String>> {
    headers
        .get(reqwest::header::CONTENT_TYPE)
        .map(|value| {
            value.to_str().map(str::to_owned).map_err(|_| {
                HermesError::Validation(
                    "web fetch response has non-UTF-8 Content-Type header".to_owned(),
                )
            })
        })
        .transpose()
}

/// Search through an explicitly configured HTTP(S) endpoint.
#[derive(Debug, Clone, Default)]
pub struct WebSearchTool {
    search_endpoint: Option<String>,
    allow_private: bool,
}

impl WebSearchTool {
    /// Construct a search tool with an optional endpoint.
    ///
    /// With no explicit endpoint, execution checks secret-scoped search backends (custom endpoint,
    /// SearXNG, Brave, Tavily, Exa) before returning offline setup guidance rather than an error.
    #[must_use]
    pub fn new(search_endpoint: Option<String>) -> Self {
        Self {
            search_endpoint,
            allow_private: false,
        }
    }

    /// Construct a search tool that permits a private endpoint, for local tests.
    #[must_use]
    pub fn new_allow_private(search_endpoint: Option<String>) -> Self {
        Self {
            search_endpoint,
            allow_private: true,
        }
    }

    /// Configured search endpoint, if any.
    #[must_use]
    pub fn search_endpoint(&self) -> Option<&str> {
        self.search_endpoint.as_deref()
    }

    async fn endpoint_for_query(
        &self,
        endpoint: &str,
        query: &str,
        secrets: Option<&SecretScope>,
    ) -> HermesResult<(Url, Vec<SocketAddr>)> {
        let (raw, has_placeholder) = expand_search_endpoint(endpoint, query)?;
        let (mut validated_url, pinned_addrs) =
            resolve_and_validate_url_bounded_with_secrets(raw, self.allow_private, secrets).await?;
        if !has_placeholder {
            validated_url.query_pairs_mut().append_pair("q", query);
        }
        Ok((validated_url, pinned_addrs))
    }

    /// Execute against an explicitly configured endpoint, echoing the raw JSON
    /// payload (historical response shape).
    async fn execute_configured_endpoint(
        &self,
        endpoint: &str,
        query: &str,
        ctx: &ToolContext,
    ) -> HermesResult<ToolResult> {
        // This path never sends `SECRET_CUSTOM_API_KEY` or any provider secret,
        // so only credentials carried by the URL itself guard cleartext HTTP.
        if let Ok(parsed) = Url::parse(endpoint) {
            reject_cleartext_url_credentials(&parsed, None)?;
        }
        let secrets = Some(ctx.secrets.as_ref());
        let (endpoint_url, pinned_addrs) =
            self.endpoint_for_query(endpoint, query, secrets).await?;
        reject_cleartext_url_credentials(&endpoint_url, Some(&pinned_addrs))?;
        let client = web_client(&endpoint_url, &pinned_addrs, secrets)?;
        let response = client
            .get(endpoint_url.clone())
            .send()
            .await
            .map_err(|error| request_error(error, secrets))?
            .error_for_status()
            .map_err(|error| request_error(error, secrets))?;
        let status = response.status().as_u16();
        let body = read_bounded_response(response, secrets).await?;
        let text = String::from_utf8_lossy(&body.bytes);
        let mut payload = serde_json::from_slice::<Value>(&body.bytes)
            .unwrap_or_else(|_| json!({"text": text.trim()}));
        sanitize_payload_value(&mut payload);
        mask_error_fields(&mut payload);
        json_output(json!({
            "query": query,
            "status": "ok",
            "http_status": status,
            "endpoint": sanitized_endpoint_for_output(&endpoint_url),
            "response": payload,
            "bytes_read": body.bytes.len(),
            "truncated": body.truncated,
        }))
    }

    /// Execute a secret-scoped backend plan, returning parsed and sanitized results.
    async fn run_search_plan(
        &self,
        plan: &SearchPlan,
        query: &str,
        limit: usize,
        secrets: &SecretScope,
    ) -> HermesResult<ToolResult> {
        if let Ok(parsed) = Url::parse(&plan.url) {
            reject_cleartext_api_key(plan.provider, &parsed, None, secrets)?;
        }
        let (validated_url, pinned_addrs) = resolve_and_validate_url_bounded_with_secrets(
            plan.url.clone(),
            self.allow_private,
            Some(secrets),
        )
        .await?;
        reject_cleartext_api_key(plan.provider, &validated_url, Some(&pinned_addrs), secrets)?;
        let secrets_ref = Some(secrets);
        let client = web_client(&validated_url, &pinned_addrs, secrets_ref)?;
        let mut request = match plan.body.as_ref() {
            Some(body) => client.post(validated_url.clone()).json(body),
            None => client.get(validated_url.clone()),
        };
        request = apply_search_auth(request, plan.provider, secrets);
        let response = request
            .send()
            .await
            .map_err(|error| request_error(error, secrets_ref))?
            .error_for_status()
            .map_err(|error| request_error(error, secrets_ref))?;
        let status = response.status().as_u16();
        let body = read_bounded_response(response, secrets_ref).await?;
        let mut payload = serde_json::from_slice::<Value>(&body.bytes).map_err(|_| {
            if body.truncated {
                HermesError::Tool(format!(
                    "{} search response was truncated at the {}-byte limit and could not be parsed as JSON",
                    plan.provider.tag(),
                    MAX_WEB_BODY_BYTES
                ))
            } else {
                HermesError::Tool(format!(
                    "{} search response was not valid JSON",
                    plan.provider.tag()
                ))
            }
        })?;
        sanitize_payload_value(&mut payload);
        mask_error_fields(&mut payload);
        let hits = plan.provider.parse_results(&payload, limit)?;
        let results: Vec<Value> = hits
            .iter()
            .map(|hit| {
                json!({
                    "title": hit.title,
                    "url": hit.url,
                    "snippet": hit.snippet,
                })
            })
            .collect();
        let result_count = results.len();
        json_output(json!({
            "query": query,
            "status": "ok",
            "provider": plan.provider.tag(),
            "http_status": status,
            "endpoint": sanitized_endpoint_for_output(&validated_url),
            "results": results,
            "result_count": result_count,
            "bytes_read": body.bytes.len(),
            "truncated": body.truncated,
        }))
    }
}

async fn memoized_search<F, Fut>(
    home: &hermes_core::HermesHome,
    provider: &str,
    query: &str,
    limit: usize,
    operation: F,
) -> HermesResult<ToolResult>
where
    F: FnOnce() -> Fut,
    Fut: std::future::Future<Output = HermesResult<ToolResult>>,
{
    let home = Some(home);
    if let Some(result) =
        crate::web_result_cache::web_search_memo().lookup(home, provider, query, limit)
    {
        return Ok(result);
    }
    let flight =
        crate::web_result_cache::web_search_memo().flight_lock(home, provider, query, limit);
    let _guard = flight.lock().await;
    if let Some(result) =
        crate::web_result_cache::web_search_memo().lookup(home, provider, query, limit)
    {
        return Ok(result);
    }
    let result = operation().await?;
    if result.metadata.get("status").and_then(Value::as_str) == Some("ok") {
        crate::web_result_cache::web_search_memo().store(
            home,
            provider,
            query,
            limit,
            result.clone(),
        );
    }
    Ok(result)
}

fn expand_search_endpoint(endpoint: &str, query: &str) -> HermesResult<(String, bool)> {
    if !endpoint.contains("{query}") {
        return Ok((endpoint.to_owned(), false));
    }
    let path_end = endpoint.find(['?', '#']).unwrap_or(endpoint.len());
    let (before_query, query_and_fragment) = endpoint.split_at(path_end);
    let query_encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();

    let expanded_before_query = if let Some(placeholder) = before_query.find("{query}") {
        let scheme_end = before_query.find("://").ok_or_else(|| {
            HermesError::Validation("web search endpoint has no URL authority".to_owned())
        })?;
        let authority_start = scheme_end + 3;
        let path_start = before_query[authority_start..]
            .find(['/', '\\'])
            .map(|offset| authority_start + offset)
            .ok_or_else(|| {
                HermesError::Validation(
                    "web search {query} placeholder must not be in the URL authority".to_owned(),
                )
            })?;
        if placeholder < path_start || before_query.as_bytes().get(path_start) == Some(&b'\\') {
            return Err(HermesError::Validation(
                "web search {query} placeholder must not be in the URL authority".to_owned(),
            ));
        }
        if query == "." || query == ".." || query.contains('/') || query.contains('\\') {
            return Err(HermesError::Validation(
                "web search query must not contain path traversal segments or separators"
                    .to_owned(),
            ));
        }
        let sentinel = unique_query_placeholder_sentinel(before_query);
        let path_encoded = query_encoded.replace('.', "%2E");
        let expanded_path = before_query.replace("{query}", &path_encoded);
        let template_path = before_query.replace("{query}", &sentinel);
        let template_url = Url::parse(&template_path).map_err(|error| {
            HermesError::Validation(format!("invalid web search endpoint: {error}"))
        })?;
        let expanded_url = Url::parse(&expanded_path).map_err(|error| {
            HermesError::Validation(format!("invalid expanded web search endpoint: {error}"))
        })?;
        validate_expanded_path(&template_url, &expanded_url, &sentinel, &path_encoded)?;
        expanded_path
    } else {
        before_query.to_owned()
    };

    let expanded_tail = query_and_fragment.replace("{query}", &query_encoded);
    Ok((format!("{expanded_before_query}{expanded_tail}"), true))
}

fn unique_query_placeholder_sentinel(before_query: &str) -> String {
    if !before_query.contains(SEARCH_QUERY_PLACEHOLDER_SENTINEL) {
        return SEARCH_QUERY_PLACEHOLDER_SENTINEL.to_owned();
    }
    let mut suffix = 1_usize;
    loop {
        let candidate = format!("{SEARCH_QUERY_PLACEHOLDER_SENTINEL}-{suffix}");
        if !before_query.contains(&candidate) {
            return candidate;
        }
        suffix = suffix.saturating_add(1);
    }
}

fn validate_expanded_path(
    template: &Url,
    expanded: &Url,
    sentinel: &str,
    encoded_query: &str,
) -> HermesResult<()> {
    let same_origin = template.scheme() == expanded.scheme()
        && template.username() == expanded.username()
        && template.password() == expanded.password()
        && template.host_str() == expanded.host_str()
        && template.port() == expanded.port();
    let expected: Vec<&str> = template.path_segments().map_or_default(Iterator::collect);
    let actual: Vec<&str> = expanded.path_segments().map_or_default(Iterator::collect);
    let preserved = same_origin
        && expected.len() == actual.len()
        && expected
            .iter()
            .zip(&actual)
            .all(|(expected, actual)| expected.replace(sentinel, encoded_query) == *actual);
    if !preserved {
        return Err(HermesError::Validation(
            "expanded web search query changes the configured URL path".to_owned(),
        ));
    }
    Ok(())
}

fn sanitized_endpoint_for_output(url: &Url) -> String {
    let mut output = format!("{}://{}", url.scheme(), url.host_str().unwrap_or(""));
    if let Some(port) = url.port() {
        let _ = std::fmt::Write::write_fmt(&mut output, format_args!(":{port}"));
    }
    output.push_str(url.path());
    output
}

/// A search backend wired through the session secret scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SearchProvider {
    /// Generic JSON endpoint configured through `HERMES_WEB_SEARCH_ENDPOINT`.
    Custom,
    /// Self-hosted SearXNG instance configured through `SEARXNG_URL`.
    SearxNg,
    /// Brave Search API keyed by `BRAVE_API_KEY`.
    Brave,
    /// Tavily search API keyed by `TAVILY_API_KEY`.
    Tavily,
    /// Exa search API keyed by `EXA_API_KEY`.
    Exa,
    /// xAI Responses API web search keyed by `XAI_API_KEY`.
    Xai,
}

impl SearchProvider {
    fn tag(self) -> &'static str {
        match self {
            Self::Custom => "custom",
            Self::SearxNg => "searxng",
            Self::Brave => "brave",
            Self::Tavily => "tavily",
            Self::Exa => "exa",
            Self::Xai => "xai",
        }
    }

    fn result_entries(self, payload: &Value) -> HermesResult<&[Value]> {
        let entries = match self {
            Self::Custom => payload
                .get("results")
                .and_then(Value::as_array)
                .or_else(|| payload.as_array()),
            Self::SearxNg | Self::Tavily | Self::Exa | Self::Xai => {
                payload.get("results").and_then(Value::as_array)
            }
            Self::Brave => payload
                .get("web")
                .and_then(|web| web.get("results"))
                .and_then(Value::as_array),
        };
        entries.map(Vec::as_slice).ok_or_else(|| {
            HermesError::Tool(format!(
                "{} search response did not contain a results array",
                self.tag()
            ))
        })
    }

    fn url_keys(self) -> &'static [&'static str] {
        match self {
            Self::Custom | Self::Xai => &["url", "link"],
            _ => &["url"],
        }
    }

    fn snippet_keys(self) -> &'static [&'static str] {
        match self {
            Self::Custom => &["snippet", "content", "description", "text"],
            Self::SearxNg | Self::Tavily => &["content", "snippet", "description"],
            Self::Brave => &["description", "snippet", "content"],
            Self::Exa => &["text", "snippet", "content"],
            Self::Xai => &["description", "content", "snippet", "text"],
        }
    }

    fn parse_results(self, payload: &Value, limit: usize) -> HermesResult<Vec<SearchHit>> {
        if self == Self::Xai {
            return parse_xai_results(payload, limit);
        }
        let entries = self.result_entries(payload)?;
        Ok(entries
            .iter()
            .take(limit)
            .filter_map(|entry| search_hit_from_entry(entry, self.url_keys(), self.snippet_keys()))
            .collect())
    }
}

/// One sanitized search result rendered into tool output.
#[derive(Debug)]
struct SearchHit {
    title: String,
    url: String,
    snippet: String,
}

/// A fully planned backend request: URL before SSRF validation plus an optional
/// POST JSON body (Tavily carries its API key inside the body).
struct SearchPlan {
    provider: SearchProvider,
    url: String,
    body: Option<Value>,
}

#[cfg(test)]
fn plan_secret_search(
    secrets: &SecretScope,
    query: &str,
    limit: usize,
) -> HermesResult<Option<SearchPlan>> {
    plan_secret_search_with_options(secrets, query, limit, false, None)
}

fn plan_secret_search_with_options(
    secrets: &SecretScope,
    query: &str,
    limit: usize,
    allow_private: bool,
    saved_xai_model: Option<&str>,
) -> HermesResult<Option<SearchPlan>> {
    if let Some(endpoint) = non_empty_secret(secrets, SECRET_CUSTOM_ENDPOINT) {
        let (raw, has_placeholder) = expand_search_endpoint(&endpoint, query)?;
        let url = with_default_query_parameter(raw, has_placeholder, query);
        if let Ok(parsed) = Url::parse(&url) {
            reject_cleartext_api_key(SearchProvider::Custom, &parsed, None, secrets)?;
        }
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Custom,
            url,
            body: None,
        }));
    }
    if let Some(base_url) = non_empty_secret(secrets, SECRET_SEARXNG_URL) {
        let plan = build_searxng_plan(&base_url, query)?;
        if let Ok(parsed) = Url::parse(&plan.url) {
            reject_cleartext_api_key(SearchProvider::SearxNg, &parsed, None, secrets)?;
        }
        return Ok(Some(plan));
    }
    if non_empty_secret(secrets, SECRET_BRAVE_API_KEY).is_some() {
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Brave,
            url: brave_search_url(query, limit),
            body: None,
        }));
    }
    if let Some(api_key) = non_empty_secret(secrets, SECRET_TAVILY_API_KEY) {
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Tavily,
            url: TAVILY_SEARCH_URL.to_owned(),
            body: Some(json!({
                "api_key": api_key.as_str(),
                "query": query,
                "max_results": limit,
            })),
        }));
    }
    if non_empty_secret(secrets, SECRET_EXA_API_KEY).is_some() {
        return Ok(Some(SearchPlan {
            provider: SearchProvider::Exa,
            url: EXA_SEARCH_URL.to_owned(),
            body: Some(json!({
                "query": query,
                "numResults": limit,
                "contents": {"text": {"maxCharacters": EXA_TEXT_MAX_CHARACTERS}},
            })),
        }));
    }
    if non_empty_secret(secrets, SECRET_XAI_API_KEY).is_some() {
        return Ok(Some(build_xai_search_plan(
            secrets,
            query,
            limit,
            allow_private,
            saved_xai_model,
        )?));
    }
    Ok(None)
}

fn build_xai_search_plan(
    secrets: &SecretScope,
    query: &str,
    limit: usize,
    allow_private: bool,
    saved_xai_model: Option<&str>,
) -> HermesResult<SearchPlan> {
    let base_url = non_empty_secret(secrets, SECRET_XAI_BASE_URL)
        .map(|value| value.as_str().trim().to_owned())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| XAI_API_BASE_URL.to_owned());
    let endpoint = format!("{}/{XAI_RESPONSES_SEGMENT}", base_url.trim_end_matches('/'));
    let validated = SsrfPolicy::validate_url(&endpoint, allow_private).map_err(|error| {
        HermesError::Validation(format!("invalid xAI search base URL: {error}"))
    })?;
    let env_model = XAI_SEARCH_MODEL_ENV_KEYS
        .iter()
        .find_map(|key| non_empty_secret(secrets, key).map(|value| value.as_str().to_owned()));
    let model = saved_xai_model
        .map(str::trim)
        .filter(|model| !model.is_empty())
        .map(str::to_owned)
        .or(env_model)
        .unwrap_or_else(|| DEFAULT_XAI_SEARCH_MODEL.to_owned());
    let prompt = format!(
        "Use the web_search tool to find current information for the query below, then respond \
         with ONLY a single JSON object with a results array of objects containing title, url, \
         and description fields. Return at most {limit} results with absolute https:// URLs. \
         If no usable results exist, return {{\"results\": []}}.\n\nQuery: {query}"
    );
    Ok(SearchPlan {
        provider: SearchProvider::Xai,
        url: validated.to_string(),
        body: Some(json!({
            "model": model,
            "input": [{"role": "user", "content": prompt}],
            "tools": [{"type": "web_search"}],
            "include": ["no_inline_citations"],
        })),
    })
}

/// Saved explicit xAI web-search model override from the profile environment
/// or `web.xai.model` in config.yaml.
fn xai_search_model_override(
    home: &hermes_core::HermesHome,
    secrets: &SecretScope,
) -> Option<String> {
    for key in XAI_SEARCH_MODEL_ENV_KEYS {
        if let Some(value) = non_empty_secret(secrets, key) {
            return Some(value.as_str().to_owned());
        }
    }
    let config = hermes_core::HermesConfig::load(&home.config_file()).ok()?;
    let model = config
        .upstream
        .get("web")?
        .get("xai")?
        .get("model")?
        .as_str()?
        .trim();
    (!model.is_empty()).then(|| model.to_owned())
}

fn non_empty_secret(secrets: &SecretScope, key: &str) -> Option<zeroize::Zeroizing<String>> {
    secrets
        .get(key)
        .filter(|value| !value.trim().is_empty())
        .map(|value| zeroize::Zeroizing::new(value.trim().to_owned()))
}

fn with_default_query_parameter(raw: String, has_placeholder: bool, query: &str) -> String {
    if has_placeholder {
        return raw;
    }
    match Url::parse(&raw) {
        Ok(mut url) => {
            url.query_pairs_mut().append_pair("q", query);
            url.to_string()
        }
        Err(_) => raw,
    }
}

fn is_loopback_host(url: &Url) -> bool {
    url.host().is_some_and(|host| match host {
        url::Host::Domain(domain) => domain.eq_ignore_ascii_case("localhost"),
        url::Host::Ipv4(address) => address.is_loopback(),
        url::Host::Ipv6(address) => address.is_loopback(),
    })
}

/// Query parameter keys whose non-empty values are treated as credentials:
/// refused over cleartext HTTP and scrubbed from URLs rendered into tool output.
const CREDENTIAL_QUERY_KEYS: &[&str] = &[
    "key",
    "api_key",
    "apikey",
    "api-key",
    "x-api-key",
    "bearer",
    "token",
    "access_token",
    "auth_token",
    "password",
    "client_secret",
    "app_key",
    "auth",
    "secret",
    "subscription-key",
];

fn is_credential_query_pair(key: &str, value: &str) -> bool {
    !value.is_empty()
        && CREDENTIAL_QUERY_KEYS
            .iter()
            .any(|candidate| key.eq_ignore_ascii_case(candidate))
}

fn url_query_has_credential(url: &Url) -> bool {
    url.query_pairs()
        .any(|(key, value)| is_credential_query_pair(&key, &value))
}

/// Whether cleartext HTTP to this destination is confined to loopback.
///
/// A resolved address list is required when known: a `localhost` host that
/// actually resolves to a non-loopback address must not be treated as loopback.
fn is_loopback_target(url: &Url, pinned_addrs: Option<&[SocketAddr]>) -> bool {
    if !is_loopback_host(url) {
        return false;
    }
    match pinned_addrs {
        None => true,
        Some(addrs) => !addrs.is_empty() && addrs.iter().all(|addr| addr.ip().is_loopback()),
    }
}

fn reject_cleartext_api_key(
    provider: SearchProvider,
    url: &Url,
    pinned_addrs: Option<&[SocketAddr]>,
    secrets: &SecretScope,
) -> HermesResult<()> {
    let has_api_key = match provider {
        SearchProvider::Custom => non_empty_secret(secrets, SECRET_CUSTOM_API_KEY).is_some(),
        SearchProvider::SearxNg => non_empty_secret(secrets, SECRET_SEARXNG_API_KEY).is_some(),
        SearchProvider::Brave | SearchProvider::Tavily | SearchProvider::Exa => false,
        SearchProvider::Xai => non_empty_secret(secrets, SECRET_XAI_API_KEY).is_some(),
    } || url_query_has_credential(url);
    if has_api_key && url.scheme() == "http" && !is_loopback_target(url, pinned_addrs) {
        return Err(HermesError::Validation(format!(
            "refusing to send {} API key over cleartext HTTP to a non-loopback host",
            provider.tag()
        )));
    }
    Ok(())
}

/// Refuse cleartext HTTP to non-loopback hosts when the URL itself carries
/// credentials, either as userinfo or as a credential query pair.
///
/// Unlike [`reject_cleartext_api_key`], this does not consider provider
/// secrets, so endpoints that never apply authentication are not rejected
/// merely because an unrelated API key is configured.
fn reject_cleartext_url_credentials(
    url: &Url,
    pinned_addrs: Option<&[SocketAddr]>,
) -> HermesResult<()> {
    let has_url_credentials =
        url_query_has_credential(url) || !url.username().is_empty() || url.password().is_some();
    if has_url_credentials && url.scheme() == "http" && !is_loopback_target(url, pinned_addrs) {
        return Err(HermesError::Validation(
            "refusing to send URL credentials over cleartext HTTP to a non-loopback host"
                .to_owned(),
        ));
    }
    Ok(())
}

fn build_searxng_plan(base_url: &str, query: &str) -> HermesResult<SearchPlan> {
    let mut url = Url::parse(base_url.trim())
        .map_err(|error| HermesError::Validation(format!("invalid SEARXNG_URL: {error}")))?;
    if url.cannot_be_a_base() || url.query().is_some() || url.fragment().is_some() {
        return Err(HermesError::Validation(
            "SEARXNG_URL must be a hierarchical base URL without query or fragment".to_owned(),
        ));
    }
    let already_search = url
        .path_segments()
        .and_then(|segments| segments.rev().find(|segment| !segment.is_empty()))
        == Some(SEARXNG_SEARCH_SEGMENT);
    {
        let Ok(mut segments) = url.path_segments_mut() else {
            return Err(HermesError::Validation(
                "SEARXNG_URL cannot be a base URL".to_owned(),
            ));
        };
        segments.pop_if_empty();
        if !already_search {
            segments.push(SEARXNG_SEARCH_SEGMENT);
        }
    }
    {
        let mut pairs = url.query_pairs_mut();
        pairs.append_pair("format", "json");
        pairs.append_pair("q", query);
        pairs.append_pair("categories", "general");
    }
    Ok(SearchPlan {
        provider: SearchProvider::SearxNg,
        url: url.to_string(),
        body: None,
    })
}

fn brave_search_url(query: &str, limit: usize) -> String {
    let encoded: String = url::form_urlencoded::byte_serialize(query.as_bytes()).collect();
    format!("{BRAVE_SEARCH_URL}?q={encoded}&count={limit}")
}

fn apply_search_auth(
    request: RequestBuilder,
    provider: SearchProvider,
    secrets: &SecretScope,
) -> RequestBuilder {
    let read_secret = |key: &str| non_empty_secret(secrets, key);
    match provider {
        SearchProvider::Custom => {
            if let Some(key) = read_secret(SECRET_CUSTOM_API_KEY) {
                return request.bearer_auth(key.as_str());
            }
        }
        SearchProvider::SearxNg => {
            if let Some(key) = read_secret(SECRET_SEARXNG_API_KEY) {
                return request.header("X-API-Key", key.as_str());
            }
        }
        SearchProvider::Brave => {
            if let Some(key) = read_secret(SECRET_BRAVE_API_KEY) {
                return request
                    .header("X-Subscription-Token", key.as_str())
                    .header(reqwest::header::ACCEPT, "application/json");
            }
        }
        SearchProvider::Tavily => {}
        SearchProvider::Exa => {
            if let Some(key) = read_secret(SECRET_EXA_API_KEY) {
                return request.header("x-api-key", key.as_str());
            }
        }
        SearchProvider::Xai => {
            if let Some(key) = read_secret(SECRET_XAI_API_KEY) {
                return request.bearer_auth(key.as_str());
            }
        }
    }
    request
}

fn search_limit_from_args(args: &Value) -> HermesResult<usize> {
    let Some(value) = args.get("limit").filter(|value| !value.is_null()) else {
        return Ok(DEFAULT_SEARCH_RESULTS);
    };
    let Some(number) = value.as_u64() else {
        return Err(HermesError::Validation(format!(
            "'limit' must be an integer between 1 and {MAX_SEARCH_RESULTS}"
        )));
    };
    if number == 0 || number > MAX_SEARCH_RESULTS as u64 {
        return Err(HermesError::Validation(format!(
            "'limit' must be an integer between 1 and {MAX_SEARCH_RESULTS}"
        )));
    }
    usize::try_from(number).map_err(|_| {
        HermesError::Validation(format!(
            "'limit' must be an integer between 1 and {MAX_SEARCH_RESULTS}"
        ))
    })
}

fn search_hit_from_entry(
    entry: &Value,
    url_keys: &[&str],
    snippet_keys: &[&str],
) -> Option<SearchHit> {
    let raw_url = url_keys
        .iter()
        .find_map(|key| entry.get(*key).and_then(Value::as_str))?;
    let url = sanitize_result_url(raw_url)?;
    let title = entry
        .get("title")
        .and_then(Value::as_str)
        .map_or_else(String::new, |text| {
            sanitize_result_text(text, MAX_RESULT_TITLE_CHARS)
        });
    let snippet = snippet_keys
        .iter()
        .find_map(|key| entry.get(*key).and_then(Value::as_str))
        .map_or_else(String::new, |text| {
            sanitize_result_text(text, MAX_RESULT_SNIPPET_CHARS)
        });
    Some(SearchHit {
        title,
        url,
        snippet,
    })
}

/// Extract xAI Responses API results from output_text JSON, url_citation
/// annotations, or the legacy citations list.
fn parse_xai_results(payload: &Value, limit: usize) -> HermesResult<Vec<SearchHit>> {
    let Some(object) = payload.as_object() else {
        return Err(HermesError::Tool(
            "xai search response did not contain a results array".to_owned(),
        ));
    };
    if object.get("error").is_some_and(error_is_present) {
        return Err(HermesError::Tool(
            "xai search response carried an error envelope".to_owned(),
        ));
    }
    let mut text_blocks = Vec::new();
    let mut annotations = Vec::new();
    if let Some(output) = object.get("output").and_then(Value::as_array) {
        let messages = output
            .iter()
            .filter(|item| item.get("type").and_then(Value::as_str) == Some("message"))
            .collect::<Vec<_>>();
        let non_commentary = messages
            .iter()
            .copied()
            .filter(|item| item.get("phase").and_then(Value::as_str) != Some("commentary"))
            .collect::<Vec<_>>();
        let selected = if non_commentary.is_empty() {
            messages
        } else {
            non_commentary
        };
        for item in selected {
            let Some(content) = item.get("content").and_then(Value::as_array) else {
                continue;
            };
            for chunk in content {
                if chunk.get("type").and_then(Value::as_str) != Some("output_text") {
                    continue;
                }
                if let Some(text) = chunk.get("text").and_then(Value::as_str)
                    && !text.trim().is_empty()
                {
                    text_blocks.push(text);
                }
                if let Some(entries) = chunk.get("annotations").and_then(Value::as_array) {
                    annotations.extend(entries.iter().filter(|entry| entry.is_object()));
                }
            }
        }
    }
    for block in &text_blocks {
        let trimmed = block.trim();
        let bounded = trimmed
            .find('{')
            .zip(trimmed.rfind('}'))
            .and_then(|(start, end)| (start < end).then(|| &trimmed[start..=end]));
        for candidate in std::iter::once(*block).chain(bounded) {
            let Ok(parsed) = serde_json::from_str::<Value>(candidate) else {
                continue;
            };
            let Some(results) = parsed.get("results").and_then(Value::as_array) else {
                continue;
            };
            let hits = results
                .iter()
                .take(limit)
                .filter_map(|entry| {
                    search_hit_from_entry(
                        entry,
                        (SearchProvider::Xai).url_keys(),
                        (SearchProvider::Xai).snippet_keys(),
                    )
                })
                .collect::<Vec<_>>();
            if !hits.is_empty() {
                return Ok(hits);
            }
        }
    }
    let mut seen = std::collections::BTreeSet::new();
    let annotation_hits = annotations
        .into_iter()
        .filter(|entry| entry.get("type").and_then(Value::as_str) == Some("url_citation"))
        .filter_map(|entry| {
            let url = entry.get("url").and_then(Value::as_str)?.trim();
            if url.is_empty() || !seen.insert(url.to_owned()) {
                return None;
            }
            let snippet = entry
                .get("title")
                .and_then(Value::as_str)
                .filter(|title| title.trim().parse::<usize>().is_err())
                .unwrap_or_default();
            search_hit_from_entry(
                &json!({"url": url, "description": snippet}),
                (SearchProvider::Xai).url_keys(),
                (SearchProvider::Xai).snippet_keys(),
            )
        })
        .take(limit)
        .collect::<Vec<_>>();
    if !annotation_hits.is_empty() {
        return Ok(annotation_hits);
    }
    if let Some(citations) = object.get("citations").and_then(Value::as_array) {
        let hits = citations
            .iter()
            .take(limit)
            .filter_map(Value::as_str)
            .filter_map(|url| {
                search_hit_from_entry(
                    &json!({"url": url}),
                    &["url"],
                    (SearchProvider::Xai).snippet_keys(),
                )
            })
            .collect::<Vec<_>>();
        if !hits.is_empty() {
            return Ok(hits);
        }
    }
    if let Some(results) = object.get("results").and_then(Value::as_array) {
        return Ok(results
            .iter()
            .take(limit)
            .filter_map(|entry| {
                search_hit_from_entry(
                    entry,
                    (SearchProvider::Xai).url_keys(),
                    (SearchProvider::Xai).snippet_keys(),
                )
            })
            .collect());
    }
    if object.contains_key("output")
        || object.contains_key("citations")
        || object.contains_key("results")
    {
        return Ok(Vec::new());
    }
    Err(HermesError::Tool(
        "xai search response did not contain a results array".to_owned(),
    ))
}

fn scrub_inline_text(input: &str) -> String {
    let mapped = input
        .chars()
        .map(|character| {
            if matches!(character, '\n' | '\r' | '\t') {
                ' '
            } else {
                character
            }
        })
        .filter(|character| {
            !character.is_control() && !crate::mcp::is_dangerous_invisible(*character)
        })
        .collect::<String>();
    mapped.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn sanitize_result_text(input: &str, max_chars: usize) -> String {
    let cleaned = scrub_inline_text(input);
    cleaned.chars().take(max_chars).collect()
}

fn is_safe_output_character(character: char) -> bool {
    !character.is_control()
        && !matches!(character, '\u{2028}' | '\u{2029}')
        && !crate::mcp::is_dangerous_invisible(character)
}

/// Strip bidi/formatting controls while preserving ordinary whitespace so
/// custom-endpoint payloads keep their JSON/text structure.
fn sanitize_payload_text(input: &str) -> String {
    input
        .chars()
        .filter(|character| {
            matches!(*character, '\n' | '\r' | '\t') || is_safe_output_character(*character)
        })
        .collect()
}

fn sanitize_payload_key(input: &str) -> String {
    input
        .chars()
        .filter(|character| is_safe_output_character(*character))
        .collect()
}

/// Recursively sanitize object keys and every string value in a custom-endpoint response.
fn sanitize_payload_value(value: &mut Value) {
    match value {
        Value::String(text) => *text = sanitize_payload_text(text),
        Value::Array(items) => {
            for item in items {
                sanitize_payload_value(item);
            }
        }
        Value::Object(fields) => {
            let mut entries = Vec::with_capacity(fields.len());
            for (key, mut field) in std::mem::take(fields) {
                let clean_key = sanitize_payload_key(&key);
                sanitize_payload_value(&mut field);
                entries.push((key, clean_key, field));
            }
            let mut taken = entries
                .iter()
                .filter(|(original, clean, _)| original == clean)
                .map(|(_, clean, _)| clean.clone())
                .collect::<std::collections::BTreeSet<_>>();
            let mut suffixes = std::collections::BTreeMap::<String, usize>::new();
            let mut sanitized = serde_json::Map::new();
            for (original, clean, field) in entries {
                let mut output_key = clean.clone();
                if output_key != original {
                    while taken.contains(&output_key) {
                        let suffix = {
                            let suffix = suffixes.entry(clean.clone()).or_insert(1);
                            *suffix = suffix.saturating_add(1);
                            *suffix
                        };
                        output_key = format!("{clean}#{suffix}");
                    }
                    taken.insert(output_key.clone());
                }
                sanitized.insert(output_key, field);
            }
            *fields = sanitized;
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

/// A backend's error text with credential shapes masked.
///
/// The text can quote our own request header, and it becomes the tool result a
/// model reads and a transcript keeps. Masking happens before any cut, because
/// the rest of a truncated key has no recognizable shape.
fn mask_backend_error_text(text: &str) -> String {
    Redactor::redact_text(text, None)
}

/// Mask every `error` string in a parsed backend payload, recursively.
///
/// A provider that returns HTTP 200 with `{"error": "..."}` carries the same
/// key-quoting text as a transport failure, so both paths need the same mask.
fn mask_error_fields(value: &mut Value) {
    match value {
        Value::Object(fields) => {
            for (key, field) in fields.iter_mut() {
                if key.eq_ignore_ascii_case("error") {
                    match field {
                        Value::String(text) => *text = mask_backend_error_text(text),
                        other => mask_error_fields(other),
                    }
                } else {
                    mask_error_fields(field);
                }
            }
        }
        Value::Array(items) => {
            for item in items {
                mask_error_fields(item);
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) | Value::String(_) => {}
    }
}

fn sanitize_result_url(raw: &str) -> Option<String> {
    let cleaned = raw
        .chars()
        .filter(|character| {
            !character.is_control() && !crate::mcp::is_dangerous_invisible(*character)
        })
        .collect::<String>();
    let mut url = Url::parse(&cleaned).ok()?;
    if !matches!(url.scheme(), "http" | "https") || url.host_str().is_none() {
        return None;
    }
    let _ = url.set_username("");
    let _ = url.set_password(None);
    url.set_fragment(None);
    redact_credential_query_values(&mut url);
    let serialized = url.to_string();
    (serialized.len() <= MAX_RESULT_URL_CHARS).then_some(serialized)
}

/// Replace the value of every credential query pair with `[REDACTED]`.
///
/// Non-credential pairs render byte-for-byte: decoding is inspection only, so
/// their original encoding survives. Both the raw and the percent-decoded key
/// are compared, matching [`scrub_fallback_query`], so encoded names like
/// `app%5fkey` cannot dodge the redaction.
fn redact_credential_query_values(url: &mut Url) {
    if !url_query_has_credential(url) {
        return;
    }
    let Some(query) = url.query() else {
        return;
    };
    let scrubbed = query
        .split('&')
        .map(|pair| {
            let Some((key, value)) = pair.split_once('=') else {
                return pair.to_owned();
            };
            let decoded_key = percent_decode_query_component(key);
            let is_credential = is_credential_query_pair(key, value)
                || is_credential_query_pair(&decoded_key, value);
            if is_credential {
                format!("{key}=[REDACTED]")
            } else {
                pair.to_owned()
            }
        })
        .collect::<Vec<_>>()
        .join("&");
    url.set_query(Some(&scrubbed));
}

/// Marker key set when a successful search returned no results.
const EMPTY_SEARCH_ABORTED: &str = "gather_aborted";
/// Human-readable explanation attached to an empty successful search.
const EMPTY_SEARCH_REASON: &str = "The search returned no results.";
/// Instruction that prevents a model from inventing data after an empty search.
const EMPTY_SEARCH_INSTRUCTION: &str = "GATHER GATE: no real data was retrieved for this step. Do NOT invent, estimate, assume, or fabricate any results, values, examples, or content to fill the gap. Report the gap honestly to the user and either stop or retry the gather (different query, URL, or provider). Fabricated placeholder data is a hard failure.";

/// Whether a payload carries an explicitly empty `web` or `results` array.
fn payload_has_no_results(value: &Value) -> bool {
    if let Some(web) = value.get("web").and_then(Value::as_array) {
        return web.is_empty();
    }
    value
        .get("results")
        .and_then(Value::as_array)
        .is_some_and(Vec::is_empty)
}

/// Whether a successful search result explicitly says that it found nothing.
fn search_returned_no_data(value: &Value) -> bool {
    if value.get("status").and_then(Value::as_str) != Some("ok") {
        return false;
    }
    if value.get("results").and_then(Value::as_array).is_some() {
        return value
            .get("results")
            .and_then(Value::as_array)
            .is_some_and(Vec::is_empty);
    }
    let Some(response) = value.get("response") else {
        return false;
    };
    if response.get("success").and_then(Value::as_bool) == Some(false) {
        return false;
    }
    if payload_has_no_results(response) {
        return true;
    }
    response.get("data").is_some_and(payload_has_no_results)
}

/// Add the upstream no-data signal to an empty successful search.
///
/// Real results, provider failures, and the offline setup guidance pass through
/// unchanged. The signal is part of the serialized tool output as well as its
/// structured metadata so both the model and a UI see the same gap.
fn signal_empty_search(mut result: ToolResult) -> HermesResult<ToolResult> {
    if result.is_error || !search_returned_no_data(&result.metadata) {
        return Ok(result);
    }
    let Some(object) = result.metadata.as_object_mut() else {
        return Ok(result);
    };
    object.insert(EMPTY_SEARCH_ABORTED.to_owned(), Value::Bool(true));
    object.insert(
        "gather_reason".to_owned(),
        Value::String(EMPTY_SEARCH_REASON.to_owned()),
    );
    object.insert(
        "gather_instruction".to_owned(),
        Value::String(EMPTY_SEARCH_INSTRUCTION.to_owned()),
    );
    json_output(result.metadata)
}

/// Per-URL refusal for an anti-bot challenge page reported as a normal success.
pub const CHALLENGE_PAGE_ERROR: &str = "Blocked by anti-bot verification: the site answered with a challenge page instead of its content, so nothing was read. Extracting this URL again will likely meet the same page; use another source.";

/// A challenge page is a few lines of text; a longer body is a real page that mentions one.
const CHALLENGE_PAGE_MAX_CHARS: usize = 2_000;

/// Whole titles only a challenge page has: the common "Just a moment..."
/// challenge, its block page, and two other bot-management interstitials.
/// "Access Denied" and "Are you a robot?" are not here: ordinary short pages
/// carry them too.
const CHALLENGE_TITLES: [&str; 8] = [
    "just a moment...",
    "just a moment\u{2026}",
    "\u{8bf7}\u{7a0d}\u{5019}\u{2026}",
    "attention required! | cloudflare",
    "access to this page has been denied",
    "access to this page has been denied.",
    "pardon our interruption",
    "pardon our interruption...",
];

/// Challenge text for backends that drop or rewrite the title. Two must match,
/// outside quotation marks, in a very short body: a help page quotes them and
/// explains them.
const CHALLENGE_PHRASES_MAX_CHARS: usize = 600;
const CHALLENGE_PHRASES: [&str; 13] = [
    "perform security verification",
    "performing security verification",
    "verifying you are human",
    "verify you are human",
    "checking your browser before accessing",
    "checking if the site connection is secure",
    "enable javascript and cookies to continue",
    "needs to review the security of your connection",
    "sorry, you have been blocked",
    "made us think you were a bot",
    "unusual traffic from your computer network",
    "unusual activity from your computer network",
    "let us know you're not a robot",
];

/// Quote characters that open a quoted span.
const QUOTE_OPENERS: [char; 6] = ['"', '\u{201c}', '\'', '\u{2018}', '\u{ab}', '`'];

/// Quote characters that close a quoted span.
const QUOTE_CLOSERS: [char; 6] = ['"', '\u{201d}', '\'', '\u{2019}', '\u{bb}', '`'];

/// Remove quoted spans from `text`, matching the upstream `_QUOTED_RE`: an
/// opening quote not preceded by a word character, up to 200 characters that are
/// neither a closing quote nor a newline, then a closing quote.
fn strip_quoted_spans(text: &str) -> String {
    let characters: Vec<char> = text.chars().collect();
    let mut kept = String::with_capacity(text.len());
    let mut index = 0_usize;
    while index < characters.len() {
        let character = characters[index];
        let opens = QUOTE_OPENERS.contains(&character)
            && (index == 0
                || !(characters[index - 1].is_alphanumeric() || characters[index - 1] == '_'));
        if opens {
            let mut end = None;
            let mut offset = 1_usize;
            while offset <= 200 && index + offset < characters.len() {
                let candidate = characters[index + offset];
                if candidate == '\n' {
                    break;
                }
                if QUOTE_CLOSERS.contains(&candidate) {
                    end = Some(index + offset);
                    break;
                }
                offset += 1;
            }
            if let Some(end) = end {
                index = end + 1;
                continue;
            }
        }
        kept.push(character);
        index += 1;
    }
    kept
}

/// Turn anti-bot challenge pages, which backends report as a normal success,
/// into per-URL errors, so the model learns the page was not read and the
/// challenge is never cached as its content.
///
/// Returns whether any entry changed.
pub fn mark_challenge_pages(entries: &mut [Value]) -> bool {
    let mut changed = false;
    for entry in entries {
        let Some(object) = entry.as_object_mut() else {
            continue;
        };
        if object.get("error").is_some_and(error_is_present) {
            continue;
        }
        let content = ["raw_content", "content", "text"]
            .iter()
            .filter_map(|key| object.get(*key).and_then(Value::as_str))
            .find(|text| !text.is_empty())
            .unwrap_or("")
            .to_owned();
        if content.chars().count() > CHALLENGE_PAGE_MAX_CHARS {
            continue;
        }
        let title = match object.get("title") {
            Some(Value::String(text)) => text.clone(),
            Some(other) => other.to_string(),
            None => String::new(),
        };
        let title = title
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ")
            .to_lowercase();
        let body = if content.chars().count() <= CHALLENGE_PHRASES_MAX_CHARS {
            strip_quoted_spans(&content.to_lowercase())
        } else {
            String::new()
        };
        let title_matches = CHALLENGE_TITLES.contains(&title.as_str());
        let phrase_matches = CHALLENGE_PHRASES
            .iter()
            .filter(|phrase| body.contains(*phrase))
            .count();
        if title_matches || phrase_matches >= 2 {
            // Clear only the body fields the entry actually carries: injecting
            // synthetic `content`/`raw_content` keys would change the shape of
            // Rust-side entries that never had them.
            if object.contains_key("content") {
                object.insert("content".to_owned(), Value::String(String::new()));
            }
            if object.contains_key("raw_content") {
                object.insert("raw_content".to_owned(), Value::String(String::new()));
            }
            object.insert("text".to_owned(), Value::String(String::new()));
            if object.contains_key("ok") {
                object.insert("ok".to_owned(), Value::Bool(false));
            }
            object.insert(
                "error".to_owned(),
                Value::String(CHALLENGE_PAGE_ERROR.to_owned()),
            );
            changed = true;
        }
    }
    changed
}

/// Whether a provider's `error` field is truthy.
///
/// Null, false, zero, and whitespace-only strings all mean "no error"; every
/// other shape keeps the provider's own error verbatim.
fn error_is_present(error: &Value) -> bool {
    match error {
        Value::Null => false,
        Value::Bool(present) => *present,
        Value::String(error) => !error.trim().is_empty(),
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::Array(items) => !items.is_empty(),
        Value::Object(fields) => !fields.is_empty(),
    }
}

#[async_trait]
impl Tool for WebSearchTool {
    fn name(&self) -> &str {
        "web_search"
    }

    fn description(&self) -> &str {
        "Search the web through a configured endpoint or a secret-scoped backend (SearXNG, Brave, Tavily, Exa, xAI), or explain how to enable search when offline."
    }

    fn toolset(&self) -> &str {
        "web"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Non-empty web search query"},
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": MAX_SEARCH_RESULTS,
                    "description": "Maximum number of results to return (1-10, default 5)"
                }
            },
            "required": ["query"],
            "additionalProperties": false
        })
    }

    async fn execute(&self, args: Value, ctx: &ToolContext) -> HermesResult<ToolResult> {
        let query = required_string(&args, "query")?;
        let limit = search_limit_from_args(&args)?;
        let explicit_endpoint = self
            .search_endpoint
            .as_deref()
            .map(str::trim)
            .filter(|endpoint| !endpoint.is_empty());
        if let Some(endpoint) = explicit_endpoint {
            let provider = format!("configured:{}", Redactor::sha256_hex(endpoint.as_bytes()));
            let result = memoized_search(&ctx.hermes_home, &provider, query, limit, || {
                self.execute_configured_endpoint(endpoint, query, ctx)
            })
            .await?;
            return signal_empty_search(result);
        }
        let saved_xai_model = xai_search_model_override(&ctx.hermes_home, ctx.secrets.as_ref());
        if let Some(plan) = plan_secret_search_with_options(
            ctx.secrets.as_ref(),
            query,
            limit,
            self.allow_private,
            saved_xai_model.as_deref(),
        )? {
            let result =
                memoized_search(&ctx.hermes_home, plan.provider.tag(), query, limit, || {
                    self.run_search_plan(&plan, query, limit, ctx.secrets.as_ref())
                })
                .await?;
            return signal_empty_search(result);
        }
        json_output(json!({
            "query": query,
            "status": "offline",
            "results": [],
            "guidance": "Web search is not configured. Set a search endpoint with a {query} placeholder or an HTTP endpoint that accepts a q query parameter; until then, use local sources or provide a direct URL to web_fetch."
        }))
    }
}

/// Decide whether an explicit fetch should be refused as a binary download now that
/// the response `Content-Type` is known. A binary-looking path is only a hint: a
/// readable text, HTML, JSON, or XML payload served from it still succeeds.
fn binary_download_response_note(raw_url: &str, media_type: Option<&str>) -> Option<&'static str> {
    if !is_binary_download_url(raw_url) {
        return None;
    }
    let media = media_type?;
    (!is_supported_fetch_media_type(media)).then_some(BINARY_DOWNLOAD_NOTE)
}

fn is_supported_fetch_media_type(media_type: &str) -> bool {
    media_type
        .strip_prefix("text/")
        .is_some_and(|sub| !sub.is_empty())
        || matches!(
            media_type,
            "application/json"
                | "application/xhtml+xml"
                | "application/xml"
                | "application/javascript"
                | "application/ecmascript"
        )
        || media_type
            .strip_prefix("application/")
            .and_then(|sub| {
                sub.strip_suffix("+json")
                    .or_else(|| sub.strip_suffix("+xml"))
            })
            .is_some_and(|sub| !sub.is_empty())
}

fn is_html_media_type(media_type: Option<&str>) -> bool {
    matches!(media_type, Some("text/html" | "application/xhtml+xml"))
}

struct BoundedBody {
    bytes: Vec<u8>,
    truncated: bool,
}

async fn read_bounded_response(
    mut response: Response,
    secrets: Option<&SecretScope>,
) -> HermesResult<BoundedBody> {
    let mut bytes = Vec::new();
    // Truncation is tracked strictly by the incoming chunk bytes: a spoofed or
    // compressed `Content-Length` never marks a complete body truncated, and
    // never lets a body that actually exceeds the cap pass as complete.
    let mut truncated = false;
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|error| request_error(error, secrets))?
    {
        let remaining = MAX_WEB_BODY_BYTES.saturating_sub(bytes.len());
        if chunk.len() > remaining {
            bytes.extend_from_slice(&chunk[..remaining]);
            truncated = true;
            break;
        }
        bytes.extend_from_slice(&chunk);
    }
    if truncated {
        // A multi-byte character split at the byte cap must not surface as a
        // spurious replacement character, so drop the incomplete tail sequence.
        bytes.truncate(utf8_complete_prefix_len(&bytes));
    }
    Ok(BoundedBody { bytes, truncated })
}

/// Length of the longest prefix of `bytes` that ends on a UTF-8 character boundary.
///
/// Only an incomplete sequence at the very end is trimmed; interior invalid
/// bytes are left for `String::from_utf8_lossy` to replace. Interior invalid
/// bytes are skipped while scanning so a truncated trailing multi-byte
/// sequence after them is still trimmed.
fn utf8_complete_prefix_len(bytes: &[u8]) -> usize {
    let mut offset = 0;
    while offset < bytes.len() {
        match std::str::from_utf8(&bytes[offset..]) {
            Ok(_) => return bytes.len(),
            Err(error) => match error.error_len() {
                // A definite interior invalid sequence: skip past it and keep
                // checking the remainder for a truncated tail.
                Some(invalid) => offset += error.valid_up_to() + invalid,
                // Incomplete trailing multi-byte sequence: trim here.
                None => return offset + error.valid_up_to(),
            },
        }
    }
    bytes.len()
}

fn web_client(
    validated_url: &Url,
    pinned_addrs: &[SocketAddr],
    secrets: Option<&SecretScope>,
) -> HermesResult<Client> {
    let mut builder = hermes_security::reqwest_client_builder_with_extra_ca()
        .redirect(Policy::none())
        .no_proxy();
    if let Some(url::Host::Domain(domain)) = validated_url.host() {
        builder = builder.resolve_to_addrs(domain, pinned_addrs);
    }
    builder
        .timeout(Duration::from_secs(WEB_REQUEST_TIMEOUT_SECS))
        .user_agent(concat!("hermes-tools/", env!("CARGO_PKG_VERSION")))
        .build()
        .map_err(|error| request_error(error, secrets))
}

fn request_error(error: reqwest::Error, secrets: Option<&SecretScope>) -> HermesError {
    let message = format!("web request failed: {}", error.without_url());
    HermesError::Tool(Redactor::redact_text(&message, secrets))
}

fn required_string<'a>(args: &'a Value, key: &str) -> HermesResult<&'a str> {
    args.get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or_else(|| HermesError::Validation(format!("'{key}' must be a non-empty string")))
}

fn bounded_fetch_output(
    url: &str,
    status: u16,
    content_type: Option<&str>,
    title: Option<&str>,
    text: &str,
    bytes_read: usize,
    mut truncated: bool,
) -> HermesResult<ToolResult> {
    let mut end = text.len();
    let mut trimmed_to_budget = false;
    loop {
        let mut candidate = json!({
            "url": url,
            "status": status,
            "content_type": content_type,
            "text": &text[..end],
            "bytes_read": bytes_read,
            "truncated": truncated,
        });
        if let Some(title) = title {
            candidate["title"] = Value::String(title.to_owned());
        }
        if let Ok(output) = bounded_compact_json(&candidate, MAX_WEB_BODY_BYTES, "web fetch output")
        {
            return Ok(ToolResult {
                output,
                is_error: false,
                metadata: candidate,
            });
        }
        if end == 0 {
            return Err(HermesError::Serialization(format!(
                "web fetch output exceeds the {MAX_WEB_BODY_BYTES}-byte compact JSON limit"
            )));
        }
        truncated = true;
        let next = if trimmed_to_budget {
            end / 2
        } else {
            let mut empty = json!({
                "url": url,
                "status": status,
                "content_type": content_type,
                "text": "",
                "bytes_read": bytes_read,
                "truncated": true,
            });
            if let Some(title) = title {
                empty["title"] = Value::String(title.to_owned());
            }
            let base_len =
                bounded_compact_json(&empty, MAX_WEB_BODY_BYTES, "web fetch output")?.len();
            let budget = MAX_WEB_BODY_BYTES.saturating_sub(base_len);
            trimmed_to_budget = true;
            end.saturating_sub(1).min(budget)
        };
        end = text.floor_char_boundary(next);
    }
}

fn json_output(value: Value) -> HermesResult<ToolResult> {
    let output = bounded_compact_json(&value, MAX_WEB_BODY_BYTES, "web tool output")?;
    Ok(ToolResult {
        output,
        is_error: false,
        metadata: value,
    })
}

static HTML_SCRIPT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<script\b[^>]*>.*?</script\s*>").ok());
static HTML_STYLE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<style\b[^>]*>.*?</style\s*>").ok());
static HTML_UNCLOSED_BLOCK_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<(?:script|style)\b[^>]*>.*$").ok());
static HTML_COMMENT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)<!--.*?-->").ok());
static HTML_BREAK_TAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(r"(?i)</?(?:address|article|aside|blockquote|br|dd|div|dl|dt|fieldset|figcaption|figure|footer|form|h[1-6]|header|hr|li|main|nav|ol|p|pre|section|table|tbody|td|tfoot|th|thead|tr|ul)\b[^>]*>").ok()
});
static HTML_TAG_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"(?s)<[^>]+>").ok());
static HTML_TITLE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<title\b[^>]*>(.*?)</title\s*>").ok());

/// Extract the inner text of the first `<title>...</title>` tag in `html`.
///
/// The opening tag is matched case-insensitively and may carry attributes
/// (`<title lang="en">`); the inner text is entity-decoded, whitespace is
/// collapsed to single spaces, and an empty title yields `None`.
fn extract_html_title(html: &str) -> Option<String> {
    let expression = HTML_TITLE_RE.as_ref()?;
    let inner = expression.captures(html)?.get(1)?.as_str();
    let decoded = decode_html_entities(inner);
    let collapsed = decoded.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.is_empty() {
        None
    } else {
        Some(collapsed)
    }
}

/// Sanitize, redact, and bound a document title for tool output.
///
/// Bidi overrides, invisible tag characters, and control characters are
/// stripped, embedded secrets are redacted, and the result is capped at
/// [`MAX_RESULT_TITLE_CHARS`] characters on a char boundary. A title that is
/// empty after sanitizing and trimming yields `None`.
fn sanitize_page_title(title: &str, secrets: Option<&SecretScope>) -> Option<String> {
    let sanitized = sanitize_payload_text(title);
    let redacted = Redactor::redact_text(&sanitized, secrets);
    let trimmed = redacted.trim();
    if trimmed.is_empty() {
        return None;
    }
    let capped: String = trimmed.chars().take(MAX_RESULT_TITLE_CHARS).collect();
    Some(capped.trim_end().to_owned())
}

fn html_to_text(input: &str) -> HermesResult<String> {
    let without_scripts = replace_pattern(input, &HTML_SCRIPT_RE, "")?;
    let without_styles = replace_pattern(&without_scripts, &HTML_STYLE_RE, "")?;
    // Comments are stripped before the unclosed-block fallback: a comment like
    // `<!-- <script> -->` would otherwise let the fallback wipe out the rest
    // of the document.
    let without_comments = replace_pattern(&without_styles, &HTML_COMMENT_RE, "")?;
    let without_unclosed_blocks = replace_pattern(&without_comments, &HTML_UNCLOSED_BLOCK_RE, "")?;
    let with_breaks = replace_pattern(&without_unclosed_blocks, &HTML_BREAK_TAG_RE, "\n")?;
    let without_tags = replace_pattern(&with_breaks, &HTML_TAG_RE, "")?;
    // `decode_numeric_entity` only rejects dangerous scalars spelled as numeric
    // entities, so raw Unicode Tags, bidi overrides, and control characters in
    // the document must be filtered here before reaching direct callers.
    let decoded = sanitize_payload_text(&decode_html_entities(&without_tags));
    Ok(normalize_text(&decoded))
}

fn replace_pattern(
    input: &str,
    pattern: &LazyLock<Option<Regex>>,
    replacement: &str,
) -> HermesResult<String> {
    let expression = pattern
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    Ok(expression.replace_all(input, replacement).into_owned())
}

fn decode_html_entities(input: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(ampersand) = rest.find('&') {
        output.push_str(&rest[..ampersand]);
        let candidate = &rest[ampersand..];
        let window_end = candidate.floor_char_boundary(candidate.len().min(17));
        let Some(semicolon) = candidate[..window_end].find(';') else {
            output.push('&');
            rest = &rest[ampersand + 1..];
            continue;
        };
        let entity = &candidate[1..semicolon];
        let replacement = match entity {
            "amp" => Some('&'),
            "lt" => Some('<'),
            "gt" => Some('>'),
            "quot" => Some('"'),
            "apos" | "#39" => Some('\''),
            "nbsp" | "#160" => Some(' '),
            _ => decode_numeric_entity(entity),
        };
        if let Some(character) = replacement {
            output.push(character);
            rest = &candidate[semicolon + 1..];
        } else {
            // Unrecognized entity: emit only the ampersand and rescan right
            // after it so a following valid entity (`a & b &lt;`) still decodes.
            output.push('&');
            rest = &rest[ampersand + 1..];
        }
    }
    output.push_str(rest);
    output
}

fn decode_numeric_entity(entity: &str) -> Option<char> {
    let digits = entity.strip_prefix('#')?;
    let code = if let Some(hex) = digits
        .strip_prefix('x')
        .or_else(|| digits.strip_prefix('X'))
    {
        u32::from_str_radix(hex, 16).ok()?
    } else {
        digits.parse::<u32>().ok()?
    };
    let character = char::from_u32(code)?;
    if (character.is_control() && !matches!(character, '\n' | '\r' | '\t'))
        || crate::mcp::is_dangerous_invisible(character)
    {
        return None;
    }
    Some(character)
}

fn normalize_text(input: &str) -> String {
    let mut lines = Vec::new();
    for line in input.lines() {
        let compact = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if compact.is_empty() && (lines.last().is_some_and(String::is_empty) || lines.is_empty()) {
            continue;
        }
        lines.push(compact);
    }
    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

static MD_COMMENT_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?s)<!--.*?-->|<!--.*$").ok());
static MD_PRE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<pre\b[^>]*>(.*?)</pre\s*>").ok());
static MD_CODE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<code\b[^>]*>(.*?)</code\s*>").ok());
static MD_LINK_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r#"(?is)<a\b[^>]*?\s+href\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s"'<>]+))[^>]*>(.*?)</a\s*>"#,
    )
    .ok()
});
static MD_HEADING_OPEN_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<h([1-6])\b[^>]*>").ok());
static MD_HEADING_CLOSE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)</h[1-6]\s*>").ok());
static MD_LIST_OPEN_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)<li\b[^>]*>").ok());
static MD_LIST_CLOSE_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)</li\s*>").ok());
static MD_PARA_RE: LazyLock<Option<Regex>> =
    LazyLock::new(|| Regex::new(r"(?is)</?p\b[^>]*>").ok());
static MD_BREAK_RE: LazyLock<Option<Regex>> = LazyLock::new(|| Regex::new(r"(?is)<br\s*/?>").ok());
static MD_BOUNDARY_RE: LazyLock<Option<Regex>> = LazyLock::new(|| {
    Regex::new(
        r"(?is)</?(?:address|article|aside|blockquote|dd|div|dl|dt|fieldset|figcaption|figure|form|header|hr|main|ol|section|table|tbody|td|tfoot|th|thead|tr|ul)\b[^>]*>",
    )
    .ok()
});

fn html_to_markdown(input: &str) -> HermesResult<String> {
    // Strip NUL bytes first so `\0M<index>\0` placeholders cannot collide with input
    // (`decode_numeric_entity` also rejects NUL), avoiding double-decoding of stashed tokens.
    let without_nul = input.replace('\0', "");
    // Script/style pairs are stripped and <pre>/<code> stashed before comments:
    // a `<!--` inside JS or code would otherwise swallow the rest of the page.
    let without_scripts = replace_pattern(&without_nul, &HTML_SCRIPT_RE, "")?;
    let without_styles = replace_pattern(&without_scripts, &HTML_STYLE_RE, "")?;
    let mut tokens = Vec::new();
    let with_pre = replace_pre_blocks(&without_styles, &mut tokens)?;
    let with_code = replace_code_spans(&with_pre, &mut tokens)?;
    let without_comments = replace_pattern(&with_code, &MD_COMMENT_RE, "")?;
    let without_blocks = strip_markdown_blocks(&without_comments)?;
    let with_links = replace_links(&without_blocks, &mut tokens)?;
    let with_heading_closes = replace_pattern(&with_links, &MD_HEADING_CLOSE_RE, "\n\n")?;
    let with_heading_opens = replace_heading_opens(&with_heading_closes)?;
    let with_list_closes = replace_pattern(&with_heading_opens, &MD_LIST_CLOSE_RE, "")?;
    let with_list_opens = replace_pattern(&with_list_closes, &MD_LIST_OPEN_RE, "\n- ")?;
    let with_paras = replace_pattern(&with_list_opens, &MD_PARA_RE, "\n\n")?;
    let with_breaks = replace_pattern(&with_paras, &MD_BREAK_RE, "\n")?;
    let with_boundaries = replace_pattern(&with_breaks, &MD_BOUNDARY_RE, "\n")?;
    let without_tags = replace_pattern(&with_boundaries, &HTML_TAG_RE, "")?;
    let decoded = decode_and_restore_tokens(&without_tags, &tokens);
    Ok(normalize_markdown_text(&decoded))
}

fn strip_markdown_blocks(input: &str) -> HermesResult<String> {
    let without_noscript = strip_nested_block_spans(input, "noscript");
    let without_svg = strip_nested_block_spans(&without_noscript, "svg");
    let without_aside = strip_nested_block_spans(&without_svg, "aside");
    let without_footer = strip_nested_block_spans(&without_aside, "footer");
    let without_nav = strip_nested_block_spans(&without_footer, "nav");
    replace_pattern(&without_nav, &HTML_UNCLOSED_BLOCK_RE, "")
}

/// Removes every `<tag ...> ... </tag>` span, nested same-name spans included,
/// with a single depth-tracking linear pass per tag so nested blocks cannot
/// leak their outer content and pathological nesting cannot blow up into
/// quadratic rescanning. An open tag with no matching close strips to the end
/// of the input, mirroring the unclosed-block fallback it replaces.
fn strip_nested_block_spans(input: &str, tag: &str) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some((open_at, open)) = find_block_open(rest, tag) {
        output.push_str(&rest[..open_at]);
        match open {
            TagOpenOutcome::Closed { len, self_closing } => {
                if self_closing {
                    // A self-closing tag carries no content and waits for no close.
                    rest = &rest[open_at + len..];
                    continue;
                }
                let content = &rest[open_at + len..];
                match find_block_close(content, tag) {
                    Some(consumed) => {
                        rest = &content[consumed..];
                    }
                    None => {
                        // Unclosed block: the remainder of the document is dropped.
                        rest = "";
                    }
                }
            }
            TagOpenOutcome::Unterminated | TagOpenOutcome::NotAtTag => {
                // `find_block_open` only yields Closed or Unterminated. Fail
                // closed and drop everything from the candidate to EOF.
                rest = "";
                break;
            }
        }
    }
    output.push_str(rest);
    output
}

/// Position and outcome of the next `<tag ...>` candidate for `tag`.
fn find_block_open(input: &str, tag: &str) -> Option<(usize, TagOpenOutcome)> {
    let mut scan = 0_usize;
    while let Some(offset) = input[scan..].find('<') {
        let at = scan + offset;
        match tag_open_len(&input[at..], tag) {
            TagOpenOutcome::NotAtTag => scan = at + 1,
            outcome => return Some((at, outcome)),
        }
    }
    None
}

/// Byte length consumed up to and including the `</tag>` close that matches
/// the already-consumed opening tag, skipping over nested same-name opens.
/// Returns `None` when the open tag is never closed or an inner tag is
/// unterminated, so the caller can drop the outer block without rescanning.
fn find_block_close(content: &str, tag: &str) -> Option<usize> {
    let mut depth = 0_usize;
    let mut scan = 0_usize;
    while let Some(offset) = content[scan..].find('<') {
        let at = scan + offset;
        if let Some(close_len) = tag_close_len(&content[at..], tag) {
            if depth == 0 {
                return Some(at + close_len);
            }
            depth -= 1;
            scan = at + close_len;
        } else {
            match tag_open_len(&content[at..], tag) {
                TagOpenOutcome::Closed { len, self_closing } => {
                    if !self_closing {
                        depth += 1;
                    }
                    scan = at + len;
                }
                TagOpenOutcome::Unterminated => return None,
                TagOpenOutcome::NotAtTag => match any_tag_len(&content[at..]) {
                    TagOpenOutcome::Closed { len, .. } => {
                        // Skip whole other tags so tag-like text inside their
                        // quoted attribute values is never mistaken for a
                        // block boundary.
                        scan = at + len;
                    }
                    TagOpenOutcome::Unterminated => return None,
                    TagOpenOutcome::NotAtTag => scan = at + 1,
                },
            }
        }
    }
    None
}

/// Outcome of inspecting an opening tag at a `<` boundary.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TagOpenOutcome {
    /// The input does not start with the tag sought by the caller.
    NotAtTag,
    /// The tag closes after `len` bytes, optionally self-closing.
    Closed { len: usize, self_closing: bool },
    /// A tag candidate starts here but has no unquoted `>` before EOF.
    Unterminated,
}

/// Attribute parsing state used only to classify a trailing `/>`.
#[derive(Clone, Copy)]
enum AttributeState {
    Space,
    AttrName,
    AfterEq,
    Quoted(u8),
    UnquotedValue,
}

/// Outcome of scanning an opening tag `<tag ...>` at the start of `input`.
/// The tag name must be followed by a non-name byte so `<naval>` never
/// matches a `nav` block. Quoted attribute values may contain `>`, `/`, and
/// tag-like text, none of which terminate the tag. Attribute state ensures a
/// slash before `>` self-closes only when it is not part of an unquoted
/// attribute value. Scanning that reaches EOF without an unquoted `>` returns
/// `Unterminated`.
fn tag_open_len(input: &str, tag: &str) -> TagOpenOutcome {
    let Some(after_lt) = input.strip_prefix('<') else {
        return TagOpenOutcome::NotAtTag;
    };
    if after_lt.len() < tag.len()
        || !after_lt.is_char_boundary(tag.len())
        || !after_lt[..tag.len()].eq_ignore_ascii_case(tag)
    {
        return TagOpenOutcome::NotAtTag;
    }
    let after_name = &after_lt[tag.len()..];
    let Some(boundary) = after_name.chars().next() else {
        return TagOpenOutcome::Unterminated;
    };
    if matches!(
        boundary,
        'a'..='z' | 'A'..='Z' | '0'..='9' | '-' | '_' | ':'
    ) {
        return TagOpenOutcome::NotAtTag;
    }
    let bytes = after_name.as_bytes();
    let mut state = AttributeState::Space;
    let mut index = 0_usize;
    while index < bytes.len() {
        let byte = bytes[index];
        match state {
            AttributeState::Quoted(open_quote) => {
                if byte == open_quote {
                    state = AttributeState::Space;
                }
            }
            AttributeState::Space => match byte {
                b'>' => {
                    let self_closing = index > 0 && bytes[index - 1] == b'/';
                    return TagOpenOutcome::Closed {
                        len: 1 + tag.len() + index + 1,
                        self_closing,
                    };
                }
                b'"' | b'\'' => state = AttributeState::Quoted(byte),
                b'/' => {}
                byte if byte.is_ascii_whitespace() => {}
                _ => state = AttributeState::AttrName,
            },
            AttributeState::AttrName => match byte {
                b'>' => {
                    let self_closing = index > 0 && bytes[index - 1] == b'/';
                    return TagOpenOutcome::Closed {
                        len: 1 + tag.len() + index + 1,
                        self_closing,
                    };
                }
                b'=' => state = AttributeState::AfterEq,
                b'"' | b'\'' => state = AttributeState::Quoted(byte),
                b'/' => {}
                byte if byte.is_ascii_whitespace() => state = AttributeState::Space,
                _ => {}
            },
            AttributeState::AfterEq => match byte {
                b'>' => {
                    return TagOpenOutcome::Closed {
                        len: 1 + tag.len() + index + 1,
                        self_closing: false,
                    };
                }
                b'"' | b'\'' => state = AttributeState::Quoted(byte),
                byte if byte.is_ascii_whitespace() => {}
                _ => state = AttributeState::UnquotedValue,
            },
            AttributeState::UnquotedValue => match byte {
                b'>' => {
                    return TagOpenOutcome::Closed {
                        len: 1 + tag.len() + index + 1,
                        self_closing: false,
                    };
                }
                byte if byte.is_ascii_whitespace() => state = AttributeState::Space,
                _ => {}
            },
        }
        index += 1;
    }
    TagOpenOutcome::Unterminated
}

/// Outcome of scanning any tag `<...>` at the start of `input`.
/// Quoted attribute values may contain `>` and `<tag`-like text without
/// terminating the tag; an unquoted `<` means this is plain text, not a tag.
/// Reaching EOF without an unquoted `>` returns `Unterminated`.
fn any_tag_len(input: &str) -> TagOpenOutcome {
    let Some(after_lt) = input.strip_prefix('<') else {
        return TagOpenOutcome::NotAtTag;
    };
    let bytes = after_lt.as_bytes();
    let mut quote: Option<u8> = None;
    for (index, &byte) in bytes.iter().enumerate() {
        match quote {
            Some(open_quote) if byte == open_quote => quote = None,
            Some(_) => {}
            None => match byte {
                b'>' => {
                    return TagOpenOutcome::Closed {
                        len: index + 2,
                        // Self-closing state is irrelevant when skipping
                        // non-target tags.
                        self_closing: false,
                    };
                }
                b'"' | b'\'' => quote = Some(byte),
                b'<' => return TagOpenOutcome::NotAtTag,
                _ => {}
            },
        }
    }
    TagOpenOutcome::Unterminated
}

/// Byte length of a closing tag `</tag>` (with optional trailing whitespace)
/// at the start of `input`, if any.
fn tag_close_len(input: &str, tag: &str) -> Option<usize> {
    let after_close = input.strip_prefix("</")?;
    if !matches_name_prefix(after_close, tag) {
        return None;
    }
    let after_name = &after_close[tag.len()..];
    let trimmed = after_name.trim_start();
    trimmed.strip_prefix('>')?;
    Some(input.len() - trimmed.len() + 1)
}

/// ASCII case-insensitive check that `input` starts with `tag` as a whole
/// name (followed by at least one more byte on a char boundary).
fn matches_name_prefix(input: &str, tag: &str) -> bool {
    let name_len = tag.len();
    input.len() > name_len
        && input.is_char_boundary(name_len)
        && input[..name_len].eq_ignore_ascii_case(tag)
}

fn stash_markdown_token(tokens: &mut Vec<String>, rendered: String) -> String {
    let index = tokens.len();
    tokens.push(rendered);
    format!("\0M{index}\0")
}

fn decode_and_restore_tokens(input: &str, tokens: &[String]) -> String {
    let mut output = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(start) = rest.find('\0') {
        output.push_str(&decode_html_entities(&rest[..start]));
        let after_nul = &rest[start + 1..];
        if let Some(after_tag) = after_nul.strip_prefix('M')
            && let Some(end) = after_tag.find('\0')
            && let Ok(index) = after_tag[..end].parse::<usize>()
            && let Some(token) = tokens.get(index)
        {
            output.push_str(token);
            rest = &after_tag[end + 1..];
            continue;
        }
        rest = after_nul;
    }
    output.push_str(&decode_html_entities(rest));
    output
}

fn replace_pre_blocks(input: &str, tokens: &mut Vec<String>) -> HermesResult<String> {
    let expression = MD_PRE_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let content = captures.get(1).map_or("", |matched| matched.as_str());
        let decoded = decode_html_entities(&strip_html_tags(content));
        let text = scrub_markdown_block(&decoded);
        let fence = backtick_fence(&text);
        stash_markdown_token(tokens, format!("\n\n{fence}\n{text}\n{fence}\n\n"))
    });
    Ok(replaced.into_owned())
}

fn replace_code_spans(input: &str, tokens: &mut Vec<String>) -> HermesResult<String> {
    let expression = MD_CODE_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let content = captures.get(1).map_or("", |matched| matched.as_str());
        let decoded = decode_html_entities(&strip_html_tags(content));
        let text = scrub_inline_text(&decoded);
        stash_markdown_token(tokens, inline_code_span(&text))
    });
    Ok(replaced.into_owned())
}

fn replace_links(input: &str, tokens: &mut Vec<String>) -> HermesResult<String> {
    let expression = MD_LINK_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let raw_href = captures
            .get(1)
            .or_else(|| captures.get(2))
            .or_else(|| captures.get(3))
            .map_or("", |matched| matched.as_str());
        let raw_label = captures.get(4).map_or("", |matched| matched.as_str());
        let href = decode_html_entities(raw_href);
        let decoded_label = decode_and_restore_tokens(&strip_html_tags(raw_label), tokens);
        let label = scrub_inline_text(&decoded_label);
        // Only http(s) destinations survive; other schemes degrade to bare text.
        let rendered = if let Some(url) = sanitize_result_url(&href) {
            let escaped_url = url.replace(')', "%29");
            if label.is_empty() {
                escaped_url
            } else {
                let escaped_label = label
                    .replace('\\', "\\\\")
                    .replace('[', "\\[")
                    .replace(']', "\\]");
                format!("[{escaped_label}]({escaped_url})")
            }
        } else {
            label
        };
        stash_markdown_token(tokens, rendered)
    });
    Ok(replaced.into_owned())
}

fn replace_heading_opens(input: &str) -> HermesResult<String> {
    let expression = MD_HEADING_OPEN_RE
        .as_ref()
        .ok_or_else(|| HermesError::Tool("invalid HTML cleanup pattern".to_owned()))?;
    let replaced = expression.replace_all(input, |captures: &regex::Captures<'_>| {
        let level = captures.get(1).map_or("1", |matched| matched.as_str());
        let hashes = "#".repeat(level.parse::<usize>().unwrap_or(1).clamp(1, 6));
        format!("\n\n{hashes} ")
    });
    Ok(replaced.into_owned())
}

fn strip_html_tags(input: &str) -> String {
    match HTML_TAG_RE.as_ref() {
        Some(expression) => expression.replace_all(input, "").into_owned(),
        None => input.to_owned(),
    }
}

fn longest_backtick_run(content: &str) -> usize {
    let mut longest_run = 0_usize;
    let mut current_run = 0_usize;
    for character in content.chars() {
        if character == '`' {
            current_run += 1;
            longest_run = longest_run.max(current_run);
        } else {
            current_run = 0;
        }
    }
    longest_run
}

fn backtick_fence(content: &str) -> String {
    "`".repeat(longest_backtick_run(content).max(2) + 1)
}

fn inline_code_span(text: &str) -> String {
    let ticks = "`".repeat(longest_backtick_run(text) + 1);
    if text.starts_with('`') || text.ends_with('`') {
        format!("{ticks} {text} {ticks}")
    } else {
        format!("{ticks}{text}{ticks}")
    }
}

fn fence_backtick_count(trimmed: &str) -> Option<usize> {
    let count = trimmed.bytes().take_while(|byte| *byte == b'`').count();
    (count >= 3).then_some(count)
}

fn scrub_markdown_block(input: &str) -> String {
    let unified_newlines = input.replace("\r\n", "\n").replace('\r', "\n");
    unified_newlines
        .chars()
        .filter(|character| {
            matches!(*character, '\n' | '\t') || is_safe_output_character(*character)
        })
        .collect()
}

fn normalize_markdown_text(input: &str) -> String {
    let scrubbed = scrub_markdown_block(input);
    let mut kept: Vec<&str> = Vec::new();
    let mut open_fence: Option<usize> = None;
    let mut previous_blank = false;
    for line in scrubbed.lines() {
        let trimmed = line.trim_end();
        if let Some(ticks) = fence_backtick_count(trimmed) {
            match open_fence {
                // Open only on a clean fence line: backticks after the fence
                // mean content, never an opener that could lock the fence
                // state open for the rest of the document.
                None if !trimmed[ticks..].contains('`') => open_fence = Some(ticks),
                // A closing fence may be longer than the opening one.
                Some(expected) if ticks >= expected && trimmed.len() == ticks => {
                    open_fence = None;
                }
                _ => {}
            }
            kept.push(trimmed);
            previous_blank = false;
        } else if open_fence.is_some() {
            kept.push(trimmed);
        } else if trimmed.is_empty() {
            if !previous_blank && !kept.is_empty() {
                kept.push(trimmed);
            }
            previous_blank = true;
        } else {
            kept.push(trimmed);
            previous_blank = false;
        }
    }
    let start = kept
        .iter()
        .position(|line| !line.is_empty())
        .unwrap_or(kept.len());
    let end = kept
        .iter()
        .rposition(|line| !line.is_empty())
        .map_or(0, |index| index + 1);
    if start >= end {
        return String::new();
    }
    kept[start..end].join("\n")
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    use axum::extract::State;
    use axum::{Json, Router};

    /// Request line, auth headers, and POST body captured by the offline
    /// search-backend stub server.
    #[derive(Default)]
    struct RecordedSearchRequest {
        uri: String,
        authorization: Option<String>,
        subscription_token: Option<String>,
        api_key_header: Option<String>,
        accept: Option<String>,
        body: String,
    }

    /// Offline stub for every wired search backend: records the incoming request
    /// and answers with a small provider-shaped JSON payload.
    async fn search_backend_stub(
        State(state): State<Arc<Mutex<RecordedSearchRequest>>>,
        uri: axum::http::Uri,
        headers: axum::http::HeaderMap,
        body: String,
    ) -> Json<Value> {
        let mut record = state.lock().unwrap();
        record.uri = uri.to_string();
        record.authorization = headers
            .get("authorization")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.subscription_token = headers
            .get("x-subscription-token")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.api_key_header = headers
            .get("x-api-key")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.accept = headers
            .get("accept")
            .and_then(|value| value.to_str().ok())
            .map(str::to_owned);
        record.body = body;
        let response = match uri.path() {
            "/search" => json!({
                "results": [{"title": "Sear hit", "url": "https://sear.example/one", "content": "sear snippet"}]
            }),
            "/brave" => json!({
                "web": {"results": [{"title": "Brave hit", "url": "https://brave.example/one", "description": "brave snippet"}]}
            }),
            "/tavily" => json!({
                "results": [{"title": "Tavily hit", "url": "https://tavily.example/one", "content": "tavily snippet"}]
            }),
            "/exa" => json!({
                "results": [{"title": "Exa hit", "url": "https://exa.example/one", "text": "exa snippet"}]
            }),
            "/responses" => json!({
                "output": [{
                    "type": "message",
                    "content": [{
                        "type": "output_text",
                        "text": "{\"results\": [{\"title\": \"XA hit\", \"url\": \"https://xai.example/one\", \"description\": \"xai snippet\"}]}"
                    }]
                }]
            }),
            _ => json!({"results": []}),
        };
        Json(response)
    }

    fn test_context(root: &std::path::Path, secrets: SecretScope) -> ToolContext {
        let home = hermes_core::HermesHome::new(root, "default").unwrap();
        let terminal: Arc<dyn hermes_terminal::TerminalBackend> =
            Arc::new(hermes_terminal::LocalTerminal::new(root.to_path_buf()));
        ToolContext {
            call_id: None,
            cancel_rx: None,
            workspace_root: root.to_path_buf(),
            path_policy: hermes_security::PathPolicy::new(root).unwrap(),
            approval: hermes_security::ApprovalEngine::new(hermes_core::ApprovalConfig {
                mode: hermes_core::ApprovalMode::Yolo,
                ..hermes_core::ApprovalConfig::default()
            })
            .unwrap(),
            store: Arc::new(hermes_storage::StateStore::open_in_memory().unwrap()),
            skills: Arc::new(hermes_skills::SkillManager::new(&home, Vec::new())),
            hermes_home: home,
            terminal,
            bg_processes: Arc::new(hermes_terminal::BackgroundProcessRegistry::new(
                root.to_path_buf(),
            )),
            session_id: hermes_core::SessionId::generate(),
            secrets: Arc::new(secrets),
            delegation_depth: 0,
            max_delegation_depth: 2,
            subagent_runner: None,
            secret_prompt_run: hermes_skills::SecretPromptRun::default(),
            secret_capture: None,
        }
    }

    #[test]
    fn binary_download_suffixes_are_refused_before_fetch() {
        for url in [
            "https://hub.example/org/model/resolve/main/model-00001-of-00005.safetensors",
            "https://dl.example/build.tar.gz?token=x",
            "https://dl.example/archive.ZIP#latest",
            "https://dl.example/Tool%20Setup.EXE",
            "https://dl.example/image.iso",
            "https://dl.example/package.whl",
            "https://dl.example/library.dll",
            "https://dl.example/weights.gguf",
        ] {
            assert!(is_binary_download_url(url), "{url}");
            assert_eq!(binary_download_url_note(url), Some(BINARY_DOWNLOAD_NOTE));
        }
        for url in [
            "https://example.zip",
            "https://example.com/paper.pdf",
            "https://example.com/v1.0",
            "https://example.com/?file=a.zip",
            "https://example.com/page#archive.tar.gz",
        ] {
            assert!(!is_binary_download_url(url), "{url}");
        }
        for url in [
            "https://man.archlinux.org/man/ld.so",
            "https://whois.example/domain.so",
            "https://github.com/org/repo/blob/main/weights.bin",
            "https://en.wikipedia.org/wiki/Setup.exe",
            "https://gitlab.com/org/repo/-/blob/main/archive.tar.gz?ref=main",
        ] {
            assert!(!is_binary_download_url(url), "{url}");
            assert_eq!(binary_download_url_note(url), None);
        }
    }

    #[test]
    fn binary_viewer_exemptions_require_recognized_hosts() {
        // A `/blob/` or `/wiki/` path only earns the page exemption on a
        // recognized code or wiki host, including its subdomains.
        for url in [
            "https://github.com/org/repo/blob/main/weights.bin",
            "https://www.github.com/org/repo/blob/main/tool.exe",
            "https://gitlab.com/org/repo/-/blob/main/archive.tar.gz",
            "https://codeberg.org/org/repo/blob/main/disk.iso",
            "https://bitbucket.org/org/repo/blob/main/bundle.zip",
            "https://en.wikipedia.org/wiki/Setup.exe",
            "https://en.m.wikipedia.org/wiki/Archive.zip",
            "https://meta.wikimedia.org/wiki/Archive.zip",
        ] {
            assert!(!is_binary_download_url(url), "{url}");
            assert!(!is_unambiguous_binary_download_url(url), "{url}");
        }
        // An arbitrary domain cannot dodge detection by inserting the viewer
        // markers into its path.
        for url in [
            "https://github.com.evil.example/org/repo/blob/main/weights.bin",
            "https://notgithub.com/org/repo/blob/main/tool.exe",
            "https://evil.example/wiki/Setup.exe",
            "https://wikipedia.org.evil.example/wiki/Archive.zip",
        ] {
            assert!(is_binary_download_url(url), "{url}");
        }
    }

    #[test]
    fn unambiguous_binary_download_urls_are_refused_before_network() {
        // Archives, disk images, installers, and model weights are unambiguous.
        for url in [
            "https://dl.example/build.tar.gz",
            "https://dl.example/archive.zip",
            "https://dl.example/Tool%20Setup.exe",
            "https://dl.example/image.iso",
            "https://dl.example/installer.dmg",
            "https://dl.example/package.msi",
            "https://hub.example/model/resolve/main/weights.safetensors",
            "https://hub.example/model/resolve/main/weights.gguf",
        ] {
            assert!(is_unambiguous_binary_download_url(url), "{url}");
            assert!(is_binary_download_url(url), "{url}");
        }
        // `.bin` is ambiguous: it is a binary download, but it is not refused
        // before the network because it may be served as a readable page.
        assert!(is_binary_download_url("https://api.example/api/data.bin"));
        assert!(!is_unambiguous_binary_download_url(
            "https://api.example/api/data.bin"
        ));
        // Ordinary pages are neither.
        for url in [
            "https://example.com/index.html",
            "https://example.com/paper.pdf",
            "https://example.com/v1.0",
        ] {
            assert!(!is_binary_download_url(url), "{url}");
            assert!(!is_unambiguous_binary_download_url(url), "{url}");
        }
    }

    #[test]
    fn binary_download_content_type_decision_allows_readable_payloads() {
        for media in [
            "text/html",
            "application/json",
            "application/xml",
            "text/plain",
        ] {
            assert_eq!(
                binary_download_response_note("https://api.example/api/data.bin", Some(media)),
                None,
                "{media}"
            );
        }
        for media in [
            "application/octet-stream",
            "application/zip",
            "application/pdf",
            "image/png",
            "video/mp4",
            "audio/mpeg",
        ] {
            assert_eq!(
                binary_download_response_note("https://dl.example/download.zip", Some(media)),
                Some(BINARY_DOWNLOAD_NOTE),
                "{media}"
            );
        }
        assert_eq!(
            binary_download_response_note("https://example.com/paper.pdf", Some("application/pdf")),
            None
        );
    }

    #[tokio::test]
    async fn web_fetch_judges_binary_named_urls_by_tier() {
        use axum::http::header;
        use axum::routing::get;
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();

        // Ambiguous suffix: a `.bin` path serving a readable page still succeeds,
        // because the refusal is decided by Content-Type rather than the name.
        let app = Router::new().route(
            "/api/data.bin",
            get(|| async {
                (
                    [(header::CONTENT_TYPE, "text/html; charset=utf-8")],
                    "<html><body><p>bin page</p></body></html>",
                )
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let html = tool
            .execute(json!({"url": format!("http://{addr}/api/data.bin")}), &ctx)
            .await
            .unwrap();
        assert!(html.metadata["text"].as_str().unwrap().contains("bin page"));

        // Ambiguous suffix: a `.bin` path serving a binary Content-Type is refused
        // after headers arrive, without buffering the oversized body.
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = tcp.local_addr().unwrap();
        let _srv = tokio::spawn(async move {
            let (mut stream, _) = tcp.accept().await.unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            loop {
                line.clear();
                if reader.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" {
                    break;
                }
            }
            let stream = reader.into_inner();
            let headers = "HTTP/1.1 200 OK\r\nContent-Type: application/octet-stream\r\nContent-Length: 1048576\r\n\r\n";
            stream.write_all(headers.as_bytes()).await.unwrap();
            stream.flush().await.unwrap();
            tokio::time::sleep(Duration::from_secs(5)).await;
            let _ = stream.shutdown().await;
        });
        let error = tokio::time::timeout(
            Duration::from_secs(2),
            tool.execute(json!({"url": format!("http://{addr}/api/data.bin")}), &ctx),
        )
        .await
        .unwrap_or_else(|_| panic!("ambiguous binary buffered the response body"))
        .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("binary download"), "{error}");

        // Unambiguous suffix: archive and installer downloads are refused before
        // any network work, so a hostile endpoint cannot stall the turn waiting on
        // response headers. The listener is kept idle: any network attempt hangs.
        for path in ["/archive.zip", "/bundle.tar.gz", "/tool.exe"] {
            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = tcp.local_addr().unwrap();
            let _idle = tcp;
            let error = tokio::time::timeout(
                Duration::from_secs(2),
                tool.execute(json!({"url": format!("http://{addr}{path}")}), &ctx),
            )
            .await
            .unwrap_or_else(|_| panic!("{path} attempted the network for an unambiguous binary"))
            .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{path}: {error}"
            );
            assert!(
                error.to_string().contains("binary download"),
                "{path}: {error}"
            );
        }
    }

    #[test]
    fn sanitized_endpoint_strips_userinfo_query_and_fragment() {
        let url =
            Url::parse("https://user:pass@api.example.com:8443/v1/search?apikey=secret&q=rust#top")
                .unwrap();
        assert_eq!(
            sanitized_endpoint_for_output(&url),
            "https://api.example.com:8443/v1/search"
        );
        let ipv6 = Url::parse("http://[::1]:8080/search?key=xyz").unwrap();
        assert_eq!(
            sanitized_endpoint_for_output(&ipv6),
            "http://[::1]:8080/search"
        );
        let default_port = Url::parse("https://api.example.com:443/search?q=1").unwrap();
        assert_eq!(
            sanitized_endpoint_for_output(&default_port),
            "https://api.example.com/search"
        );
    }

    #[test]
    fn expand_search_endpoint_rejects_authority_placeholders_and_path_traversal() {
        for bad_endpoint in [
            "{query}://api.example.com/search",
            "https://{query}@api.example.com/search",
            "https://{query}.example.com/search",
            "https://api.example.com:{query}/search",
            "https://api.example.com\\{query}",
            "https://api.example.com\\{query}/items",
        ] {
            let err = expand_search_endpoint(bad_endpoint, "rust").unwrap_err();
            assert!(
                matches!(err, HermesError::Validation(_)),
                "{bad_endpoint}: {err}"
            );
        }

        for endpoint in [
            "https://api.example.com/v1/search/{query}/items",
            "https://api.example.com/v1/search/{query}",
            "https://api.example.com/{query}",
        ] {
            for bad_query in ["..", ".", "../x", "a/b", "a\\b"] {
                let err = expand_search_endpoint(endpoint, bad_query).unwrap_err();
                assert!(
                    matches!(err, HermesError::Validation(_)),
                    "{endpoint} with {bad_query:?}: {err}"
                );
            }
        }

        // Valid path queries preserve segment structure and encode dots/spaces.
        let (expanded, has_placeholder) =
            expand_search_endpoint("https://api.example.com/v1/search/{query}/items", "v1.2")
                .unwrap();
        assert!(has_placeholder);
        assert_eq!(expanded, "https://api.example.com/v1/search/v1%2E2/items");
        let (embedded, _) =
            expand_search_endpoint("https://api.example.com/v1/pre-{query}-post", "rust").unwrap();
        assert_eq!(embedded, "https://api.example.com/v1/pre-rust-post");

        // Literal sentinel text in the configured path does not collide with placeholder checks.
        let (literal_sentinel, _) = expand_search_endpoint(
            "https://api.example.com/v1/hermes-query-placeholder/{query}",
            "rust",
        )
        .unwrap();
        assert_eq!(
            literal_sentinel,
            "https://api.example.com/v1/hermes-query-placeholder/rust"
        );

        // Query-string placeholders still allow slashes and dots (form-encoded).
        let (in_query, _) = expand_search_endpoint(
            "https://api.example.com/search?apikey=secret&q={query}",
            "a/b",
        )
        .unwrap();
        assert_eq!(
            in_query,
            "https://api.example.com/search?apikey=secret&q=a%2Fb"
        );
    }

    #[tokio::test]
    async fn web_search_output_strips_query_and_request_error_redacts_url_and_secrets() {
        use axum::{http::StatusCode, routing::get};

        let app = Router::new()
            .route("/search", get(|| async { Json(json!({"results": []})) }))
            .route("/fail", get(|| async { StatusCode::BAD_GATEWAY }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("SEARCH_API_KEY", "synthetic-search-secret-999")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);

        let tool = WebSearchTool::new_allow_private(Some(format!(
            "http://{addr}/search?apikey=synthetic-search-secret-999&q={{query}}#frag"
        )));
        let result = tool.execute(json!({"query": "rust"}), &ctx).await.unwrap();
        assert_eq!(result.metadata["endpoint"], format!("http://{addr}/search"));
        assert!(!result.output.contains("synthetic-search-secret-999"));
        assert!(!result.output.contains("apikey="));
        assert!(!result.output.contains("#frag"));

        let failing_tool = WebSearchTool::new_allow_private(Some(format!(
            "http://{addr}/fail?apikey=synthetic-search-secret-999&q={{query}}"
        )));
        let err = failing_tool
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap_err()
            .to_string();
        assert!(!err.contains("synthetic-search-secret-999"), "{err}");
        assert!(!err.contains("apikey="), "{err}");
        assert!(!err.contains(&format!("http://{addr}/fail")), "{err}");
    }

    #[tokio::test]
    async fn custom_endpoint_payload_text_strips_bidi_and_control_characters() {
        use axum::routing::get;

        let app = Router::new().route(
            "/search",
            get(|| async {
                Json(json!({
                    "results": [{
                        "title": "safe\u{202e}title\u{200b}",
                        "snippet": "line one\nline two\u{7}end"
                    }],
                    "nested": {"deep": "a\u{202d}b\u{1b}c"},
                    "count": 1
                }))
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool =
            WebSearchTool::new_allow_private(Some(format!("http://{addr}/search?q={{query}}")));
        let result = tool.execute(json!({"query": "rust"}), &ctx).await.unwrap();
        let response = &result.metadata["response"];
        assert_eq!(response["results"][0]["title"], "safetitle");
        assert_eq!(response["results"][0]["snippet"], "line one\nline twoend");
        assert_eq!(response["nested"]["deep"], "abc");
        assert_eq!(response["count"], 1);
        for forbidden in ['\u{202e}', '\u{200b}', '\u{202d}', '\u{1b}', '\u{7}'] {
            assert!(!result.output.contains(forbidden), "{forbidden:?}");
        }
    }

    #[tokio::test]
    async fn resolve_and_validate_url_bounded_sanitizes_urls_in_errors() {
        for raw in [
            "http://127.0.0.1/?apikey=supersecret",
            "http://user:superpass@127.0.0.1/?apikey=supersecret",
            "http://[::1/?apikey=supersecret",
        ] {
            let err = resolve_and_validate_url_bounded(raw.to_owned(), false)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Security(_)), "{raw}: {err}");
            let rendered = err.to_string();
            assert!(!rendered.contains("supersecret"), "{raw}: {rendered}");
            assert!(!rendered.contains("superpass"), "{raw}: {rendered}");
            assert!(!rendered.contains("apikey="), "{raw}: {rendered}");
        }

        let empty_dns = sanitize_url_error(
            HermesError::Security(
                "SSRF policy violation: URL 'https://api.example.com/search?apikey=supersecret' resolved to no addresses".to_owned(),
            ),
            "https://api.example.com/search?apikey=supersecret",
            None,
        );
        assert!(matches!(empty_dns, HermesError::Security(_)));
        assert_eq!(
            empty_dns.to_string(),
            "security refusal: SSRF policy violation: URL 'https://api.example.com/search' resolved to no addresses"
        );

        // The `Url`-normalized spelling of the input is replaced as well, and
        // Security, Validation, and Tool variants all have secret values redacted.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("SEARCH_TOKEN", "synthetic-search-secret-999")
            .unwrap();
        let normalized = sanitize_url_error(
            HermesError::Tool(
                "request to 'http://example.com/a?apikey=supersecret' failed".to_owned(),
            ),
            "HTTP://Example.com:80/a?apikey=supersecret",
            None,
        );
        assert_eq!(
            normalized.to_string(),
            "tool error: request to 'http://example.com/a' failed"
        );
        for error in [
            HermesError::Security("leaked synthetic-search-secret-999".to_owned()),
            HermesError::Validation("leaked synthetic-search-secret-999".to_owned()),
            HermesError::Tool("leaked synthetic-search-secret-999".to_owned()),
        ] {
            let rendered = sanitize_url_error(
                error,
                "https://api.example.com/search?q=rust",
                Some(&secrets),
            )
            .to_string();
            assert!(
                !rendered.contains("synthetic-search-secret-999"),
                "{rendered}"
            );
        }
    }

    #[test]
    fn html_numeric_entities_reject_controls_and_dangerous_invisible_scalars() {
        for blocked in ["#0", "#x1b", "#x7f", "#x85", "#x200b", "#x202e", "#xe0001"] {
            assert_eq!(decode_numeric_entity(blocked), None, "{blocked}");
        }
        assert_eq!(decode_numeric_entity("#10"), Some('\n'));
        assert_eq!(decode_numeric_entity("#9"), Some('\t'));
        assert_eq!(decode_numeric_entity("#32"), Some(' '));
        assert_eq!(decode_numeric_entity("#65"), Some('A'));
        let rendered = html_to_text("<p>a&#0;&#x1b;&#x202e;&#65;b</p>").unwrap();
        assert!(!rendered.contains('\0'));
        assert!(!rendered.contains('\x1b'));
        assert!(!rendered.contains('\u{202e}'));
        assert!(rendered.contains("Ab"), "{rendered}");
    }

    #[test]
    fn html_to_text_strips_raw_invisible_and_control_characters() {
        // Raw scalars in the document body never pass through
        // `decode_numeric_entity`, so `html_to_text` must filter the decoded
        // text itself: raw Unicode Tags, bidi RLO, zero-width space, NUL, and
        // ANSI escapes are prompt-injection vectors.
        let poisoned = concat!(
            "<p>keep\u{e0001}\u{e0042}\u{e0070}",
            "\u{202e}bidi",
            "\u{200b}zero",
            "nul\0",
            "esc\x1b[31m",
            "</p>"
        );
        let text = html_to_text(poisoned).unwrap();
        for forbidden in [
            '\u{e0001}',
            '\u{e0042}',
            '\u{e0070}',
            '\u{202e}',
            '\u{200b}',
            '\0',
            '\x1b',
        ] {
            assert!(!text.contains(forbidden), "{forbidden:?} in {text:?}");
        }
        // Benign text between the stripped scalars survives in reading order.
        assert_eq!(text, "keepbidizeronulesc[31m");
    }

    #[tokio::test]
    async fn web_fetch_validates_content_type_and_preserves_json_and_exact_chunked_cap() {
        use axum::{http::header, routing::get};
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        let app = Router::new()
            .route(
                "/bin",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/octet-stream")],
                        vec![0_u8, 1, 2],
                    )
                }),
            )
            .route(
                "/pdf",
                get(|| async { ([(header::CONTENT_TYPE, "application/pdf")], "pdf") }),
            )
            .route(
                "/json",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "application/json; charset=utf-8")],
                        r#"{"html":"<b>hi</b>"}"#,
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();

        for path in ["/bin", "/pdf"] {
            let err = tool
                .execute(json!({"url": format!("http://{addr}{path}")}), &ctx)
                .await
                .unwrap_err();
            assert!(matches!(err, HermesError::Validation(_)), "{path}: {err}");
        }

        let json_res = tool
            .execute(json!({"url": format!("http://{addr}/json")}), &ctx)
            .await
            .unwrap();
        assert_eq!(json_res.metadata["text"], r#"{"html":"<b>hi</b>"}"#);

        // Exact-cap chunked response -> truncated: false; cap + 1 -> truncated: true.
        for (total_len, expect_truncated) in
            [(MAX_WEB_BODY_BYTES, false), (MAX_WEB_BODY_BYTES + 1, true)]
        {
            let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let tcp_addr = tcp.local_addr().unwrap();
            let _srv = tokio::spawn(async move {
                let (mut stream, _) = tcp.accept().await.unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                }
                let stream = reader.into_inner();
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n",
                    )
                    .await
                    .unwrap();
                let payload = vec![b'a'; total_len];
                for part in payload.chunks(65_536) {
                    let header = format!("{:x}\r\n", part.len());
                    if stream.write_all(header.as_bytes()).await.is_err()
                        || stream.write_all(part).await.is_err()
                        || stream.write_all(b"\r\n").await.is_err()
                    {
                        return;
                    }
                }
                let _ = stream.write_all(b"0\r\n\r\n").await;
                let _ = stream.flush().await;
            });
            let response = Client::builder()
                .no_proxy()
                .build()
                .unwrap()
                .get(format!("http://{tcp_addr}/"))
                .send()
                .await
                .unwrap();
            let body = read_bounded_response(response, None).await.unwrap();
            assert_eq!(body.bytes.len(), MAX_WEB_BODY_BYTES);
            assert_eq!(body.truncated, expect_truncated, "total_len={total_len}");
        }
    }

    #[tokio::test]
    async fn read_bounded_response_ignores_content_length_and_trims_split_utf8() {
        use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

        // A Content-Length equal to the cap is not trusted to end the body early:
        // truncation still depends purely on whether more bytes arrive.
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let mut framed = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nContent-Length: {MAX_WEB_BODY_BYTES}\r\nConnection: close\r\n\r\n"
        )
        .into_bytes();
        framed.resize(framed.len() + MAX_WEB_BODY_BYTES, b'a');
        let _srv = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            loop {
                line.clear();
                if reader.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" {
                    break;
                }
            }
            let stream = reader.into_inner();
            let _ = stream.write_all(&framed).await;
            let _ = stream.flush().await;
        });
        let response = Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{addr}/"))
            .send()
            .await
            .unwrap();
        let body = read_bounded_response(response, None).await.unwrap();
        assert_eq!(body.bytes.len(), MAX_WEB_BODY_BYTES);
        assert!(!body.truncated);

        // A multi-byte character split at the cap is trimmed instead of decoding
        // to a spurious replacement character.
        let tcp = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let tcp_addr = tcp.local_addr().unwrap();
        let _split = tokio::spawn(async move {
            let (mut stream, _) = tcp.accept().await.unwrap();
            let mut reader = BufReader::new(&mut stream);
            let mut line = String::new();
            loop {
                line.clear();
                if reader.read_line(&mut line).await.unwrap() == 0 || line == "\r\n" {
                    break;
                }
            }
            let stream = reader.into_inner();
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\nTransfer-Encoding: chunked\r\n\r\n",
                )
                .await
                .unwrap();
            let mut payload = vec![b'a'; MAX_WEB_BODY_BYTES - 2];
            payload.extend_from_slice("\u{1F600}".as_bytes());
            assert_eq!(payload.len(), MAX_WEB_BODY_BYTES + 2);
            for part in payload.chunks(65_536) {
                let header = format!("{:x}\r\n", part.len());
                if stream.write_all(header.as_bytes()).await.is_err()
                    || stream.write_all(part).await.is_err()
                    || stream.write_all(b"\r\n").await.is_err()
                {
                    return;
                }
            }
            let _ = stream.write_all(b"0\r\n\r\n").await;
            let _ = stream.flush().await;
        });
        let response = Client::builder()
            .no_proxy()
            .build()
            .unwrap()
            .get(format!("http://{tcp_addr}/"))
            .send()
            .await
            .unwrap();
        let body = read_bounded_response(response, None).await.unwrap();
        assert!(body.truncated);
        assert_eq!(body.bytes.len(), MAX_WEB_BODY_BYTES - 2);
        let decoded = String::from_utf8_lossy(&body.bytes);
        assert!(!decoded.contains('\u{FFFD}'), "{decoded}");
        assert_eq!(decoded.len(), MAX_WEB_BODY_BYTES - 2);
    }

    #[test]
    fn utf8_complete_prefix_len_trims_only_incomplete_trailing_sequences() {
        assert_eq!(utf8_complete_prefix_len(b""), 0);
        assert_eq!(
            utf8_complete_prefix_len(b"plain ascii"),
            b"plain ascii".len()
        );
        assert_eq!(utf8_complete_prefix_len("h\u{e9}llo".as_bytes()), 6);
        let emoji = "\u{1F600}";
        assert_eq!(emoji.len(), 4);
        assert_eq!(utf8_complete_prefix_len(emoji.as_bytes()), 4);

        // Split multi-byte sequences trim back to the last complete character.
        let split_emoji = &emoji.as_bytes()[..3];
        assert_eq!(utf8_complete_prefix_len(split_emoji), 0);
        let mixed = format!("a{emoji}");
        assert_eq!(
            utf8_complete_prefix_len(&mixed.as_bytes()[..mixed.len() - 1]),
            1
        );
        let split_two_byte = &"\u{e9}".as_bytes()[..1];
        assert_eq!(utf8_complete_prefix_len(split_two_byte), 0);

        // Interior invalid bytes are left in place for lossy decoding.
        let interior_invalid = [b'a', 0xFF, b'b'];
        assert_eq!(utf8_complete_prefix_len(&interior_invalid), 3);
    }

    #[tokio::test]
    async fn run_search_plan_reports_truncation_for_oversized_responses() {
        use axum::routing::get;

        let app = Router::new()
            .route(
                "/truncated",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/plain")],
                        format!("{{\"results\": [\"{}\"]}}", "x".repeat(300_000)),
                    )
                }),
            )
            .route(
                "/not-json",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/plain")],
                        "definitely not json",
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebSearchTool::new_allow_private(None);

        let truncated_plan = SearchPlan {
            provider: SearchProvider::Custom,
            url: format!("http://{addr}/truncated?q=rust"),
            body: None,
        };
        let error = tool
            .run_search_plan(&truncated_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("was truncated at the"), "{rendered}");
        assert!(!rendered.contains("was not valid JSON"), "{rendered}");

        let not_json_plan = SearchPlan {
            provider: SearchProvider::Custom,
            url: format!("http://{addr}/not-json?q=rust"),
            body: None,
        };
        let error = tool
            .run_search_plan(&not_json_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap_err();
        let rendered = error.to_string();
        assert!(rendered.contains("was not valid JSON"), "{rendered}");
        assert!(!rendered.contains("was truncated at the"), "{rendered}");
    }

    #[test]
    fn search_backend_parsers_extract_fields_and_drop_unsafe_entries() {
        let searxng = json!({
            "results": [
                {"title": "Rust", "url": "https://rust-lang.org", "content": "systems language"},
                {"title": "Script", "url": "javascript:alert(1)"},
                {"title": "No URL", "content": "dropped"},
                {"url": "https://no-title.example", "content": "kept without title"},
                {"title": "C\u{202e}tl", "url": "https://rtl.example", "content": "s\u{200b}nippet"}
            ]
        });
        let hits = SearchProvider::SearxNg.parse_results(&searxng, 10).unwrap();
        assert_eq!(hits.len(), 3, "{hits:?}");
        assert_eq!(hits[0].title, "Rust");
        assert_eq!(hits[0].url, "https://rust-lang.org/");
        assert_eq!(hits[0].snippet, "systems language");
        assert_eq!(hits[1].title, "");
        assert_eq!(hits[1].url, "https://no-title.example/");
        assert_eq!(hits[2].title, "Ctl");
        assert_eq!(hits[2].snippet, "snippet");

        let brave = json!({
            "web": {
                "results": [
                    {"title": "B1", "url": "https://b1.example/x?y=1#z", "description": "d1"},
                    {"title": "B2", "url": "https://b2.example", "description": "d2"},
                    {"title": "B3", "url": "https://b3.example", "description": "d3"}
                ]
            }
        });
        let brave_hits = SearchProvider::Brave.parse_results(&brave, 2).unwrap();
        assert_eq!(brave_hits.len(), 2, "{brave_hits:?}");
        assert_eq!(brave_hits[0].url, "https://b1.example/x?y=1");
        assert_eq!(brave_hits[0].snippet, "d1");
        assert_eq!(brave_hits[1].title, "B2");

        let tavily =
            json!({"results": [{"title": "T", "url": "https://t.example", "content": "c"}]});
        let tavily_hits = SearchProvider::Tavily.parse_results(&tavily, 5).unwrap();
        assert_eq!(tavily_hits.len(), 1);
        assert_eq!(tavily_hits[0].snippet, "c");

        let exa = json!({"results": [{"title": "E", "url": "https://e.example", "text": "body"}]});
        let exa_hits = SearchProvider::Exa.parse_results(&exa, 5).unwrap();
        assert_eq!(exa_hits.len(), 1);
        assert_eq!(exa_hits[0].snippet, "body");

        let custom =
            json!({"results": [{"title": "C", "link": "https://c.example", "snippet": "s"}]});
        let custom_hits = SearchProvider::Custom.parse_results(&custom, 5).unwrap();
        assert_eq!(custom_hits.len(), 1);
        assert_eq!(custom_hits[0].url, "https://c.example/");
        assert_eq!(custom_hits[0].snippet, "s");

        let top_level = json!([{"title": "A", "url": "https://a.example", "description": "d"}]);
        let top_hits = SearchProvider::Custom.parse_results(&top_level, 5).unwrap();
        assert_eq!(top_hits.len(), 1);
        assert_eq!(top_hits[0].snippet, "d");
    }

    #[test]
    fn search_backend_parsers_reject_malformed_payloads_and_apply_caps() {
        for (provider, payload) in [
            (SearchProvider::SearxNg, json!({"nope": 1})),
            (SearchProvider::Brave, json!({"results": []})),
            (SearchProvider::Tavily, json!("not an object")),
            (SearchProvider::Exa, json!({})),
            (SearchProvider::Custom, json!({"count": 3})),
        ] {
            let error = provider.parse_results(&payload, 5).unwrap_err();
            assert!(matches!(error, HermesError::Tool(_)), "{error}");
        }

        let credentialed = json!({"results": [{"title": "X", "url": "http://user:pass@evil.example/p", "content": "c"}]});
        let cred_hits = SearchProvider::Tavily
            .parse_results(&credentialed, 5)
            .unwrap();
        assert_eq!(cred_hits.len(), 1);
        assert_eq!(cred_hits[0].url, "http://evil.example/p");

        let long = json!({"results": [{"title": "t".repeat(600), "url": "https://l.example", "content": "c"}]});
        let long_hits = SearchProvider::Tavily.parse_results(&long, 5).unwrap();
        assert_eq!(long_hits[0].title.chars().count(), MAX_RESULT_TITLE_CHARS);

        let oversized = json!({"results": [{"title": "t", "url": format!("https://h.example/{}", "a".repeat(3000)), "content": "c"}]});
        let oversized_hits = SearchProvider::Tavily.parse_results(&oversized, 5).unwrap();
        assert_eq!(oversized_hits.len(), 0);
    }

    #[test]
    fn secret_backend_selection_follows_priority_order() {
        let empty = SecretScope::in_memory();
        assert!(plan_secret_search(&empty, "rust", 5).unwrap().is_none());

        let mut secrets = SecretScope::in_memory();
        secrets.set(SECRET_EXA_API_KEY, "exa-key").unwrap();
        let exa_plan = plan_secret_search(&secrets, "rust", 3).unwrap().unwrap();
        assert_eq!(exa_plan.provider, SearchProvider::Exa);
        assert_eq!(exa_plan.url, EXA_SEARCH_URL);
        let exa_body = exa_plan.body.as_ref().unwrap();
        assert_eq!(exa_body["query"], "rust");
        assert_eq!(exa_body["numResults"], 3);
        assert_eq!(exa_body["contents"]["text"]["maxCharacters"], 500);

        secrets.set(SECRET_TAVILY_API_KEY, "tavily-key").unwrap();
        let tavily_plan = plan_secret_search(&secrets, "rust", 4).unwrap().unwrap();
        assert_eq!(tavily_plan.provider, SearchProvider::Tavily);
        let tavily_body = tavily_plan.body.as_ref().unwrap();
        assert_eq!(tavily_body["api_key"], "tavily-key");
        assert_eq!(tavily_body["max_results"], 4);

        secrets.set(SECRET_BRAVE_API_KEY, "brave-key").unwrap();
        let brave_plan = plan_secret_search(&secrets, "rust lang", 5)
            .unwrap()
            .unwrap();
        assert_eq!(brave_plan.provider, SearchProvider::Brave);
        assert_eq!(
            brave_plan.url,
            format!("{BRAVE_SEARCH_URL}?q=rust+lang&count=5")
        );
        assert!(brave_plan.body.is_none());

        secrets
            .set(SECRET_SEARXNG_URL, "https://searxng.example.invalid")
            .unwrap();
        let searxng_plan = plan_secret_search(&secrets, "rust", 5).unwrap().unwrap();
        assert_eq!(searxng_plan.provider, SearchProvider::SearxNg);
        assert_eq!(
            searxng_plan.url,
            "https://searxng.example.invalid/search?format=json&q=rust&categories=general"
        );

        secrets
            .set(
                SECRET_CUSTOM_ENDPOINT,
                "https://custom.example.invalid/search?q={query}",
            )
            .unwrap();
        let custom_plan = plan_secret_search(&secrets, "rust", 5).unwrap().unwrap();
        assert_eq!(custom_plan.provider, SearchProvider::Custom);
        assert_eq!(
            custom_plan.url,
            "https://custom.example.invalid/search?q=rust"
        );

        let mut unkeyed = SecretScope::in_memory();
        unkeyed.set(SECRET_SEARXNG_URL, "   ").unwrap();
        assert!(plan_secret_search(&unkeyed, "rust", 5).unwrap().is_none());
        unkeyed
            .set(
                SECRET_CUSTOM_ENDPOINT,
                "https://custom.example.invalid/no-placeholder",
            )
            .unwrap();
        let appended = plan_secret_search(&unkeyed, "rust lang", 5)
            .unwrap()
            .unwrap();
        assert_eq!(
            appended.url,
            "https://custom.example.invalid/no-placeholder?q=rust+lang"
        );
    }

    #[test]
    fn empty_search_signal_only_applies_to_empty_successes() {
        let empty = ToolResult {
            output: String::new(),
            is_error: false,
            metadata: json!({"status": "ok", "results": []}),
        };
        let signalled = signal_empty_search(empty).unwrap();
        assert_eq!(signalled.metadata["gather_aborted"], true);
        assert_eq!(
            signalled.metadata["gather_reason"],
            "The search returned no results."
        );
        assert!(
            signalled
                .output
                .contains("no real data was retrieved for this step")
        );

        let hit = ToolResult {
            output: String::new(),
            is_error: false,
            metadata: json!({"status": "ok", "results": [{"title": "real"}]}),
        };
        assert!(
            signal_empty_search(hit.clone())
                .unwrap()
                .metadata
                .get("gather_aborted")
                .is_none()
        );
        let failure = ToolResult {
            output: String::new(),
            is_error: true,
            metadata: json!({"status": "ok", "results": []}),
        };
        assert!(
            signal_empty_search(failure)
                .unwrap()
                .metadata
                .get("gather_aborted")
                .is_none()
        );
        let offline = ToolResult {
            output: String::new(),
            is_error: false,
            metadata: json!({"status": "offline", "results": []}),
        };
        assert!(
            signal_empty_search(offline)
                .unwrap()
                .metadata
                .get("gather_aborted")
                .is_none()
        );
        let configured_empty = ToolResult {
            output: String::new(),
            is_error: false,
            metadata: json!({
                "status": "ok",
                "response": {"success": true, "data": {"web": []}}
            }),
        };
        assert_eq!(
            signal_empty_search(configured_empty).unwrap().metadata["gather_aborted"],
            true
        );
    }

    #[tokio::test]
    async fn configured_endpoint_empty_search_reports_the_gap() {
        use axum::http::StatusCode;
        use axum::routing::get;

        let app = Router::new()
            .route(
                "/empty",
                get(|| async { Json(json!({"success": true, "data": {"web": []}})) }),
            )
            .route(
                "/hit",
                get(|| async {
                    Json(json!({
                        "success": true,
                        "data": {"web": [{"title": "one", "url": "https://example.invalid"}]}
                    }))
                }),
            )
            .route("/fail", get(|| async { StatusCode::BAD_GATEWAY }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());

        let empty =
            WebSearchTool::new_allow_private(Some(format!("http://{addr}/empty?q={{query}}")))
                .execute(json!({"query": "rust"}), &ctx)
                .await
                .unwrap();
        assert_eq!(empty.metadata["gather_aborted"], true);
        assert!(empty.output.contains("gather_instruction"));

        let hit = WebSearchTool::new_allow_private(Some(format!("http://{addr}/hit?q={{query}}")))
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap();
        assert!(hit.metadata.get("gather_aborted").is_none());

        let error =
            WebSearchTool::new_allow_private(Some(format!("http://{addr}/fail?q={{query}}")))
                .execute(json!({"query": "rust"}), &ctx)
                .await
                .unwrap_err();
        assert!(!error.to_string().contains("gather_aborted"));
    }

    #[tokio::test]
    async fn web_search_without_secrets_returns_offline_guidance() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let result = WebSearchTool::new(None)
            .execute(json!({"query": "rust async"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["status"], "offline");
        assert_eq!(result.metadata["results"].as_array().unwrap().len(), 0);
        assert!(
            result.metadata["guidance"]
                .as_str()
                .unwrap()
                .contains("not configured")
        );
    }

    #[tokio::test]
    async fn web_search_validates_limit_argument() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        for bad in [
            json!({"query": "rust", "limit": 0}),
            json!({"query": "rust", "limit": 11}),
            json!({"query": "rust", "limit": "5"}),
            json!({"query": "rust", "limit": 1.5}),
            json!({"query": "rust", "limit": true}),
        ] {
            let error = WebSearchTool::new(None)
                .execute(bad.clone(), &ctx)
                .await
                .unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn web_search_uses_searxng_from_secrets_and_sends_api_key() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/search", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(SECRET_SEARXNG_URL, format!("http://{addr}"))
            .unwrap();
        secrets
            .set(SECRET_SEARXNG_API_KEY, "synthetic-searxng-key-777")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);

        let result = WebSearchTool::new_allow_private(None)
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["status"], "ok");
        assert_eq!(result.metadata["provider"], "searxng");
        assert_eq!(result.metadata["result_count"], 1);
        assert_eq!(result.metadata["results"][0]["title"], "Sear hit");
        assert_eq!(
            result.metadata["results"][0]["url"],
            "https://sear.example/one"
        );
        assert_eq!(result.metadata["results"][0]["snippet"], "sear snippet");
        assert_eq!(result.metadata["endpoint"], format!("http://{addr}/search"));
        assert!(!result.output.contains("synthetic-searxng-key-777"));
        let record = recorded.lock().unwrap();
        assert_eq!(record.uri, "/search?format=json&q=rust&categories=general");
        assert_eq!(
            record.api_key_header.as_deref(),
            Some("synthetic-searxng-key-777")
        );
    }

    #[tokio::test]
    async fn web_search_uses_custom_endpoint_and_bearer_key_from_secrets() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/search", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(
                SECRET_CUSTOM_ENDPOINT,
                format!("http://{addr}/search?q={{query}}&token=secret-token-value"),
            )
            .unwrap();
        secrets
            .set(SECRET_CUSTOM_API_KEY, "synthetic-custom-key-123")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);

        let result = WebSearchTool::new_allow_private(None)
            .execute(json!({"query": "hermes"}), &ctx)
            .await
            .unwrap();
        assert_eq!(result.metadata["status"], "ok");
        assert_eq!(result.metadata["provider"], "custom");
        assert_eq!(result.metadata["results"][0]["title"], "Sear hit");
        assert_eq!(result.metadata["endpoint"], format!("http://{addr}/search"));
        assert!(!result.output.contains("secret-token-value"));
        assert!(!result.output.contains("synthetic-custom-key-123"));
        let record = recorded.lock().unwrap();
        assert_eq!(record.uri, "/search?q=hermes&token=secret-token-value");
        assert_eq!(
            record.authorization.as_deref(),
            Some("Bearer synthetic-custom-key-123")
        );
    }

    #[tokio::test]
    async fn web_search_executes_brave_tavily_and_exa_plans_against_local_mocks() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/brave", axum::routing::any(search_backend_stub))
            .route("/tavily", axum::routing::any(search_backend_stub))
            .route("/exa", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(SECRET_BRAVE_API_KEY, "synthetic-brave-key-555")
            .unwrap();
        secrets
            .set(SECRET_TAVILY_API_KEY, "synthetic-tavily-key-666")
            .unwrap();
        secrets
            .set(SECRET_EXA_API_KEY, "synthetic-exa-key-888")
            .unwrap();
        let ctx = test_context(dir.path(), secrets);
        let tool = WebSearchTool::new_allow_private(None);

        let brave_plan = SearchPlan {
            provider: SearchProvider::Brave,
            url: format!("http://{addr}/brave?q=rust&count=5"),
            body: None,
        };
        let brave = tool
            .run_search_plan(&brave_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap();
        assert_eq!(brave.metadata["provider"], "brave");
        assert_eq!(brave.metadata["results"][0]["title"], "Brave hit");
        assert_eq!(brave.metadata["results"][0]["snippet"], "brave snippet");
        assert!(!brave.output.contains("synthetic-brave-key-555"));
        {
            let record = recorded.lock().unwrap();
            assert_eq!(
                record.subscription_token.as_deref(),
                Some("synthetic-brave-key-555")
            );
            assert_eq!(record.accept.as_deref(), Some("application/json"));
        }

        let tavily_plan = SearchPlan {
            provider: SearchProvider::Tavily,
            url: format!("http://{addr}/tavily"),
            body: Some(json!({
                "api_key": "synthetic-tavily-key-666",
                "query": "rust",
                "max_results": 5
            })),
        };
        let tavily = tool
            .run_search_plan(&tavily_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap();
        assert_eq!(tavily.metadata["provider"], "tavily");
        assert_eq!(tavily.metadata["results"][0]["snippet"], "tavily snippet");
        assert!(!tavily.output.contains("synthetic-tavily-key-666"));
        {
            let record = recorded.lock().unwrap();
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["api_key"], "synthetic-tavily-key-666");
            assert_eq!(sent["query"], "rust");
            assert_eq!(sent["max_results"], 5);
        }

        let exa_plan = SearchPlan {
            provider: SearchProvider::Exa,
            url: format!("http://{addr}/exa"),
            body: Some(json!({
                "query": "rust",
                "numResults": 5,
                "contents": {"text": {"maxCharacters": 500}}
            })),
        };
        let exa = tool
            .run_search_plan(&exa_plan, "rust", 5, ctx.secrets.as_ref())
            .await
            .unwrap();
        assert_eq!(exa.metadata["provider"], "exa");
        assert_eq!(exa.metadata["results"][0]["snippet"], "exa snippet");
        assert!(!exa.output.contains("synthetic-exa-key-888"));
        {
            let record = recorded.lock().unwrap();
            assert_eq!(
                record.api_key_header.as_deref(),
                Some("synthetic-exa-key-888")
            );
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["numResults"], 5);
            assert_eq!(sent["contents"]["text"]["maxCharacters"], 500);
        }
    }

    #[tokio::test]
    async fn web_search_uses_xai_default_and_preserves_saved_model_override() {
        let recorded = Arc::new(Mutex::new(RecordedSearchRequest::default()));
        let app = Router::new()
            .route("/responses", axum::routing::any(search_backend_stub))
            .with_state(Arc::clone(&recorded));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(SECRET_XAI_API_KEY, "aaaaaaaaaa")
            .unwrap();
        secrets
            .set(SECRET_XAI_BASE_URL, format!("http://{addr}"))
            .unwrap();
        let ctx = test_context(dir.path(), secrets);
        let tool = WebSearchTool::new_allow_private(None);

        let default_result = tool
            .execute(json!({"query": "default model"}), &ctx)
            .await
            .unwrap();
        assert_eq!(default_result.metadata["provider"], "xai");
        assert_eq!(default_result.metadata["results"][0]["title"], "XA hit");
        assert_eq!(
            default_result.metadata["results"][0]["url"],
            "https://xai.example/one"
        );
        assert_eq!(
            default_result.metadata["results"][0]["snippet"],
            "xai snippet"
        );
        assert!(!default_result.output.contains("aaaaaaaaaa"));
        {
            let record = recorded.lock().unwrap();
            assert_eq!(record.uri, "/responses");
            assert_eq!(
                record.authorization.as_deref(),
                Some("Bearer aaaaaaaaaa")
            );
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["model"], DEFAULT_XAI_SEARCH_MODEL);
            assert_eq!(sent["tools"][0]["type"], "web_search");
        }

        std::fs::write(
            ctx.hermes_home.config_file(),
            "web:\n  xai:\n    model: grok-4.3\n",
        )
        .unwrap();
        let saved_result = tool
            .execute(json!({"query": "saved model"}), &ctx)
            .await
            .unwrap();
        assert_eq!(saved_result.metadata["provider"], "xai");
        {
            let record = recorded.lock().unwrap();
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["model"], "grok-4.3");
        }

        let mut env_secrets = SecretScope::in_memory();
        env_secrets
            .set(SECRET_XAI_API_KEY, "aaaaaaaaaa")
            .unwrap();
        env_secrets
            .set(SECRET_XAI_BASE_URL, format!("http://{addr}"))
            .unwrap();
        env_secrets.set("XAI_WEB_SEARCH_MODEL", "grok-4.5").unwrap();
        let env_ctx = test_context(dir.path(), env_secrets);
        let env_result = tool
            .execute(json!({"query": "env model"}), &env_ctx)
            .await
            .unwrap();
        assert_eq!(env_result.metadata["provider"], "xai");
        {
            let record = recorded.lock().unwrap();
            let sent: Value = serde_json::from_str(&record.body).unwrap();
            assert_eq!(sent["model"], "grok-4.5");
        }
    }

    #[tokio::test]
    async fn web_fetch_validates_url_urls_and_format_arguments() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();
        for bad in [
            json!({}),
            json!({"url": "http://a.example", "urls": ["http://b.example"]}),
            json!({"url": "   "}),
            json!({"urls": []}),
            json!({"urls": ["http://a.example", "http://b.example", "http://c.example", "http://d.example", "http://e.example", "http://f.example"]}),
            json!({"urls": "http://a.example"}),
            json!({"urls": [42]}),
            json!({"urls": ["   "]}),
            json!({"url": "http://a.example", "format": "html"}),
            json!({"url": "http://a.example", "format": 7}),
        ] {
            let error = tool.execute(bad.clone(), &ctx).await.unwrap_err();
            assert!(
                matches!(error, HermesError::Validation(_)),
                "{bad}: {error}"
            );
        }
    }

    #[tokio::test]
    async fn web_fetch_batch_isolates_failures_and_shares_output_budget() {
        use axum::response::Html;
        use axum::routing::get;

        let app = Router::new()
            .route(
                "/page",
                get(|| async { Html("<html><body><p>hello batch</p></body></html>") }),
            )
            .route(
                "/big",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/plain")],
                        "x".repeat(300_000),
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();

        // One blocked URL reports ok:false without aborting the valid one.
        let mixed = tool
            .execute(
                json!({"urls": [format!("http://{addr}/page"), "ftp://blocked.example/file"]}),
                &ctx,
            )
            .await
            .unwrap();
        let parsed: Value = serde_json::from_str(&mixed.output).unwrap();
        let entries = parsed["results"].as_array().unwrap();
        assert_eq!(entries.len(), 2);
        assert_eq!(entries[0]["ok"], true);
        assert_eq!(entries[0]["status"], 200);
        assert!(entries[0]["text"].as_str().unwrap().contains("hello batch"));
        assert_eq!(entries[1]["ok"], false);
        let failure = entries[1]["error"].as_str().unwrap();
        assert!(failure.contains("scheme"), "{failure}");
        assert!(!failure.contains("blocked.example/file"), "{failure}");

        // Two oversized pages share one output budget; the serialized JSON envelope
        // stays within MAX_WEB_BODY_BYTES after shrinking the longest entry.
        let capped = tool
            .execute(
                json!({"urls": [format!("http://{addr}/big"), format!("http://{addr}/big")]}),
                &ctx,
            )
            .await
            .unwrap();
        let parsed_cap: Value = serde_json::from_str(&capped.output).unwrap();
        let capped_entries = parsed_cap["results"].as_array().unwrap();
        assert_eq!(capped_entries.len(), 2);
        let mut total_text_bytes = 0_usize;
        for entry in capped_entries {
            assert_eq!(entry["ok"], true);
            let len = entry["text"].as_str().unwrap().len();
            assert!(len > 0 && len <= MAX_WEB_BODY_BYTES / 2, "len={len}");
            total_text_bytes += len;
            assert_eq!(entry["truncated"], true);
        }
        assert!(total_text_bytes < MAX_WEB_BODY_BYTES);
        assert!(capped.output.len() <= MAX_WEB_BODY_BYTES);
    }

    #[tokio::test]
    async fn web_fetch_markdown_mode_strips_noise_and_preserves_structure() {
        use axum::response::Html;
        use axum::routing::get;

        let page = concat!(
            "<html><head><style>hidden-css</style><script>hidden-js</script></head><body>",
            "<nav>nav-noise</nav><footer>footer-noise</footer><aside>aside-noise</aside>",
            "<noscript>noscript-noise</noscript><svg>svg-noise</svg>",
            "<h1>Main Title</h1><h3>Sub Title</h3>",
            "<p>Intro <a href=\"https://example.com/docs\">docs</a> and <a href=\"javascript:alert(1)\">evil</a> links.</p>",
            "<ul><li>alpha</li><li>beta</li></ul>",
            "<pre>line1 &lt;b&gt; line2</pre>",
            "<p>tail <code>x &amp; y</code> done</p>",
            "</body></html>"
        );
        let app = Router::new().route("/doc", get(move || async move { Html(page) }));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let value: Value = serde_json::from_str(
            &WebFetchTool::new_allow_private()
                .execute(
                    json!({"url": format!("http://{addr}/doc"), "format": "markdown"}),
                    &ctx,
                )
                .await
                .unwrap()
                .output,
        )
        .unwrap();
        let text = value["text"].as_str().unwrap();
        assert!(text.contains("# Main Title"), "{text}");
        assert!(text.contains("### Sub Title"), "{text}");
        assert!(text.contains("[docs](https://example.com/docs)"), "{text}");
        assert!(text.contains("evil"), "{text}");
        assert!(!text.contains("javascript:"), "{text}");
        assert!(text.contains("- alpha"), "{text}");
        assert!(text.contains("- beta"), "{text}");
        assert!(text.contains("```\nline1 <b> line2\n```"), "{text}");
        assert!(text.contains("`x & y`"), "{text}");
        for noise in [
            "hidden-css",
            "hidden-js",
            "nav-noise",
            "footer-noise",
            "aside-noise",
            "noscript-noise",
            "svg-noise",
        ] {
            assert!(!text.contains(noise), "{noise} leaked: {text}");
        }
        // Single-URL response schema is unchanged in markdown mode.
        assert_eq!(value["status"], 200);
        assert!(
            value["content_type"]
                .as_str()
                .unwrap()
                .starts_with("text/html")
        );
        assert_eq!(value["truncated"], false);
    }

    #[test]
    fn html_to_markdown_escapes_labels_and_neutralizes_unsafe_links() {
        let markdown = html_to_markdown(concat!(
            "<h2>Re\u{202e}port</h2>",
            "<p><a href=\"https://example.com/a(b)\">ta]ble [x</a> ",
            "<a href=\"ftp://host/file\">file</a></p>",
            "<pre>code `with` ticks</pre>",
            "<p>line\u{2028}sep</p>"
        ))
        .unwrap();
        assert!(markdown.contains("## Report"), "{markdown}");
        assert!(
            markdown.contains("[ta\\]ble \\[x](https://example.com/a(b%29)"),
            "{markdown}"
        );
        assert!(markdown.contains("file"), "{markdown}");
        assert!(!markdown.contains("ftp://"), "{markdown}");
        assert_eq!(markdown.matches("```").count(), 2, "{markdown}");
        assert!(markdown.contains("code `with` ticks"), "{markdown}");
        assert!(!markdown.contains('\u{202e}'), "{markdown}");
        assert!(!markdown.contains('\u{2028}'), "{markdown}");
    }

    #[test]
    fn bounded_batch_output_handles_multibyte_utf8_without_looping() {
        let mut tiny = vec![json!({"ok": true, "text": "é", "truncated": false})];
        assert!(shrink_longest_batch_text(&mut tiny));
        assert_eq!(tiny[0]["text"].as_str().unwrap().len(), 0);
        assert!(!shrink_longest_batch_text(&mut tiny));

        let entries = vec![
            json!({"ok": true, "text": "é".repeat(MAX_WEB_BODY_BYTES), "truncated": false}),
            json!({"ok": true, "text": "😀".repeat(MAX_WEB_BODY_BYTES), "truncated": false}),
        ];
        let result = bounded_batch_output(entries).unwrap();
        assert!(result.output.len() <= MAX_WEB_BODY_BYTES);
        let parsed: Value = serde_json::from_str(&result.output).unwrap();
        for entry in parsed["results"].as_array().unwrap() {
            assert_eq!(entry["truncated"], true);
        }
    }

    #[test]
    fn html_to_markdown_blocks_cross_tag_leaks_and_entity_breakouts() {
        let cross_tag =
            html_to_markdown("<script>a<nav>b</nav>LEAKED</script><p>safe</p>").unwrap();
        assert!(!cross_tag.contains("LEAKED"), "{cross_tag}");
        assert!(cross_tag.contains("safe"), "{cross_tag}");

        let unclosed_comment = html_to_markdown("<p>before</p><!-- unclosed secret").unwrap();
        assert!(!unclosed_comment.contains("secret"), "{unclosed_comment}");
        assert!(unclosed_comment.contains("before"), "{unclosed_comment}");

        let pre =
            html_to_markdown("<pre>&#96;&#96;&#96;\n\n\ninjected\n&#96;&#96;&#96;</pre>").unwrap();
        assert_eq!(pre, "````\n```\n\n\ninjected\n```\n````");

        let link =
            html_to_markdown("<a href=\"https://ok.example\">x&#93;(javascript:alert(1))</a>")
                .unwrap();
        assert_eq!(link, "[x\\](javascript:alert(1))](https://ok.example/)");

        let encoded_js =
            html_to_markdown("<a href=\"&#106;avascript:alert(1)\">no-js</a>").unwrap();
        assert_eq!(encoded_js, "no-js");

        let data_href =
            html_to_markdown("<a data-href=\"https://evil.example\">no link</a>").unwrap();
        assert_eq!(data_href, "no link");

        let inline_code = html_to_markdown("<code>a `b` c</code>").unwrap();
        assert_eq!(inline_code, "``a `b` c``");

        let edge_code = html_to_markdown("<code>&#96;edge&#96;</code>").unwrap();
        assert_eq!(edge_code, "`` `edge` ``");

        let nested_code =
            html_to_markdown("<a href=\"https://ok.example/p\">see <code>x &amp; y</code></a>")
                .unwrap();
        assert_eq!(nested_code, "[see `x & y`](https://ok.example/p)");

        let literal_tag = html_to_markdown("<p>&lt;script&gt;literal&lt;/script&gt;</p>").unwrap();
        assert_eq!(literal_tag, "<script>literal</script>");

        let no_double_decode = html_to_markdown("<pre>&amp;amp;</pre>").unwrap();
        assert_eq!(no_double_decode, "```\n&amp;\n```");

        let many_amps = "&".repeat(4096);
        assert_eq!(decode_html_entities(&many_amps), many_amps);
    }

    #[test]
    fn searxng_plan_and_cleartext_api_key_validation() {
        assert_eq!(
            build_searxng_plan("https://searx.example/sub/", "rust lang")
                .unwrap()
                .url,
            "https://searx.example/sub/search?format=json&q=rust+lang&categories=general"
        );
        assert_eq!(
            build_searxng_plan("https://searx.example/search", "rust")
                .unwrap()
                .url,
            "https://searx.example/search?format=json&q=rust&categories=general"
        );
        assert_eq!(
            build_searxng_plan("https://searx.example/search/", "rust")
                .unwrap()
                .url,
            "https://searx.example/search?format=json&q=rust&categories=general"
        );
        for bad in [
            "data:text/plain,hi",
            "https://searx.example?x=1",
            "https://searx.example#frag",
        ] {
            assert!(
                matches!(
                    build_searxng_plan(bad, "rust"),
                    Err(HermesError::Validation(_))
                ),
                "expected validation error for {bad}"
            );
        }

        let mut custom_http = SecretScope::in_memory();
        custom_http
            .set(SECRET_CUSTOM_ENDPOINT, "http://search.example/s?q={query}")
            .unwrap();
        assert!(
            plan_secret_search(&custom_http, "rust", 5)
                .unwrap()
                .is_some()
        );
        custom_http
            .set(SECRET_CUSTOM_API_KEY, "cleartext-secret")
            .unwrap();
        assert!(matches!(
            plan_secret_search(&custom_http, "rust", 5),
            Err(HermesError::Validation(_))
        ));

        let mut searx_http = SecretScope::in_memory();
        searx_http
            .set(SECRET_SEARXNG_URL, "http://searx.example")
            .unwrap();
        searx_http
            .set(SECRET_SEARXNG_API_KEY, "cleartext-secret")
            .unwrap();
        assert!(matches!(
            plan_secret_search(&searx_http, "rust", 5),
            Err(HermesError::Validation(_))
        ));

        for loopback in [
            "http://localhost:8080",
            "http://127.0.0.1:8080",
            "http://[::1]:8080",
        ] {
            let mut local = SecretScope::in_memory();
            local.set(SECRET_SEARXNG_URL, loopback).unwrap();
            local.set(SECRET_SEARXNG_API_KEY, "local-secret").unwrap();
            assert!(
                plan_secret_search(&local, "rust", 5).unwrap().is_some(),
                "loopback {loopback} should be allowed"
            );
        }
    }

    #[tokio::test]
    async fn web_fetch_batch_redacts_failure_url_credentials() {
        let credential_url = concat!("https://user", ":", "pass@", "127.0.0.1/private");
        let clean_url = "ftp://batch.example/a%2fb?mode=raw";
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let result = WebFetchTool::new()
            .execute(json!({"urls": [credential_url, clean_url]}), &ctx)
            .await
            .unwrap();
        let metadata = serde_json::to_string(&result.metadata).unwrap();
        for rendered in [&result.output, &metadata] {
            assert!(!rendered.contains(concat!(":", "pass", "@")), "{rendered}");
        }
        assert_eq!(
            result.metadata["results"][0]["url"],
            "https://127.0.0.1/private"
        );
        assert_eq!(result.metadata["results"][1]["url"], clean_url);
        assert_eq!(redact_url_userinfo_for_output(clean_url), clean_url);

        let malformed = concat!("https://user", ":", "pass@", "[::1/private");
        assert!(!redact_url_userinfo_for_output(malformed).contains("pass"));
        let ambiguous = concat!("https://user", ":", "pass@");
        assert_eq!(
            redact_url_userinfo_for_output(ambiguous),
            "https://[REDACTED_URL]"
        );
    }

    #[test]
    fn redact_url_userinfo_for_output_rejects_malformed_scheme() {
        assert_eq!(
            redact_url_userinfo_for_output("bad scheme:supersecret@://example.invalid/p"),
            "[REDACTED_URL]"
        );
    }

    #[test]
    fn redact_url_userinfo_for_output_redacts_opaque_urls_and_credential_queries() {
        // Opaque (cannot-be-a-base) and hostless URLs never render their payload.
        for opaque in [
            "mailto:user:secret@example.com",
            "data:text/plain,user:secret@example.com",
            "user:secret@example.invalid",
        ] {
            assert_eq!(redact_url_userinfo_for_output(opaque), "[REDACTED_URL]");
        }

        // Credential query pairs are dropped; ordinary pairs and empty values survive.
        assert_eq!(
            redact_url_userinfo_for_output(
                "https://api.example.com/v1/search?apikey=supersecret&q=rust&mode=raw"
            ),
            "https://api.example.com/v1/search?q=rust&mode=raw"
        );
        assert_eq!(
            redact_url_userinfo_for_output("https://api.example.com/v1/search?password=hunter2"),
            "https://api.example.com/v1/search"
        );
        assert_eq!(
            redact_url_userinfo_for_output("https://api.example.com/v1/search?token=&q=rust"),
            "https://api.example.com/v1/search?token=&q=rust"
        );

        // Userinfo, credential query, and fragment stripping combine cleanly.
        assert_eq!(
            redact_url_userinfo_for_output(
                "https://user:pass@api.example.com:8443/v1/search?x-api-key=abc&q=rust#top"
            ),
            "https://api.example.com:8443/v1/search?q=rust"
        );

        // Unparsable fallback URLs also drop credential query pairs.
        assert_eq!(
            redact_url_userinfo_for_output(
                "https://user:secret@ho st/p?api_key=supersecret&q=rust"
            ),
            "https://ho st/p?q=rust"
        );
        assert_eq!(
            redact_url_userinfo_for_output("https://ho st/p?app_key=abc#frag"),
            "https://ho st/p#frag"
        );
    }

    #[tokio::test]
    async fn web_fetch_batch_redacts_secret_values_in_failure_errors() {
        let dir = tempfile::tempdir().unwrap();
        let mut secrets = SecretScope::in_memory();
        secrets.set("FAILED_HOST_WORD", "loopback").unwrap();
        let ctx = test_context(dir.path(), secrets);
        // 127.0.0.1 is refused by SSRF before any DNS or connection attempt.
        let result = WebFetchTool::new()
            .execute(json!({"urls": ["http://127.0.0.1:9/private"]}), &ctx)
            .await
            .unwrap();
        let metadata = serde_json::to_string(&result.metadata).unwrap();
        for rendered in [&result.output, &metadata] {
            assert!(!rendered.contains("loopback"), "{rendered}");
        }
        assert_eq!(result.metadata["results"][0]["ok"], false);
        assert_eq!(
            result.metadata["results"][0]["url"],
            "http://127.0.0.1:9/private"
        );
    }

    #[tokio::test]
    async fn configured_endpoint_rejects_cleartext_query_credentials() {
        let secrets = SecretScope::in_memory();
        for key in [
            "key",
            "API_KEY",
            "ApiKey",
            "api-key",
            "x-api-key",
            "X-Api-Key",
            "bearer",
            "TOKEN",
            "access_token",
            "auth_token",
            "password",
            "PASSWORD",
            "client_secret",
            "app_key",
            "Auth",
            "secret",
            "subscription-key",
        ] {
            let endpoint = format!("http://search.example.invalid/search?{key}=credential-value");
            let url = Url::parse(&endpoint).unwrap();
            assert!(
                matches!(
                    reject_cleartext_url_credentials(&url, None),
                    Err(HermesError::Validation(_))
                ),
                "cleartext query key {key} should be refused"
            );
        }
        for allowed in [
            "https://search.example.invalid/search?token=credential-value",
            "http://localhost:8080/search?token=credential-value",
            "http://127.0.0.1:8080/search?token=credential-value",
            "http://[::1]:8080/search?token=credential-value",
            "http://search.example.invalid/search?token=&q=rust",
            "http://search.example.invalid/search?q=credential-value",
        ] {
            let url = Url::parse(allowed).unwrap();
            assert!(
                reject_cleartext_url_credentials(&url, None).is_ok(),
                "allowed endpoint {allowed} should not be refused"
            );
        }
        // Loopback allowance survives a resolved address check, and cleartext
        // userinfo is refused just like query credentials.
        let local = Url::parse("http://localhost:8080/search?token=credential-value").unwrap();
        let loopback = [SocketAddr::from(([127, 0, 0, 1], 8080))];
        assert!(reject_cleartext_url_credentials(&local, Some(&loopback)).is_ok());
        let userinfo = Url::parse("http://user:secret@search.example.invalid/search").unwrap();
        assert!(matches!(
            reject_cleartext_url_credentials(&userinfo, None),
            Err(HermesError::Validation(_))
        ));
        let https_userinfo =
            Url::parse("https://user:secret@search.example.invalid/search").unwrap();
        assert!(reject_cleartext_url_credentials(&https_userinfo, None).is_ok());

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), secrets);
        let tool = WebSearchTool::new(Some(
            "http://search.example.invalid/search?API-KEY=credential-value".to_owned(),
        ));
        let error = tool
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
    }

    #[tokio::test]
    async fn configured_endpoint_http_without_url_credentials_ignores_api_key_secret() {
        // The configured-endpoint path never applies `SECRET_CUSTOM_API_KEY`,
        // so an HTTP endpoint without URL credentials must not be refused merely
        // because that secret is present in the scope; it fails later at SSRF.
        let mut secrets = SecretScope::in_memory();
        secrets
            .set(SECRET_CUSTOM_API_KEY, "synthetic-custom-key-123")
            .unwrap();
        let plain = Url::parse("http://search.example.invalid/search?q=rust").unwrap();
        assert!(reject_cleartext_url_credentials(&plain, None).is_ok());
        assert!(matches!(
            reject_cleartext_api_key(SearchProvider::Custom, &plain, None, &secrets),
            Err(HermesError::Validation(_))
        ));

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), secrets);
        let tool = WebSearchTool::new(Some("http://203.0.113.10/search?q={query}".to_owned()));
        let error = tool
            .execute(json!({"query": "rust"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(error, HermesError::Security(_)), "{error}");
    }

    #[test]
    fn cleartext_api_key_guard_requires_loopback_pinned_addresses() {
        let secrets = SecretScope::in_memory();
        let url = Url::parse("http://localhost:8080/search?token=credential-value").unwrap();

        // A `localhost` host that resolves to a non-loopback address is refused.
        let public = [SocketAddr::from(([203, 0, 113, 10], 8080))];
        assert!(matches!(
            reject_cleartext_api_key(SearchProvider::Custom, &url, Some(&public), &secrets),
            Err(HermesError::Validation(_))
        ));
        assert!(matches!(
            reject_cleartext_url_credentials(&url, Some(&public)),
            Err(HermesError::Validation(_))
        ));

        // Resolved loopback addresses are still allowed, as is the pre-resolution
        // host check before any address is known.
        let loopback = [
            SocketAddr::from(([127, 0, 0, 1], 8080)),
            SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], 8080)),
        ];
        assert!(
            reject_cleartext_api_key(SearchProvider::Custom, &url, Some(&loopback), &secrets)
                .is_ok()
        );
        assert!(reject_cleartext_url_credentials(&url, Some(&loopback)).is_ok());
        assert!(reject_cleartext_api_key(SearchProvider::Custom, &url, None, &secrets).is_ok());

        // An empty resolution is treated as non-loopback.
        assert!(matches!(
            reject_cleartext_api_key(SearchProvider::Custom, &url, Some(&[]), &secrets),
            Err(HermesError::Validation(_))
        ));
    }

    #[test]
    fn url_query_has_credential_covers_expanded_key_set() {
        for key in CREDENTIAL_QUERY_KEYS {
            let url = Url::parse(&format!(
                "https://api.example.com/search?{key}=credential-value"
            ))
            .unwrap();
            assert!(url_query_has_credential(&url), "{key}");
            let upper = Url::parse(&format!(
                "https://api.example.com/search?{}=credential-value",
                key.to_uppercase()
            ))
            .unwrap();
            assert!(url_query_has_credential(&upper), "{key}");
        }
        for benign in [
            "q",
            "query",
            "count",
            "format",
            "categories",
            "mode",
            "page",
        ] {
            let url =
                Url::parse(&format!("https://api.example.com/search?{benign}=value")).unwrap();
            assert!(!url_query_has_credential(&url), "{benign}");
        }
        let empty = Url::parse("https://api.example.com/search?token=").unwrap();
        assert!(!url_query_has_credential(&empty));
    }

    #[test]
    fn sanitize_result_url_redacts_credential_query_parameters() {
        // Credential values are replaced with the shared `[REDACTED]` marker
        // while non-credential pairs render byte-for-byte.
        assert_eq!(
            sanitize_result_url("https://api.example.com/v1/search?api_key=secret&q=rust"),
            Some("https://api.example.com/v1/search?api_key=[REDACTED]&q=rust".to_owned())
        );
        assert_eq!(
            sanitize_result_url("https://api.example.com/v1/search?token=abc123"),
            Some("https://api.example.com/v1/search?token=[REDACTED]".to_owned())
        );
        assert_eq!(
            sanitize_result_url("https://api.example.com/v1/search?q=rust"),
            Some("https://api.example.com/v1/search?q=rust".to_owned())
        );
        // Empty credential values carry no secret and survive unchanged.
        assert_eq!(
            sanitize_result_url("https://api.example.com/v1/search?token=&q=rust"),
            Some("https://api.example.com/v1/search?token=&q=rust".to_owned())
        );
        // Percent-encoded credential keys cannot dodge the redaction.
        assert_eq!(
            sanitize_result_url("https://api.example.com/p?api%5Fkey=secret&q=rust"),
            Some("https://api.example.com/p?api%5Fkey=[REDACTED]&q=rust".to_owned())
        );
    }

    #[tokio::test]
    async fn web_fetch_text_output_strips_invisible_and_control_characters() {
        use axum::response::Html;
        use axum::routing::get;

        let app = Router::new()
            .route("/html", get(|| async { Html("<p>a\u{202e}b</p>") }))
            .route(
                "/plain",
                get(|| async {
                    (
                        [(axum::http::header::CONTENT_TYPE, "text/plain")],
                        "first\r\nsecond\té a\u{202e}b\u{2028}c\u{7}",
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();
        let html = tool
            .execute(
                json!({"url": format!("http://{addr}/html"), "format": "text"}),
                &ctx,
            )
            .await
            .unwrap();
        assert_eq!(html.metadata["text"], "ab");
        assert!(!html.output.contains('\u{202e}'));

        let plain = tool
            .execute(json!({"url": format!("http://{addr}/plain")}), &ctx)
            .await
            .unwrap();
        assert_eq!(plain.metadata["text"], "first\r\nsecond\té abc");
        for forbidden in ['\u{202e}', '\u{2028}', '\u{7}'] {
            assert!(!plain.output.contains(forbidden), "{forbidden:?}");
        }
    }

    #[test]
    fn payload_object_keys_are_sanitized_with_deterministic_collisions() {
        let mut single = json!({"\u{202e}status": "ok"});
        sanitize_payload_value(&mut single);
        assert_eq!(single, json!({"status": "ok"}));

        let mut payload = json!({
            "status": "clean",
            "status#2": "reserved",
            "\u{202e}status": "collision",
            "plain\u{7}key": "control",
            "nested": {"line\nkey": "a\u{202e}b"}
        });
        sanitize_payload_value(&mut payload);
        assert_eq!(payload["status"], "clean");
        assert_eq!(payload["status#2"], "reserved");
        assert_eq!(payload["status#3"], "collision");
        assert_eq!(payload["plainkey"], "control");
        assert_eq!(payload["nested"]["linekey"], "ab");
        for key in payload.as_object().unwrap().keys() {
            assert!(key.chars().all(|character| {
                !character.is_control() && !crate::mcp::is_dangerous_invisible(character)
            }));
        }
    }

    #[test]
    fn html_to_text_strips_comments_before_unclosed_block_fallback() {
        let text = html_to_text("A<!-- <script> -->B<p>tail</p>").unwrap();
        assert_eq!(text, "AB\ntail");
    }

    #[test]
    fn html_to_markdown_strips_scripts_and_stashes_code_before_comments() {
        let markdown = html_to_markdown(concat!(
            "<p>start</p>",
            "<code>&lt;!-- keep --&gt;</code>",
            "<pre>literal <!-- open</pre>",
            "<script>var x = \"<!--\";</script>",
            "<p>end</p>"
        ))
        .unwrap();
        assert!(markdown.contains("start"), "{markdown}");
        assert!(markdown.contains("<!-- keep -->"), "{markdown}");
        assert!(markdown.contains("literal <!-- open"), "{markdown}");
        assert!(markdown.contains("end"), "{markdown}");
        assert!(!markdown.contains("var x"), "{markdown}");
    }

    #[test]
    fn html_to_markdown_strips_nested_block_tags_without_leaking_outer_content() {
        let markdown = html_to_markdown(concat!(
            "<nav>nav-outer<nav>nav-inner</nav>nav-leak</nav>",
            "<footer>footer-outer<footer>footer-inner</footer>footer-leak</footer>",
            "<aside>aside-outer<aside>aside-inner</aside>aside-leak</aside>",
            "<noscript>ns-outer<noscript>ns-inner</noscript>ns-leak</noscript>",
            "<svg>svg-outer<svg>svg-inner</svg>svg-leak</svg>",
            "<p>kept</p>"
        ))
        .unwrap();
        for leaked in [
            "nav-outer",
            "nav-inner",
            "nav-leak",
            "footer-outer",
            "footer-inner",
            "footer-leak",
            "aside-outer",
            "aside-inner",
            "aside-leak",
            "ns-outer",
            "ns-inner",
            "ns-leak",
            "svg-outer",
            "svg-inner",
            "svg-leak",
        ] {
            assert!(!markdown.contains(leaked), "{leaked} leaked: {markdown}");
        }
        assert!(markdown.contains("kept"), "{markdown}");
    }

    #[test]
    fn html_to_markdown_unclosed_nested_block_wipes_to_end() {
        let markdown = html_to_markdown("<nav>nav-outer<nav>nav-inner</nav>nav-tail").unwrap();
        assert_eq!(markdown, "");
    }

    #[test]
    fn html_to_markdown_stashes_code_before_block_stripping() {
        let markdown = html_to_markdown("<pre>code with <nav> inside</pre><p>after</p>").unwrap();
        assert!(markdown.contains("code with"), "{markdown}");
        assert!(markdown.contains("inside"), "{markdown}");
        assert!(markdown.contains("after"), "{markdown}");
    }

    #[test]
    fn decode_html_entities_bare_ampersand_does_not_swallow_following_entities() {
        assert_eq!(
            decode_html_entities("a & b &lt;script&gt;"),
            "a & b <script>"
        );
        assert_eq!(decode_html_entities("&&amp;"), "&&");
        assert_eq!(decode_html_entities("&unknown;tail"), "&unknown;tail");
    }

    #[test]
    fn html_to_markdown_escapes_backslashes_in_link_labels() {
        let markdown =
            html_to_markdown("<a href=\"https://example.com/back\">la\\bel [x]</a>").unwrap();
        assert_eq!(markdown, "[la\\\\bel \\[x\\]](https://example.com/back)");
    }

    #[test]
    fn normalize_markdown_text_never_locks_code_fence_state() {
        // A backtick-heavy line is not a fence opener (info strings may not
        // contain backticks), so blank-line collapsing still applies after it.
        let unlocked = normalize_markdown_text("``` `not-a-fence\na\n\n\n\nb\n");
        assert_eq!(unlocked, "``` `not-a-fence\na\n\nb");

        // A longer all-backtick line closes a shorter open fence.
        let closed = normalize_markdown_text("```\n`````\n\n\nend");
        assert_eq!(closed, "```\n`````\n\nend");
    }

    #[test]
    fn urls_from_args_enforces_per_url_length_cap() {
        let args = json!({"urls": ["https://example.com/one"]});
        assert_eq!(
            urls_from_args(&args).unwrap(),
            vec!["https://example.com/one".to_owned()]
        );

        let base = "https://example.com/?q=";
        let exact = format!("{base}{}", "a".repeat(MAX_WEB_URL_BYTES - base.len()));
        let args = json!({"urls": [exact]});
        assert!(urls_from_args(&args).is_ok());

        let oversized = json!({"urls": [format!("{base}{}", "a".repeat(MAX_WEB_URL_BYTES))]});
        let error = urls_from_args(&oversized).unwrap_err();
        assert!(error.to_string().contains("8192"), "{error}");
    }

    #[test]
    fn bounded_batch_output_trims_error_strings_instead_of_failing() {
        let entries = vec![json!({
            "url": "https://example.com/",
            "ok": false,
            "error": "x".repeat(MAX_WEB_BODY_BYTES * 2),
        })];
        let result = bounded_batch_output(entries).unwrap();
        let parsed: Value = serde_json::from_str(&result.output).unwrap();
        assert_eq!(parsed["results"][0]["ok"], false);
        let error_len = parsed["results"][0]["error"].as_str().unwrap().len();
        assert!(
            error_len < MAX_WEB_BODY_BYTES,
            "error_len={error_len}, output={}",
            result.output.len()
        );
        assert_eq!(parsed["results"][0]["truncated"], true);
    }

    #[test]
    fn redact_url_userinfo_for_output_scrubs_schemeless_credential_queries() {
        // Scheme-relative and relative inputs never bypass the query scrub.
        let scheme_relative =
            redact_url_userinfo_for_output("//example.invalid/p?app_key=supersecret");
        assert_eq!(scheme_relative, "//example.invalid/p");
        assert!(
            !scheme_relative.contains("supersecret"),
            "{scheme_relative}"
        );

        assert_eq!(
            redact_url_userinfo_for_output("/p?app_key=supersecret&keep=yes"),
            "/p?keep=yes"
        );

        // Userinfo before the path is dropped even without a scheme.
        assert_eq!(
            redact_url_userinfo_for_output("//user:secret@example.invalid/p?q=1"),
            "//example.invalid/p?q=1"
        );
        assert_eq!(
            redact_url_userinfo_for_output("//user:secret@/p?q=1"),
            "[REDACTED_URL]"
        );
    }

    #[test]
    fn redact_url_userinfo_for_output_percent_decodes_fallback_query_keys() {
        // Percent-encoded credential keys must not dodge the fallback scrub.
        let encoded = redact_url_userinfo_for_output("https://ho st/p?app%5fkey=supersecret");
        assert_eq!(encoded, "https://ho st/p");
        assert!(!encoded.contains("supersecret"), "{encoded}");

        assert_eq!(
            redact_url_userinfo_for_output("https://ho st/p?api%5Fkey=secret&q=rust"),
            "https://ho st/p?q=rust"
        );
        assert_eq!(
            redact_url_userinfo_for_output("https://ho st/p?subscription%2Dkey=abc"),
            "https://ho st/p"
        );

        // Kept pairs render byte-for-byte; decoding is inspection only.
        assert_eq!(
            redact_url_userinfo_for_output("https://ho st/p?q=a+b&app%5Fkey=secret"),
            "https://ho st/p?q=a+b"
        );
    }

    #[test]
    fn strip_nested_block_spans_ignores_tag_text_inside_quoted_attributes() {
        // A quoted `>` must not end the open tag, and the quoted `<nav>` must
        // not count as a nested open: only the real `</nav>` closes.
        let quoted_gt = "<nav title=\"> <nav> \">blocked</nav><p>must-survive</p>";
        let stripped_gt = strip_nested_block_spans(quoted_gt, "nav");
        assert_eq!(stripped_gt, "<p>must-survive</p>");
        assert!(!stripped_gt.contains("blocked"), "{stripped_gt}");

        // A quoted `</nav>` must not close the block early.
        let quoted_close = "<nav title=\"</nav>\">blocked</nav><p>must-survive</p>";
        let stripped_close = strip_nested_block_spans(quoted_close, "nav");
        assert_eq!(stripped_close, "<p>must-survive</p>");
        assert!(!stripped_close.contains("blocked"), "{stripped_close}");

        // Tag-like text inside another tag's quoted attribute is skipped.
        let other_tag = "<nav><span title=\"<nav>\">inner</span></nav>after";
        assert_eq!(strip_nested_block_spans(other_tag, "nav"), "after");
    }

    #[test]
    fn strip_nested_block_spans_strips_self_closing_tags() {
        // A self-closing tag is stripped without waiting for a close.
        assert_eq!(strip_nested_block_spans("<nav/>kept", "nav"), "kept");
        assert_eq!(
            strip_nested_block_spans("<nav title=\"x\"/>kept", "nav"),
            "kept"
        );
        assert_eq!(
            strip_nested_block_spans("<nav><nav />inner</nav>after", "nav"),
            "after"
        );
    }

    #[test]
    fn strip_nested_block_spans_does_not_self_close_unquoted_slash() {
        let stripped = strip_nested_block_spans("<nav title=x/>blocked</nav>kept", "nav");
        assert_eq!(stripped, "kept");
        assert!(!stripped.contains("blocked"), "{stripped}");
    }

    #[test]
    fn strip_nested_block_spans_fails_closed_on_unterminated_tags() {
        let unterminated_quote = "<nav title='>blocked</nav><p>must-survive</p>";
        let stripped = strip_nested_block_spans(unterminated_quote, "nav");
        assert_eq!(stripped, "");
        assert!(!stripped.contains("blocked"), "{stripped}");

        // The close scan must also fail closed for unterminated target and
        // non-target tags rather than rescanning the remainder.
        for input in [
            "<nav><nav title='>blocked</nav>kept",
            "<nav><span title='>blocked</nav>kept",
        ] {
            let stripped = strip_nested_block_spans(input, "nav");
            assert_eq!(stripped, "", "{input}");
            assert!(!stripped.contains("blocked"), "{input}: {stripped}");
        }

        // This would be quadratic if each unterminated candidate were rescanned.
        let repeated = "<nav ".repeat(5_000);
        assert_eq!(strip_nested_block_spans(&repeated, "nav"), "");
    }

    #[test]
    fn utf8_complete_prefix_len_trims_tail_after_interior_invalid_bytes() {
        // Interior invalid bytes are skipped for lossy decoding, and the
        // truncated trailing sequence behind them is still trimmed.
        assert_eq!(utf8_complete_prefix_len(&[0xFF, 0xF0, 0x9F, 0x98]), 1);
        assert_eq!(utf8_complete_prefix_len(b"ok\xFF\xF0\x9F\x98"), 3);
        assert_eq!(utf8_complete_prefix_len(&[0xFF, 0xF0, 0x9F, 0x98, 0x98]), 5);
    }

    #[test]
    fn fetch_target_from_args_enforces_single_url_length_cap() {
        let base = "https://example.com/?q=";

        let exact = format!("{base}{}", "a".repeat(MAX_WEB_URL_BYTES - base.len()));
        let args = json!({"url": exact});
        assert!(fetch_target_from_args(&args).is_ok());

        let oversized = format!("{base}{}", "a".repeat(MAX_WEB_URL_BYTES + 1 - base.len()));
        let args = json!({"url": oversized});
        let error = fetch_target_from_args(&args).unwrap_err();
        assert!(matches!(error, HermesError::Validation(_)), "{error}");
        assert!(error.to_string().contains("8192"), "{error}");
    }

    #[test]
    fn challenge_titles_are_recognized_after_whitespace_and_case_folding() {
        for title in [
            "Just a moment...",
            "  just   a moment… ",
            "请稍候…",
            "Attention Required! | Cloudflare",
            "Access to this page has been denied.",
            "Pardon our interruption...",
        ] {
            let mut entries = vec![json!({"title": title, "content": "some body"})];
            assert!(
                mark_challenge_pages(&mut entries),
                "title {title:?} must be recognised"
            );
            assert_eq!(entries[0]["error"], CHALLENGE_PAGE_ERROR);
            assert_eq!(entries[0]["content"], "");
        }
    }

    #[test]
    fn challenge_phrases_require_two_matches_outside_quotation_marks() {
        let mut one = vec![json!({
            "title": "Checking your browser",
            "content": "Please wait while we perform security verification."
        })];
        assert!(!mark_challenge_pages(&mut one));

        let mut two = vec![json!({
            "title": "Checking your browser",
            "content": "Please wait while we perform security verification. Verifying you are human."
        })];
        assert!(mark_challenge_pages(&mut two));
        assert_eq!(two[0]["error"], CHALLENGE_PAGE_ERROR);

        let mut quoted = vec![json!({
            "title": "How to fix a challenge page",
            "content": "The phrases \"performing security verification\" and \"verifying you are human\" mean a challenge page."
        })];
        assert!(!mark_challenge_pages(&mut quoted));
    }

    #[test]
    fn challenge_detection_respects_the_body_length_and_provider_error_gates() {
        let mut long = vec![json!({
            "title": "Just a moment...",
            "content": format!("{}x", "y".repeat(CHALLENGE_PAGE_MAX_CHARS))
        })];
        assert!(!mark_challenge_pages(&mut long));

        let mut failed = vec![json!({
            "title": "Just a moment...",
            "content": "",
            "error": "Target responded 403 Forbidden"
        })];
        assert!(!mark_challenge_pages(&mut failed));
        assert_eq!(failed[0]["error"], "Target responded 403 Forbidden");

        let mut empty = vec![json!({"title": "Just a moment...", "content": ""})];
        assert!(mark_challenge_pages(&mut empty));
        assert_eq!(empty[0]["error"], CHALLENGE_PAGE_ERROR);
    }

    #[test]
    fn strip_quoted_spans_leaves_unquoted_text_and_apostrophes() {
        assert_eq!(
            strip_quoted_spans("don't say \"performing security verification\" here"),
            "don't say  here"
        );
        assert_eq!(
            strip_quoted_spans("\u{201c}quoted\u{201d} and `code`"),
            " and "
        );
        assert_eq!(
            strip_quoted_spans("a 'single' quote and a \"double\" quote"),
            "a  quote and a  quote"
        );
    }

    #[test]
    fn challenge_title_from_the_real_html_fetch_pipeline_is_reported_as_not_read() {
        // The markup a live `fetch_page` receives: a challenge title in the
        // document head and a short body that quotes no challenge phrase, so
        // only the title rule can fire.
        let html = "<html><head><title>Just a moment...</title></head>\
                    <body><p>Please wait while the page loads.</p></body></html>";
        let page = FetchedPage {
            url: "https://example.invalid/page".to_owned(),
            status: 200,
            content_type: Some("text/html".to_owned()),
            text: html_to_text(html).unwrap(),
            title: extract_html_title(html),
            bytes_read: html.len(),
            truncated: false,
        };
        assert_eq!(page.title.as_deref(), Some("Just a moment..."));
        let (text, truncated) = truncate_text_to_budget(&page.text, usize::MAX, page.truncated);
        let mut entries = vec![fetched_page_batch_entry(&page, &text, truncated)];
        assert!(mark_challenge_pages(&mut entries));
        assert_eq!(entries[0]["title"], "Just a moment...");
        assert_eq!(entries[0]["error"], CHALLENGE_PAGE_ERROR);
        assert_eq!(entries[0]["text"], "");
        assert_eq!(entries[0]["ok"], false);
        assert!(entries[0].get("content").is_none());
        assert!(entries[0].get("raw_content").is_none());
    }

    #[test]
    fn page_title_strips_bidi_overrides_and_zero_width_characters() {
        // A hostile document can hide bidi overrides, zero-width spaces, and
        // invisible tag characters inside `<title>`; extraction keeps them, but
        // the payload sanitizer must strip every one before output.
        let html = "<html><head><title>\u{202E}Legit\u{200B} \u{E0001}title\u{2066}\
                    </title></head></html>";
        let extracted = extract_html_title(html).unwrap();
        assert!(extracted.contains('\u{202E}'));
        assert!(extracted.contains('\u{200B}'));
        let title = sanitize_page_title(&extracted, None).unwrap();
        assert_eq!(title, "Legit title");
    }

    #[test]
    fn page_title_that_sanitizes_to_nothing_yields_none() {
        // Invisible characters alone are not a title: once the sanitizer strips
        // them the field must be omitted rather than emitted empty.
        let html = "<html><head><title>\u{200B}\u{202E}\u{E0001}</title></head></html>";
        let extracted = extract_html_title(html).unwrap();
        assert_eq!(sanitize_page_title(&extracted, None), None);
        // A whitespace-only title never survives extraction either.
        let blank = "<html><head><title>   </title></head></html>";
        assert_eq!(extract_html_title(blank), None);
    }

    #[test]
    fn page_title_is_capped_on_char_boundary() {
        // Multi-byte characters must not be split when the title is capped.
        let html = format!(
            "<html><head><title>{}</title></head></html>",
            "é".repeat(MAX_RESULT_TITLE_CHARS + 88)
        );
        let extracted = extract_html_title(&html).unwrap();
        let title = sanitize_page_title(&extracted, None).unwrap();
        assert_eq!(title.chars().count(), MAX_RESULT_TITLE_CHARS);
        assert_eq!(title, "é".repeat(MAX_RESULT_TITLE_CHARS));
    }

    #[test]
    fn page_title_redacts_embedded_secrets() {
        let mut secrets = SecretScope::in_memory();
        secrets
            .set("HERMES_TEST_TITLE_SECRET", "super-secret-value-42")
            .unwrap();
        let title =
            sanitize_page_title("Token super-secret-value-42 here", Some(&secrets)).unwrap();
        assert_eq!(title, "Token [REDACTED] here");
    }

    #[test]
    fn bounded_fetch_output_includes_title_and_respects_byte_budget() {
        // The single-URL result shape carries the title at the top level.
        let result = bounded_fetch_output(
            "https://example.invalid/page",
            200,
            Some("text/html"),
            Some("A readable title"),
            "body text",
            9,
            false,
        )
        .unwrap();
        assert_eq!(result.metadata["url"], "https://example.invalid/page");
        assert_eq!(result.metadata["status"], 200);
        assert_eq!(result.metadata["text"], "body text");
        assert_eq!(result.metadata["title"], "A readable title");
        assert!(result.output.contains("\"title\":\"A readable title\""));

        // Even a title longer than the per-field cap must not push the compact
        // JSON over the byte budget: the body text shrinks instead.
        let long_title = "t".repeat(MAX_RESULT_TITLE_CHARS * 4);
        let body = "b".repeat(MAX_WEB_BODY_BYTES);
        let result = bounded_fetch_output(
            "https://example.invalid/long",
            200,
            Some("text/html"),
            Some(&long_title),
            &body,
            body.len(),
            false,
        )
        .unwrap();
        assert!(result.output.len() <= MAX_WEB_BODY_BYTES);
        assert_eq!(result.metadata["title"], long_title);
        assert_eq!(result.metadata["truncated"], true);
    }

    #[tokio::test]
    async fn web_fetch_only_captures_titles_from_html_bodies() {
        use axum::http::header;
        use axum::routing::get;

        let app = Router::new()
            .route(
                "/plain",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "text/plain")],
                        "<title>Not a real title</title>",
                    )
                }),
            )
            .route(
                "/html",
                get(|| async {
                    (
                        [(header::CONTENT_TYPE, "text/html")],
                        "<html><head><title>\u{202E}Real\u{200B} title</title></head>\
                         <body><p>ok</p></body></html>",
                    )
                }),
            );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let _server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        let dir = tempfile::tempdir().unwrap();
        let ctx = test_context(dir.path(), SecretScope::in_memory());
        let tool = WebFetchTool::new_allow_private();

        // A literal <title> tag in a plain-text body is body text, not a title.
        let plain = tool
            .execute(json!({"url": format!("http://{addr}/plain")}), &ctx)
            .await
            .unwrap();
        assert!(plain.metadata.get("title").is_none());
        assert_eq!(plain.metadata["text"], "<title>Not a real title</title>");

        // HTML bodies still report the sanitized title.
        let html = tool
            .execute(json!({"url": format!("http://{addr}/html")}), &ctx)
            .await
            .unwrap();
        assert_eq!(html.metadata["title"], "Real title");
    }

    #[test]
    fn inline_base64_images_collapse_to_a_short_marker() {
        let text = concat!(
            "before ![chart](data:image/png;base64,AAAA) ",
            "middle (data:image/webp;base64,BBBB) ",
            "after data:image/svg+xml;base64,CCCC end"
        );
        let converted = super::convert_base64_images_to_links(text);
        assert_eq!(
            converted,
            "before [IMAGE: chart] middle [IMAGE] after [IMAGE] end"
        );
        assert!(
            !converted.contains("data:image"),
            "no inline payload survives: {converted}"
        );
    }

    #[test]
    fn an_unclosed_alt_bracket_cannot_absorb_following_text() {
        let text = "![a[b](data:image/png;base64,AAAA) trailing text";
        let converted = super::convert_base64_images_to_links(text);
        assert!(converted.ends_with(" trailing text"), "{converted}");
        assert!(converted.contains("[IMAGE]"), "{converted}");
        assert!(!converted.contains("data:image"), "{converted}");
    }

    #[test]
    fn a_non_image_data_uri_is_untouched() {
        let text = "data:text/plain;base64,AAAA";
        assert_eq!(super::convert_base64_images_to_links(text), text);
    }

    #[test]
    fn backend_error_fields_mask_credential_shapes_before_cutting() {
        let key = format!("sk-{}", "A".repeat(32));
        let mut payload = json!({
            "error": format!("upstream rejected the request with {key}"),
            "echo": key,
            "nested": [{"error": format!("bearer {key}")}]
        });
        super::mask_error_fields(&mut payload);
        assert_eq!(
            payload["error"],
            "upstream rejected the request with [REDACTED]"
        );
        assert_eq!(payload["nested"][0]["error"], "bearer [REDACTED]");
        assert!(
            payload["echo"]
                .as_str()
                .is_some_and(|text| text.contains("sk-")),
            "only error text is masked"
        );
    }
}
