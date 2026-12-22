#![forbid(unsafe_code)]
#![allow(clippy::expect_used, clippy::unwrap_used)]

//! Loopback native conversation and adversarial tests for the SMS, email, IRC,
//! and SimpleX adapters.
//!
//! Every network fixture binds `127.0.0.1:0`, all email addresses are built at
//! runtime, and every credential is synthetic. The tests cover a successful
//! inbound-to-outbound turn plus signature, framing, command-smuggling, size,
//! and error-redaction refusals.

use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use base64::Engine as _;
use hermes_core::HermesError;
use hermes_platforms::email::{
    EMAIL_MAX_RAW_MESSAGE_BYTES, EMAIL_TRUST_FROM_HEADER_ENV, EmailAdapter, EmailConfig,
    email_trust_from_header, parse_rfc5322_message, trust_from_header_enabled,
};
use hermes_platforms::irc::{
    IRC_MAX_LINE_BYTES, IRC_MAX_TAGS, IRC_MAX_TAGS_BYTES, IrcAdapter, IrcConfig, IrcNativeClient,
    format_privmsg, parse_irc_frame,
};
use hermes_platforms::simplex::{
    SIMPLEX_MAX_RPC_FRAME_BYTES, SimpleXAdapter, SimpleXConfig, build_simplex_jsonrpc_send,
    format_simplex_cli_send,
};
use hermes_platforms::sms::{SmsAdapter, SmsConfig, twiml_message_response};
use ring::hmac;
use serde_json::Value;
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::net::{TcpListener, TcpStream};
use tokio::task::JoinHandle;

/// Upper bound for one loopback fixture operation.
const IO_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum accepted request size for the loopback HTTP fixture.
const MAX_MOCK_HTTP_REQUEST_BYTES: usize = 64 * 1024;

/// One request captured by the loopback HTTP fixture.
#[derive(Debug, Clone)]
struct HttpCapture {
    /// Request path without the query string.
    path: String,
    /// Optional authorization header value.
    authorization: Option<String>,
    /// Raw request body.
    body: Vec<u8>,
}

/// Build a synthetic credential without a production-shaped literal.
fn secret(label: &str) -> String {
    ["test", label, "placeholder"].join("-")
}

/// Build a valid synthetic Twilio account SID.
fn account_sid() -> String {
    format!("AC{}", "a".repeat(32))
}

/// Build a test email address at runtime.
fn address(local: &str) -> String {
    [local, "example.invalid"].join("@")
}

/// Build a runtime angle-bracketed message id.
fn message_id(local: &str) -> String {
    format!("<{}>", address(local))
}

/// Build an IRC source prefix without a literal mailbox-shaped value.
fn irc_prefix(nick: &str) -> String {
    let source = ["user", "host"].join("@");
    format!("{nick}!{source}")
}

/// Find a byte sequence in one request buffer.
fn find_bytes(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

/// Read one bounded HTTP request from a loopback fixture connection.
async fn read_http_request(stream: &mut TcpStream) -> Option<HttpCapture> {
    let mut buffer = Vec::new();
    loop {
        if let Some(header_end) = find_bytes(&buffer, b"\r\n\r\n") {
            let head = std::str::from_utf8(buffer.get(..header_end)?).ok()?;
            let mut lines = head.split("\r\n");
            let request_line = lines.next()?;
            let mut request_parts = request_line.split_whitespace();
            let _method = request_parts.next()?;
            let path = request_parts.next()?.to_owned();
            let mut authorization = None;
            let mut content_length = 0_usize;
            for line in lines {
                let Some((name, value)) = line.split_once(':') else {
                    continue;
                };
                let name = name.trim();
                let value = value.trim();
                if name.eq_ignore_ascii_case("authorization") {
                    authorization = Some(value.to_owned());
                } else if name.eq_ignore_ascii_case("content-length") {
                    content_length = value.parse().ok()?;
                }
            }
            let body_start = header_end.saturating_add(4);
            let total = body_start.checked_add(content_length)?;
            while buffer.len() < total {
                let mut chunk = [0_u8; 1_024];
                let read = stream.read(&mut chunk).await.ok()?;
                if read == 0 {
                    return None;
                }
                buffer.extend_from_slice(chunk.get(..read)?);
                if buffer.len() > MAX_MOCK_HTTP_REQUEST_BYTES {
                    return None;
                }
            }
            return Some(HttpCapture {
                path,
                authorization,
                body: buffer.get(body_start..total)?.to_vec(),
            });
        }
        if buffer.len() > MAX_MOCK_HTTP_REQUEST_BYTES {
            return None;
        }
        let mut chunk = [0_u8; 1_024];
        let read = stream.read(&mut chunk).await.ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(chunk.get(..read)?);
    }
}

/// Spawn a loopback HTTP fixture that answers a fixed number of requests.
async fn spawn_http_mock(
    expected_requests: usize,
    status: u16,
    response_body: String,
) -> (SocketAddr, Arc<Mutex<Vec<HttpCapture>>>, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("HTTP fixture bind");
    let address = listener.local_addr().expect("HTTP fixture address");
    let captured: Arc<Mutex<Vec<HttpCapture>>> = Arc::new(Mutex::new(Vec::new()));
    let captured_for_task = captured.clone();
    let handle = tokio::spawn(async move {
        let mut served = 0_usize;
        while served < expected_requests {
            let Ok((mut stream, _peer)) = listener.accept().await else {
                break;
            };
            let Some(capture) = read_http_request(&mut stream).await else {
                break;
            };
            captured_for_task
                .lock()
                .expect("HTTP fixture capture log")
                .push(capture);
            let reason = match status {
                201 => "Created",
                500 => "Internal Server Error",
                _ => "OK",
            };
            let response = format!(
                "HTTP/1.1 {status} {reason}\r\nContent-Type: text/plain\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                response_body.len(),
                response_body
            );
            let _ = stream.write_all(response.as_bytes()).await;
            let _ = stream.flush().await;
            served = served.saturating_add(1);
        }
    });
    (address, captured, handle)
}

/// Compute the Twilio canonical HMAC-SHA1 signature.
fn twilio_signature(token: &str, url: &str, params: &BTreeMap<String, String>) -> String {
    let mut canonical = String::from(url);
    for (key, value) in params {
        canonical.push_str(key);
        canonical.push_str(value);
    }
    let key = hmac::Key::new(hmac::HMAC_SHA1_FOR_LEGACY_USE_ONLY, token.as_bytes());
    let tag = hmac::sign(&key, canonical.as_bytes());
    base64::engine::general_purpose::STANDARD.encode(tag.as_ref())
}

/// Encode one form parameter map.
fn form_body(params: &BTreeMap<String, String>) -> Vec<u8> {
    let mut serializer = url::form_urlencoded::Serializer::new(String::new());
    for (key, value) in params {
        serializer.append_pair(key, value);
    }
    serializer.finish().into_bytes()
}

#[tokio::test]
async fn sms_twilio_form_hmac_and_rest_reply_round_trip() {
    let token = secret("token");
    let webhook_url = "https://hooks.example.invalid/twilio";
    let (http_address, captured, server) = spawn_http_mock(1, 201, String::new()).await;
    let config = SmsConfig::new_with_private_access(
        format!("http://127.0.0.1:{}", http_address.port()),
        account_sid(),
        &token,
        "+15551234567",
        true,
    )
    .expect("SMS config")
    .with_webhook_url(webhook_url)
    .expect("SMS webhook URL");
    let adapter = SmsAdapter::new(config, secret("pairing")).expect("SMS adapter");
    let params = BTreeMap::from([
        ("From".to_owned(), "+15557654321".to_owned()),
        ("To".to_owned(), "+15551234567".to_owned()),
        ("Body".to_owned(), "hello from Twilio".to_owned()),
        ("MessageSid".to_owned(), format!("SM{}", "b".repeat(32))),
    ]);
    let body = form_body(&params);
    let signature = twilio_signature(&token, webhook_url, &params);
    let inbound = adapter
        .parse_verified_webhook_form(&body, &signature)
        .expect("verified Twilio form");
    assert_eq!(inbound.len(), 1);
    assert_eq!(inbound[0].sender_id, "+15557654321");
    assert_eq!(inbound[0].text, "hello from Twilio");

    let tampered = twilio_signature(&secret("other"), webhook_url, &params);
    let error = adapter
        .parse_verified_webhook_form(&body, &tampered)
        .expect_err("tampered signature");
    assert!(matches!(error, HermesError::Security(_)), "{error}");

    let twiml = twiml_message_response("Thanks <&>").expect("TwiML response");
    assert_eq!(
        twiml,
        "<Response><Message>Thanks &lt;&amp;&gt;</Message></Response>"
    );

    adapter
        .send_message(&inbound[0].sender_id, "reply & <safe>")
        .await
        .expect("Twilio REST reply");
    let requests = captured.lock().expect("SMS capture log").clone();
    assert_eq!(requests.len(), 1);
    assert_eq!(
        requests[0].path,
        format!("/2010-04-01/Accounts/{}/Messages.json", account_sid())
    );
    assert!(
        requests[0]
            .authorization
            .as_deref()
            .is_some_and(|value| value.starts_with("Basic "))
    );
    let fields: BTreeMap<String, String> = url::form_urlencoded::parse(requests[0].body.as_slice())
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect();
    assert_eq!(
        fields.get("Body").map(String::as_str),
        Some("reply & <safe>")
    );
    assert_eq!(fields.get("To").map(String::as_str), Some("+15557654321"));
    assert!(
        adapter
            .parse_inbound_form(&vec![b'a'; 64 * 1024 + 1])
            .is_err()
    );
    server.await.expect("SMS HTTP fixture");
}

#[tokio::test]
async fn sms_provider_error_scrubs_the_auth_token() {
    let token = secret("token");
    let response_body = format!("upstream echoed {token} and Basic synthetic-value");
    let (http_address, captured, server) = spawn_http_mock(1, 500, response_body).await;
    let config = SmsConfig::new_with_private_access(
        format!("http://127.0.0.1:{}", http_address.port()),
        account_sid(),
        &token,
        "+15551234567",
        true,
    )
    .expect("SMS config");
    let adapter = SmsAdapter::new(config, secret("pairing")).expect("SMS adapter");
    let error = adapter
        .send_message("+15557654321", "hello")
        .await
        .expect_err("provider error");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    assert!(!error.to_string().contains(&token), "{error}");
    assert_eq!(captured.lock().expect("SMS capture log").len(), 1);
    server.await.expect("SMS HTTP fixture");
}

#[tokio::test]
async fn email_rfc5322_thread_reply_round_trip_and_injection_rejections() {
    let sender = address("visitor");
    let recipient = address("bridge");
    let prior_id = message_id("prior");
    let current_id = message_id("current");
    let raw = format!(
        "From: Visitor <{sender}>\r\nTo: {recipient}\r\nSubject: Weekly status\r\nMessage-ID: {current_id}\r\nIn-Reply-To: {prior_id}\r\nReferences: {prior_id} {current_id}\r\n\r\nfirst line\r\nsecond line\r\n"
    );
    let parsed = parse_rfc5322_message(raw.as_bytes(), true).expect("trusted RFC 5322 message");
    assert_eq!(parsed.from, sender);
    assert_eq!(parsed.to.as_deref(), Some(recipient.as_str()));
    assert_eq!(parsed.subject.as_deref(), Some("Weekly status"));
    assert_eq!(parsed.text, "first line\nsecond line\n");
    assert_eq!(parsed.message_id.as_deref(), Some(current_id.as_str()));
    assert_eq!(parsed.in_reply_to.as_deref(), Some(prior_id.as_str()));
    assert_eq!(
        parsed.references,
        vec![prior_id.clone(), current_id.clone()]
    );

    let untrusted = parse_rfc5322_message(raw.as_bytes(), false)
        .expect_err("untrusted From header must fail closed");
    assert!(matches!(untrusted, HermesError::Security(_)), "{untrusted}");
    assert!(
        untrusted.to_string().contains(EMAIL_TRUST_FROM_HEADER_ENV),
        "{untrusted}"
    );
    assert!(email_trust_from_header(Some("true")));
    assert!(!email_trust_from_header(Some("false")));
    assert!(!email_trust_from_header(Some("1")));
    assert!(!email_trust_from_header(None));
    if std::env::var(EMAIL_TRUST_FROM_HEADER_ENV).is_err() {
        assert!(!trust_from_header_enabled());
        assert!(matches!(
            parse_rfc5322_message(raw.as_bytes(), trust_from_header_enabled()),
            Err(HermesError::Security(_))
        ));
    }

    let injected = format!(
        "From: {sender}\r\nSubject: safe\r\n Bcc: {}\r\n\r\nbody",
        address("other")
    );
    assert!(
        parse_rfc5322_message(injected.as_bytes(), true).is_err(),
        "obsolete folding must be rejected"
    );
    let duplicate_from = format!("From: {sender}\r\nFrom: {}\r\n\r\nbody", address("other"));
    assert!(
        parse_rfc5322_message(duplicate_from.as_bytes(), true).is_err(),
        "duplicate From headers must be rejected"
    );
    assert!(
        parse_rfc5322_message(&vec![b'a'; EMAIL_MAX_RAW_MESSAGE_BYTES + 1], true).is_err(),
        "oversized raw messages must be rejected"
    );

    let (http_address, captured, server) = spawn_http_mock(1, 201, String::new()).await;
    let config = EmailConfig::new_with_private_access(
        format!("http://127.0.0.1:{}", http_address.port()),
        recipient.clone(),
        secret("key"),
        secret("webhook"),
        true,
    )
    .expect("email config");
    let adapter = EmailAdapter::new(config, secret("pairing")).expect("email adapter");
    let error = adapter
        .send_email(&sender, "hello", Some("safe\r\nBcc: attacker"), None)
        .await
        .expect_err("header injection must be rejected");
    assert!(matches!(error, HermesError::Validation(_)), "{error}");
    adapter
        .send_thread_reply(&parsed, "reply text")
        .await
        .expect("threaded email reply");
    let requests = captured.lock().expect("email capture log").clone();
    assert_eq!(requests.len(), 1);
    let payload: Value =
        serde_json::from_slice(requests[0].body.as_slice()).expect("email JSON payload");
    assert_eq!(payload["to"], sender);
    assert_eq!(payload["subject"], "Re: Weekly status");
    assert_eq!(payload["in_reply_to"], current_id);
    assert_eq!(
        payload["references"],
        serde_json::json!([prior_id, current_id])
    );
    server.await.expect("email HTTP fixture");
}

#[tokio::test]
async fn email_provider_error_scrubs_both_secrets() {
    let key = secret("key");
    let webhook = secret("webhook");
    let response_body = format!("upstream echoed {key} and {webhook}");
    let (http_address, captured, server) = spawn_http_mock(1, 500, response_body).await;
    let config = EmailConfig::new_with_private_access(
        format!("http://127.0.0.1:{}", http_address.port()),
        address("bridge"),
        &key,
        &webhook,
        true,
    )
    .expect("email config");
    let adapter = EmailAdapter::new(config, secret("pairing")).expect("email adapter");
    let error = adapter
        .send_email(&address("visitor"), "hello", None, None)
        .await
        .expect_err("provider error");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    let rendered = error.to_string();
    assert!(!rendered.contains(&key), "{rendered}");
    assert!(!rendered.contains(&webhook), "{rendered}");
    assert_eq!(captured.lock().expect("email capture log").len(), 1);
    server.await.expect("email HTTP fixture");
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn irc_native_loop_answers_ping_and_round_trips_privmsg() {
    let webhook = secret("webhook");
    let response_body = format!("upstream echoed {webhook}");
    let (http_address, captured, http_server) = spawn_http_mock(1, 500, response_body).await;
    let config = IrcConfig::new_with_private_access(
        format!("http://127.0.0.1:{}", http_address.port()),
        "bridge",
        "#operations",
        &webhook,
        true,
    )
    .expect("IRC config");
    let adapter = IrcAdapter::new(config.clone(), secret("pairing")).expect("IRC adapter");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("IRC fixture bind");
    let server_address = listener.local_addr().expect("IRC fixture address");
    let server = tokio::spawn(async move {
        let mut observed = Vec::new();
        let mut notice_reply = None;
        let Ok((stream, _peer)) = listener.accept().await else {
            return (observed, notice_reply);
        };
        let (read_half, mut write_half) = stream.into_split();
        let mut lines = BufReader::new(read_half).lines();
        for _ in 0..32 {
            let next = tokio::time::timeout(IO_TIMEOUT, lines.next_line()).await;
            let Ok(Ok(Some(line))) = next else {
                break;
            };
            let line = line.trim_end_matches('\r').to_owned();
            if line.is_empty() {
                continue;
            }
            observed.push(line.clone());
            if line.starts_with("USER ") {
                let _ = write_half
                    .write_all(b":server 001 bridge :welcome\r\nPING :keepalive-token\r\n")
                    .await;
                let _ = write_half.flush().await;
            } else if line.starts_with("JOIN ") {
                let _ = write_half
                    .write_all(b":bridge!user@host JOIN #operations\r\n")
                    .await;
                let _ = write_half.flush().await;
            } else if line.starts_with("PRIVMSG #operations :") {
                let notice = format!(
                    ":{} NOTICE #operations :notice text\r\n",
                    irc_prefix("visitor")
                );
                let _ = write_half.write_all(notice.as_bytes()).await;
                let _ = write_half.flush().await;
                let unexpected =
                    tokio::time::timeout(Duration::from_millis(250), lines.next_line()).await;
                if let Ok(Ok(Some(reply))) = unexpected {
                    notice_reply = Some(reply.trim_end_matches('\r').to_owned());
                }
                let reply = format!(
                    ":{} PRIVMSG #operations :hello from server\r\n",
                    irc_prefix("visitor")
                );
                let _ = write_half.write_all(reply.as_bytes()).await;
                let _ = write_half.flush().await;
                break;
            }
        }
        (observed, notice_reply)
    });

    let mut client = IrcNativeClient::connect("127.0.0.1", server_address.port(), true, true)
        .await
        .expect("IRC native connect");
    client.register(&config).await.expect("IRC registration");
    let welcome = client.next_frame().await.expect("IRC welcome");
    assert_eq!(welcome.command, "001");
    let ping = client.next_frame().await.expect("IRC PING");
    assert!(ping.is_command("PING"));
    assert!(client.answer_ping(&ping).await.expect("IRC PONG"));
    let join = client.next_frame().await.expect("IRC JOIN echo");
    assert!(join.is_command("JOIN"));
    client
        .send_privmsg("#operations", "hello from client")
        .await
        .expect("IRC PRIVMSG");
    let inbound = client
        .await_privmsg(&config)
        .await
        .expect("IRC inbound text");
    assert_eq!(inbound.sender_id, "visitor");
    assert_eq!(inbound.channel_id, "#operations");
    assert_eq!(inbound.text, "hello from server");
    let (observed, notice_reply) = server.await.expect("IRC fixture");
    assert_eq!(notice_reply, None);
    assert!(!observed.iter().any(|line| line.contains("notice text")));
    assert!(observed.iter().any(|line| line == "NICK bridge"));
    assert!(
        observed
            .iter()
            .any(|line| line == "USER bridge 0 * :IRC relay")
    );
    assert!(observed.iter().any(|line| line == "JOIN #operations"));
    assert!(observed.iter().any(|line| line == "PONG :keepalive-token"));
    assert!(
        observed
            .iter()
            .any(|line| line == "PRIVMSG #operations :hello from client")
    );

    let tagged = parse_irc_frame(
        format!(
            "@example.com/msgid=abc;+example.com/reply=one\\stwo;draft/escaped=cr\\rlf\\n;unknown=left\\qright;trailing=end\\ :{} PRIVMSG #operations :tagged\r\n",
            irc_prefix("visitor")
        )
        .as_bytes(),
    )
    .expect("IRCv3 tagged frame");
    assert_eq!(
        tagged.tags.get("example.com/msgid").map(String::as_str),
        Some("abc")
    );
    assert_eq!(
        tagged.tags.get("+example.com/reply").map(String::as_str),
        Some("one two")
    );
    assert_eq!(
        tagged.tags.get("draft/escaped").map(String::as_str),
        Some("cr\rlf\n")
    );
    assert_eq!(
        tagged.tags.get("unknown").map(String::as_str),
        Some("leftqright")
    );
    assert_eq!(tagged.tags.get("trailing").map(String::as_str), Some("end"));
    let notice_line = format!(":{} NOTICE #operations :notice text", irc_prefix("visitor"));
    assert!(
        adapter
            .parse_inbound_line(&notice_line)
            .expect("IRC NOTICE parse")
            .is_none()
    );
    let notice_frame = format!(
        "@msgid=notice :{} NOTICE #operations :notice text\r\n",
        irc_prefix("visitor")
    );
    assert!(
        adapter
            .parse_inbound_frame(notice_frame.as_bytes())
            .expect("IRC NOTICE frame parse")
            .is_none()
    );

    assert!(parse_irc_frame(b"PRIVMSG #operations :bad\0line").is_err());
    assert!(parse_irc_frame(b"PRIVMSG #operations :bad\rline").is_err());
    assert!(
        parse_irc_frame(
            b"@example.com/msgid=bad\rvalue :nick!user@host PRIVMSG #operations :hello"
        )
        .is_err()
    );
    assert!(
        parse_irc_frame(
            b"@example.com/msgid=bad\nvalue :nick!user@host PRIVMSG #operations :hello"
        )
        .is_err()
    );
    assert!(
        parse_irc_frame(
            b"@example.com/msgid=bad\0value :nick!user@host PRIVMSG #operations :hello"
        )
        .is_err()
    );
    assert!(
        parse_irc_frame(
            format!(
                "@tag={} PRIVMSG #operations :hello",
                "a".repeat(IRC_MAX_TAGS_BYTES)
            )
            .as_bytes()
        )
        .is_err()
    );
    assert!(
        parse_irc_frame(
            format!("PRIVMSG #operations :{}", "a".repeat(IRC_MAX_LINE_BYTES)).as_bytes()
        )
        .is_err()
    );
    assert!(format_privmsg("#operations", "bad\rtext").is_err());

    let error = adapter
        .send_message("#operations", "hello")
        .await
        .expect_err("IRC relay provider error");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    assert!(!error.to_string().contains(&webhook), "{error}");
    assert_eq!(captured.lock().expect("IRC capture log").len(), 1);
    http_server.await.expect("IRC HTTP fixture");
}

#[tokio::test]
async fn irc_relay_send_refuses_sasl_configuration() {
    let sasl = secret("sasl");
    let config = IrcConfig::new(
        "https://relay.example.org",
        "bridge",
        "#operations",
        secret("webhook"),
    )
    .expect("IRC SASL relay config")
    .with_sasl_password(&sasl)
    .expect("IRC SASL relay password");
    let adapter = IrcAdapter::new(config, secret("pairing")).expect("IRC SASL relay adapter");

    let registration_error = adapter
        .registration_lines()
        .expect_err("SASL relay registration must fail closed");
    assert!(
        matches!(&registration_error, HermesError::Security(_)),
        "{registration_error}"
    );
    assert!(
        registration_error.to_string().contains("IrcNativeClient"),
        "{registration_error}"
    );
    assert!(
        !registration_error.to_string().contains(&sasl),
        "{registration_error}"
    );

    let send_error = adapter
        .send_message("#operations", "hello")
        .await
        .expect_err("SASL relay send must fail closed");
    assert!(
        matches!(&send_error, HermesError::Security(_)),
        "{send_error}"
    );
    assert!(
        send_error.to_string().contains("IrcNativeClient"),
        "{send_error}"
    );
    assert!(!send_error.to_string().contains(&sasl), "{send_error}");
}

#[test]
fn irc_message_tags_skip_invalid_keys_and_keep_last_duplicate() {
    for forward_compatible in [
        &b"@example..com/msgid=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@example.com//msgid=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@example.com/msgid.more=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@+/msgid=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@example.com/=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@; :nick!user@host PRIVMSG #operations :x"[..],
    ] {
        let parsed =
            parse_irc_frame(forward_compatible).expect("invalid tag keys must not reject a frame");
        assert!(parsed.tags.is_empty(), "{:?}", parsed.tags);
    }

    let mixed = parse_irc_frame(
        b"@example..com/msgid=x;example.com//msgid=y;example.com/msgid.more=z;+/msgid=w;example.com/=v;=empty;x=1;;y=2 :nick!user@host PRIVMSG #operations :ok\r\n",
    )
    .expect("valid tags must survive invalid neighbours");
    assert_eq!(mixed.tags.get("x").map(String::as_str), Some("1"));
    assert_eq!(mixed.tags.get("y").map(String::as_str), Some("2"));
    assert_eq!(mixed.tags.len(), 2);

    let valid = parse_irc_frame(
        b"@+client=2;example.com/vendor=3;example.com/msgid=4;duplicate=first;duplicate=last :nick!user@host PRIVMSG #operations :ok\r\n",
    )
    .expect("valid vendor, client, and duplicate tags");
    assert_eq!(valid.tags.get("+client").map(String::as_str), Some("2"));
    assert_eq!(
        valid.tags.get("example.com/vendor").map(String::as_str),
        Some("3")
    );
    assert_eq!(
        valid.tags.get("example.com/msgid").map(String::as_str),
        Some("4")
    );
    assert_eq!(
        valid.tags.get("duplicate").map(String::as_str),
        Some("last")
    );
    let escaped = parse_irc_frame(
        b"@escape=one\\:two\\sthree\\\\ :nick!user@host PRIVMSG #operations :ok\r\n",
    )
    .expect("all IRCv3 tag escapes");
    assert_eq!(
        escaped.tags.get("escape").map(String::as_str),
        Some("one;two three\\")
    );
}

#[test]
fn irc_message_tags_enforce_control_length_and_count_bounds() {
    for invalid in [
        &b"@bad\rkey=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@bad\nkey=x :nick!user@host PRIVMSG #operations :x"[..],
        &b"@bad\0key=x :nick!user@host PRIVMSG #operations :x"[..],
    ] {
        assert!(parse_irc_frame(invalid).is_err(), "control accepted");
    }

    let oversized = format!(
        "@tag={} :nick!user@host PRIVMSG #operations :x",
        "a".repeat(IRC_MAX_TAGS_BYTES)
    );
    assert!(parse_irc_frame(oversized.as_bytes()).is_err());

    let at_limit = (0..IRC_MAX_TAGS)
        .map(|index| format!("t{index}=x"))
        .collect::<Vec<_>>()
        .join(";");
    let parsed =
        parse_irc_frame(format!("@{at_limit} :nick!user@host PRIVMSG #operations :x").as_bytes())
            .expect("maximum tag count");
    assert_eq!(parsed.tags.len(), IRC_MAX_TAGS);

    let too_many = (0..=IRC_MAX_TAGS)
        .map(|index| format!("t{index}=x"))
        .collect::<Vec<_>>()
        .join(";");
    assert!(
        parse_irc_frame(format!("@{too_many} :nick!user@host PRIVMSG #operations :x").as_bytes())
            .is_err()
    );
}

#[tokio::test]
async fn irc_native_transport_refuses_ssrf_and_non_loopback_plaintext() {
    let loopback_ssrf = IrcNativeClient::connect("127.0.0.1", 6667, false, false)
        .await
        .expect_err("loopback SSRF refusal");
    assert!(
        matches!(&loopback_ssrf, HermesError::Security(_)),
        "{loopback_ssrf}"
    );

    let private_ssrf = IrcNativeClient::connect("10.0.0.1", 6667, false, false)
        .await
        .expect_err("private-address SSRF refusal");
    assert!(
        matches!(&private_ssrf, HermesError::Security(_)),
        "{private_ssrf}"
    );

    let plaintext = IrcNativeClient::connect("203.0.113.1", 6667, true, true)
        .await
        .expect_err("non-loopback plaintext refusal");
    assert!(
        matches!(&plaintext, HermesError::Security(_)),
        "{plaintext}"
    );
}

#[tokio::test]
async fn irc_native_sasl31_handshake_chunks_payload_and_waits_for_903() {
    let base = secret("sasl");
    let sasl_password = format!("{base}{}", "s".repeat(292_usize.saturating_sub(base.len())));
    assert_eq!(sasl_password.len(), 292);
    let expected_payload = base64::engine::general_purpose::STANDARD
        .encode(format!("\0bridge\0{sasl_password}").as_bytes());
    assert_eq!(expected_payload.len(), 400);
    let config = IrcConfig::new(
        "https://relay.example.org",
        "bridge",
        "#operations",
        secret("webhook"),
    )
    .expect("IRC SASL config")
    .with_sasl_password(&sasl_password)
    .expect("IRC SASL password");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("SASL fixture bind");
    let server_address = listener.local_addr().expect("SASL fixture address");
    let server = tokio::spawn(async move {
        let mut observed = Vec::new();
        let mut sasl_payload = String::new();
        let mut sasl_complete = false;
        let Ok((stream, _peer)) = listener.accept().await else {
            return (observed, sasl_payload);
        };
        let (read_half, mut write_half) = stream.into_split();
        let mut lines = BufReader::new(read_half).lines();
        for _ in 0..64 {
            let next = tokio::time::timeout(IO_TIMEOUT, lines.next_line()).await;
            let Ok(Ok(Some(line))) = next else {
                break;
            };
            let line = line.trim_end_matches('\r').to_owned();
            if line.is_empty() {
                continue;
            }
            observed.push(line.clone());
            if line == "CAP LS 302" {
                let _ = write_half
                    .write_all(b":server CAP * LS :sasl=PLAIN\r\n")
                    .await;
                let _ = write_half.flush().await;
            } else if line == "CAP REQ :sasl" {
                let _ = write_half.write_all(b":server CAP * ACK :sasl\r\n").await;
                let _ = write_half.flush().await;
            } else if line == "AUTHENTICATE PLAIN" {
                let _ = write_half.write_all(b"AUTHENTICATE +\r\n").await;
                let _ = write_half.flush().await;
            } else if let Some(chunk) = line.strip_prefix("AUTHENTICATE ") {
                if chunk == "+" {
                    sasl_complete = true;
                    let _ = write_half
                        .write_all(b":server 903 bridge :SASL authentication successful\r\n")
                        .await;
                    let _ = write_half.flush().await;
                } else {
                    sasl_payload.push_str(chunk);
                }
            } else if line == "CAP END" && sasl_complete {
                let _ = write_half
                    .write_all(b":server 001 bridge :welcome\r\n")
                    .await;
                let _ = write_half.flush().await;
            } else if line.starts_with("JOIN ") {
                break;
            }
        }
        (observed, sasl_payload)
    });

    let mut client = IrcNativeClient::connect("127.0.0.1", server_address.port(), true, true)
        .await
        .expect("SASL native connect");
    client
        .register(&config)
        .await
        .expect("IRCv3 SASL registration");
    let welcome = client.next_frame().await.expect("SASL welcome");
    assert_eq!(welcome.command, "001");
    let (observed, sasl_payload) = server.await.expect("SASL fixture");
    assert_eq!(sasl_payload, expected_payload);
    let index = |needle: &str| {
        observed
            .iter()
            .position(|line| line == needle)
            .expect("SASL fixture line")
    };
    let cap_ls = index("CAP LS 302");
    let cap_req = index("CAP REQ :sasl");
    let auth_plain = index("AUTHENTICATE PLAIN");
    let cap_end = index("CAP END");
    let join = index("JOIN #operations");
    assert!(cap_ls < cap_req, "{observed:?}");
    assert!(cap_req < auth_plain, "{observed:?}");
    assert!(auth_plain < cap_end, "{observed:?}");
    assert!(cap_end < join, "{observed:?}");
    let payload_lines: Vec<&String> = observed
        .iter()
        .filter(|line| {
            line.starts_with("AUTHENTICATE ")
                && line.as_str() != "AUTHENTICATE PLAIN"
                && line.as_str() != "AUTHENTICATE +"
        })
        .collect();
    assert_eq!(payload_lines.len(), 1);
    let payload_line = payload_lines.first().expect("SASL payload frame");
    assert_eq!(payload_line.len(), "AUTHENTICATE ".len() + 400);
    assert!(observed.iter().any(|line| line == "AUTHENTICATE +"));
}

#[tokio::test]
async fn irc_native_sasl31_rejects_904_without_cap_end_or_join() {
    let config = IrcConfig::new(
        "https://relay.example.org",
        "bridge",
        "#operations",
        secret("webhook"),
    )
    .expect("IRC SASL failure config")
    .with_sasl_password(secret("sasl"))
    .expect("IRC SASL failure password");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("SASL failure fixture bind");
    let server_address = listener.local_addr().expect("SASL failure fixture address");
    let server = tokio::spawn(async move {
        let mut observed = Vec::new();
        let Ok((stream, _peer)) = listener.accept().await else {
            return observed;
        };
        let (read_half, mut write_half) = stream.into_split();
        let mut lines = BufReader::new(read_half).lines();
        for _ in 0..32 {
            let next = tokio::time::timeout(IO_TIMEOUT, lines.next_line()).await;
            let Ok(Ok(Some(line))) = next else {
                break;
            };
            let line = line.trim_end_matches('\r').to_owned();
            if line.is_empty() {
                continue;
            }
            observed.push(line.clone());
            if line == "CAP LS 302" {
                let _ = write_half
                    .write_all(b":server CAP * LS :sasl=PLAIN\r\n")
                    .await;
                let _ = write_half.flush().await;
            } else if line == "CAP REQ :sasl" {
                let _ = write_half.write_all(b":server CAP * ACK :sasl\r\n").await;
                let _ = write_half.flush().await;
            } else if line == "AUTHENTICATE PLAIN" {
                let _ = write_half.write_all(b"AUTHENTICATE +\r\n").await;
                let _ = write_half.flush().await;
            } else if line.starts_with("AUTHENTICATE ") && line != "AUTHENTICATE +" {
                let _ = write_half
                    .write_all(b":server 904 bridge :SASL authentication failed\r\n")
                    .await;
                let _ = write_half.flush().await;
                let unexpected =
                    tokio::time::timeout(Duration::from_millis(250), lines.next_line()).await;
                if let Ok(Ok(Some(reply))) = unexpected {
                    observed.push(reply.trim_end_matches('\r').to_owned());
                }
                break;
            }
        }
        observed
    });

    let mut client = IrcNativeClient::connect("127.0.0.1", server_address.port(), true, true)
        .await
        .expect("SASL failure native connect");
    let error = client
        .register(&config)
        .await
        .expect_err("904 must fail closed");
    assert!(matches!(&error, HermesError::Security(_)), "{error}");
    let observed = server.await.expect("SASL failure fixture");
    assert!(
        !observed.iter().any(|line| line == "CAP END"),
        "{observed:?}"
    );
    assert!(
        !observed.iter().any(|line| line.starts_with("JOIN ")),
        "{observed:?}"
    );
}

#[tokio::test]
async fn simplex_jsonrpc_round_trip_and_command_smuggling_rejections() {
    let token = secret("token");
    let webhook = secret("webhook");
    let response_body = format!("upstream echoed {token} and {webhook}");
    let (http_address, captured, http_server) = spawn_http_mock(1, 500, response_body).await;
    let config = SimpleXConfig::new_with_private_access(
        format!("http://127.0.0.1:{}", http_address.port()),
        &webhook,
        true,
    )
    .expect("SimpleX config")
    .with_bridge_token(&token)
    .expect("SimpleX bridge token");
    let adapter = SimpleXAdapter::new(config, secret("pairing")).expect("SimpleX adapter");

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("SimpleX fixture bind");
    let server_address = listener.local_addr().expect("SimpleX fixture address");
    let inbound_frame = serde_json::json!({
        "jsonrpc": "2.0",
        "method": "newChatItem",
        "params": {
            "chatItem": {
                "chatInfo": {
                    "type": "direct",
                    "contact": { "contactId": "7" }
                },
                "chatDir": { "type": "directRcv" },
                "content": {
                    "type": "rcvMsgContent",
                    "msgContent": { "text": "hello from simplex" }
                }
            }
        }
    });
    let inbound_line = format!(
        "{}\n",
        serde_json::to_string(&inbound_frame).expect("SimpleX inbound JSON")
    );
    let server = tokio::spawn(async move {
        let Ok((stream, _peer)) = listener.accept().await else {
            return Value::Null;
        };
        let (read_half, mut write_half) = stream.into_split();
        if write_half.write_all(inbound_line.as_bytes()).await.is_err() {
            return Value::Null;
        }
        let _ = write_half.flush().await;
        let mut lines = BufReader::new(read_half).lines();
        let next = tokio::time::timeout(IO_TIMEOUT, lines.next_line()).await;
        let Ok(Ok(Some(line))) = next else {
            return Value::Null;
        };
        serde_json::from_str(&line).unwrap_or(Value::Null)
    });

    let stream = TcpStream::connect(server_address)
        .await
        .expect("SimpleX native connect");
    let (read_half, mut write_half) = stream.into_split();
    let mut lines = BufReader::new(read_half).lines();
    let next = tokio::time::timeout(IO_TIMEOUT, lines.next_line()).await;
    let inbound_line = next
        .expect("SimpleX inbound timeout")
        .expect("SimpleX inbound IO")
        .expect("SimpleX inbound line");
    let messages = adapter
        .parse_jsonrpc_frame(inbound_line.trim().as_bytes())
        .expect("SimpleX JSON-RPC inbound");
    assert_eq!(messages.len(), 1);
    assert_eq!(messages[0].channel_id, "@7");
    assert_eq!(messages[0].sender_id, "7");
    assert_eq!(messages[0].text, "hello from simplex");

    let reply =
        build_simplex_jsonrpc_send("corr-1", "@7", "reply text").expect("SimpleX reply request");
    let reply_line = format!(
        "{}\n",
        serde_json::to_string(&reply).expect("SimpleX reply JSON")
    );
    write_half
        .write_all(reply_line.as_bytes())
        .await
        .expect("SimpleX reply write");
    write_half.flush().await.expect("SimpleX reply flush");
    let received = server.await.expect("SimpleX fixture");
    assert_eq!(received["corrId"], "corr-1");
    assert_eq!(received["cmd"], "/s @7 reply text");

    for bad_text in ["/delete", "line one\n/connect", "bad\rtext", "bad\0text"] {
        assert!(
            format_simplex_cli_send("@7", bad_text).is_err(),
            "CLI text accepted: {bad_text:?}"
        );
    }
    assert!(format_simplex_cli_send("@/delete", "hello").is_err());
    assert!(
        adapter
            .parse_jsonrpc_frame(&vec![b'x'; SIMPLEX_MAX_RPC_FRAME_BYTES + 1])
            .is_err()
    );
    assert!(adapter.parse_jsonrpc_frame(b"{not json}").is_err());

    let error = adapter
        .send_message("@7", "hello")
        .await
        .expect_err("SimpleX bridge provider error");
    assert!(matches!(error, HermesError::Provider(_)), "{error}");
    let rendered = error.to_string();
    assert!(!rendered.contains(&token), "{rendered}");
    assert!(!rendered.contains(&webhook), "{rendered}");
    assert_eq!(captured.lock().expect("SimpleX capture log").len(), 1);
    http_server.await.expect("SimpleX HTTP fixture");
}
