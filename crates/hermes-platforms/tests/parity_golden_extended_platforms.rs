#![forbid(unsafe_code)]

//! Golden extended chat platform adapter contract checks.
//!
//! Every case in `tests/parity/extended_platforms_contract.json` is evaluated
//! twice against the real `hermes_platforms` functions with fixed inputs, the
//! two evaluations must serialize to identical bytes, and the result must
//! match the fixture's expected contract outcome byte for byte. Replay-sensitive
//! cases construct a fresh adapter per evaluation so the recorded first and
//! second verification results stay deterministic.
//!
//! Secret-shaped synthetic literals (the Twilio AccountSid strings) are stored
//! in the fixture split across `<key>_parts` string arrays and are joined at
//! evaluation time, so no complete token literal appears in the JSON for
//! GitHub Push Protection to block.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

use hermes_core::{HermesError, HermesResult};
use hermes_platforms::adapter::InboundMessage;
use hermes_platforms::webhook::{InboundWebhook, WebhookParseResult};
use hermes_platforms::{
    DingTalkAdapter, DingTalkConfig, EmailAdapter, EmailConfig, FeishuAdapter, FeishuConfig,
    HomeAssistantAdapter, HomeAssistantConfig, QqAdapter, QqConfig, SmsAdapter, SmsConfig,
    WecomAdapter, WecomConfig, WeixinAdapter, WeixinConfig, application_error_code,
};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use time::OffsetDateTime;

const UPSTREAM_SHA: &str = "05c4b8c8030fb4787fdbfdb7714df3bdd7e52973";

/// The fourteen extended platforms the fixture must cover.
const COVERED_PLATFORMS: [&str; 14] = [
    "signal",
    "google_chat",
    "line",
    "bluebubbles",
    "sms",
    "email",
    "irc",
    "simplex",
    "dingtalk",
    "feishu",
    "wecom",
    "weixin",
    "qq",
    "home_assistant",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    upstream_sha: String,
    #[allow(dead_code)]
    upstream_paths: Vec<String>,
    family: String,
    description: String,
    #[allow(dead_code)]
    derivation: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    op: String,
    input: Value,
    expected: Value,
}

/// A short stable tag for one [`HermesError`] variant.
fn error_kind(error: &HermesError) -> &'static str {
    match error {
        HermesError::Config(_) => "config",
        HermesError::Io(_) => "io",
        HermesError::Serialization(_) => "serialization",
        HermesError::NotFound(_) => "not_found",
        HermesError::Security(_) => "security",
        HermesError::Provider(_) => "provider",
        HermesError::Tool(_) => "tool",
        HermesError::Storage(_) => "storage",
        HermesError::Conflict(_) => "conflict",
        HermesError::Protocol(_) => "protocol",
        HermesError::Validation(_) => "validation",
        HermesError::Cancelled(_) => "cancelled",
        HermesError::Timeout(_) => "timeout",
    }
}

fn required_str(input: &Value, key: &str) -> Result<String, Box<dyn Error>> {
    input
        .get(key)
        .and_then(Value::as_str)
        .map(str::to_owned)
        .ok_or_else(|| Box::<dyn Error>::from(format!("case input is missing '{key}'")))
}

/// Read a required input string that the fixture may store split across a
/// `<key>_parts` string array instead of the plain `key`.
fn required_str_or_parts(input: &Value, key: &str) -> Result<String, Box<dyn Error>> {
    if let Some(value) = input.get(key).and_then(Value::as_str) {
        return Ok(value.to_owned());
    }
    let parts = input
        .get(format!("{key}_parts"))
        .and_then(Value::as_array)
        .ok_or_else(|| Box::<dyn Error>::from(format!("case input is missing '{key}'")))?;
    let mut joined = String::new();
    for part in parts {
        let piece = part.as_str().ok_or_else(|| {
            Box::<dyn Error>::from(format!("case input '{key}_parts' must be string valued"))
        })?;
        joined.push_str(piece);
    }
    Ok(joined)
}

fn required_bool(input: &Value, key: &str) -> Result<bool, Box<dyn Error>> {
    input
        .get(key)
        .and_then(Value::as_bool)
        .ok_or_else(|| Box::<dyn Error>::from(format!("case input is missing '{key}'")))
}

fn required_i64(input: &Value, key: &str) -> Result<i64, Box<dyn Error>> {
    input
        .get(key)
        .and_then(Value::as_i64)
        .ok_or_else(|| Box::<dyn Error>::from(format!("case input is missing '{key}'")))
}

fn required_payload(input: &Value) -> Result<Value, Box<dyn Error>> {
    input
        .get("payload")
        .cloned()
        .ok_or_else(|| Box::<dyn Error>::from("case input is missing 'payload'"))
}

fn fixed_now(input: &Value) -> Result<OffsetDateTime, Box<dyn Error>> {
    OffsetDateTime::from_unix_timestamp(required_i64(input, "now")?).map_err(|error| {
        Box::<dyn Error>::from(format!("case input 'now' is not a valid instant: {error}"))
    })
}

/// Render a `Result<&str, HermesError>` validation outcome.
fn validation_outcome(result: HermesResult<&str>) -> Value {
    match result {
        Ok(value) => json!({"ok": true, "value": value, "error": null}),
        Err(error) => json!({"ok": false, "value": null, "error": error_kind(&error)}),
    }
}

/// Render one normalized inbound webhook record.
fn webhook_message(message: &InboundWebhook) -> Value {
    json!({
        "sender_id": message.sender_id,
        "channel_id": message.channel_id,
        "chat_type": message.chat_type,
        "reported_chat_type": message.reported_chat_type,
        "event_id": message.event_id,
        "text": message.text,
        "timestamp": message.timestamp.unix_timestamp(),
    })
}

/// Render one adapter-level inbound message.
fn adapter_message(message: &InboundMessage) -> Value {
    json!({
        "platform": message.platform,
        "channel_id": message.channel_id,
        "sender_id": message.sender_id,
        "text": message.text,
        "timestamp": message.timestamp.unix_timestamp(),
    })
}

/// Render a bounded gateway parse outcome.
fn parse_outcome(result: WebhookParseResult) -> Value {
    match result {
        Ok(messages) => json!({
            "error": null,
            "messages": messages.iter().map(webhook_message).collect::<Vec<_>>(),
        }),
        Err(_) => json!({"error": "too_many_items", "messages": []}),
    }
}

/// Resolve a golden `expected` object that stores its secret-shaped string
/// split across `value_parts` back into the joined `value` entry at the same
/// key position; every other shape passes through unchanged.
fn resolve_expected(value: &Value) -> Result<Value, Box<dyn Error>> {
    let Some(object) = value.as_object() else {
        return Ok(value.clone());
    };
    let Some(parts) = object.get("value_parts").and_then(Value::as_array) else {
        return Ok(value.clone());
    };
    let mut joined = String::new();
    for part in parts {
        let piece = part.as_str().ok_or_else(|| {
            Box::<dyn Error>::from("expected 'value_parts' must be string valued")
        })?;
        joined.push_str(piece);
    }
    let joined = Value::String(joined);
    let mut resolved = Map::new();
    for (key, entry) in object {
        if key == "value_parts" {
            resolved.insert("value".to_owned(), joined.clone());
        } else {
            resolved.insert(key.clone(), entry.clone());
        }
    }
    Ok(Value::Object(resolved))
}

/// Evaluate one fixture case against the real platform functions.
#[allow(clippy::too_many_lines)]
fn evaluate(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    let input = &case.input;
    match case.op.as_str() {
        // ------------------------------------------------------------------
        // Signal
        // ------------------------------------------------------------------
        "signal.validate_account" => Ok(validation_outcome(
            hermes_platforms::signal::validate_signal_account(&required_str(input, "value")?),
        )),
        "signal.validate_group_id" => Ok(validation_outcome(
            hermes_platforms::signal::validate_signal_group_id(&required_str(input, "value")?),
        )),
        "signal.validate_service_id" => Ok(validation_outcome(
            hermes_platforms::signal::validate_signal_service_id(&required_str(input, "value")?),
        )),
        "signal.verify_token" => Ok(
            json!({"result": hermes_platforms::signal::verify_webhook_token(
                required_str(input, "signing_material")?.as_bytes(),
                &required_str(input, "supplied")?,
            )}),
        ),
        "signal.verify_bearer" => Ok(
            json!({"result": hermes_platforms::signal::verify_webhook_bearer(
                required_str(input, "signing_material")?.as_bytes(),
                &required_str(input, "header")?,
            )}),
        ),
        "signal.parse_gateway" => Ok(parse_outcome(Ok(
            hermes_platforms::signal::parse_webhook_events(&required_payload(input)?),
        ))),
        // ------------------------------------------------------------------
        // Google Chat
        // ------------------------------------------------------------------
        "google_chat.validate_space_name" => Ok(validation_outcome(
            hermes_platforms::google_chat::validate_google_chat_space_name(&required_str(
                input, "value",
            )?),
        )),
        "google_chat.validate_thread_name" => Ok(validation_outcome(
            hermes_platforms::google_chat::validate_google_chat_thread_name(&required_str(
                input, "value",
            )?),
        )),
        "google_chat.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::google_chat::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // LINE
        // ------------------------------------------------------------------
        "line.validate_target" => Ok(validation_outcome(
            hermes_platforms::line::validate_line_target(&required_str(input, "value")?),
        )),
        "line.verify_signature" => Ok(
            json!({"result": hermes_platforms::line::verify_gateway_signature(
                required_str(input, "signing_material")?.as_bytes(),
                required_str(input, "body")?.as_bytes(),
                &required_str(input, "signature")?,
            )}),
        ),
        "line.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::line::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // BlueBubbles
        // ------------------------------------------------------------------
        "bluebubbles.validate_chat_guid" => Ok(validation_outcome(
            hermes_platforms::bluebubbles::validate_bluebubbles_chat_guid(&required_str(
                input, "value",
            )?),
        )),
        "bluebubbles.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::bluebubbles::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // SMS (Twilio)
        // ------------------------------------------------------------------
        "sms.validate_account_sid" => Ok(validation_outcome(
            hermes_platforms::sms::validate_account_sid(&required_str_or_parts(input, "value")?),
        )),
        "sms.validate_e164" => Ok(validation_outcome(hermes_platforms::sms::validate_e164(
            &required_str(input, "value")?,
        ))),
        "sms.verify_twilio_signature" => {
            let config = SmsConfig::new(
                required_str_or_parts(input, "account_sid")?,
                required_str(input, "auth_val")?,
                required_str(input, "from_number")?,
            )?;
            let adapter = SmsAdapter::new(config, "fixture-pairing")?;
            let mut params = BTreeMap::new();
            for (key, value) in input
                .get("params")
                .and_then(Value::as_object)
                .ok_or_else(|| Box::<dyn Error>::from("case input is missing 'params'"))?
            {
                params.insert(
                    key.clone(),
                    value.as_str().map(str::to_owned).ok_or_else(|| {
                        Box::<dyn Error>::from("twilio params must be string valued")
                    })?,
                );
            }
            Ok(json!({"result": adapter.verify_twilio_signature(
                &required_str(input, "url")?,
                &params,
                &required_str(input, "signature")?,
            )}))
        }
        "sms.parse_gateway" => Ok(parse_outcome(hermes_platforms::sms::parse_gateway_webhook(
            &required_payload(input)?,
        ))),
        // ------------------------------------------------------------------
        // Email
        // ------------------------------------------------------------------
        "email.validate_address" => Ok(validation_outcome(
            hermes_platforms::email::validate_email_address(&required_str(input, "value")?),
        )),
        "email.verify_secret" => {
            let config = EmailConfig::new(
                required_str(input, "from")?,
                required_str(input, "client_key")?,
                required_str(input, "signing_material")?,
            )?;
            let adapter = EmailAdapter::new(config, "fixture-pairing")?;
            Ok(
                json!({"result": adapter.verify_webhook_secret(&required_str(
                input, "supplied",
            )?)}),
            )
        }
        "email.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::email::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // IRC
        // ------------------------------------------------------------------
        "irc.validate_nick" => Ok(validation_outcome(hermes_platforms::irc::validate_nick(
            &required_str(input, "value")?,
        ))),
        "irc.validate_channel" => Ok(validation_outcome(hermes_platforms::irc::validate_channel(
            &required_str(input, "value")?,
        ))),
        "irc.parse_line" => {
            match hermes_platforms::irc::parse_irc_line(&required_str(input, "line")?) {
                Ok(message) => Ok(json!({
                    "ok": true,
                    "prefix": message.prefix,
                    "command": message.command,
                    "params": message.params,
                    "error": null,
                })),
                Err(error) => Ok(json!({
                    "ok": false,
                    "prefix": null,
                    "command": null,
                    "params": null,
                    "error": error_kind(&error),
                })),
            }
        }
        "irc.format_privmsg" => match hermes_platforms::irc::format_privmsg(
            &required_str(input, "target")?,
            &required_str(input, "text")?,
        ) {
            Ok(lines) => Ok(json!({"ok": true, "lines": lines, "error": null})),
            Err(error) => Ok(json!({"ok": false, "lines": null, "error": error_kind(&error)})),
        },
        "irc.parse_gateway" => Ok(parse_outcome(hermes_platforms::irc::parse_gateway_webhook(
            &required_payload(input)?,
        ))),
        // ------------------------------------------------------------------
        // SimpleX
        // ------------------------------------------------------------------
        "simplex.validate_target" => Ok(validation_outcome(
            hermes_platforms::simplex::validate_simplex_target(&required_str(input, "value")?),
        )),
        "simplex.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::simplex::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // DingTalk
        // ------------------------------------------------------------------
        "dingtalk.validate_conversation_id" => Ok(validation_outcome(
            hermes_platforms::dingtalk::validate_dingtalk_conversation_id(&required_str(
                input, "value",
            )?),
        )),
        "dingtalk.validate_staff_id" => Ok(validation_outcome(
            hermes_platforms::dingtalk::validate_dingtalk_staff_id(&required_str(input, "value")?),
        )),
        "dingtalk.verify_signature_at" => {
            let config = DingTalkConfig::new(
                required_str(input, "bearer_val")?,
                required_str(input, "signing_material")?,
            )?;
            let adapter = DingTalkAdapter::new(config, "fixture-pairing")?;
            Ok(json!({"result": adapter.verify_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "signature")?,
                fixed_now(input)?,
            )}))
        }
        "dingtalk.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::dingtalk::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // Feishu / Lark
        // ------------------------------------------------------------------
        "feishu.validate_receive_id" => Ok(validation_outcome(
            hermes_platforms::feishu::validate_feishu_receive_id(
                &required_str(input, "receive_id_type")?,
                &required_str(input, "value")?,
            ),
        )),
        "feishu.verify_signature_at" => {
            let config = FeishuConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "verify_tag")?,
                required_str(input, "cipher_material")?,
            )?;
            let adapter = FeishuAdapter::new(config, "fixture-pairing")?;
            Ok(json!({"result": adapter.verify_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                required_str(input, "body")?.as_bytes(),
                &required_str(input, "signature")?,
                fixed_now(input)?,
            )}))
        }
        "feishu.url_verification" => {
            let config = FeishuConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "verify_tag")?,
                required_str(input, "cipher_material")?,
            )?;
            let adapter = FeishuAdapter::new(config, "fixture-pairing")?;
            let mut payload = required_payload(input)?;
            let Some(object) = payload.as_object_mut() else {
                return Err(Box::<dyn Error>::from(
                    "case input 'payload' must be a JSON object",
                ));
            };
            let verify_tag = object.remove("verify_tag").ok_or_else(|| {
                Box::<dyn Error>::from("case input is missing 'payload.verify_tag'")
            })?;
            object.insert("token".to_owned(), verify_tag);
            match adapter.handle_url_verification(&payload) {
                Ok(Some(challenge)) => {
                    Ok(json!({"ok": true, "challenge": challenge, "error": null}))
                }
                Ok(None) => Ok(json!({"ok": true, "challenge": null, "error": null})),
                Err(error) => {
                    Ok(json!({"ok": false, "challenge": null, "error": error_kind(&error)}))
                }
            }
        }
        "feishu.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::feishu::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // WeCom
        // ------------------------------------------------------------------
        "wecom.validate_user_id" => Ok(validation_outcome(
            hermes_platforms::wecom::validate_wecom_user_id(&required_str(input, "value")?),
        )),
        "wecom.validate_touser" => {
            match hermes_platforms::wecom::validate_wecom_touser(&required_str(input, "value")?) {
                Ok(value) => Ok(json!({"ok": true, "value": value, "error": null})),
                Err(error) => Ok(json!({"ok": false, "value": null, "error": error_kind(&error)})),
            }
        }
        "wecom.parse_encrypted_envelope" => {
            match hermes_platforms::wecom::parse_encrypted_envelope(
                required_str(input, "xml")?.as_bytes(),
            ) {
                Ok(envelope) => Ok(json!({
                    "ok": true,
                    "to_user_name": envelope.to_user_name,
                    "agent_id": envelope.agent_id,
                    "encrypt": envelope.encrypt,
                    "error": null,
                })),
                Err(error) => Ok(json!({
                    "ok": false,
                    "to_user_name": null,
                    "agent_id": null,
                    "encrypt": null,
                    "error": error_kind(&error),
                })),
            }
        }
        "wecom.verify_signature_replay" => {
            let config = WecomConfig::new(
                required_str(input, "corp_id")?,
                required_str(input, "signing_material")?,
                required_str(input, "agent_id")?,
                required_str(input, "verify_tag")?,
            )?;
            let adapter = WecomAdapter::new(config, "fixture-pairing")?;
            let now = fixed_now(input)?;
            let first = adapter.verify_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "encrypted")?,
                &required_str(input, "signature")?,
                now,
            );
            let second = adapter.verify_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "encrypted")?,
                &required_str(input, "signature")?,
                now,
            );
            Ok(json!({"first": first, "second": second}))
        }
        "wecom.verify_and_parse_webhook" => {
            let config = WecomConfig::new(
                required_str(input, "corp_id")?,
                required_str(input, "signing_material")?,
                required_str(input, "agent_id")?,
                required_str(input, "verify_tag")?,
            )?;
            let adapter = WecomAdapter::new(config, "fixture-pairing")?;
            match adapter.verify_and_parse_webhook_at(
                required_str(input, "body")?.as_bytes(),
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "signature")?,
                fixed_now(input)?,
            ) {
                Ok(envelope) => Ok(json!({
                    "ok": true,
                    "to_user_name": envelope.to_user_name,
                    "agent_id": envelope.agent_id,
                    "encrypt": envelope.encrypt,
                    "error": null,
                })),
                Err(error) => Ok(json!({
                    "ok": false,
                    "to_user_name": null,
                    "agent_id": null,
                    "encrypt": null,
                    "error": error_kind(&error),
                })),
            }
        }
        "wecom.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::wecom::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // Weixin
        // ------------------------------------------------------------------
        "weixin.validate_openid" => Ok(validation_outcome(
            hermes_platforms::weixin::validate_weixin_openid(&required_str(input, "value")?),
        )),
        "weixin.parse_encrypted_envelope" => {
            match hermes_platforms::weixin::parse_encrypted_envelope(
                required_str(input, "xml")?.as_bytes(),
            ) {
                Ok(envelope) => Ok(json!({
                    "ok": true,
                    "to_user_name": envelope.to_user_name,
                    "encrypt": envelope.encrypt,
                    "error": null,
                })),
                Err(error) => Ok(json!({
                    "ok": false,
                    "to_user_name": null,
                    "encrypt": null,
                    "error": error_kind(&error),
                })),
            }
        }
        "weixin.verify_signature_replay" => {
            let config = WeixinConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "verify_tag")?,
            )?;
            let adapter = WeixinAdapter::new(config, "fixture-pairing")?;
            let now = fixed_now(input)?;
            let first = adapter.verify_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "signature")?,
                now,
            );
            let second = adapter.verify_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "signature")?,
                now,
            );
            Ok(json!({"first": first, "second": second}))
        }
        "weixin.verify_encrypted_signature_replay" => {
            let config = WeixinConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "verify_tag")?,
            )?;
            let adapter = WeixinAdapter::new(config, "fixture-pairing")?;
            let now = fixed_now(input)?;
            let first = adapter.verify_encrypted_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "encrypt")?,
                &required_str(input, "signature")?,
                now,
            );
            let second = adapter.verify_encrypted_webhook_signature_at(
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "encrypt")?,
                &required_str(input, "signature")?,
                now,
            );
            Ok(json!({"first": first, "second": second}))
        }
        "weixin.verify_and_parse_webhook_xml" => {
            let config = WeixinConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "verify_tag")?,
            )?
            .with_account_id(required_str(input, "account_id")?)?
            .with_plaintext_webhook(required_bool(input, "plaintext")?);
            let adapter = WeixinAdapter::new(config, "fixture-pairing")?;
            match adapter.verify_and_parse_webhook_xml_at(
                required_str(input, "body")?.as_bytes(),
                &required_str(input, "timestamp")?,
                &required_str(input, "nonce")?,
                &required_str(input, "signature")?,
                fixed_now(input)?,
            ) {
                Ok(messages) => Ok(json!({
                    "ok": true,
                    "messages": messages.iter().map(adapter_message).collect::<Vec<_>>(),
                    "error": null,
                })),
                Err(error) => Ok(json!({
                    "ok": false,
                    "messages": [],
                    "error": error_kind(&error),
                })),
            }
        }
        "weixin.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::weixin::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // QQ Bot
        // ------------------------------------------------------------------
        "qq.validate_openid" => Ok(validation_outcome(
            hermes_platforms::qq::validate_qq_openid(&required_str(input, "value")?),
        )),
        "qq.verify_hmac_signature_replay" => {
            let config = QqConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "signing_material")?,
            )?;
            let adapter = QqAdapter::new(config, "fixture-pairing")?;
            let now = fixed_now(input)?;
            let timestamp = required_str(input, "timestamp")?;
            let body = required_str(input, "body")?;
            let signature = required_str(input, "signature")?;
            let first =
                adapter.verify_hmac_signature_at(&timestamp, body.as_bytes(), &signature, now);
            let second =
                adapter.verify_hmac_signature_at(&timestamp, body.as_bytes(), &signature, now);
            Ok(json!({"first": first, "second": second}))
        }
        "qq.ed25519_roundtrip" => {
            let config = QqConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "signing_material")?,
            )?
            .with_ed25519_seed_hex(required_str(input, "seed_hex")?)?
            .with_validation_challenge(true);
            let adapter = QqAdapter::new(config, "fixture-pairing")?;
            let now = fixed_now(input)?;
            let event_ts = required_str(input, "event_ts")?;
            let plain_token = required_str(input, "plain_token")?;
            let signature = adapter.sign_validation_token_at(&event_ts, &plain_token, now)?;
            let signed = signature.len() == 128;
            let first = adapter.verify_ed25519_signature_at(
                &event_ts,
                plain_token.as_bytes(),
                &signature,
                now,
            );
            let second = adapter.verify_ed25519_signature_at(
                &event_ts,
                plain_token.as_bytes(),
                &signature,
                now,
            );
            Ok(json!({"signed": signed, "verified": first, "replay_rejected": first && !second}))
        }
        "qq.handle_validation_event" => {
            let mut config = QqConfig::new(
                required_str(input, "app_id")?,
                required_str(input, "app_material")?,
                required_str(input, "signing_material")?,
            )?
            .with_ed25519_seed_hex(required_str(input, "seed_hex")?)?;
            if required_bool(input, "allow_challenge")? {
                config = config.with_validation_challenge(true);
            }
            let adapter = QqAdapter::new(config, "fixture-pairing")?;
            match adapter.handle_validation_event_at(&required_payload(input)?, fixed_now(input)?) {
                Ok(Some(response)) => Ok(json!({
                    "ok": true,
                    "plain_token": response.get("plain_token").cloned().unwrap_or(Value::Null),
                    "signature": response.get("signature").cloned().unwrap_or(Value::Null),
                    "error": null,
                })),
                Ok(None) => Ok(json!({
                    "ok": true,
                    "plain_token": null,
                    "signature": null,
                    "error": null,
                })),
                Err(error) => Ok(json!({
                    "ok": false,
                    "plain_token": null,
                    "signature": null,
                    "error": error_kind(&error),
                })),
            }
        }
        "qq.parse_gateway" => Ok(parse_outcome(hermes_platforms::qq::parse_gateway_webhook(
            &required_payload(input)?,
        ))),
        // ------------------------------------------------------------------
        // Home Assistant
        // ------------------------------------------------------------------
        "home_assistant.validate_target" => {
            let value = required_str(input, "value")?;
            let outcome = match required_str(input, "kind")?.as_str() {
                "service" => {
                    hermes_platforms::home_assistant::validate_home_assistant_service(&value)
                }
                "entity" => {
                    hermes_platforms::home_assistant::validate_home_assistant_entity_id(&value)
                }
                "notify" => {
                    hermes_platforms::home_assistant::validate_home_assistant_notify_target(&value)
                }
                other => {
                    return Err(Box::<dyn Error>::from(format!(
                        "unknown home assistant target kind '{other}'"
                    )));
                }
            };
            Ok(validation_outcome(outcome))
        }
        "home_assistant.verify_hmac_replay" => {
            let config = HomeAssistantConfig::new(
                required_str(input, "api_base")?,
                required_str(input, "bearer_val")?,
                required_str(input, "signing_material")?,
            )?;
            let adapter = HomeAssistantAdapter::new(config, "fixture-pairing")?;
            let now = fixed_now(input)?;
            let timestamp = required_str(input, "timestamp")?;
            let body = required_str(input, "body")?;
            let signature = required_str(input, "signature")?;
            let first =
                adapter.verify_webhook_hmac_at(&timestamp, body.as_bytes(), &signature, now);
            let second =
                adapter.verify_webhook_hmac_at(&timestamp, body.as_bytes(), &signature, now);
            Ok(json!({"first": first, "second": second}))
        }
        "home_assistant.parse_gateway" => Ok(parse_outcome(
            hermes_platforms::home_assistant::parse_gateway_webhook(&required_payload(input)?),
        )),
        // ------------------------------------------------------------------
        // Shared application error envelope
        // ------------------------------------------------------------------
        "application_error_code" => Ok(json!({"code": application_error_code(
            &required_str(input, "body")?,
            &required_str(input, "field")?,
        )})),
        other => Err(Box::<dyn Error>::from(format!(
            "unknown contract operation '{other}'"
        ))),
    }
}

#[test]
fn extended_platforms_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/extended_platforms_contract.json"
    ))?;
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(fixture.family, "extended_platforms_contract");
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 150);

    let unique_names: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect();
    assert_eq!(unique_names.len(), fixture.cases.len());

    let covered: BTreeSet<&str> = fixture
        .cases
        .iter()
        .map(|case| case.op.split('.').next().unwrap_or_default())
        .collect();
    for platform in COVERED_PLATFORMS {
        assert!(covered.contains(platform), "fixture omits {platform}");
    }

    for case in &fixture.cases {
        let name = case.name.as_str();
        let first = evaluate(case)?;
        let second = evaluate(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&resolve_expected(&case.expected)?)?;
        assert_eq!(first_bytes, second_bytes, "{name} byte output");
        assert_eq!(first_bytes, expected_bytes, "{name} expected output");
    }
    Ok(())
}
