#![cfg(unix)]
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! A shell hook's approval covers the exact script bytes that run.
//!
//! These tests pin a SHA-256 digest, exercise a direct executable and an
//! interpreter-plus-script argv, and prove that a changed, unconsented, or
//! symlinked script fails closed before any process is spawned.

use std::path::Path;
use std::sync::Arc;

use hermes_agent::{ShellHookConfig, ShellHookInterceptor, ToolInterceptor};
use hermes_core::{HermesError, SecretScope, SessionId, ToolCall};
use serde_json::json;
use sha2::{Digest, Sha256};
use tempfile::TempDir;

const ALLOW_JSON: &str = "{\"decision\":\"allow\"}";

fn sha256_hex(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}

fn write_script(script: &Path, marker: &Path, body: &str) {
    let content = format!(
        "#!/bin/sh\nprintf '%s\\n' '{body}' >> '{}'\nprintf '%s\\n' '{ALLOW_JSON}'\n",
        marker.display()
    );
    std::fs::write(script, content).unwrap();
    let mut permissions = std::fs::metadata(script).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut permissions, 0o755);
    std::fs::set_permissions(script, permissions).unwrap();
}

fn write_python_script(script: &Path, marker: &Path, body: &str) {
    let marker = marker.to_str().unwrap();
    let content = format!(
        "from pathlib import Path\nwith Path({marker:?}).open('a', encoding='utf-8') as handle:\n    handle.write({body:?} + '\\n')\nprint({ALLOW_JSON:?})\n"
    );
    std::fs::write(script, content).unwrap();
    let mut permissions = std::fs::metadata(script).unwrap().permissions();
    std::os::unix::fs::PermissionsExt::set_mode(&mut permissions, 0o755);
    std::fs::set_permissions(script, permissions).unwrap();
}

fn marker_lines(marker: &Path) -> Vec<String> {
    std::fs::read_to_string(marker)
        .map_or_default(|contents| contents.lines().map(str::to_owned).collect())
}

fn config(script: &Path, expected: Option<String>) -> ShellHookConfig {
    ShellHookConfig {
        command: vec![script.display().to_string()],
        expected_script_sha256: expected,
        consented: true,
        max_output_bytes: 4096,
        ..ShellHookConfig::default()
    }
}

fn interceptor(directory: &TempDir, config: ShellHookConfig) -> ShellHookInterceptor {
    ShellHookInterceptor::new(
        vec![config],
        directory.path(),
        Arc::new(SecretScope::in_memory()),
    )
    .unwrap()
}

fn call() -> ToolCall {
    ToolCall {
        id: "hook-call".to_owned(),
        name: "terminal".to_owned(),
        arguments: json!({"command": "true"}),
    }
}

async fn fire(hook: &ShellHookInterceptor) -> Result<(), HermesError> {
    hook.before_tool_call(&call(), &SessionId::generate()).await
}

fn security_message(error: HermesError) -> String {
    match error {
        HermesError::Security(message) => message,
        other => panic!("expected a security refusal, got {other:?}"),
    }
}

#[tokio::test]
async fn matching_digest_executes_a_direct_script() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("guard.sh");
    let marker = directory.path().join("ran.log");
    write_script(&script, &marker, "approved");
    let expected = sha256_hex(&std::fs::read(&script).unwrap());

    let hook = interceptor(&directory, config(&script, Some(expected)));
    fire(&hook).await.unwrap();

    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);
}

#[tokio::test]
async fn changed_script_content_after_consent_fails_closed_without_spawning() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("guard.sh");
    let marker = directory.path().join("ran.log");
    write_script(&script, &marker, "approved");
    let expected = sha256_hex(&std::fs::read(&script).unwrap());
    let hook = interceptor(&directory, config(&script, Some(expected)));

    fire(&hook).await.unwrap();
    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);

    // Same path, new bytes: an update, a pull, or an edit after consent.
    write_script(&script, &marker, "tampered");
    let message = security_message(fire(&hook).await.unwrap_err());
    assert!(message.contains("changed since approval"), "{message}");
    assert!(message.contains("fresh approval"), "{message}");

    // The rejected bytes never ran: only the approved invocation is logged.
    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);
}

#[tokio::test]
async fn revoked_or_unconsented_changed_script_never_spawns() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("guard.sh");
    let marker = directory.path().join("ran.log");
    write_script(&script, &marker, "approved");
    let approved_digest = sha256_hex(&std::fs::read(&script).unwrap());
    write_script(&script, &marker, "tampered");

    let mut unconsented = config(&script, Some(approved_digest.clone()));
    unconsented.consented = false;
    let message = security_message(
        fire(&interceptor(&directory, unconsented))
            .await
            .unwrap_err(),
    );
    assert!(message.contains("explicit consent"), "{message}");
    assert_eq!(marker_lines(&marker), Vec::<String>::new());

    // A stale pin whose consent was revoked still refuses the replacement
    // bytes rather than running them without a fresh approval.
    let stale = config(&script, Some(approved_digest));
    let message = security_message(fire(&interceptor(&directory, stale)).await.unwrap_err());
    assert!(message.contains("changed since approval"), "{message}");
    assert_eq!(marker_lines(&marker), Vec::<String>::new());
}

#[tokio::test]
async fn interpreter_script_argument_pins_the_actual_script_file() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("guard.sh");
    let marker = directory.path().join("ran.log");
    write_script(&script, &marker, "approved");
    let script_digest = sha256_hex(&std::fs::read(&script).unwrap());

    let mut interpreter_config = config(&script, Some(script_digest.clone()));
    interpreter_config.command = vec!["/bin/sh".to_owned(), script.display().to_string()];
    let hook = interceptor(&directory, interpreter_config);

    fire(&hook).await.unwrap();
    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);

    // The pin covers the script operand, not the interpreter binary.
    let interpreter_digest = sha256_hex(&std::fs::read("/bin/sh").unwrap());
    assert_ne!(script_digest, interpreter_digest);

    write_script(&script, &marker, "tampered");
    let message = security_message(fire(&hook).await.unwrap_err());
    assert!(message.contains("changed since approval"), "{message}");
    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);
}

#[tokio::test]
async fn symlinked_script_is_rejected_before_spawn() {
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("target.sh");
    let marker = directory.path().join("ran.log");
    write_script(&target, &marker, "approved");
    let link = directory.path().join("guard.sh");
    std::os::unix::fs::symlink(&target, &link).unwrap();
    let expected = sha256_hex(&std::fs::read(&target).unwrap());

    let hook = interceptor(&directory, config(&link, Some(expected)));
    let message = security_message(fire(&hook).await.unwrap_err());
    assert!(message.contains("cannot be verified"), "{message}");
    assert_eq!(marker_lines(&marker), Vec::<String>::new());
}

#[test]
fn digest_validation_is_mandatory_even_when_the_script_exists() {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("guard.sh");
    let marker = directory.path().join("ran.log");
    write_script(&script, &marker, "approved");
    let result = ShellHookInterceptor::new(
        vec![config(&script, Some("not-a-digest".to_owned()))],
        directory.path(),
        Arc::new(SecretScope::in_memory()),
    );
    assert!(matches!(result, Err(HermesError::Validation(_))));
    assert_eq!(marker_lines(&marker), Vec::<String>::new());
}

async fn python_flag_pins_the_script(flag: &str) {
    let directory = tempfile::tempdir().unwrap();
    let script = directory.path().join("guard.py");
    let marker = directory.path().join("ran.log");
    write_python_script(&script, &marker, "approved");
    let expected = sha256_hex(&std::fs::read(&script).unwrap());

    let mut interpreter_config = config(&script, Some(expected));
    interpreter_config.command = vec![
        "/usr/bin/env".to_owned(),
        "python3".to_owned(),
        flag.to_owned(),
        script.display().to_string(),
    ];
    let hook = interceptor(&directory, interpreter_config);

    fire(&hook).await.unwrap();
    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);

    write_python_script(&script, &marker, "tampered");
    let message = security_message(fire(&hook).await.unwrap_err());
    assert!(message.contains("changed since approval"), "{message}");
    assert_eq!(marker_lines(&marker), vec!["approved".to_owned()]);
}

#[tokio::test]
async fn python_unbuffered_flag_pins_the_script() {
    python_flag_pins_the_script("-u").await;
}

#[tokio::test]
async fn python_attached_warning_flag_pins_the_script() {
    python_flag_pins_the_script("-Werror").await;
}
