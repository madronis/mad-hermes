#![cfg(unix)]
#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Output captured when a command is yielded to the background must pass
//! through the same secret masking as a completed foreground command.

use std::sync::Arc;
use std::time::{Duration, Instant};

use hermes_core::SecretScope;
use hermes_terminal::background::ProcessPoll;
use hermes_terminal::{
    BackgroundProcessRegistry, ExecRequest, LocalTerminal, ProcessState, TerminalBackend,
};

const SECRET: &str = "synthetic-background-yield-secret-424242";
const SESSION: &str = "background-yield-session";

fn scope() -> Arc<SecretScope> {
    let mut secrets = SecretScope::in_memory();
    secrets.set("BG_YIELD_TOKEN", SECRET).unwrap();
    Arc::new(secrets)
}

async fn wait_for_yielded_output(registry: &BackgroundProcessRegistry, id: &str) -> ProcessPoll {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let poll = registry.poll(SESSION, id).unwrap();
        if poll.output.contains("[REDACTED]") || poll.output.contains(SECRET) {
            return poll;
        }
        assert!(
            Instant::now() < deadline,
            "background process did not yield output before the deadline"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
async fn secret_printed_before_background_yield_is_masked_like_a_completed_command() {
    let directory = tempfile::tempdir().unwrap();
    let secrets = scope();

    // Reference path: a foreground command that runs to completion.
    let terminal = LocalTerminal::new(directory.path()).with_secrets(Arc::clone(&secrets));
    let completed = terminal
        .execute(&ExecRequest {
            command: format!("printf '%s\\n' '{SECRET}'"),
            ..ExecRequest::default()
        })
        .await
        .unwrap();
    assert_eq!(completed.exit_code, 0);
    assert!(!completed.stdout.contains(SECRET), "{:?}", completed.stdout);
    assert!(completed.stdout.contains("[REDACTED]"));

    // The yielded path: the command prints the secret and then keeps running,
    // so its output is read while the process is still in the background.
    let registry =
        BackgroundProcessRegistry::new(directory.path().to_path_buf()).with_secrets(secrets);
    let id = registry
        .spawn_for_session(
            ExecRequest {
                command: format!("printf '%s\\n' '{SECRET}'; sleep 30"),
                ..ExecRequest::default()
            },
            SESSION,
        )
        .unwrap();

    let yielded = wait_for_yielded_output(&registry, &id).await;
    let log = registry.log(SESSION, &id, 0, 4096).unwrap();
    let killed = registry.kill_for_session(&id, SESSION).unwrap();
    let finished = registry.wait(SESSION, &id, 5_000).await.unwrap();

    assert!(killed, "the background test process was not signalled");
    assert_eq!(yielded.state, ProcessState::Running);
    assert!(!yielded.output.contains(SECRET), "{:?}", yielded.output);
    assert!(yielded.output.contains("[REDACTED]"));
    assert!(!log.output.contains(SECRET), "{:?}", log.output);
    assert!(log.output.contains("[REDACTED]"));
    assert!(!finished.output.contains(SECRET), "{:?}", finished.output);
    assert!(finished.output.contains("[REDACTED]"));

    // The secret is replaced by the same placeholder in both paths, so the
    // yielded text is not merely truncated or dropped.
    assert_eq!(
        yielded.output.trim_end(),
        completed.stdout.trim_end(),
        "yielded output must be masked identically to completed output"
    );
    assert_eq!(log.output.trim_end(), completed.stdout.trim_end());
    assert_eq!(finished.output.trim_end(), completed.stdout.trim_end());
}
