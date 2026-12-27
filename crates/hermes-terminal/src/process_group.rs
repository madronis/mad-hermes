//! Safe process-group signaling shared by foreground and background execution.

#[cfg(windows)]
use std::path::PathBuf;

use tokio::process::Child;

/// Signal every process in the child's dedicated process group.
///
/// Invalid host PID conversions (including `0`, `1`, and values exceeding
/// `i32::MAX`) and already-reaped groups are ignored.
#[cfg(unix)]
pub(crate) fn kill_process_group(pid: u32) {
    use rustix::process::{Pid, Signal, kill_process_group};

    if pid <= 1 {
        return;
    }
    let Some(pid) = i32::try_from(pid).ok().and_then(Pid::from_raw) else {
        return;
    };
    if let Err(error) = kill_process_group(pid, Signal::KILL)
        && error != rustix::io::Errno::SRCH
    {
        tracing::debug!(%error, "failed to signal terminal process group");
    }
}

/// Non-Unix fallback; direct-child `kill_on_drop` and `start_kill` still apply.
#[cfg(all(not(unix), not(windows)))]
pub(crate) fn kill_process_group(_pid: u32) {}

/// End the child's whole process tree on Windows.
///
/// Windows has no process groups, and `kill_on_drop` or `start_kill` reach
/// only the direct child, so a wrapper's descendants would outlive a timeout
/// or a cancellation. `taskkill /T` follows the parent and child relationships
/// down from `pid`, which is still an unreaped child of this process at every
/// call site, and `/F` ends each one. The tool is started from the absolute
/// `System32` directory of this Windows installation, never through a `PATH`
/// lookup, and a missing tool leaves the direct-child kill as the fallback.
#[cfg(windows)]
pub(crate) fn kill_process_group(pid: u32) {
    use std::process::{Command, Stdio};

    if pid <= 1 {
        return;
    }
    let system_root = std::env::var_os("SystemRoot")
        .map(PathBuf::from)
        .filter(|root| root.is_absolute())
        .unwrap_or_else(|| PathBuf::from(r"C:\Windows"));
    let taskkill = system_root.join("System32").join("taskkill.exe");
    if !taskkill.is_file() {
        return;
    }
    let identifier = pid.to_string();
    let _ = Command::new(taskkill)
        .arg("/PID")
        .arg(&identifier)
        .args(["/T", "/F"])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Signal a process group when the platform provided a child identifier.
pub fn kill_optional_process_group(pid: Option<u32>) {
    if let Some(pid) = pid {
        kill_process_group(pid);
    }
}

/// Wait for `child` to terminate, kill any surviving members of its dedicated
/// process group *before* reaping the leader, invoke `before_reap`, and then
/// reap and return the child's exit status.
///
/// Waiting with `WEXITED | WNOWAIT` keeps the exited leader as an unreaped
/// zombie until after `SIGKILL` is sent to `pgid`, pinning both its PID and
/// PGID so the kernel cannot recycle `pgid` to an unrelated process.
#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
))]
pub async fn wait_and_cleanup_group(
    child: &mut Child,
    pgid: Option<u32>,
    before_reap: impl FnOnce(),
) -> std::io::Result<std::process::ExitStatus> {
    wait_and_cleanup_group_then(child, pgid, before_reap, || {}).await
}

/// Wait for `child` like [`wait_and_cleanup_group`], invoking `after_reap`
/// synchronously at the exact point the child is observed reaped.
///
/// The callback runs after `try_wait()` returns `Ok(Some(_))` or `wait()`
/// returns a status or confirms the child is gone (`ECHILD`), with no `.await`
/// between reaping and the callback. A cancellation-aware owner can therefore
/// disarm its process-group guard before the wait future can be dropped,
/// closing the window where a recycled PID/PGID could be signalled.
#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
))]
pub(crate) async fn wait_and_cleanup_group_then<B, A>(
    child: &mut Child,
    pgid: Option<u32>,
    before_reap: B,
    after_reap: A,
) -> std::io::Result<std::process::ExitStatus>
where
    B: FnOnce(),
    A: FnOnce(),
{
    use rustix::process::Pid;

    let target = child
        .id()
        .filter(|&id| pgid == Some(id) && id > 1)
        .and_then(|id| {
            i32::try_from(id)
                .ok()
                .and_then(Pid::from_raw)
                .map(|p| (id, p))
        });
    let mut after_reap = Some(after_reap);

    if let Some((raw_pid, pid)) = target
        && wait_for_exit_unreaped(pid).await
    {
        kill_process_group(raw_pid);
        before_reap();
        match child.try_wait() {
            Ok(Some(status)) => {
                if let Some(callback) = after_reap.take() {
                    callback();
                }
                return Ok(status);
            }
            Ok(None) => {}
            Err(error) => {
                if (child.id().is_none() || wait_error_confirms_reaped(&error))
                    && let Some(callback) = after_reap.take()
                {
                    callback();
                }
                return Err(error);
            }
        }
    }

    let result = child.wait().await;
    if (result.is_ok()
        || child.id().is_none()
        || result
            .as_ref()
            .err()
            .is_some_and(wait_error_confirms_reaped))
        && let Some(callback) = after_reap.take()
    {
        callback();
    }
    result
}

#[cfg(unix)]
pub(crate) fn wait_error_confirms_reaped(error: &std::io::Error) -> bool {
    error.raw_os_error() == Some(rustix::io::Errno::CHILD.raw_os_error())
}

#[cfg(not(unix))]
pub(crate) fn wait_error_confirms_reaped(_error: &std::io::Error) -> bool {
    false
}

/// Fallback for platforms without `waitid(..., WNOWAIT)`.
///
/// Never signals `pgid` after reaping `child` to avoid PID-reuse races.
#[cfg(not(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
)))]
pub async fn wait_and_cleanup_group(
    child: &mut Child,
    _pgid: Option<u32>,
    _before_reap: impl FnOnce(),
) -> std::io::Result<std::process::ExitStatus> {
    child.wait().await
}

/// Fallback version of [`wait_and_cleanup_group_then`] without `WNOWAIT`.
#[cfg(not(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
)))]
pub(crate) async fn wait_and_cleanup_group_then<B, A>(
    child: &mut Child,
    _pgid: Option<u32>,
    _before_reap: B,
    after_reap: A,
) -> std::io::Result<std::process::ExitStatus>
where
    B: FnOnce(),
    A: FnOnce(),
{
    let result = child.wait().await;
    if result.is_ok()
        || child.id().is_none()
        || result
            .as_ref()
            .err()
            .is_some_and(wait_error_confirms_reaped)
    {
        after_reap();
    }
    result
}

#[cfg(all(
    unix,
    not(any(
        target_os = "cygwin",
        target_os = "horizon",
        target_os = "openbsd",
        target_os = "redox",
        target_os = "wasi",
    ))
))]
async fn wait_for_exit_unreaped(pid: rustix::process::Pid) -> bool {
    use rustix::io::Errno;
    use rustix::process::{WaitId, WaitIdOptions, waitid};
    use tokio::signal::unix::{SignalKind, signal};

    /// Delay between transient `waitid` retries.
    const RETRY_INTERVAL: std::time::Duration = std::time::Duration::from_millis(10);

    /// Transient `waitid` failures tolerated before falling back to a direct wait.
    const MAX_WAITID_TRANSIENT_RETRIES: u32 = 10;

    let options = WaitIdOptions::EXITED | WaitIdOptions::NOWAIT | WaitIdOptions::NOHANG;
    let mut sigchld = signal(SignalKind::child()).ok();
    let mut transient_retries = 0_u32;
    loop {
        match waitid(WaitId::Pid(pid), options) {
            Ok(Some(_)) => return true,
            Ok(None) => {
                transient_retries = 0;
                match sigchld.as_mut() {
                    // A closed signal stream must fall back to a direct wait
                    // instead of spinning on a source that can never fire.
                    Some(stream) => {
                        if stream.recv().await.is_none() {
                            return false;
                        }
                    }
                    None => tokio::time::sleep(RETRY_INTERVAL).await,
                }
            }
            Err(Errno::INTR) => {}
            Err(Errno::AGAIN) => {
                transient_retries = transient_retries.saturating_add(1);
                if transient_retries > MAX_WAITID_TRANSIENT_RETRIES {
                    return false;
                }
                tokio::time::sleep(RETRY_INTERVAL).await;
            }
            Err(Errno::CHILD) => return false,
            Err(error) => {
                tracing::debug!(%error, "waitid(WNOWAIT) failed; falling back to a direct wait");
                return false;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{kill_optional_process_group, kill_process_group};

    #[test]
    fn kill_process_group_ignores_reserved_and_overflow_pids() {
        kill_process_group(0);
        kill_process_group(1);
        kill_process_group(u32::MAX);
        kill_optional_process_group(None);
        kill_optional_process_group(Some(0));
        kill_optional_process_group(Some(1));
    }

    #[cfg(all(
        unix,
        not(any(
            target_os = "cygwin",
            target_os = "horizon",
            target_os = "openbsd",
            target_os = "redox",
            target_os = "wasi",
        ))
    ))]
    #[tokio::test]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    async fn wait_for_exit_unreaped_waits_for_a_running_child() {
        use std::time::Duration;

        use super::wait_for_exit_unreaped;

        let mut child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg("sleep 0.1")
            .kill_on_drop(true)
            .spawn()
            .expect("failed to spawn wait fixture");
        let pid = child.id().expect("wait fixture has no pid");
        let pid = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap())
            .expect("wait fixture pid overflowed");

        let waited = tokio::time::timeout(Duration::from_secs(2), wait_for_exit_unreaped(pid))
            .await
            .expect("wait_for_exit_unreaped did not finish for a running child");
        assert!(
            waited,
            "wait_for_exit_unreaped reported a live child as exited"
        );
        assert!(
            child
                .wait()
                .await
                .expect("failed to reap fixture")
                .success()
        );
    }

    #[cfg(all(
        unix,
        not(any(
            target_os = "cygwin",
            target_os = "horizon",
            target_os = "openbsd",
            target_os = "redox",
            target_os = "wasi",
        ))
    ))]
    #[tokio::test]
    #[allow(clippy::unwrap_used, clippy::expect_used)]
    async fn wait_for_exit_unreaped_falls_back_for_an_already_reaped_child() {
        use std::time::Duration;

        use super::wait_for_exit_unreaped;

        let mut child = tokio::process::Command::new("sh")
            .arg("-c")
            .arg("true")
            .kill_on_drop(true)
            .spawn()
            .expect("failed to spawn wait fixture");
        let pid = child.id().expect("wait fixture has no pid");
        let pid = rustix::process::Pid::from_raw(i32::try_from(pid).unwrap())
            .expect("wait fixture pid overflowed");
        assert!(
            child
                .wait()
                .await
                .expect("failed to reap fixture")
                .success()
        );

        let waited = tokio::time::timeout(Duration::from_secs(2), wait_for_exit_unreaped(pid))
            .await
            .expect("wait_for_exit_unreaped did not finish for a reaped child");
        assert!(
            !waited,
            "wait_for_exit_unreaped must fall back once the child is reaped elsewhere"
        );
    }
}
