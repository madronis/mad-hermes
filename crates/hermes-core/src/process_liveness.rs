//! Process-ID liveness checks with a conservative Windows denied-open fallback.

#![forbid(unsafe_code)]

/// Result of attempting to inspect one process directly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessOpenStatus {
    /// The process handle is open and the process has not exited.
    Running,
    /// The process object exists but the process has exited.
    Exited,
    /// The operating system denied access to a potentially live process.
    AccessDenied,
    /// No direct handle probe is available on this backend.
    Unavailable,
    /// The process ID is not present or the direct probe gave a terminal error.
    NotFound,
}

/// Injectable operating-system operations used by the liveness decision.
pub trait ProcessProbe {
    /// Inspect one process directly.
    fn open_process(&self, pid: u32) -> ProcessOpenStatus;

    /// Return whether the active system process list contains `pid`.
    ///
    /// `None` means the list could not be read reliably.
    fn process_list_contains(&self, pid: u32) -> Option<bool>;
}

/// Decide liveness using an injectable process backend.
///
/// A denied or unavailable direct probe is confirmed against the active process
/// list. This distinguishes another user's running process from an exited
/// process whose handle remains open. An unreadable list stays conservatively
/// alive rather than releasing a lock that may still be owned.
#[must_use]
pub fn process_is_running_with_probe(pid: u32, probe: &dyn ProcessProbe) -> bool {
    if pid == 0 {
        return false;
    }
    match probe.open_process(pid) {
        ProcessOpenStatus::Running => true,
        ProcessOpenStatus::AccessDenied | ProcessOpenStatus::Unavailable => {
            probe.process_list_contains(pid).unwrap_or(true)
        }
        ProcessOpenStatus::Exited | ProcessOpenStatus::NotFound => false,
    }
}

/// Return whether `pid` names a currently running process.
#[must_use]
#[cfg(unix)]
pub fn process_is_running(pid: u32) -> bool {
    let Some(pid) = i32::try_from(pid)
        .ok()
        .and_then(rustix::process::Pid::from_raw)
    else {
        return false;
    };
    match rustix::process::test_kill_process(pid) {
        Ok(()) => true,
        Err(error) => error == rustix::io::Errno::PERM,
    }
}

/// Return whether `pid` is on the active Windows process list.
///
/// Direct Win32 handle inspection requires unsafe FFI. The safe backend always
/// takes the denied-open path and asks the operating system's `tasklist` tool
/// for the active list instead. A held-open exited process is absent from that
/// list, while another user's live process remains present. Tool or output
/// failures conservatively read as alive.
#[must_use]
#[cfg(windows)]
pub fn process_is_running(pid: u32) -> bool {
    process_is_running_with_probe(pid, &WindowsProcessListProbe)
}

/// Return false on platforms without a supported process probe.
#[must_use]
#[cfg(not(any(unix, windows)))]
pub fn process_is_running(_pid: u32) -> bool {
    false
}

#[cfg(windows)]
struct WindowsProcessListProbe;

#[cfg(windows)]
impl ProcessProbe for WindowsProcessListProbe {
    fn open_process(&self, _pid: u32) -> ProcessOpenStatus {
        ProcessOpenStatus::Unavailable
    }

    fn process_list_contains(&self, pid: u32) -> Option<bool> {
        let system_root = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .filter(|root| root.is_absolute())
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        let tasklist = system_root.join("System32").join("tasklist.exe");
        if !tasklist.is_file() {
            return None;
        }
        let output = std::process::Command::new(tasklist)
            .arg("/FI")
            .arg(format!("PID eq {pid}"))
            .args(["/FO", "CSV", "/NH"])
            .stdin(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .output()
            .ok()?;
        if !output.status.success() {
            return None;
        }
        tasklist_output_contains(&String::from_utf8_lossy(&output.stdout), pid)
    }
}

#[cfg(any(windows, test))]
fn tasklist_output_contains(output: &str, pid: u32) -> Option<bool> {
    let output = output.trim();
    if output.is_empty() {
        return None;
    }
    if output
        .get(.."INFO: No tasks".len())
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("INFO: No tasks"))
    {
        return Some(false);
    }

    let mut parsed_rows = 0usize;
    for line in output.lines() {
        let Some(raw_pid) = line.split("\",\"").nth(1) else {
            continue;
        };
        let listed_pid = raw_pid.trim_matches('"').trim().parse::<u32>().ok()?;
        parsed_rows = parsed_rows.saturating_add(1);
        if listed_pid == pid {
            return Some(true);
        }
    }
    (parsed_rows > 0).then_some(false)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use std::cell::Cell;

    use super::{ProcessOpenStatus, ProcessProbe, process_is_running_with_probe};

    struct Fixture {
        opened: ProcessOpenStatus,
        listed: Option<bool>,
        list_calls: Cell<usize>,
    }

    impl ProcessProbe for Fixture {
        fn open_process(&self, _pid: u32) -> ProcessOpenStatus {
            self.opened
        }

        fn process_list_contains(&self, _pid: u32) -> Option<bool> {
            self.list_calls.set(self.list_calls.get().saturating_add(1));
            self.listed
        }
    }

    #[test]
    fn a_running_direct_process_is_alive_without_reading_the_process_list() {
        let probe = Fixture {
            opened: ProcessOpenStatus::Running,
            listed: None,
            list_calls: Cell::new(0),
        };

        assert!(process_is_running_with_probe(42, &probe));
        assert_eq!(probe.list_calls.get(), 0);
    }

    #[test]
    fn an_exited_held_open_process_absent_from_the_list_is_dead() {
        let probe = Fixture {
            opened: ProcessOpenStatus::AccessDenied,
            listed: Some(false),
            list_calls: Cell::new(0),
        };

        assert!(!process_is_running_with_probe(42, &probe));
        assert_eq!(probe.list_calls.get(), 1);
    }

    #[test]
    fn an_access_denied_process_present_in_the_list_is_alive() {
        let probe = Fixture {
            opened: ProcessOpenStatus::AccessDenied,
            listed: Some(true),
            list_calls: Cell::new(0),
        };

        assert!(process_is_running_with_probe(42, &probe));
        assert_eq!(probe.list_calls.get(), 1);
    }

    #[test]
    fn an_access_denied_process_with_an_unreadable_list_stays_conservatively_alive() {
        let probe = Fixture {
            opened: ProcessOpenStatus::AccessDenied,
            listed: None,
            list_calls: Cell::new(0),
        };

        assert!(process_is_running_with_probe(42, &probe));
        assert_eq!(probe.list_calls.get(), 1);
    }

    #[test]
    fn an_unavailable_direct_probe_uses_the_same_process_list_fallback() {
        for (listed, expected) in [(Some(true), true), (Some(false), false), (None, true)] {
            let probe = Fixture {
                opened: ProcessOpenStatus::Unavailable,
                listed,
                list_calls: Cell::new(0),
            };
            assert_eq!(process_is_running_with_probe(42, &probe), expected);
        }
    }

    #[test]
    fn unrecognized_tasklist_output_is_unknown_instead_of_a_pid_miss() {
        assert_eq!(
            super::tasklist_output_contains("Aufgaben werden angezeigt", 42),
            None
        );
    }

    #[test]
    fn parsed_tasklist_rows_and_the_no_match_banner_are_definitive() {
        assert_eq!(
            super::tasklist_output_contains("\"agent.exe\",\"41\",\"Console\"", 42),
            Some(false)
        );
        assert_eq!(
            super::tasklist_output_contains("\"agent.exe\",\"42\",\"Console\"", 42),
            Some(true)
        );
        assert_eq!(
            super::tasklist_output_contains(
                "INFO: No tasks are running which match the specified criteria.",
                42
            ),
            Some(false)
        );
    }
}
