//! `hermes-sandbox`: bounded code-execution kernel and cloud sandbox backends.
//!
//! The crate provides two complementary execution surfaces:
//!
//! - [`kernel::CodeExecutionKernel`] runs untrusted snippets written in
//!   [`kernel::CodeLanguage`] inside ephemeral, workspace-confined session
//!   directories, with a rebuilt child environment (loader and injection
//!   variables such as `LD_PRELOAD`, `PYTHONPATH`, `NODE_OPTIONS`,
//!   `BASH_ENV`, and `PATH` overrides are always stripped), argv-only
//!   interpreter invocation, hard deadlines with kill-on-expiry, bounded
//!   head-and-tail output capture, secret redaction, and optional Linux
//!   `bwrap` OS-level isolation with a fail-closed strict policy;
//! - [`cloud`] implements SSRF-guarded cloud sandbox terminal backends
//!   ([`cloud::ModalTerminal`], [`cloud::DaytonaTerminal`], and
//!   [`cloud::VercelSandboxTerminal`]) that refuse redirects, pin resolved
//!   addresses, redact every credential from `Debug`, and bound response
//!   bodies.
//!
//! [`tools::CodeExecutionTool`] exposes the kernel to models as the
//! `code_execution` tool with structured JSON metadata.

#![forbid(unsafe_code)]
// `Tool::{name, description, toolset}` and `CloudSandboxBackend::name` return
// `&str` so dynamic adapters can borrow owned strings while static built-ins
// return literals.
#![allow(clippy::unnecessary_literal_bound)]

pub mod cloud;
pub mod kernel;
pub mod tools;

pub use cloud::{
    CloudSandboxBackend, DEFAULT_CLOUD_OUTPUT_BYTES, DEFAULT_CLOUD_TIMEOUT_SECS, DaytonaConfig,
    DaytonaTerminal, MAX_CLOUD_BODY_BYTES, ModalConfig, ModalTerminal, VercelSandboxConfig,
    VercelSandboxTerminal,
};
pub use kernel::{
    CodeExecutionKernel, CodeExecutionOutput, CodeExecutionRequest, CodeLanguage,
    DEFAULT_MAX_OUTPUT_BYTES, DEFAULT_TIMEOUT_SECS, KernelLimits, MAX_CODE_BYTES, NestedToolCalls,
    in_flight_fields, saved_output_advice,
};
pub use tools::CodeExecutionTool;

/// Current visibility of OS-level isolation through Linux `bwrap`.
///
/// Availability reports executable resolution only; it does not attempt to
/// create namespaces or otherwise probe host sandbox policy.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct OsIsolationStatus {
    /// Whether an executable `bwrap` binary was resolved.
    pub available: bool,
    /// Resolved binary path when available.
    pub binary: Option<std::path::PathBuf>,
    /// Human-readable explanation of the resolution result.
    pub reason: String,
}

/// Inspect OS-level isolation using automatic `bwrap` discovery on `PATH`.
///
/// This performs filesystem metadata checks only and never shells out. The
/// ambient `PATH` is sanitized first: empty, relative, and `.` entries are
/// discarded, so an attacker-writable working directory cannot influence
/// `bwrap` discovery. Discovery then trusts no `PATH` entry further than the
/// standard system binary directories (`/usr/bin`, `/bin`, `/usr/sbin`,
/// `/sbin`, `/usr/local/bin`), and accepts a candidate only when every
/// ancestor directory up to `/` and the binary itself are root-owned,
/// non-symlinked, and not group- or world-writable - so an
/// attacker-writable entry such as `/tmp` or `$HOME/.local/bin` can never
/// supply the sandbox wrapper. Use [`CodeExecutionKernel::os_isolation_status`]
/// to include an explicitly configured binary in the report.
#[must_use]
pub fn os_isolation_status() -> OsIsolationStatus {
    let path = std::env::var_os("PATH");
    os_isolation_status_on_sanitized(path.as_deref())
}

/// Resolve `bwrap` on a sanitized search list, without mutating the process
/// environment.
fn os_isolation_status_on_sanitized(path_value: Option<&std::ffi::OsStr>) -> OsIsolationStatus {
    let sanitized = path_value.map(sanitize_search_path);
    kernel::os_isolation_status_on(None, sanitized.as_deref())
}

/// Keep only the `PATH` entries that cannot resolve against the process
/// working directory: empty, relative, and `.`-style entries are discarded.
///
/// A search list whose entries are all discarded sanitizes to the empty
/// `PATH`, which fails closed during discovery. Re-joining the kept entries
/// fails closed the same way.
fn sanitize_search_path(path_value: &std::ffi::OsStr) -> std::ffi::OsString {
    let kept: Vec<std::path::PathBuf> = std::env::split_paths(path_value)
        .filter(|entry| !entry.as_os_str().is_empty() && entry.is_absolute())
        .collect();
    std::env::join_paths(kept).unwrap_or_default()
}

/// Crate semantic version string.
pub const CRATE_VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use super::*;
    use hermes_tools::Tool as _;
    use std::ffi::OsString;
    use tempfile::tempdir;

    #[test]
    fn crate_version_is_not_empty() {
        assert_ne!(CRATE_VERSION, "");
    }

    #[test]
    fn os_isolation_status_exposes_resolution_and_reason() {
        let status = os_isolation_status();
        assert_eq!(status.available, status.binary.is_some());
        assert_ne!(status.reason, "");
        #[cfg(not(target_os = "linux"))]
        assert!(!status.available);
    }

    #[cfg(unix)]
    #[test]
    fn sanitize_search_path_discards_empty_relative_and_dot_entries() {
        let raw =
            std::env::join_paths(["/usr/bin", "", ".", "./bin", "relative", "/usr/local/bin"])
                .unwrap();
        assert_eq!(
            sanitize_search_path(raw.as_os_str()),
            std::env::join_paths(["/usr/bin", "/usr/local/bin"]).unwrap()
        );
    }

    #[test]
    fn sanitize_search_path_fails_closed_when_no_entry_survives() {
        for raw in [
            vec![OsString::from(".")],
            vec![OsString::from("")],
            vec![OsString::from("./bin")],
            vec![OsString::from("relative/bin")],
            vec![
                OsString::from("."),
                OsString::from(""),
                OsString::from("bin"),
            ],
        ] {
            let path_value = std::env::join_paths(raw).unwrap();
            assert_eq!(
                sanitize_search_path(path_value.as_os_str()),
                OsString::new(),
                "a search list of only relative entries must sanitize to the empty PATH"
            );
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn bwrap_discovery_rejects_attacker_writable_path_entries() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        // The temp root is an ancestor of the fixture directory; pin it so the
        // discovery fixture never depends on the process umask.
        std::fs::set_permissions(directory.path(), std::fs::Permissions::from_mode(0o755)).unwrap();
        let bin = directory.path().join("bin");
        std::fs::create_dir(&bin).unwrap();
        // Explicit mode so the pinned-binary parent check never depends on
        // the process umask.
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let binary = bin.join("bwrap");
        std::fs::write(&binary, b"#!/bin/sh\ntrue\n").unwrap();
        std::fs::set_permissions(&binary, std::fs::Permissions::from_mode(0o755)).unwrap();

        // A fake executable `bwrap` planted in a writable tempdir - reached
        // through relative entries, an absolute tempdir entry, and a
        // `$HOME`-style `.local/bin` spelling - must never be selected, and
        // discovery must fail closed while no trusted entry is on the list.
        let relative = relative_path_from_cwd(&bin);
        for path_value in [
            std::env::join_paths([OsString::from("."), relative.clone().into()]).unwrap(),
            std::env::join_paths([
                OsString::from("."),
                relative.into(),
                bin.as_os_str().to_owned(),
            ])
            .unwrap(),
            std::env::join_paths([bin.as_os_str().to_owned()]).unwrap(),
            std::env::join_paths([
                directory.path().join(".local/bin").into_os_string(),
                bin.as_os_str().to_owned(),
            ])
            .unwrap(),
        ] {
            let status = os_isolation_status_on_sanitized(Some(path_value.as_os_str()));
            assert!(!status.available, "{}", status.reason);
            assert_eq!(
                status.binary, None,
                "the fake tempdir bwrap must never be selected"
            );
        }

        // The pinned-binary escape hatch is unaffected: an explicitly
        // configured binary is honored without trusting any `PATH` entry.
        let pinned =
            crate::CodeExecutionKernel::new(directory.path(), crate::KernelLimits::default())
                .unwrap()
                .with_sandbox_binary(Some(binary.clone()));
        let status = pinned.os_isolation_status();
        assert!(status.available, "{}", status.reason);
        assert_eq!(status.binary, Some(binary));
    }

    /// Best-effort relative spelling of `target` from the process working
    /// directory, used to build relative `PATH` entries in tests.
    #[cfg(target_os = "linux")]
    fn relative_path_from_cwd(target: &std::path::Path) -> std::path::PathBuf {
        let cwd = std::env::current_dir().unwrap();
        let cwd_components: Vec<_> = cwd.components().collect();
        let target_components: Vec<_> = target.components().collect();
        let mut common = 0;
        while common < cwd_components.len()
            && common < target_components.len()
            && cwd_components[common] == target_components[common]
        {
            common += 1;
        }
        let mut relative = std::path::PathBuf::new();
        for _ in common..cwd_components.len() {
            relative.push("..");
        }
        for component in &target_components[common..] {
            relative.push(component.as_os_str());
        }
        relative
    }

    #[test]
    fn re_exports_are_usable_and_limits_are_hardened() {
        let directory = tempdir().unwrap();
        let kernel = CodeExecutionKernel::new(directory.path(), KernelLimits::default()).unwrap();
        assert_eq!(kernel.limits().max_code_bytes, MAX_CODE_BYTES);
        assert_eq!(MAX_CODE_BYTES, 256 * 1024);
        assert!(!kernel.limits().allow_network);

        let tool = CodeExecutionTool::new(kernel);
        assert_eq!(tool.name(), "code_execution");
        assert_eq!(tool.toolset(), "code_execution");

        let config = ModalConfig::new("https://api.modal.com", "ws", "app");
        assert_eq!(config.timeout_secs, DEFAULT_CLOUD_TIMEOUT_SECS);
        assert_eq!(DEFAULT_CLOUD_OUTPUT_BYTES, DEFAULT_MAX_OUTPUT_BYTES);
        assert!(ModalTerminal::new(config).is_ok());
        assert!(
            DaytonaTerminal::new(DaytonaConfig::new("https://api.daytona.example", "sbx")).is_ok()
        );
        assert!(
            VercelSandboxTerminal::new(VercelSandboxConfig::new(
                "https://api.vercel.example",
                "proj",
                "team"
            ))
            .is_ok()
        );
    }
}
