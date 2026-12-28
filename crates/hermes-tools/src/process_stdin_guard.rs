//! Line-buffered dangerous-command guard for background `process` stdin writes.
//!
//! A shell or interpreter started as a background process reads further
//! commands from its stdin. The text sent there must receive the same command
//! check as a terminal command, but a caller can split one command over several
//! writes (`"rm -"` followed by `"rf /\n"`). [`StdinLineGuard`] therefore keeps
//! an unfinished line across calls, checks the line only when a line terminator
//! (`\n`, a lone `\r`, or an end-of-input character `\x04`) finishes it, and
//! forwards nothing from that call when the policy refuses the line. A `\r\n`
//! pair is one terminator.
//!
//! The remembered line is bounded. A line that would exceed the bound is
//! refused rather than truncated, because a truncated line is not the line the
//! reader will execute. A completed line, an end-of-input flush, or
//! [`StdinLineGuard::reset`] drops the remembered buffer.

use std::io::Write;

use thiserror::Error;

/// Default maximum bytes remembered for one unfinished stdin line.
pub const DEFAULT_MAX_LINE_BYTES: usize = 4096;

/// End-of-input character. A terminal hands typed text to the reader at it, and
/// a close finishes the line for a pipe.
pub const END_OF_INPUT: char = '\u{4}';

/// Policy used to judge one completed command line.
pub trait DangerousCommandPolicy {
    /// Return whether `command` must be refused.
    fn is_dangerous(&self, command: &str) -> bool;
}

impl<F> DangerousCommandPolicy for F
where
    F: Fn(&str) -> bool,
{
    fn is_dangerous(&self, command: &str) -> bool {
        self(command)
    }
}

/// Why a stdin write or flush was refused.
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum StdinGuardError {
    /// One line would exceed the bounded line buffer.
    #[error("stdin line exceeds the {limit}-byte buffer bound")]
    LineTooLong {
        /// The configured bound in bytes.
        limit: usize,
    },
    /// The dangerous-command policy refused the completed line.
    #[error("stdin line refused by dangerous-command policy: {command}")]
    DangerousCommand {
        /// The completed line, trimmed for the check.
        command: String,
    },
    /// The writable sink failed after the line passed the policy.
    #[error("stdin write failed: {message}")]
    Write {
        /// The I/O error text.
        message: String,
    },
}

/// A conservative built-in dangerous-command policy.
///
/// It recognizes the commands a background shell must never receive: a
/// recursive force delete of the filesystem root or a home directory, a
/// filesystem format, a raw write to a block device, a fork bomb, a recursive
/// permission change of `/`, a shutdown/reboot, and an append/redirect to a
/// block device. Ordinary text, including `rm -rf /tmp/scratch`, passes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ConservativeDangerousPolicy;

impl DangerousCommandPolicy for ConservativeDangerousPolicy {
    fn is_dangerous(&self, command: &str) -> bool {
        detect_dangerous_command(command)
    }
}

/// Return whether `command` is dangerous under the conservative policy.
#[must_use]
pub fn detect_dangerous_command(command: &str) -> bool {
    let normalized = command
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    if normalized.is_empty() {
        return false;
    }
    let catastrophic = [
        ":(){",
        ":(){ :|:& };:",
        "mkfs",
        "> /dev/sd",
        "of=/dev/sd",
        "of=/dev/nvme",
        "of=/dev/vd",
    ];
    if catastrophic
        .iter()
        .any(|fragment| normalized.contains(*fragment))
    {
        return true;
    }
    let tokens: Vec<&str> = normalized.split_whitespace().collect();
    if let Some(rm_index) = tokens
        .iter()
        .position(|token| *token == "rm" || token.ends_with("/rm"))
    {
        let after_rm = &tokens[rm_index + 1..];
        let mut recursive = false;
        let mut force = false;
        let mut targets = Vec::new();
        for token in after_rm {
            let bare = token.trim_matches(|character: char| {
                matches!(character, '"' | '\'' | ';' | '&' | '|' | '(' | ')')
            });
            if bare.starts_with('-') && bare != "-" {
                recursive |= bare.contains('r') || bare.contains("recursive");
                force |= bare.contains('f') || bare.contains("force");
            } else if !bare.is_empty() {
                targets.push(bare);
            }
        }
        if recursive
            && force
            && targets
                .iter()
                .any(|target| matches!(*target, "/" | "/*" | "~" | "$home" | "${home}"))
        {
            return true;
        }
    }
    if let Some(chmod_index) = tokens.iter().position(|token| *token == "chmod") {
        let after_chmod = &tokens[chmod_index + 1..];
        if after_chmod.contains(&"/")
            && after_chmod
                .iter()
                .any(|token| token.contains("777") || token.contains("a+rwx"))
        {
            return true;
        }
    }
    let first = tokens.first().copied().unwrap_or_default();
    if matches!(first, "shutdown" | "reboot" | "poweroff" | "halt") {
        return true;
    }
    if matches!(first, "sudo" | "doas")
        && tokens
            .get(1)
            .is_some_and(|token| matches!(*token, "shutdown" | "reboot" | "poweroff" | "halt"))
    {
        return true;
    }
    false
}

/// A line-buffered guard around one child's stdin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StdinLineGuard<P> {
    policy: P,
    max_line_bytes: usize,
    buffer: String,
}

impl<P: DangerousCommandPolicy> StdinLineGuard<P> {
    /// Create a guard with an explicit line-buffer bound.
    #[must_use]
    pub fn new(policy: P, max_line_bytes: usize) -> Self {
        Self {
            policy,
            max_line_bytes,
            buffer: String::new(),
        }
    }

    /// Create a guard with [`DEFAULT_MAX_LINE_BYTES`].
    #[must_use]
    pub fn with_default_limit(policy: P) -> Self {
        Self::new(policy, DEFAULT_MAX_LINE_BYTES)
    }

    /// The line text remembered from earlier calls.
    #[must_use]
    pub fn buffered(&self) -> &str {
        &self.buffer
    }

    /// The configured line-buffer bound in bytes.
    #[must_use]
    pub fn max_line_bytes(&self) -> usize {
        self.max_line_bytes
    }

    /// Drop the remembered buffer without writing it.
    pub fn reset(&mut self) {
        self.buffer.clear();
    }

    /// Buffer `data`, check every line it finishes, then forward only those
    /// finished lines to `sink`.
    ///
    /// Text after the last terminator stays in the buffer. If any finished line
    /// is too long or refused, nothing from this call is written, and the text
    /// remembered from earlier calls stays remembered: the child may still hold
    /// that prefix, so a later call must judge it again with whatever it sends.
    /// Returns the number of bytes written.
    pub fn write_all<W: Write>(
        &mut self,
        data: &str,
        sink: &mut W,
    ) -> Result<usize, StdinGuardError> {
        // Keep the remembered text in `self.buffer` until the whole call passes.
        // Every error path then leaves it in place for the next judgment.
        let mut pending = self.buffer.clone();
        let mut output = String::new();
        let mut rest = data;
        loop {
            if let Some((index, terminator)) = rest.char_indices().find(|(_, character)| {
                matches!(*character, '\n' | '\r') || *character == END_OF_INPUT
            }) {
                let mut terminator_len = terminator.len_utf8();
                if terminator == '\r' && rest[index + terminator_len..].starts_with('\n') {
                    terminator_len += 1;
                }
                let end = index + terminator_len;
                pending.push_str(&rest[..end]);
                let line_without_terminator = &pending[..pending.len() - terminator_len];
                if line_without_terminator.len() > self.max_line_bytes {
                    return Err(StdinGuardError::LineTooLong {
                        limit: self.max_line_bytes,
                    });
                }
                let command = line_without_terminator.trim();
                if !command.is_empty() && self.policy.is_dangerous(command) {
                    let command = command.to_owned();
                    return Err(StdinGuardError::DangerousCommand { command });
                }
                output.push_str(&pending);
                pending.clear();
                rest = &rest[end..];
            } else {
                pending.push_str(rest);
                let unfinished = pending.strip_suffix('\r').unwrap_or(pending.as_str());
                if unfinished.len() > self.max_line_bytes {
                    return Err(StdinGuardError::LineTooLong {
                        limit: self.max_line_bytes,
                    });
                }
                break;
            }
        }
        if let Err(error) = sink.write_all(output.as_bytes()) {
            return Err(StdinGuardError::Write {
                message: error.to_string(),
            });
        }
        self.buffer = pending;
        Ok(output.len())
    }

    /// Finish the remembered line as if stdin closed, check it, and write it.
    ///
    /// An empty buffer writes nothing and returns zero. A refusal leaves the
    /// remembered line in place, so another call cannot forward it unjudged.
    pub fn finish<W: Write>(&mut self, sink: &mut W) -> Result<usize, StdinGuardError> {
        let pending = self.buffer.clone();
        if pending.is_empty() {
            return Ok(0);
        }
        let unfinished = pending.trim_end_matches(['\r', '\n']);
        if unfinished.len() > self.max_line_bytes {
            return Err(StdinGuardError::LineTooLong {
                limit: self.max_line_bytes,
            });
        }
        let command = unfinished.trim();
        if !command.is_empty() && self.policy.is_dangerous(command) {
            return Err(StdinGuardError::DangerousCommand {
                command: command.to_owned(),
            });
        }
        if let Err(error) = sink.write_all(pending.as_bytes()) {
            return Err(StdinGuardError::Write {
                message: error.to_string(),
            });
        }
        self.buffer.clear();
        Ok(pending.len())
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::assert_is_empty)]
mod tests {
    use super::*;

    fn denying_split_rm(command: &str) -> bool {
        command.contains("rm -rf /")
    }

    #[test]
    fn a_command_split_over_calls_is_judged_as_the_line_it_forms() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("rm -", &mut sink).unwrap(), 0);
        assert_eq!(guard.buffered(), "rm -");
        assert!(sink.is_empty());
        assert_eq!(
            guard.write_all("rf /\n", &mut sink).unwrap_err(),
            StdinGuardError::DangerousCommand {
                command: "rm -rf /".to_owned()
            }
        );
        assert!(sink.is_empty());
        assert_eq!(guard.buffered(), "rm -");
    }

    #[test]
    fn a_safe_command_split_over_calls_arrives_whole() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("echo ", &mut sink).unwrap(), 0);
        assert_eq!(guard.write_all("hello\n", &mut sink).unwrap(), 11);
        assert_eq!(sink, b"echo hello\n");
        assert!(guard.buffered().is_empty());
    }

    #[test]
    fn eof_flushes_the_remembered_line() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("echo done", &mut sink).unwrap(), 0);
        assert_eq!(guard.finish(&mut sink).unwrap(), 9);
        assert_eq!(sink, b"echo done");
        assert!(guard.buffered().is_empty());
        assert_eq!(guard.finish(&mut sink).unwrap(), 0);
    }

    #[test]
    fn an_end_of_input_character_finishes_the_line_in_the_same_call() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("rm -", &mut sink).unwrap(), 0);
        assert_eq!(
            guard.write_all("rf /\u{4}", &mut sink).unwrap_err(),
            StdinGuardError::DangerousCommand {
                command: "rm -rf /".to_owned()
            }
        );
        assert!(sink.is_empty());
        assert_eq!(guard.buffered(), "rm -");

        let mut safe = StdinLineGuard::with_default_limit(denying_split_rm);
        assert_eq!(safe.write_all("echo hi\u{4}", &mut sink).unwrap(), 8);
        assert_eq!(sink, b"echo hi\x04");
    }

    #[test]
    fn a_dangerous_unfinished_line_is_refused_at_eof() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("rm -rf /", &mut sink).unwrap(), 0);
        assert_eq!(
            guard.finish(&mut sink).unwrap_err(),
            StdinGuardError::DangerousCommand {
                command: "rm -rf /".to_owned()
            }
        );
        assert!(sink.is_empty());
        assert_eq!(guard.buffered(), "rm -rf /");
        assert!(guard.finish(&mut sink).is_err());
        assert_eq!(guard.buffered(), "rm -rf /");
        guard.reset();
        assert_eq!(guard.finish(&mut sink).unwrap(), 0);
    }

    #[test]
    fn a_refused_line_stays_remembered_until_reset() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("rm -rf /", &mut sink).unwrap(), 0);
        assert!(matches!(
            guard.write_all("\n", &mut sink),
            Err(StdinGuardError::DangerousCommand { .. })
        ));
        assert_eq!(guard.buffered(), "rm -rf /");
        assert!(matches!(
            guard.write_all("\n", &mut sink),
            Err(StdinGuardError::DangerousCommand { .. })
        ));
        assert!(sink.is_empty());
        guard.reset();
        assert_eq!(guard.write_all("echo ok\n", &mut sink).unwrap(), 8);
        assert_eq!(sink, b"echo ok\n");
    }

    #[test]
    fn the_line_buffer_bound_fails_closed_without_truncating() {
        let mut guard = StdinLineGuard::new(denying_split_rm, 8);
        let mut sink = Vec::new();
        assert_eq!(
            guard.write_all("123456789", &mut sink).unwrap_err(),
            StdinGuardError::LineTooLong { limit: 8 }
        );
        assert!(sink.is_empty());
        assert!(guard.buffered().is_empty());

        assert_eq!(guard.write_all("1234", &mut sink).unwrap(), 0);
        assert_eq!(
            guard.write_all("56789", &mut sink).unwrap_err(),
            StdinGuardError::LineTooLong { limit: 8 }
        );
        assert!(sink.is_empty());
        assert_eq!(guard.buffered(), "1234");
        assert_eq!(
            guard.write_all("123456789\n", &mut sink).unwrap_err(),
            StdinGuardError::LineTooLong { limit: 8 }
        );
        assert_eq!(guard.buffered(), "1234");
        assert!(guard.write_all("12345678\n", &mut sink).is_err());
        guard.reset();
        assert_eq!(guard.write_all("12345678\n", &mut sink).unwrap(), 9);
        assert_eq!(sink, b"12345678\n");
    }

    #[test]
    fn safe_multiline_text_arrives_in_one_write() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(
            guard.write_all("echo one\necho two\n", &mut sink).unwrap(),
            18
        );
        assert_eq!(sink, b"echo one\necho two\n");
        assert!(guard.buffered().is_empty());
    }

    #[test]
    fn a_dangerous_later_line_refuses_the_whole_call() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(
            guard
                .write_all("echo one\nrm -rf /\necho two\n", &mut sink)
                .unwrap_err(),
            StdinGuardError::DangerousCommand {
                command: "rm -rf /".to_owned()
            }
        );
        assert!(sink.is_empty());
        assert!(guard.buffered().is_empty());
    }

    #[test]
    fn reset_drops_the_remembered_prefix() {
        let mut guard = StdinLineGuard::with_default_limit(denying_split_rm);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("rm -rf /", &mut sink).unwrap(), 0);
        assert_eq!(guard.buffered(), "rm -rf /");
        guard.reset();
        assert!(guard.buffered().is_empty());
        assert_eq!(guard.write_all("echo ok\n", &mut sink).unwrap(), 8);
        assert_eq!(sink, b"echo ok\n");
    }

    #[test]
    fn a_lone_carriage_return_splits_lines_for_a_prefix_sensitive_policy() {
        let checks = std::cell::Cell::new(0_u32);
        let mut guard = StdinLineGuard::with_default_limit(|command: &str| {
            checks.set(checks.get() + 1);
            command.starts_with("rm -rf /")
        });
        let mut sink = Vec::new();
        assert_eq!(
            guard
                .write_all("safe-prefix\rrm -rf /\n", &mut sink)
                .unwrap_err(),
            StdinGuardError::DangerousCommand {
                command: "rm -rf /".to_owned()
            }
        );
        assert_eq!(checks.get(), 2);
        assert!(sink.is_empty());
        assert!(guard.buffered().is_empty());
    }

    #[test]
    fn a_carriage_return_line_feed_pair_is_one_terminator() {
        let checked = std::cell::RefCell::new(Vec::new());
        let mut guard = StdinLineGuard::with_default_limit(|command: &str| {
            checked.borrow_mut().push(command.to_owned());
            false
        });
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("echo ok\r\n", &mut sink).unwrap(), 9);
        assert_eq!(sink, b"echo ok\r\n");
        assert_eq!(checked.borrow().len(), 1);
        assert_eq!(
            checked.borrow().first().map(String::as_str),
            Some("echo ok")
        );
        assert!(guard.buffered().is_empty());
    }

    #[test]
    fn blank_lines_are_forwarded_without_asking_the_policy() {
        let mut guard = StdinLineGuard::with_default_limit(|_command: &str| true);
        let mut sink = Vec::new();
        assert_eq!(guard.write_all("\n\n", &mut sink).unwrap(), 2);
        assert_eq!(sink, b"\n\n");
    }

    #[test]
    fn conservative_policy_refuses_catastrophic_commands_only() {
        for command in [
            "rm -rf /",
            "sudo rm -rf /",
            "rm -fr /",
            "rm --recursive --force /",
            "mkfs.ext4 /dev/sda1",
            "dd if=/dev/zero of=/dev/sda",
            ":(){ :|:& };:",
            "chmod -R 777 /",
            "shutdown -h now",
            "reboot",
            "echo x > /dev/sda",
        ] {
            assert!(detect_dangerous_command(command), "{command}");
        }
        for command in [
            "echo one",
            "rm -rf /tmp/scratch",
            "rm -rf ./build",
            "git status",
            "ls -la /",
            "echo shutdown",
        ] {
            assert!(!detect_dangerous_command(command), "{command}");
        }
    }
}
