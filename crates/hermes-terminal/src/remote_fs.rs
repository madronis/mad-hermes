//! Atomic remote file replacement over an SSH command channel.
//!
//! A save must not leave a half-written file, and it must not silently widen a
//! private file or drop a script's execute bit. The generated POSIX shell
//! script stages the new bytes in a private directory on the same filesystem,
//! copies the replaced file's owner and mode onto the staged copy, and only
//! then renames it into place. A symlink is replaced by a plain file that
//! inherits the linked file's owner and its permission bits without set-id
//! bits, because the link's own type is gone after the save.
//!
//! The script is intentionally pure `sh`: `stat` is probed in its GNU and BSD
//! spellings, and a host where neither works refuses the save instead of
//! writing a file whose mode it cannot read.

#![forbid(unsafe_code)]

use std::fmt::Write as _;

/// Largest remote file content one save accepts.
pub const MAX_REMOTE_WRITE_BYTES: usize = 16 * 1024 * 1024;

/// Longest accepted remote target path.
pub const MAX_REMOTE_TARGET_BYTES: usize = 4_096;

/// Why a remote file save could not be staged.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum RemoteWriteError {
    /// The target is not an absolute POSIX path or carries a control byte.
    #[error("remote write target must be an absolute POSIX path without control characters")]
    InvalidTarget,
    /// The content exceeds [`MAX_REMOTE_WRITE_BYTES`].
    #[error("remote write content exceeds {max} bytes")]
    TooLarge {
        /// Maximum accepted content size.
        max: usize,
    },
}

/// Quote one value as a POSIX shell word.
fn posix_quote(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len().saturating_add(2));
    quoted.push('\'');
    for character in value.chars() {
        if character == '\'' {
            quoted.push_str("'\\''");
        } else {
            quoted.push(character);
        }
    }
    quoted.push('\'');
    quoted
}

/// Whether any component of `path` climbs to a parent directory.
///
/// A relative path computed on Windows uses backslashes, so both separators
/// count; checking a suffix such as `../` alone would miss `..\\`.
fn has_traversal_component(path: &str) -> bool {
    path.split(['/', '\\']).any(|component| component == "..")
}

/// Split an absolute target into its parent and file name.
fn split_target(target: &str) -> Option<(&str, &str)> {
    let (parent, name) = target.rsplit_once('/')?;
    if name.is_empty() || name == "." || name == ".." || has_traversal_component(target) {
        return None;
    }
    Some((if parent.is_empty() { "/" } else { parent }, name))
}

/// Build the shell script that atomically replaces `target` with stdin.
///
/// `content_len` is the exact number of bytes the caller will write; the script
/// refuses to rename a staged file of any other size, so a dropped connection
/// that looks like end-of-file cannot truncate the target.
///
/// # Errors
///
/// Returns [`RemoteWriteError::InvalidTarget`] when `target` is not an absolute
/// POSIX path with a file name, or [`RemoteWriteError::TooLarge`] when the
/// content exceeds [`MAX_REMOTE_WRITE_BYTES`].
pub fn atomic_replace_script(target: &str, content_len: usize) -> Result<String, RemoteWriteError> {
    if content_len > MAX_REMOTE_WRITE_BYTES {
        return Err(RemoteWriteError::TooLarge {
            max: MAX_REMOTE_WRITE_BYTES,
        });
    }
    if !target.starts_with('/')
        || target.len() > MAX_REMOTE_TARGET_BYTES
        || target.chars().any(char::is_control)
    {
        return Err(RemoteWriteError::InvalidTarget);
    }
    let Some((parent, name)) = split_target(target) else {
        return Err(RemoteWriteError::InvalidTarget);
    };
    let stage = format!(
        "{parent}/.{name}.hermes-tmp-{}",
        uuid::Uuid::new_v4().simple()
    );
    let mut script = String::with_capacity(4_096);
    writeln!(script, "target={}", posix_quote(target))
        .map_err(|_| RemoteWriteError::InvalidTarget)?;
    writeln!(script, "parent={}", posix_quote(parent))
        .map_err(|_| RemoteWriteError::InvalidTarget)?;
    writeln!(script, "stage={}", posix_quote(&stage))
        .map_err(|_| RemoteWriteError::InvalidTarget)?;
    script.push_str(
        "if [ ! -d \"$parent\" ]; then printf '__HERMES_FS_ERROR__:ENOENT\\n'; exit 44; fi\n",
    );
    script.push_str(
        "if [ -e \"$target\" ] && [ ! -f \"$target\" ]; then printf '__HERMES_FS_ERROR__:ENOTREG\\n'; exit 45; fi\n",
    );
    // Whoever may write to the parent can swap a staged file for a link, which
    // a root chown or chmod would follow. Stage only inside a folder this
    // account alone can enter, and work from inside it rather than by path.
    script.push_str("( umask 077; mkdir \"$stage\" ) || exit 1\n");
    script.push_str("(\n");
    // Only the folder this script made is removed: a directory swapped in at
    // the staging path is not ours to delete, and `rmdir` refuses a full one.
    script.push_str("trap 'rmdir \"$stage\" 2>/dev/null' EXIT HUP INT TERM\n");
    script.push_str("cd -P \"$stage\" || exit 1\n");
    // Not the shell's own pwd, which may answer from memory: a link put here
    // meanwhile leads to another name.
    script.push_str("real=$(env pwd -P) && [ \"${real##*/}\" = \"${stage##*/}\" ] || exit 1\n");
    // The folder just made is empty; one that is not was moved here in its
    // place, so change nothing in it.
    script.push_str("[ -z \"$(ls -A)\" ] || exit 1\n");
    // An ACL inherited from the parent may let others in, so lock the folder.
    script.push_str("locked= meta=\n");
    script.push_str("[ -O . ] && chmod go-rwx . 2>/dev/null && locked=1\n");
    script.push_str("if [ -f \"$target\" ]; then\n");
    script.push_str(
        "  look() { stat \"$@\" -c '%A %a %u:%g' \"$target\" 2>/dev/null || stat \"$@\" -f '%Sp %Mp%Lp %u:%g' \"$target\" 2>/dev/null; }\n",
    );
    // Type and mode in one look: between two, a link to a set-id file could be
    // swapped for a plain file.
    script.push_str("  meta=$(look) || exit 1\n");
    script.push_str("  link=\n");
    script.push_str("  case $meta in l*) link=1; meta=$(look -L) || exit 1;; esac\n");
    script.push_str("  meta=${meta#* }\n");
    script.push_str("  mode=${meta%% *} owner=${meta##* }\n");
    script.push_str("  plain=$(printf %o $((0$mode & 0777)))\n");
    script.push_str("  [ -z \"$link\" ] || mode=$plain\n");
    // Created with the old file's readers and no others, so a refused chmod
    // neither adds nor removes any.
    script.push_str("  umask \"$(printf %o $((0177 & ~0$mode)))\"\n");
    script.push_str("fi\n");
    // Where the folder could not be locked, others may still put a "new" here.
    // noclobber refuses a file or a link to one, but opens a device or pipe:
    // hence the look at what was opened, before any text goes to it.
    script.push_str("set -C\n");
    script.push_str("{\n");
    script.push_str("  trap 'rm -f new; rmdir \"$stage\" 2>/dev/null' EXIT HUP INT TERM\n");
    script.push_str(
        "  if [ -e /dev/fd/1 ]; then [ -f /dev/fd/1 ]; else [ -f new ] && [ ! -L new ]; fi && cat\n",
    );
    script.push_str("} > new || exit 1\n");
    // A dropped connection looks like the end of the content to cat: swap only
    // the whole of it.
    writeln!(script, "[ \"$(wc -c < new)\" -eq {content_len} ] || exit 1")
        .map_err(|_| RemoteWriteError::InvalidTarget)?;
    script.push_str("if [ -n \"$locked\" ] && [ -n \"$meta\" ]; then\n");
    // As far as the account may: the owner, else the group alone and no set-id
    // bits, which would act for another account than before. Mode last: a
    // change of owner clears them.
    script.push_str(
        "  chown \"$owner\" new 2>/dev/null || { mode=$plain; chown \":${owner#*:}\" new 2>/dev/null; }\n",
    );
    script.push_str("  chmod \"$mode\" new 2>/dev/null\n");
    script.push_str("fi\n");
    script.push_str("mv -f new \"$target\"\n");
    script.push_str(")\n");
    Ok(script)
}

/// Build the POSIX shell command that copies stdin into `target` for a remote
/// reader and removes the partial file if the write fails, times out, or is
/// stopped.
///
/// This is the Rust port of upstream `tools/results.py::_write_to_sandbox`
/// with a `run` runner: the writing shell traps its own file away on exit, on
/// a hangup, or on an interrupt or termination signal, so a dropped connection
/// or a hard stop never leaves a half-written spill for the next reader. The
/// storage directory and the spill file are created inside subshells that set
/// their own `umask 077`, so the caller shell's umask is untouched. The
/// command never changes directory, so the session's active shell cwd and
/// state are left untouched.
///
/// # Errors
///
/// Returns [`RemoteWriteError::InvalidTarget`] when `target` is not an absolute
/// POSIX path with a file name, or when `storage_dir` is not a non-empty
/// absolute POSIX path.
pub fn spill_copy_command(target: &str, storage_dir: &str) -> Result<String, RemoteWriteError> {
    validate_absolute_target(target)?;
    if !storage_dir.starts_with('/')
        || storage_dir.len() > MAX_REMOTE_TARGET_BYTES
        || storage_dir.chars().any(char::is_control)
    {
        return Err(RemoteWriteError::InvalidTarget);
    }
    let mut script = String::with_capacity(256);
    // The private directory is created inside a subshell with its own umask,
    // so the caller shell's umask and cwd are untouched.
    writeln!(
        script,
        "( umask 077; mkdir -p {} ) || exit 1",
        posix_quote(storage_dir)
    )
    .map_err(|_| RemoteWriteError::InvalidTarget)?;
    // The write is self-cleaning: the trap removes the partial file on any
    // exit, hangup, interrupt, or termination, and is disarmed only once the
    // whole body landed. The subshell sets its own `umask 077` so the spill
    // file is private without touching the caller's umask. The cleanup
    // command is quoted as a whole, exactly as the upstream
    // `shlex.quote('rm -f ' + shlex.quote(remote_path))` spells it.
    let cleanup = format!("rm -f {}", posix_quote(target));
    writeln!(
        script,
        "( umask 077; trap {} EXIT HUP INT TERM; cat > {} && trap - EXIT )",
        posix_quote(&cleanup),
        posix_quote(target)
    )
    .map_err(|_| RemoteWriteError::InvalidTarget)?;
    Ok(script)
}

/// Build the POSIX shell command that prints the byte count of `target`.
///
/// This is the byte-count probe for the spill copy: the caller runs it after
/// [`spill_copy_command`], compares the printed count with the number of bytes
/// written, and removes the spill and fails the transfer when they disagree,
/// because a zero exit from `cat` alone does not prove the bytes landed.
///
/// # Errors
///
/// Returns [`RemoteWriteError::InvalidTarget`] when `target` is not an absolute
/// POSIX path with a file name.
pub fn spill_size_probe_command(target: &str) -> Result<String, RemoteWriteError> {
    validate_absolute_target(target)?;
    Ok(format!("wc -c < {}", posix_quote(target)))
}

/// Validate an absolute POSIX target path with a file name and no controls.
fn validate_absolute_target(target: &str) -> Result<(), RemoteWriteError> {
    if !target.starts_with('/')
        || target.len() > MAX_REMOTE_TARGET_BYTES
        || target.chars().any(char::is_control)
        || split_target(target).is_none()
    {
        return Err(RemoteWriteError::InvalidTarget);
    }
    Ok(())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    #[cfg(unix)]
    use std::io::Write as _;
    #[cfg(unix)]
    use std::process::{Command, Stdio};

    #[cfg(unix)]
    use tempfile::tempdir;

    use super::*;

    #[cfg(unix)]
    fn run_script(script: &str, content: &str) -> std::process::Output {
        let mut child = Command::new("sh")
            .arg("-c")
            .arg(script)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        if let Some(mut stdin) = child.stdin.take() {
            // A script that refuses before it reads closes the pipe first, which
            // is the refusal under test, not a failure of the harness.
            let _ = stdin.write_all(content.as_bytes());
        }
        child.wait_with_output().unwrap()
    }

    #[test]
    fn a_relative_or_control_bearing_target_is_refused() {
        for target in [
            "relative.txt",
            "",
            "/",
            "/srv/",
            "/srv/a\nb",
            "/srv/a\0b",
            "/srv/../etc/passwd",
            "/srv/a/../../etc/passwd",
            "/srv/..\\etc\\passwd",
        ] {
            assert_eq!(
                atomic_replace_script(target, 1),
                Err(RemoteWriteError::InvalidTarget),
                "{target:?}"
            );
        }
        assert_eq!(
            atomic_replace_script("/srv/file.txt", MAX_REMOTE_WRITE_BYTES + 1),
            Err(RemoteWriteError::TooLarge {
                max: MAX_REMOTE_WRITE_BYTES,
            })
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_remote_save_keeps_the_mode_of_the_file_it_replaces() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let target = directory.path().join("deploy.sh");
        std::fs::write(&target, "old\n").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o750)).unwrap();
        let script = atomic_replace_script(target.to_str().unwrap(), "new\n".len()).unwrap();

        let output = run_script(&script, "new\n");

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "new\n");
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o750
        );
    }

    #[cfg(unix)]
    #[test]
    fn a_remote_save_over_a_link_stays_private_and_leaves_its_target_alone() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let private = directory.path().join("private.txt");
        let link = directory.path().join("link.txt");
        std::fs::write(&private, "old\n").unwrap();
        std::fs::set_permissions(&private, std::fs::Permissions::from_mode(0o600)).unwrap();
        std::os::unix::fs::symlink(&private, &link).unwrap();
        let script = atomic_replace_script(link.to_str().unwrap(), "new\n".len()).unwrap();

        let output = run_script(&script, "new\n");

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(!link.is_symlink());
        assert_eq!(std::fs::read_to_string(&link).unwrap(), "new\n");
        assert_eq!(
            std::fs::metadata(&link).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(std::fs::read_to_string(&private).unwrap(), "old\n");
    }

    #[cfg(unix)]
    #[test]
    fn a_remote_save_refuses_a_non_regular_target_and_a_short_body() {
        let directory = tempdir().unwrap();
        let target = directory.path().join("folder");
        std::fs::create_dir(&target).unwrap();
        let script = atomic_replace_script(target.to_str().unwrap(), 8).unwrap();
        let output = run_script(&script, "new\n");
        assert_eq!(output.status.code(), Some(45));

        let file = directory.path().join("notes.txt");
        std::fs::write(&file, "old\n").unwrap();
        let script = atomic_replace_script(file.to_str().unwrap(), 16).unwrap();
        let output = run_script(&script, "new\n");
        assert!(!output.status.success());
        assert_eq!(std::fs::read_to_string(&file).unwrap(), "old\n");
    }

    #[cfg(unix)]
    #[test]
    fn a_folder_put_in_place_of_the_staging_folder_is_never_deleted() {
        let directory = tempdir().unwrap();
        let target = directory.path().join("notes.txt");
        std::fs::write(&target, "old\n").unwrap();
        let script = atomic_replace_script(target.to_str().unwrap(), 8).unwrap();
        // Whoever may write the parent can move a filled folder onto the fresh
        // staging path between the two steps: the save must refuse and must
        // leave that folder alone.
        let intrusion = concat!(
            "mv \"$stage\" \"$stage.own\" || exit 1\n",
            "mkdir \"$stage\" || exit 1\n",
            "printf kept > \"$stage/kept.txt\" || exit 1\n",
        );
        let anchor = "( umask 077; mkdir \"$stage\" ) || exit 1\n";
        assert!(script.contains(anchor));
        let patched = script.replacen(anchor, &format!("{anchor}{intrusion}"), 1);

        let output = run_script(&patched, "new\n");

        assert!(!output.status.success(), "the save must refuse");
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "old\n");
        let kept = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().path().join("kept.txt"))
            .find(|path| path.is_file())
            .expect("the swapped folder stays where the script left it");
        assert_eq!(std::fs::read_to_string(kept).unwrap(), "kept");
    }

    #[cfg(unix)]
    #[test]
    fn a_remote_save_of_a_new_file_uses_the_shell_umask() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let target = directory.path().join("new.txt");
        let script = format!(
            "umask 022\n{}",
            atomic_replace_script(target.to_str().unwrap(), "new\n".len()).unwrap()
        );

        let output = run_script(&script, "new\n");

        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o644
        );
    }

    #[cfg(unix)]
    #[test]
    fn spill_copy_command_writes_stdin_and_the_probe_counts_bytes() {
        use std::os::unix::fs::PermissionsExt;

        let directory = tempdir().unwrap();
        let storage = directory.path().join("spill");
        let target = storage.join("out.txt");
        let script =
            spill_copy_command(target.to_str().unwrap(), storage.to_str().unwrap()).unwrap();
        let output = run_script(&script, "saved output\n");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "saved output\n");
        // The spill lands private: the writing subshell sets its own umask.
        assert_eq!(
            std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
            0o600
        );

        let probe = spill_size_probe_command(target.to_str().unwrap()).unwrap();
        let output = run_script(&probe, "");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "13");
    }

    #[test]
    fn spill_copy_and_probe_refuse_relative_control_and_bad_storage_targets() {
        for target in ["relative.txt", "", "/", "/srv/", "/srv/a\nb", "/srv/a\0b"] {
            assert_eq!(
                spill_copy_command(target, "/srv/spill"),
                Err(RemoteWriteError::InvalidTarget),
                "{target:?}"
            );
            assert_eq!(
                spill_size_probe_command(target),
                Err(RemoteWriteError::InvalidTarget),
                "{target:?}"
            );
        }
        for storage in ["", "relative", "/srv/a\nb"] {
            assert_eq!(
                spill_copy_command("/srv/spill/out.txt", storage),
                Err(RemoteWriteError::InvalidTarget),
                "{storage:?}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn spill_copy_command_is_self_cleaning_and_never_changes_directory() {
        let directory = tempdir().unwrap();
        let storage = directory.path().join("spill");
        let target = storage.join("out.txt");
        let script =
            spill_copy_command(target.to_str().unwrap(), storage.to_str().unwrap()).unwrap();
        // Both subshells set their own `umask 077` (the caller's umask and cwd
        // are untouched), the write runs in a subshell whose trap removes the
        // partial file on exit, hangup, interrupt, or termination and is
        // disarmed only once the whole body landed, and no command changes
        // the caller's directory.
        assert!(script.starts_with("( umask 077; mkdir -p "), "{script}");
        assert!(script.contains("( umask 077; trap 'rm -f "), "{script}");
        assert!(script.contains("' EXIT HUP INT TERM; cat > "), "{script}");
        assert!(script.contains("&& trap - EXIT )"), "{script}");
        assert!(!script.contains("cd "), "{script}");
    }

    #[cfg(unix)]
    #[test]
    fn spill_copy_command_leaves_the_caller_umask_alone() {
        let directory = tempdir().unwrap();
        let storage = directory.path().join("spill");
        let target = storage.join("out.txt");
        let script =
            spill_copy_command(target.to_str().unwrap(), storage.to_str().unwrap()).unwrap();
        // The umask is set inside the subshells only: after the copy, the
        // calling shell still has the umask it started with.
        let wrapper = format!("umask 022\n{script}\numask");
        let output = run_script(&wrapper, "saved output\n");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            u32::from_str_radix(String::from_utf8_lossy(&output.stdout).trim(), 8),
            Ok(0o022)
        );
        assert_eq!(std::fs::read_to_string(&target).unwrap(), "saved output\n");
    }

    #[cfg(unix)]
    #[test]
    fn spill_copy_command_fails_closed_when_the_target_cannot_be_written() {
        let directory = tempdir().unwrap();
        let storage = directory.path().join("spill");
        std::fs::create_dir_all(&storage).unwrap();
        // A directory at the target path makes `cat` fail once the trap is armed.
        let target = storage.join("out.txt");
        std::fs::create_dir(&target).unwrap();
        let script =
            spill_copy_command(target.to_str().unwrap(), storage.to_str().unwrap()).unwrap();
        let output = run_script(&script, "partial");
        assert!(!output.status.success(), "the write must fail");
        assert!(target.is_dir(), "the trap must not remove a directory");
    }
}
