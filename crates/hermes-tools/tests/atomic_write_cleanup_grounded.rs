#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

//! Grounded checks for atomic-write cleanup and non-truncation.
//!
//! A failed or racing publication must remove its temporary sibling and leave
//! the destination exactly as it was. A successful write replaces the whole
//! file and leaves no temporary entry behind.

use std::path::Path;

use hermes_core::HermesError;
use hermes_security::PathPolicy;
use tempfile::TempDir;

const TEMP_PREFIX: &str = ".hermes-write-";

fn policy(directory: &TempDir) -> PathPolicy {
    PathPolicy::new(directory.path()).expect("path policy")
}

fn temporary_names(root: &Path) -> Vec<String> {
    std::fs::read_dir(root)
        .expect("read workspace")
        .filter_map(Result::ok)
        .filter_map(|entry| entry.file_name().into_string().ok())
        .filter(|name| name.starts_with(TEMP_PREFIX))
        .collect()
}

#[test]
fn verify_refusal_keeps_existing_contents_and_leaves_no_temporary() {
    let directory = TempDir::new().expect("temp dir");
    let policy = policy(&directory);
    let target = policy.root().join("notes.txt");
    std::fs::write(&target, b"original\n").expect("seed target");

    let error = policy
        .write_atomic_with_verified_target(
            Path::new("notes.txt"),
            b"replacement\n",
            false,
            None,
            |_resolved, _previous| {
                Err(HermesError::Security(
                    "grounded verifier refusal".to_owned(),
                ))
            },
        )
        .expect_err("a refusing verifier must fail the write");
    assert!(matches!(error, HermesError::Security(_)), "{error}");
    assert_eq!(
        std::fs::read(&target).expect("read target"),
        b"original\n".to_vec()
    );
    assert_eq!(temporary_names(policy.root()), Vec::<String>::new());
}

#[test]
fn publication_race_keeps_the_winner_and_removes_the_temporary() {
    let directory = TempDir::new().expect("temp dir");
    let policy = policy(&directory);
    let target = policy.root().join("raced.txt");

    let mut winner = None;
    let error = policy
        .write_atomic_with_verified_target(
            Path::new("raced.txt"),
            b"replacement\n",
            false,
            None,
            |resolved, previous| {
                use std::io::Write as _;

                assert_eq!(previous, None);
                // Create the destination after the pinned no-follow check,
                // exactly like a concurrent writer winning the race.
                let mut options = std::fs::OpenOptions::new();
                options.write(true).create_new(true);
                #[cfg(windows)]
                {
                    use std::os::windows::fs::OpenOptionsExt as _;
                    options.share_mode(0);
                }
                let mut file = options.open(resolved).expect("create winner");
                file.write_all(b"winner\n").expect("write winner");
                winner = Some(file);
                Ok(())
            },
        )
        .expect_err("a concurrently created target must not be replaced");
    drop(winner);
    assert_ne!(error.to_string(), "");
    assert_eq!(
        std::fs::read(&target).expect("read target"),
        b"winner\n".to_vec()
    );
    assert_eq!(temporary_names(policy.root()), Vec::<String>::new());
}

#[test]
fn successful_write_replaces_the_whole_file_and_leaves_no_temporary() {
    let directory = TempDir::new().expect("temp dir");
    let policy = policy(&directory);
    let target = policy.root().join("whole.txt");
    std::fs::write(&target, b"old content that is longer than the new one\n").expect("seed target");

    let outcome = policy
        .write_atomic_with_verified_target(
            Path::new("whole.txt"),
            b"new\n",
            false,
            None,
            |_resolved, _previous| Ok(()),
        )
        .expect("atomic replacement");
    assert!(!outcome.created);
    assert_eq!(
        std::fs::read(&target).expect("read target"),
        b"new\n".to_vec(),
        "the destination must contain the whole new content, not a prefix"
    );
    assert_eq!(temporary_names(policy.root()), Vec::<String>::new());
}
