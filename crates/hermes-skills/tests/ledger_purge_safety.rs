//! Purges remove archived content only while their undo entry is retained.
//!
//! A batch records every undo entry first. If later appends trim an earlier
//! entry, that archive stays on disk. A failed undo capture also leaves the
//! archive untouched.

#![forbid(unsafe_code)]

use std::error::Error;
use std::fs;
use std::path::PathBuf;

use hermes_core::HermesError;
use hermes_skills::{MAX_LEDGER_ENTRIES_PER_SKILL, PurgeOutcome, SkillLedger};
use tempfile::TempDir;

type TestResult<T = ()> = Result<T, Box<dyn Error>>;

#[derive(Debug, Clone, Copy)]
enum BlobDamage {
    Missing,
    Corrupt,
    Truncated,
}

fn blob_path(ledger: &SkillLedger, skill_name: &str, revision: u64) -> TestResult<PathBuf> {
    let entry = ledger
        .history(skill_name)?
        .into_iter()
        .find(|entry| entry.revision == revision)
        .ok_or("recorded revision disappeared")?;
    Ok(ledger
        .root()
        .join(skill_name)
        .join(format!("{}.blob", entry.sha256)))
}

/// Only a revision still present in the ledger authorizes removal.
#[test]
fn stale_purge_entry_keeps_the_archive() -> TestResult {
    let directory = TempDir::new()?;
    let ledger = SkillLedger::open(directory.path().join("ledger"))?;
    for index in 0..=MAX_LEDGER_ENTRIES_PER_SKILL {
        ledger.record("archived", format!("version-{index}").as_bytes(), None)?;
    }
    let history = ledger.history("archived")?;
    assert!(
        !history.iter().any(|entry| entry.revision == 1),
        "the oldest entry was expected to be pruned"
    );
    let retained = history.last().ok_or("history unexpectedly empty")?.revision;
    let archive = directory.path().join("archive.bin");
    fs::write(&archive, "archived bytes")?;

    let removed = ledger.remove_if_revision_retained("archived", 1, || {
        fs::remove_file(&archive)?;
        Ok(())
    })?;
    assert!(!removed);
    assert!(archive.exists(), "a stale undo entry must keep the archive");

    let removed = ledger.remove_if_revision_retained("archived", retained, || {
        fs::remove_file(&archive)?;
        Ok(())
    })?;
    assert!(removed);
    assert!(!archive.exists());
    Ok(())
}

/// A successful purge returns the exact rollback entry, and an entry that
/// cannot be recorded stops the removal.
#[test]
fn a_purge_records_an_undo_entry_before_removing() -> TestResult {
    let directory = TempDir::new()?;
    let ledger = SkillLedger::open(directory.path().join("ledger"))?;
    let archive = directory.path().join("bundle.bin");
    fs::write(&archive, "exact archived bytes")?;

    let outcome = ledger.purge_with_undo("bundle", b"exact archived bytes", || {
        fs::remove_file(&archive)?;
        Ok(())
    })?;
    let PurgeOutcome::Purged(entry) = outcome else {
        return Err("purge did not record a retained entry".into());
    };
    assert_eq!(
        ledger.load_revision("bundle", entry.revision)?,
        b"exact archived bytes"
    );
    assert!(!archive.exists());

    let kept = directory.path().join("kept.bin");
    fs::write(&kept, "must survive")?;
    let result = ledger.purge_with_undo("bad/name", b"content", || {
        fs::remove_file(&kept)?;
        Ok(())
    });
    assert!(result.is_err(), "an invalid ledger name must fail");
    assert!(kept.exists(), "a failed undo capture must keep the archive");

    let result = ledger.purge_with_undo("bundle", b"other", || {
        Err(HermesError::Io(std::io::Error::other("unavailable")))
    });
    assert!(result.is_err());
    Ok(())
}

/// A retained index row is not enough to authorize removal: the backing blob
/// must still exist, be readable, and match its recorded SHA-256 and length.
/// Every unverifiable blob refuses the archive deletion and never runs the
/// removal closure.
#[test]
fn unverifiable_undo_blob_refuses_archive_deletion() -> TestResult {
    for damage in [
        BlobDamage::Missing,
        BlobDamage::Corrupt,
        BlobDamage::Truncated,
    ] {
        let directory = TempDir::new()?;
        let ledger = SkillLedger::open(directory.path().join("ledger"))?;
        let entry = ledger.record("archived", b"exact archived bytes", None)?;
        let blob = blob_path(&ledger, "archived", entry.revision)?;
        let original = fs::read(&blob)?;
        match damage {
            BlobDamage::Missing => fs::remove_file(&blob)?,
            BlobDamage::Corrupt => fs::write(&blob, vec![b'x'; original.len()])?,
            BlobDamage::Truncated => fs::write(&blob, &original[..original.len() / 2])?,
        }
        let archive = directory.path().join("archive.bin");
        fs::write(&archive, "archived bytes")?;

        let result = ledger.remove_if_revision_retained("archived", entry.revision, || {
            fs::remove_file(&archive)?;
            Ok(())
        });

        assert!(result.is_err(), "{damage:?} must refuse the deletion");
        assert!(
            archive.exists(),
            "{damage:?} must leave the archive untouched"
        );
    }
    Ok(())
}
