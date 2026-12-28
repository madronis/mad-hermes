//! Grounded integration tests for checkpointed file version history and restore.

#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use async_trait::async_trait;
use hermes_agent::{AIAgent, AgentConfig, CheckpointManager, CheckpointedFile, FileVersionError};
use hermes_core::{HermesConfig, HermesHome, Message, SessionId, TokenUsage};
use hermes_providers::types::{ChatRequest, ChatResponse, ChunkSender, LlmProvider};
use hermes_security::Redactor;
use hermes_storage::StateStore;
use tempfile::{TempDir, tempdir};
use tokio::sync::{Barrier, watch};

const SESSION: &str = "file-version-grounded";

struct Fixture {
    directory: TempDir,
    home: HermesHome,
    session_root: PathBuf,
    checkpoint_root: PathBuf,
    target: PathBuf,
    relative: String,
    manager: Arc<CheckpointManager>,
}

impl Fixture {
    fn new(nested: bool) -> Self {
        let directory = tempdir().unwrap();
        let home = HermesHome::new(directory.path().join("home"), "default").unwrap();
        home.ensure_layout().unwrap();
        let session_root = directory.path().join("workspace");
        let checkpoint_root = if nested {
            session_root.join("nested-project")
        } else {
            session_root.clone()
        };
        let source = checkpoint_root.join("src");
        std::fs::create_dir_all(&source).unwrap();
        let manager = Arc::new(CheckpointManager::new(home.root().to_path_buf(), 50).unwrap());
        Self {
            relative: if nested {
                "nested-project/src/a[1].txt".to_owned()
            } else {
                "src/a[1].txt".to_owned()
            },
            target: source.join("a[1].txt"),
            directory,
            home,
            session_root,
            checkpoint_root,
            manager,
        }
    }

    fn file(&self) -> CheckpointedFile<'_> {
        CheckpointedFile::new(&self.manager, &self.session_root, &self.relative).unwrap()
    }

    async fn snapshot(&self, turn: u64, reason: &str) {
        let taken = self
            .manager
            .snapshot(&self.checkpoint_root, SESSION, turn, reason)
            .await
            .unwrap();
        assert!(taken.is_some(), "snapshot was unexpectedly empty: {reason}");
    }

    fn agent(&self) -> AIAgent {
        let store = Arc::new(StateStore::open_in_memory().unwrap());
        AIAgent::new_scripted(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 32_000,
                workspace_root: self.session_root.clone(),
                home: self.home.clone(),
            },
            store,
            Vec::new(),
        )
        .unwrap()
        .with_checkpoints(Arc::clone(&self.manager))
    }
}

fn digest(path: &Path) -> String {
    Redactor::sha256_hex(&std::fs::read(path).unwrap())
}

async fn listing_and_restore_preserve_current_work(nested: bool) {
    let fixture = Fixture::new(nested);
    let affected = fixture.checkpoint_root.join("src/a[1].txt");
    let unrelated = fixture.checkpoint_root.join("src/a1.txt");
    std::fs::write(&affected, b"one\r\ntail\n").unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&affected, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    std::fs::write(&unrelated, "other one\n").unwrap();
    fixture.snapshot(1, "before write_file").await;
    std::fs::write(&unrelated, "other two\n").unwrap();
    fixture.snapshot(2, "before patch").await;
    std::fs::write(&affected, b"two\ntail\n").unwrap();
    fixture.snapshot(3, "before terminal").await;
    std::fs::write(&affected, b"unsaved work\ntail\n").unwrap();

    let file = fixture.file();
    let absolute = affected.to_string_lossy().into_owned();
    let absolute_file =
        CheckpointedFile::new(&fixture.manager, &fixture.session_root, &absolute).unwrap();
    let versions = file.versions(SESSION).await.unwrap();
    assert_eq!(
        versions
            .iter()
            .map(|version| version.reason.as_str())
            .collect::<Vec<_>>(),
        ["before terminal", "before write_file"]
    );
    assert_eq!(absolute_file.versions(SESSION).await.unwrap(), versions);
    let first = &versions[1];
    let selected = file.select(&versions, &first.hash).unwrap();
    assert_eq!(
        file.content(&selected.blob).await.unwrap(),
        b"one\r\ntail\n"
    );
    let patch = file
        .diff(b"unsaved work\ntail\n", b"one\r\ntail\n")
        .await
        .unwrap();
    assert!(patch.starts_with(&format!("--- a/{}\n+++ b/", "src/a[1].txt")));
    assert!(patch.contains("-unsaved work\n+one\r\n tail\n"));
    assert!(
        file.matching(&versions, &digest(&affected))
            .await
            .unwrap()
            .is_none()
    );

    let compared = digest(&affected);
    std::fs::write(&affected, b"newer work\n").unwrap();
    let error = file
        .restore(SESSION, &first.hash, &compared)
        .await
        .unwrap_err();
    assert!(matches!(error, FileVersionError::Changed));
    assert_eq!(std::fs::read(&affected).unwrap(), b"newer work\n");

    let newer_hash = digest(&affected);
    file.restore(SESSION, &first.hash, &newer_hash)
        .await
        .unwrap();
    assert_eq!(std::fs::read(&affected).unwrap(), b"one\r\ntail\n");
    assert_eq!(std::fs::read_to_string(&unrelated).unwrap(), "other two\n");
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        assert_eq!(
            std::fs::metadata(&affected).unwrap().permissions().mode() & 0o777,
            0o755
        );
    }

    let after = file.versions(SESSION).await.unwrap();
    let backup = after.first().unwrap();
    assert!(backup.reason.starts_with("pre-rollback snapshot"));
    assert_eq!(file.content(&backup.blob).await.unwrap(), b"newer work\n");
    assert_eq!(
        file.matching(&after, &digest(&affected))
            .await
            .unwrap()
            .map(|version| version.hash),
        Some(first.hash.clone())
    );
    file.restore(SESSION, &backup.hash, &digest(&affected))
        .await
        .unwrap();
    assert_eq!(std::fs::read(&affected).unwrap(), b"newer work\n");

    std::fs::write(&affected, b"next ordinary turn\n").unwrap();
    fixture.snapshot(4, "later ordinary turn").await;
    let later = file.versions(SESSION).await.unwrap();
    assert_eq!(later.first().unwrap().reason, "later ordinary turn");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn top_level_history_diff_and_restore_are_undoable() {
    listing_and_restore_preserve_current_work(false).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn nested_store_history_diff_and_restore_are_undoable() {
    listing_and_restore_preserve_current_work(true).await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn refusals_leave_targets_and_external_bytes_untouched() {
    let fixture = Fixture::new(false);
    std::fs::write(&fixture.target, b"small\n").unwrap();
    fixture.snapshot(1, "before write_file").await;
    let file = fixture.file();
    let selected = file
        .versions(SESSION)
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();

    let outside = fixture.directory.path().join("outside.txt");
    std::fs::write(&outside, b"outside\n").unwrap();
    for path in [
        outside.to_string_lossy().into_owned(),
        "../outside.txt".to_owned(),
        "missing.txt".to_owned(),
        "src".to_owned(),
    ] {
        let error =
            CheckpointedFile::new(&fixture.manager, &fixture.session_root, &path).unwrap_err();
        assert!(matches!(
            error,
            FileVersionError::InvalidPath
                | FileVersionError::OutsideSession
                | FileVersionError::Missing
                | FileVersionError::NotRegular
        ));
    }
    assert_eq!(std::fs::read(&outside).unwrap(), b"outside\n");

    #[cfg(unix)]
    {
        let link = fixture.session_root.join("linked.txt");
        std::os::unix::fs::symlink(&fixture.target, &link).unwrap();
        let error = CheckpointedFile::new(&fixture.manager, &fixture.session_root, "linked.txt")
            .unwrap_err();
        assert!(matches!(error, FileVersionError::Symlink));
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }

    let uncheckpointed = fixture.session_root.join("uncheckpointed.txt");
    std::fs::write(&uncheckpointed, b"new bytes\n").unwrap();
    let plain = CheckpointedFile::new(
        &fixture.manager,
        &fixture.session_root,
        "uncheckpointed.txt",
    )
    .unwrap();
    assert_eq!(plain.versions(SESSION).await.unwrap().len(), 0);
    let error = plain
        .restore(SESSION, &selected.hash, &digest(&uncheckpointed))
        .await
        .unwrap_err();
    assert!(matches!(error, FileVersionError::VersionGone));
    assert_eq!(std::fs::read(&uncheckpointed).unwrap(), b"new bytes\n");

    let compared = digest(&fixture.target);
    std::fs::write(&fixture.target, b"raced bytes\n").unwrap();
    let error = file
        .restore(SESSION, &selected.hash, &compared)
        .await
        .unwrap_err();
    assert!(matches!(error, FileVersionError::Changed));
    assert_eq!(std::fs::read(&fixture.target).unwrap(), b"raced bytes\n");

    let oversized = vec![b'x'; 16 * 1024 * 1024 + 1];
    std::fs::write(&fixture.target, &oversized).unwrap();
    let oversized_hash = digest(&fixture.target);
    let error = file
        .restore(SESSION, &selected.hash, &oversized_hash)
        .await
        .unwrap_err();
    assert!(matches!(error, FileVersionError::BackupFailed));
    assert_eq!(std::fs::read(&fixture.target).unwrap(), oversized);

    std::fs::remove_file(&fixture.target).unwrap();
    let error = file
        .restore(SESSION, &selected.hash, &oversized_hash)
        .await
        .unwrap_err();
    assert!(matches!(error, FileVersionError::Changed));
    assert!(!fixture.target.exists());
    let error = file.digest().unwrap_err();
    assert!(matches!(error, FileVersionError::Missing));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn preview_caps_images_and_large_current_files_are_explicit() {
    let fixture = Fixture::new(false);
    let agent = fixture.agent();
    let session = SessionId(SESSION.to_owned());
    std::fs::write(&fixture.target, b"small\n").unwrap();
    fixture.snapshot(1, "small text").await;
    let file = fixture.file();
    let small = file
        .versions(SESSION)
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();

    let large = vec![b'x'; 4 * 1024 * 1024 + 1];
    std::fs::write(&fixture.target, &large).unwrap();
    let current_large = agent
        .file_history(&session, &fixture.relative, Some(&small.hash))
        .await
        .unwrap()
        .unwrap();
    let preview = current_large.preview.unwrap();
    assert_eq!(preview.text.as_deref(), Some("small\n"));
    assert_eq!(
        preview.unavailable.as_deref(),
        Some("The current file is too large to compare.")
    );

    fixture.snapshot(2, "large text").await;
    let large_version = file
        .versions(SESSION)
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let too_large = agent
        .file_history(&session, &fixture.relative, Some(&large_version.hash))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(
        too_large.preview.unwrap().unavailable.as_deref(),
        Some("This version is too large to preview.")
    );

    let image = b"\x89PNG\r\n\x1a\nminimal-grounded-image";
    std::fs::write(&fixture.target, image).unwrap();
    fixture.snapshot(3, "image").await;
    let image_version = file
        .versions(SESSION)
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    let shown = agent
        .file_history(&session, &fixture.relative, Some(&image_version.hash))
        .await
        .unwrap()
        .unwrap();
    assert!(
        shown
            .preview
            .unwrap()
            .image
            .is_some_and(|url| url.starts_with("data:image/png;base64,"))
    );
}

struct BlockingProvider {
    entered: Arc<Barrier>,
    release: Arc<Barrier>,
}

#[async_trait]
impl LlmProvider for BlockingProvider {
    fn name(&self) -> &'static str {
        "grounded-blocking-provider"
    }

    async fn complete(
        &self,
        _request: &ChatRequest,
        _stream_tx: Option<ChunkSender>,
    ) -> hermes_core::HermesResult<ChatResponse> {
        self.entered.wait().await;
        self.release.wait().await;
        Ok(ChatResponse {
            message: Message::assistant("finished", None, Vec::new()),
            usage: TokenUsage::default(),
            finish_reason: "stop".to_owned(),
            model: "grounded-test-model".to_owned(),
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn active_turn_restore_checks_the_digest_without_touching_history() {
    let fixture = Fixture::new(false);
    std::fs::write(&fixture.target, b"checkpointed\n").unwrap();
    fixture.snapshot(1, "before active turn").await;
    let selected = fixture
        .file()
        .versions(SESSION)
        .await
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
    std::fs::write(&fixture.target, b"current work\n").unwrap();

    let entered = Arc::new(Barrier::new(2));
    let release = Arc::new(Barrier::new(2));
    let provider = Arc::new(BlockingProvider {
        entered: Arc::clone(&entered),
        release: Arc::clone(&release),
    });
    let store = Arc::new(StateStore::open_in_memory().unwrap());
    let agent = Arc::new(
        AIAgent::new_scripted_with_provider(
            AgentConfig {
                config: HermesConfig::default(),
                context_window: 32_000,
                workspace_root: fixture.session_root.clone(),
                home: fixture.home.clone(),
            },
            Arc::clone(&store),
            provider,
        )
        .unwrap()
        .with_checkpoints(Arc::clone(&fixture.manager)),
    );
    let session = agent
        .create_session_with_id(
            SessionId(SESSION.to_owned()),
            "Active file restore",
            "cli",
            false,
        )
        .unwrap();
    let running_agent = Arc::clone(&agent);
    let running_session = session.id.clone();
    let turn = tokio::spawn(async move {
        running_agent
            .run_turn(
                &running_session,
                "hold the restore",
                watch::channel(false).1,
            )
            .await
    });
    entered.wait().await;
    let history = store.load_messages(&session.id).unwrap();

    let compared = digest(&fixture.target);
    agent
        .restore_file_version(&session.id, &fixture.relative, &selected.hash, &compared)
        .await
        .unwrap();
    assert_eq!(std::fs::read(&fixture.target).unwrap(), b"checkpointed\n");

    // The active turn changed the file after the viewer captured its digest.
    // The same mid-turn operation must fail closed and leave those bytes alone.
    std::fs::write(&fixture.target, b"active turn edits\n").unwrap();
    let error = agent
        .restore_file_version(&session.id, &fixture.relative, &selected.hash, &compared)
        .await
        .unwrap_err();
    assert!(matches!(error, hermes_core::HermesError::Validation(_)));
    assert_eq!(
        std::fs::read(&fixture.target).unwrap(),
        b"active turn edits\n"
    );
    assert_eq!(store.load_messages(&session.id).unwrap(), history);

    release.wait().await;
    turn.await.unwrap().unwrap();
}
