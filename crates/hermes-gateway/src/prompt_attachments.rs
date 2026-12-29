//! Prompt attachment staging and host-file routing for remote workspaces.
//!
//! Uploaded bytes are authoritative. A same-named gateway file is reused only
//! after exact byte comparison and only for a non-staged in-workspace reference.

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};

use hermes_core::{HermesError, HermesResult};
use uuid::Uuid;

use crate::upload_max_path_logs_and_install::validate_retained_digest;

const MAX_ATTACHMENT_NAME_CHARS: usize = 128;

/// One file attachment offered with a prompt.
#[derive(Debug, Clone, Copy)]
pub struct PromptAttachment<'a> {
    /// Path supplied by the client. It may name a file on the client, not this host.
    pub host_path: Option<&'a Path>,
    /// Optional display name used when bytes must be stored.
    pub name: Option<&'a str>,
    /// Exact bytes the client read, when it supplied an inline upload.
    pub uploaded_bytes: Option<&'a [u8]>,
    /// Whether the path names a browser-staged upload that must always be copied.
    pub staged: bool,
}

/// How a staged prompt attachment refers to its content.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptAttachmentSource {
    /// The original workspace file is intentionally edited in place.
    WorkspaceReference,
    /// Uploaded or copied bytes were stored in the session attachment directory.
    StoredCopy,
}

/// Result of staging one prompt attachment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StagedPromptAttachment {
    /// Path the prompt should reference.
    pub path: PathBuf,
    /// Whether this is a live workspace reference or an owned copy.
    pub source: PromptAttachmentSource,
}

/// Stage one attachment under `attachment_root`, keeping exact workspace references.
///
/// Inline bytes win over a colliding host path. The sole exception is an
/// unchanged, non-staged workspace file whose current bytes exactly equal the
/// upload: that file remains a live reference, so remote edits reach the picked
/// file rather than a detached copy. Path-only in-workspace files also remain
/// references; path-only external or browser-staged files are copied.
///
/// A stored copy is created only when the workspace and `attachment_root` are
/// real directories and the resolved `attachment_root` lies inside the
/// workspace, so a directory swapped for a symlink cannot redirect the write.
pub fn stage_prompt_attachment(
    attachment: PromptAttachment<'_>,
    workspace_path: &Path,
    attachment_root: &Path,
    max_bytes: u64,
) -> HermesResult<StagedPromptAttachment> {
    let workspace = std::fs::canonicalize(workspace_path)?;
    let resolved = match attachment.host_path {
        Some(path) if attachment.uploaded_bytes.is_some() => {
            canonical_regular_file_best_effort(path)
        }
        Some(path) => canonical_regular_file(path)?,
        None => None,
    };
    if let Some(payload) = attachment.uploaded_bytes {
        if u64::try_from(payload.len()).unwrap_or(u64::MAX) > max_bytes {
            return Err(HermesError::Validation(format!(
                "inline attachment exceeds the {max_bytes}-byte limit"
            )));
        }
        if !attachment.staged
            && let Some(path) = resolved.as_deref()
            && path.starts_with(&workspace)
            && file_has_bytes(path, payload)
        {
            return Ok(StagedPromptAttachment {
                path: path.to_path_buf(),
                source: PromptAttachmentSource::WorkspaceReference,
            });
        }
        let filename = attachment_name(attachment.name, attachment.host_path);
        let path = write_new_attachment(
            workspace_path,
            &workspace,
            attachment_root,
            &filename,
            payload,
        )?;
        return Ok(StagedPromptAttachment {
            path,
            source: PromptAttachmentSource::StoredCopy,
        });
    }

    let Some(path) = resolved else {
        return Err(HermesError::Validation(
            "attachment was not found on the gateway and carries no uploaded bytes".to_owned(),
        ));
    };
    if !attachment.staged && path.starts_with(&workspace) {
        let _probe = File::open(&path)?;
        return Ok(StagedPromptAttachment {
            path,
            source: PromptAttachmentSource::WorkspaceReference,
        });
    }
    if attachment.staged {
        let size = std::fs::metadata(&path)?.len();
        if size > max_bytes {
            return Err(HermesError::Validation(format!(
                "staged attachment exceeds the {max_bytes}-byte limit"
            )));
        }
    }
    let filename = attachment_name(attachment.name, Some(&path));
    let copied = copy_new_attachment(
        workspace_path,
        &workspace,
        attachment_root,
        &filename,
        &path,
    )?;
    Ok(StagedPromptAttachment {
        path: copied,
        source: PromptAttachmentSource::StoredCopy,
    })
}

fn canonical_regular_file(path: &Path) -> HermesResult<Option<PathBuf>> {
    match std::fs::canonicalize(path) {
        Ok(canonical) => {
            let metadata = std::fs::metadata(&canonical)?;
            Ok(metadata.is_file().then_some(canonical))
        }
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn canonical_regular_file_best_effort(path: &Path) -> Option<PathBuf> {
    let canonical = std::fs::canonicalize(path).ok()?;
    std::fs::metadata(&canonical)
        .is_ok_and(|metadata| metadata.is_file())
        .then_some(canonical)
}

fn file_has_bytes(path: &Path, payload: &[u8]) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let expected_size = u64::try_from(payload.len()).unwrap_or(u64::MAX);
    match file.metadata() {
        Ok(metadata) if metadata.len() == expected_size => {}
        Ok(_) | Err(_) => return false,
    }
    let read_limit = expected_size.saturating_add(1);
    let mut bytes = Vec::with_capacity(payload.len().saturating_add(1));
    file.take(read_limit).read_to_end(&mut bytes).is_ok() && bytes == payload
}

fn attachment_name(requested: Option<&str>, source: Option<&Path>) -> String {
    let source_name = source
        .and_then(Path::file_name)
        .map(|name| name.to_string_lossy());
    let raw = requested
        .map(str::trim)
        .filter(|name| !name.is_empty())
        .or(source_name.as_deref())
        .unwrap_or("attachment");
    let mut sanitized = raw
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .take(MAX_ATTACHMENT_NAME_CHARS)
        .collect::<String>();
    while sanitized.starts_with('.') {
        sanitized.remove(0);
    }
    if sanitized.is_empty() {
        "attachment".to_owned()
    } else {
        sanitized
    }
}

/// Open a new attachment file under `root` without following a swapped directory.
///
/// `workspace_path` is the workspace as the caller named it and
/// `canonical_workspace` the form resolved when staging began. The nearest
/// existing ancestor of `root` must already resolve inside the workspace, so
/// creating the directory cannot follow a symlink outside it. Right before
/// the file is created, the workspace and the attachment directory must both
/// be real directories rather than symlinks, and the resolved attachment
/// directory must still lie inside the workspace. A directory swapped for a
/// symlink after staging began can therefore not redirect the write.
fn create_new_attachment(
    workspace_path: &Path,
    canonical_workspace: &Path,
    root: &Path,
    filename: &str,
) -> HermesResult<(File, PathBuf)> {
    if let Some(ancestor) = root
        .ancestors()
        .find(|ancestor| std::fs::symlink_metadata(ancestor).is_ok())
        && !std::fs::canonicalize(ancestor)?.starts_with(canonical_workspace)
    {
        return Err(attachment_directory_refused(ancestor));
    }
    std::fs::create_dir_all(root)?;
    for directory in [workspace_path, root] {
        let metadata = std::fs::symlink_metadata(directory)?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(attachment_directory_refused(directory));
        }
    }
    let root = std::fs::canonicalize(root)?;
    if !root.starts_with(canonical_workspace) {
        return Err(attachment_directory_refused(&root));
    }
    let path = root.join(format!("{}-{filename}", Uuid::new_v4().simple()));
    let file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)?;
    Ok((file, path))
}

fn attachment_directory_refused(directory: &Path) -> HermesError {
    HermesError::Security(format!(
        "refusing attachment directory '{}' that is not a real directory inside the workspace",
        directory.display()
    ))
}

fn write_new_attachment(
    workspace_path: &Path,
    canonical_workspace: &Path,
    root: &Path,
    filename: &str,
    payload: &[u8],
) -> HermesResult<PathBuf> {
    let (mut file, path) =
        create_new_attachment(workspace_path, canonical_workspace, root, filename)?;
    if let Err(error) = file.write_all(payload) {
        let _ = std::fs::remove_file(&path);
        return Err(error.into());
    }
    Ok(path)
}

/// Copy `source` into a new attachment file, keeping the source permission bits.
fn copy_new_attachment(
    workspace_path: &Path,
    canonical_workspace: &Path,
    root: &Path,
    filename: &str,
    source: &Path,
) -> HermesResult<PathBuf> {
    let (mut destination, path) =
        create_new_attachment(workspace_path, canonical_workspace, root, filename)?;
    let mut input = File::open(source)?;
    let copied = std::io::copy(&mut input, &mut destination)
        .and_then(|_copied| destination.set_permissions(input.metadata()?.permissions()));
    if let Err(error) = copied {
        drop(destination);
        let _ = std::fs::remove_file(&path);
        return Err(error.into());
    }
    Ok(path)
}

/// Host-owned locations used by remote-workspace read and download routes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostFileLocations {
    /// Media cache directories in which only direct children are host previews.
    pub media_cache_dirs: Vec<PathBuf>,
    /// Directory containing direct-child files staged by `file.attach`.
    pub attachments_dir: PathBuf,
    /// Root containing retained native inputs at `<sha256>/<name>`.
    pub native_inputs_root: PathBuf,
}

/// Kind of host-owned file found for a remote workspace read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HostFileKind {
    /// Direct child of a chat media cache.
    CachedMedia,
    /// Direct child of the profile attachment directory.
    SentAttachment,
    /// Retained native input exactly one level beneath its SHA-256 directory.
    RetainedNativeInput,
}

/// Which filesystem should answer a remote-workspace read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RemoteReadRoute {
    /// Read this host's media cache, sent copy, or retained native input.
    Host,
    /// Ask the SSH or other remote workspace backend.
    RemoteWorkspace,
}

/// Classify a canonical regular file as host-owned under the exact cache layouts.
///
/// Attachments and native inputs are intentionally distinct from cached media:
/// their read routing does not grant a locked-root download exception.
#[must_use]
pub fn classify_host_file(path: &Path, locations: &HostFileLocations) -> Option<HostFileKind> {
    let target = std::fs::canonicalize(path).ok()?;
    if !std::fs::metadata(&target).ok()?.is_file() {
        return None;
    }
    for cache in &locations.media_cache_dirs {
        if canonical_direct_parent(&target, cache) {
            return Some(HostFileKind::CachedMedia);
        }
    }
    if canonical_direct_parent(&target, &locations.attachments_dir) {
        return Some(HostFileKind::SentAttachment);
    }
    let native_root = std::fs::canonicalize(&locations.native_inputs_root).ok()?;
    let digest_dir = target.parent()?;
    if digest_dir.parent()? != native_root {
        return None;
    }
    let digest = digest_dir.file_name()?.to_str()?;
    if validate_retained_digest(digest).is_ok()
        && digest
            .bytes()
            .all(|byte| byte.is_ascii_digit() || matches!(byte, b'a'..=b'f'))
    {
        Some(HostFileKind::RetainedNativeInput)
    } else {
        None
    }
}

fn canonical_direct_parent(target: &Path, folder: &Path) -> bool {
    let Ok(folder) = std::fs::canonicalize(folder) else {
        return false;
    };
    target.parent() == Some(folder.as_path())
}

/// Route a read without confusing sent host copies for remote workspace files.
#[must_use]
pub fn remote_read_route(path: &Path, locations: &HostFileLocations) -> RemoteReadRoute {
    if classify_host_file(path, locations).is_some() {
        RemoteReadRoute::Host
    } else {
        RemoteReadRoute::RemoteWorkspace
    }
}

/// Decision for a download made while ordinary files are confined to one root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LockedDownload {
    /// The target remains inside the ordinary locked files root.
    ContainedWorkspaceFile,
    /// The exact cached chat image that the preview route can display.
    PreviewedChatImage,
    /// The target must not be downloaded through this locked-root route.
    Denied,
}

/// Authorize a locked-root download with only the chat-image preview exception.
///
/// Image types and sizes match preview eligibility. Sent attachments, retained
/// native inputs, oversized images, non-image media, and every traversal or
/// symlink escape stay denied unless the canonical target is inside the root.
#[must_use]
pub fn locked_download_decision(
    path: &Path,
    locked_root: &Path,
    locations: &HostFileLocations,
    preview_max_bytes: u64,
) -> LockedDownload {
    let Ok(target) = std::fs::canonicalize(path) else {
        return LockedDownload::Denied;
    };
    let Ok(metadata) = std::fs::metadata(&target) else {
        return LockedDownload::Denied;
    };
    if !metadata.is_file() {
        return LockedDownload::Denied;
    }
    if std::fs::canonicalize(locked_root).is_ok_and(|root| target.starts_with(root)) {
        return LockedDownload::ContainedWorkspaceFile;
    }
    if metadata.len() <= preview_max_bytes
        && is_chat_image_path(&target)
        && classify_host_file(&target, locations) == Some(HostFileKind::CachedMedia)
    {
        LockedDownload::PreviewedChatImage
    } else {
        LockedDownload::Denied
    }
}

fn is_chat_image_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            matches!(
                extension.to_ascii_lowercase().as_str(),
                "png" | "jpg" | "jpeg" | "gif" | "webp" | "bmp" | "svg" | "ico"
            )
        })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    fn locations(root: &Path) -> HostFileLocations {
        HostFileLocations {
            media_cache_dirs: vec![root.join("cache/images")],
            attachments_dir: root.join("attachments"),
            native_inputs_root: root.join("native-inputs"),
        }
    }

    #[test]
    fn uploaded_bytes_beat_colliding_host_paths_inside_and_outside_workspace() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        let external = dir.path().join("external");
        std::fs::create_dir_all(&workspace).unwrap();
        std::fs::create_dir_all(&external).unwrap();
        let attachments = workspace.join("profile/attachments");
        for host_path in [workspace.join("handoff.md"), external.join("handoff.md")] {
            std::fs::write(&host_path, b"OLD gateway copy").unwrap();
            let staged = stage_prompt_attachment(
                PromptAttachment {
                    host_path: Some(&host_path),
                    name: Some("handoff.md"),
                    uploaded_bytes: Some(b"NEW client bytes"),
                    staged: false,
                },
                &workspace,
                &attachments,
                1_024,
            )
            .unwrap();
            assert_eq!(staged.source, PromptAttachmentSource::StoredCopy);
            assert_eq!(std::fs::read(staged.path).unwrap(), b"NEW client bytes");
            assert_eq!(std::fs::read(host_path).unwrap(), b"OLD gateway copy");
        }
    }

    #[test]
    fn uploaded_bytes_survive_broken_and_colliding_host_paths() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let missing = workspace.join("missing-parent/upload.txt");
        let colliding_directory = workspace.join("directory.txt");
        std::fs::create_dir(&colliding_directory).unwrap();
        for host_path in [&missing, &colliding_directory] {
            let staged = stage_prompt_attachment(
                PromptAttachment {
                    host_path: Some(host_path),
                    name: Some("upload.txt"),
                    uploaded_bytes: Some(b"authoritative upload"),
                    staged: false,
                },
                &workspace,
                &workspace.join("attachments"),
                1_024,
            )
            .unwrap();
            assert_eq!(staged.source, PromptAttachmentSource::StoredCopy);
            assert_eq!(std::fs::read(staged.path).unwrap(), b"authoritative upload");
        }
    }

    #[cfg(unix)]
    #[test]
    fn uploaded_bytes_survive_a_symlink_loop() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let first = workspace.join("first.txt");
        let second = workspace.join("second.txt");
        std::os::unix::fs::symlink(&second, &first).unwrap();
        std::os::unix::fs::symlink(&first, &second).unwrap();
        let staged = stage_prompt_attachment(
            PromptAttachment {
                host_path: Some(&first),
                name: Some("upload.txt"),
                uploaded_bytes: Some(b"authoritative upload"),
                staged: false,
            },
            &workspace,
            &workspace.join("attachments"),
            1_024,
        )
        .unwrap();
        assert_eq!(staged.source, PromptAttachmentSource::StoredCopy);
        assert_eq!(std::fs::read(staged.path).unwrap(), b"authoritative upload");
    }

    #[test]
    fn unchanged_remote_workspace_file_stays_a_live_reference() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let path = workspace.join("notes.md");
        std::fs::write(&path, b"same bytes").unwrap();
        let staged = stage_prompt_attachment(
            PromptAttachment {
                host_path: Some(&path),
                name: Some("notes.md"),
                uploaded_bytes: Some(b"same bytes"),
                staged: false,
            },
            &workspace,
            &dir.path().join("attachments"),
            1_024,
        )
        .unwrap();
        assert_eq!(staged.source, PromptAttachmentSource::WorkspaceReference);
        assert_eq!(staged.path, std::fs::canonicalize(path).unwrap());
    }

    #[test]
    fn path_only_reference_and_copy_controls_are_preserved() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let inside = workspace.join("inside.txt");
        let outside = dir.path().join("outside.txt");
        std::fs::write(&inside, b"inside").unwrap();
        std::fs::write(&outside, b"outside").unwrap();
        let attachment_root = workspace.join("attachments");

        let reference = stage_prompt_attachment(
            PromptAttachment {
                host_path: Some(&inside),
                name: None,
                uploaded_bytes: None,
                staged: false,
            },
            &workspace,
            &attachment_root,
            1_024,
        )
        .unwrap();
        assert_eq!(reference.source, PromptAttachmentSource::WorkspaceReference);

        for (path, staged) in [(outside.as_path(), false), (inside.as_path(), true)] {
            let copied = stage_prompt_attachment(
                PromptAttachment {
                    host_path: Some(path),
                    name: None,
                    uploaded_bytes: None,
                    staged,
                },
                &workspace,
                &attachment_root,
                1_024,
            )
            .unwrap();
            assert_eq!(copied.source, PromptAttachmentSource::StoredCopy);
            let canonical_root = std::fs::canonicalize(&attachment_root).unwrap();
            assert!(copied.path.starts_with(canonical_root));
        }
    }

    #[test]
    fn sent_copies_route_to_host_without_widening_layouts() {
        let dir = tempdir().unwrap();
        let locations = locations(dir.path());
        let attachment = locations.attachments_dir.join("report.txt");
        let digest = "a".repeat(64);
        let retained = locations.native_inputs_root.join(&digest).join("image.png");
        let nested = locations.attachments_dir.join("nested/report.txt");
        std::fs::create_dir_all(attachment.parent().unwrap()).unwrap();
        std::fs::create_dir_all(retained.parent().unwrap()).unwrap();
        std::fs::create_dir_all(nested.parent().unwrap()).unwrap();
        std::fs::write(&attachment, b"attachment").unwrap();
        std::fs::write(&retained, b"native").unwrap();
        std::fs::write(&nested, b"nested").unwrap();

        assert_eq!(
            classify_host_file(&attachment, &locations),
            Some(HostFileKind::SentAttachment)
        );
        assert_eq!(
            classify_host_file(&retained, &locations),
            Some(HostFileKind::RetainedNativeInput)
        );
        assert_eq!(
            remote_read_route(&nested, &locations),
            RemoteReadRoute::RemoteWorkspace
        );

        let wrong_digest = locations.native_inputs_root.join("not-a-digest/image.png");
        std::fs::create_dir_all(wrong_digest.parent().unwrap()).unwrap();
        std::fs::write(&wrong_digest, b"wrong").unwrap();
        assert_eq!(classify_host_file(&wrong_digest, &locations), None);
    }

    #[test]
    fn locked_download_allows_only_contained_files_and_previewed_chat_images() {
        let dir = tempdir().unwrap();
        let locations = locations(dir.path());
        let locked = dir.path().join("locked");
        let cache = &locations.media_cache_dirs[0];
        std::fs::create_dir_all(&locked).unwrap();
        std::fs::create_dir_all(cache).unwrap();
        std::fs::create_dir_all(&locations.attachments_dir).unwrap();
        let contained = locked.join("plain.txt");
        let image = cache.join("pasted.png");
        let icon = cache.join("favicon.ico");
        let movie = cache.join("clip.mp4");
        let oversized = cache.join("large.png");
        let attachment = locations.attachments_dir.join("also.png");
        for path in [&contained, &image, &icon, &movie, &oversized, &attachment] {
            std::fs::write(path, b"12345678").unwrap();
        }
        std::fs::write(&oversized, b"123456789").unwrap();

        assert_eq!(
            locked_download_decision(&contained, &locked, &locations, 8),
            LockedDownload::ContainedWorkspaceFile
        );
        assert_eq!(
            locked_download_decision(&image, &locked, &locations, 8),
            LockedDownload::PreviewedChatImage
        );
        assert_eq!(
            locked_download_decision(&icon, &locked, &locations, 8),
            LockedDownload::PreviewedChatImage
        );
        assert_eq!(
            locked_download_decision(&movie, &locked, &locations, 8),
            LockedDownload::Denied
        );
        assert_eq!(
            locked_download_decision(&oversized, &locked, &locations, 8),
            LockedDownload::Denied
        );
        assert_eq!(
            locked_download_decision(&attachment, &locked, &locations, 8),
            LockedDownload::Denied
        );
        assert_eq!(
            locked_download_decision(&locked.join("missing"), &locked, &locations, 8),
            LockedDownload::Denied
        );
    }

    #[cfg(unix)]
    #[test]
    fn locked_download_does_not_follow_a_symlink_escape() {
        let dir = tempdir().unwrap();
        let locations = locations(dir.path());
        let locked = dir.path().join("locked");
        let cache = &locations.media_cache_dirs[0];
        std::fs::create_dir_all(&locked).unwrap();
        std::fs::create_dir_all(cache).unwrap();
        let outside = dir.path().join("outside.png");
        std::fs::write(&outside, b"image").unwrap();
        let cache_link = cache.join("escape.png");
        std::os::unix::fs::symlink(&outside, &cache_link).unwrap();
        assert_eq!(
            locked_download_decision(&cache_link, &locked, &locations, 8),
            LockedDownload::Denied
        );
        let workspace_link = locked.join("escape.png");
        std::os::unix::fs::symlink(&outside, &workspace_link).unwrap();
        assert_eq!(
            locked_download_decision(&workspace_link, &locked, &locations, 8),
            LockedDownload::Denied
        );
    }

    #[cfg(unix)]
    #[test]
    fn staging_refuses_a_symlinked_attachment_directory() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let attachments = workspace.join("attachments");
        std::os::unix::fs::symlink(&outside, &attachments).unwrap();
        let source = dir.path().join("source.txt");
        std::fs::write(&source, b"copied payload").unwrap();

        // Both the inline upload and the staged copy refuse the swapped directory.
        for attachment in [
            PromptAttachment {
                host_path: None,
                name: Some("upload.txt"),
                uploaded_bytes: Some(b"uploaded payload"),
                staged: true,
            },
            PromptAttachment {
                host_path: Some(source.as_path()),
                name: None,
                uploaded_bytes: None,
                staged: true,
            },
        ] {
            let error =
                stage_prompt_attachment(attachment, &workspace, &attachments, 1_024).unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
        }
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn staging_confines_every_attachment_write_to_the_real_workspace() {
        let dir = tempdir().unwrap();
        let workspace = dir.path().join("workspace");
        std::fs::create_dir_all(&workspace).unwrap();
        let outside = dir.path().join("outside");
        std::fs::create_dir_all(&outside).unwrap();
        let beside = dir.path().join("attachments");
        let escape = workspace.join("escape");
        let linked = dir.path().join("linked");
        std::os::unix::fs::symlink(&outside, &escape).unwrap();
        std::os::unix::fs::symlink(&workspace, &linked).unwrap();
        let upload = PromptAttachment {
            host_path: None,
            name: Some("upload.txt"),
            uploaded_bytes: Some(b"payload"),
            staged: true,
        };

        for (workspace_path, attachments) in [
            // An attachment directory beside the workspace is not confined by it.
            (workspace.clone(), beside.clone()),
            // A symlink between the workspace and the attachment directory leaves it.
            (workspace.clone(), escape.join("attachments")),
            // A workspace that is itself a symlink is refused.
            (linked.clone(), linked.join("attachments")),
        ] {
            let error =
                stage_prompt_attachment(upload, &workspace_path, &attachments, 1_024).unwrap_err();
            assert!(matches!(&error, HermesError::Security(_)), "{error}");
        }
        assert!(!beside.exists());
        assert!(!outside.join("attachments").exists());
        assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
    }
}
