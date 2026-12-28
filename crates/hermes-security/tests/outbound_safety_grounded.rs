#![forbid(unsafe_code)]
//! Integration tests for outbound path safety helpers.

use std::path::{Path, PathBuf};

use hermes_security::{
    OutboundPathDenial, check_raw_path, is_blocked_device_path, is_project_env_basename,
    is_pseudo_filesystem_write_path, strip_windows_verbatim_drive,
};

#[test]
fn check_raw_path_rejects_empty_and_nul() {
    assert!(matches!(
        check_raw_path(Path::new("")),
        Err(OutboundPathDenial::InvalidPath)
    ));
    assert!(matches!(
        check_raw_path(Path::new("/example/bad\0name")),
        Err(OutboundPathDenial::InvalidPath)
    ));
    assert!(check_raw_path(Path::new("/example/file.txt")).is_ok());
}

#[test]
fn strip_windows_verbatim_drive_removes_prefix() {
    let verbatim = Path::new(r"\\?\C:\Users\example\file.txt");
    assert_eq!(
        strip_windows_verbatim_drive(verbatim),
        PathBuf::from(r"C:\Users\example\file.txt")
    );
    let plain = Path::new("/example/file.txt");
    assert_eq!(
        strip_windows_verbatim_drive(plain),
        PathBuf::from("/example/file.txt")
    );
}

#[test]
fn blocked_device_paths_are_detected() {
    assert!(is_blocked_device_path(Path::new("/dev/zero")));
    assert!(is_blocked_device_path(Path::new("/dev/random")));
    assert!(!is_blocked_device_path(Path::new("/example/file.txt")));
}

#[test]
fn pseudo_filesystem_write_paths_are_detected() {
    assert!(is_pseudo_filesystem_write_path(Path::new("/proc/self/mem")));
    assert!(is_pseudo_filesystem_write_path(Path::new(
        "/sys/kernel/example"
    )));
    assert!(!is_pseudo_filesystem_write_path(Path::new(
        "/example/file.txt"
    )));
}

#[test]
fn project_env_basenames_are_detected() {
    assert!(is_project_env_basename(".env"));
    assert!(is_project_env_basename(".env.local"));
    assert!(is_project_env_basename(".env.production.local"));
    assert!(is_project_env_basename(".env.backup"));
    assert!(is_project_env_basename(".op.env.bak"));
    assert!(is_project_env_basename(".op.env.local"));
    assert!(!is_project_env_basename(".env.example"));
    assert!(!is_project_env_basename(".op.env.example"));
    assert!(!is_project_env_basename("config.toml"));
    assert!(!is_project_env_basename("env"));
}

#[test]
fn denial_variants_are_distinct() {
    assert_ne!(
        OutboundPathDenial::InvalidPath,
        OutboundPathDenial::BroadRoot
    );
    assert_ne!(
        OutboundPathDenial::BlockedDevicePath,
        OutboundPathDenial::PseudoFilesystemWrite
    );
    assert_ne!(
        OutboundPathDenial::HomeCredentialDir,
        OutboundPathDenial::CredentialFileName
    );
}
