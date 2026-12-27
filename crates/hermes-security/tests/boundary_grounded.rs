#![forbid(unsafe_code)]
//! Integration tests for boundary fact derivation and mount display behavior.

use hermes_security::{
    BoundaryFacts, DockerBoundaryConfig, Knowledge, MAX_DISPLAY_MOUNTS, MountInfo, NetworkPolicy,
    derive_boundary_facts,
};

#[test]
fn local_and_device_facts() {
    let local = derive_boundary_facts("local", None, false, None);
    assert_eq!(local.env_type, "local");
    assert_eq!(local.host_label, "tool_host");
    assert_eq!(local.availability, Knowledge::Verified);
    assert_eq!(local.network, NetworkPolicy::Unrestricted);
    assert!(!local.host_access);
    assert_eq!(local.notes, Vec::<String>::new());
    assert_eq!(local.mounts.first().map(MountInfo::path), Some("/"));

    let device = derive_boundary_facts("device", None, false, None);
    assert_eq!(device.host_label, "device");
    assert_eq!(device.availability, Knowledge::Unknown);
    assert_eq!(device.network, NetworkPolicy::Unrestricted);
    assert_ne!(device.notes, Vec::<String>::new());
    assert_eq!(device.mounts.len(), 1);
}

#[test]
fn ssh_and_unknown_facts() {
    let ssh = derive_boundary_facts("ssh", None, false, None);
    assert_eq!(ssh.availability, Knowledge::Configured);
    assert_eq!(ssh.network, NetworkPolicy::Unknown);
    assert_ne!(ssh.notes, Vec::<String>::new());
    assert_eq!(ssh.mounts.len(), 1);

    let unknown = derive_boundary_facts("plugin", None, false, None);
    assert_eq!(unknown.availability, Knowledge::Unknown);
    assert_eq!(unknown.network, NetworkPolicy::Unknown);
    assert_eq!(unknown.mounts, Vec::<MountInfo>::new());
    assert_ne!(unknown.notes, Vec::<String>::new());
}

#[test]
fn docker_default_config_and_unreadable_config() {
    let config = DockerBoundaryConfig::default();
    assert_eq!(config.docker_volumes, Vec::<String>::new());
    assert_eq!(config.docker_extra_args, Vec::<String>::new());
    assert!(config.docker_network);
    assert!(config.container_persistent);
    assert!(config.automatic_mounts);
    assert_eq!(config.cwd, "");

    let facts = derive_boundary_facts("docker", Some(&config), false, None);
    assert_eq!(facts.availability, Knowledge::Configured);
    assert_eq!(facts.network, NetworkPolicy::On);
    assert!(!facts.host_access);
    assert_ne!(facts.mounts, Vec::<MountInfo>::new());
    assert!(facts.mounts.iter().any(MountInfo::is_automatic));
    assert!(facts.mounts.iter().any(MountInfo::is_automatic_read_only));

    let unreadable = derive_boundary_facts("docker", None, true, None);
    assert_eq!(unreadable.network, NetworkPolicy::Unknown);
    assert_eq!(unreadable.mounts, Vec::<MountInfo>::new());
    assert!(unreadable.host_access);
    assert_ne!(unreadable.notes, Vec::<String>::new());
}

#[test]
fn mount_info_constructors_and_accessors() {
    let explicit = MountInfo::new("/data", false, false);
    assert_eq!(explicit.path(), "/data");
    assert!(!explicit.is_read_only());
    assert!(explicit.is_explicit());
    assert!(!explicit.is_automatic_read_only());

    let automatic = MountInfo::automatic_read_only("/cache");
    assert_eq!(automatic.path(), "/cache");
    assert!(automatic.is_read_only());
    assert!(automatic.is_automatic());
    assert!(automatic.is_automatic_read_only());
}

#[test]
fn display_mounts_ordering_and_cap() {
    let facts = BoundaryFacts {
        env_type: "docker".to_owned(),
        host_label: "tool_host".to_owned(),
        availability: Knowledge::Configured,
        network: NetworkPolicy::On,
        mounts: vec![
            MountInfo::automatic_read_only("/auto"),
            MountInfo::new("/ro", true, false),
            MountInfo::new("/rw", false, false),
        ],
        host_access: false,
        notes: Vec::new(),
    };
    let paths: Vec<&str> = facts.display_mounts().iter().map(|m| m.path()).collect();
    assert_eq!(paths, vec!["/rw", "/ro", "/auto"]);
    assert_eq!(facts.hidden_mount_count(), 0);

    let mounts = (0..(MAX_DISPLAY_MOUNTS + 3))
        .map(|index| MountInfo::new(format!("/m{index}"), false, false))
        .collect();
    let capped = BoundaryFacts { mounts, ..facts };
    assert_eq!(capped.display_mounts().len(), MAX_DISPLAY_MOUNTS);
    assert_eq!(capped.hidden_mount_count(), 3);
}

#[test]
fn unavailable_override_adds_note() {
    let facts = derive_boundary_facts("local", None, false, Some(Knowledge::Unavailable));
    assert_eq!(facts.availability, Knowledge::Unavailable);
    assert_ne!(facts.notes, Vec::<String>::new());
    let ssh = derive_boundary_facts("ssh", None, false, Some(Knowledge::Unavailable));
    assert_eq!(ssh.notes.len(), 2);
}
