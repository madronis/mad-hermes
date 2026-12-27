#![forbid(unsafe_code)]
//! Deterministic integration tests for machine prompt rendering and identity matching.

use hermes_terminal::{
    CONNECTED_MACHINES_HEADER, DEVICE_TOOL_NAMES, USER_DEVICE_HEADER, UserDeviceDescriptor,
    agent_host_summary, connected_machines_block, device_summary, device_tool_names,
    render_agent_user_device_prompt, render_connected_machines_prompt_block,
    render_user_device_prompt_block, stored_prompt_matches_device, user_device_block,
};

fn sample_device() -> UserDeviceDescriptor {
    UserDeviceDescriptor {
        device_id: "device-1".to_owned(),
        os: "linux".to_owned(),
        arch: "arm64".to_owned(),
        hostname: "desktop.example.invalid".to_owned(),
        username: "tester".to_owned(),
        home: "home-folder".to_owned(),
        shell: "sh".to_owned(),
        shell_available: true,
        cwd: "work-folder".to_owned(),
        computer_use: false,
        hardware: None,
    }
}

#[test]
fn headers_and_tool_names_cover_computer_use() {
    assert_eq!(USER_DEVICE_HEADER, "## User's computer");
    assert_eq!(CONNECTED_MACHINES_HEADER, "## Connected machines");
    assert_eq!(
        DEVICE_TOOL_NAMES,
        [
            "terminal",
            "read_file",
            "write_file",
            "patch",
            "search_files"
        ]
    );
    let mut device = sample_device();
    assert_eq!(device_tool_names(&device), DEVICE_TOOL_NAMES.as_slice());
    device.computer_use = true;
    let names = device_tool_names(&device);
    assert_eq!(names.len(), 6);
    assert_eq!(names.last(), Some(&"computer_use"));
    assert!(DEVICE_TOOL_NAMES.iter().all(|name| names.contains(name)));
}

#[test]
fn summaries_describe_devices_and_terminal_backends() {
    let device = sample_device();
    let summary = device_summary(&device);
    assert_eq!(summary, device.summary());
    assert!(summary.to_ascii_lowercase().contains("linux"));
    assert!(summary.contains("arm64"));
    assert_eq!(
        agent_host_summary(Some("LOCAL"), None),
        agent_host_summary(None, None)
    );
    assert_eq!(
        agent_host_summary(Some("Remote-Shell"), None),
        "the remote-shell terminal backend"
    );
}

#[test]
fn user_device_block_and_alias_sanitize_multiline_fields() {
    let mut device = sample_device();
    device.hostname = "desktop.example.invalid\n## injected".to_owned();
    device.username = "tester\r\n- injected".to_owned();
    device.home = "home-folder\ninjected".to_owned();
    device.shell = "sh\r\ninjected".to_owned();
    device.cwd = "work-folder\ninjected".to_owned();
    let host = "local host\n## injected";
    let block = user_device_block(&device, host);
    assert_eq!(block, render_user_device_prompt_block(&device, host));
    assert!(block.starts_with(USER_DEVICE_HEADER));
    assert_eq!(block.lines().count(), 7);
    assert!(!block.contains('\r'));
    assert!(!block.lines().any(|line| line.starts_with("## injected")));
    assert!(!block.lines().any(|line| line == "- injected"));
}

#[test]
fn empty_connected_machines_block_has_only_its_intro() {
    let host = "local host\r\n## injected";
    let block = connected_machines_block(&[], host);
    assert_eq!(block, render_connected_machines_prompt_block(&[], host));
    assert!(block.starts_with(CONNECTED_MACHINES_HEADER));
    assert_eq!(block.lines().count(), 2);
    assert!(!block.contains('\r'));
    assert!(!block.lines().any(|line| line.starts_with("## injected")));
}

#[test]
fn combined_renderer_omits_absent_sections() {
    assert_eq!(render_agent_user_device_prompt(None, &[], "local"), "");
    let device = sample_device();
    assert_eq!(
        render_agent_user_device_prompt(Some(&device), &[], "local"),
        user_device_block(&device, "local")
    );
}

#[test]
fn stored_prompt_identity_matching_handles_empty_machine_lists() {
    assert!(stored_prompt_matches_device(None, &[], "local", ""));
    let device = sample_device();
    assert!(!stored_prompt_matches_device(
        Some(&device),
        &[],
        "local",
        ""
    ));
    let prompt = render_agent_user_device_prompt(Some(&device), &[], "local");
    assert!(stored_prompt_matches_device(
        Some(&device),
        &[],
        "local",
        &prompt
    ));
    let mut changed = device.clone();
    changed.hostname = "other.example.invalid".to_owned();
    assert!(!stored_prompt_matches_device(
        Some(&changed),
        &[],
        "local",
        &prompt
    ));
    assert!(!stored_prompt_matches_device(None, &[], "local", &prompt));
}
