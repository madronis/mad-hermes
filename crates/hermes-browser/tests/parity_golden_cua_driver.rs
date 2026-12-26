#![forbid(unsafe_code)]

//! Golden checks for the driver manifest, bundle identity, private daemon
//! configuration, token-derived paths, and child environment contract.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::path::{Path, PathBuf};

use hermes_browser::cua_driver::{
    CuaDriverPlatform, EmbeddedCuaDaemonConfig, EmbeddedCuaPermissionMode,
    build_mcp_invocation_args, cua_lock_path_for_token, cua_socket_path_for_token,
    parse_codesign_identity, resolve_cua_driver_app_bundle_path,
    sanitize_cua_driver_env_for_platform, validate_cua_driver_manifest, verify_codesign_identity,
    wsl_windows_path_to_posix,
};
use serde::Deserialize;
use serde_json::{Value, json};

const UPSTREAM_SHA: &str = "789b19489a7006db4804c1f92ba24b3995e10291";
const UPSTREAM_PATHS: &[&str] = &[
    "tools/computer_use/cua_backend.py",
    "tools/computer_use/cua_backend_daemon.py",
    "tools/computer_use/cua_backend_driver.py",
];

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct GoldenFixture {
    family: String,
    upstream_sha: String,
    upstream_paths: Vec<String>,
    derivation: String,
    description: String,
    cases: Vec<ContractCase>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ContractCase {
    name: String,
    kind: String,
    input: Value,
    expected: Value,
}

fn main_manifest() -> Value {
    let command = |name: &str, flags: &[&str]| {
        json!({
            "name": name,
            "args": flags.iter().map(|flag| json!({"name": flag})).collect::<Vec<_>>(),
        })
    };
    json!({
        "binary_version": "0.20.0",
        "mcp_invocation": {
            "command": "/opt/CuaDriver.app/Contents/MacOS/cua-driver",
            "args": ["mcp"]
        },
        "subcommands": [
            command("mcp", &["--socket", "--grant"]),
            command("serve", &["--socket", "--permission-mode", "--capability-manifest", "--approve-capability-manifest", "--embedded"]),
            command("stop", &["--socket"]),
        ]
    })
}

fn evaluate(case: &ContractCase) -> Result<Value, Box<dyn Error>> {
    match case.kind.as_str() {
        "manifest" => evaluate_manifest(&case.input),
        "manifest_semver" => evaluate_manifest_semver(&case.input),
        "overlay" => {
            let args: Vec<String> = serde_json::from_value(case.input["args"].clone())?;
            let no_overlay = case.input["no_overlay"]
                .as_bool()
                .ok_or("overlay case requires a boolean")?;
            Ok(json!(build_mcp_invocation_args(&args, no_overlay)))
        }
        "wsl" => {
            let path = case.input["path"].as_str().ok_or("WSL path required")?;
            let is_wsl = case.input["is_wsl"].as_bool().ok_or("WSL flag required")?;
            Ok(json!({"path": wsl_windows_path_to_posix(path, is_wsl)}))
        }
        "bundle" => {
            let path = case.input["path"].as_str().ok_or("bundle path required")?;
            let resolved = resolve_cua_driver_app_bundle_path(Path::new(path));
            Ok(json!({
                "accepted": resolved.is_ok(),
                "bundle": resolved.ok().map(|path| path.to_string_lossy().into_owned()),
            }))
        }
        "codesign" => {
            let stderr = case.input["stderr"]
                .as_str()
                .ok_or("codesign stderr required")?;
            let allow_unsigned = case.input["allow_unsigned_driver"]
                .as_bool()
                .ok_or("local-signing flag required")?;
            let identity = parse_codesign_identity(stderr).unwrap_or_default();
            Ok(json!({
                "accepted": verify_codesign_identity(stderr, allow_unsigned).is_ok(),
                "identifier": identity.identifier,
                "team_identifier": identity.team_identifier,
            }))
        }
        "permission" => evaluate_permission(&case.input),
        "token" => {
            let token = case.input["token"].as_str().ok_or("token required")?;
            let base = Path::new("/tmp/cua");
            let paths = cua_socket_path_for_token(base, token)
                .and_then(|socket| cua_lock_path_for_token(base, token).map(|lock| (socket, lock)));
            Ok(match paths {
                Ok((socket, lock)) => json!({
                    "accepted": true,
                    "socket": socket.to_string_lossy().replace('\\', "/"),
                    "lock": lock.to_string_lossy().replace('\\', "/"),
                }),
                Err(_) => json!({"accepted": false, "socket": null, "lock": null}),
            })
        }
        "environment" => {
            let source: BTreeMap<String, String> =
                serde_json::from_value(case.input["environment"].clone())?;
            Ok(serde_json::to_value(sanitize_cua_driver_env_for_platform(
                CuaDriverPlatform::MacOs,
                &source,
            ))?)
        }
        other => Err(format!("unknown fixture kind {other}").into()),
    }
}

fn evaluate_manifest_semver(input: &Value) -> Result<Value, Box<dyn Error>> {
    let versions: Vec<String> = serde_json::from_value(input["versions"].clone())?;
    let results = versions
        .into_iter()
        .map(|version| {
            let mut manifest = main_manifest();
            manifest["binary_version"] = json!(version);
            let payload = serde_json::to_vec(&manifest)?;
            let status = validate_cua_driver_manifest(&payload, false);
            Ok(json!({
                "version": version,
                "ready": status.ready,
            }))
        })
        .collect::<Result<Vec<_>, serde_json::Error>>()?;
    Ok(json!(results))
}

fn evaluate_manifest(input: &Value) -> Result<Value, Box<dyn Error>> {
    let operation = input["operation"]
        .as_str()
        .ok_or("manifest operation required")?;
    let is_wsl = input
        .get("is_wsl")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let mut manifest = main_manifest();
    if let Some(version) = input.get("version").and_then(Value::as_str) {
        manifest["binary_version"] = json!(version);
    }
    match operation {
        "valid" => {}
        "missing_version" => {
            if let Some(object) = manifest.as_object_mut() {
                object.remove("binary_version");
            }
        }
        "missing_args" => {
            if let Some(object) = manifest["mcp_invocation"].as_object_mut() {
                object.remove("args");
            }
        }
        "non_string_args" => manifest["mcp_invocation"]["args"] = json!(["mcp", 7]),
        "missing_flags" => {
            manifest["subcommands"] = json!([
                {"name": "mcp", "args": [{"name": "--socket"}]}
            ]);
        }
        "non_object" => manifest = Value::Null,
        "wsl_command" => {
            manifest["mcp_invocation"]["command"] = json!(r"C:\tools\CuaDriver\cua-driver.exe");
        }
        other => return Err(format!("unknown manifest operation {other}").into()),
    }
    let payload = serde_json::to_vec(&manifest)?;
    let status = validate_cua_driver_manifest(&payload, is_wsl);
    Ok(json!({
        "ready": status.ready,
        "version": status.version,
        "command": status.command.map(|path| path.to_string_lossy().into_owned()),
        "mcp_args": status.mcp_args,
        "missing_items": status.missing_items,
        "reason": status.reason,
    }))
}

fn evaluate_permission(input: &Value) -> Result<Value, Box<dyn Error>> {
    let mode = match input["mode"].as_str() {
        Some("bounded") => EmbeddedCuaPermissionMode::Bounded,
        Some("unrestricted") => EmbeddedCuaPermissionMode::Unrestricted,
        _ => return Err("permission case requires a supported mode".into()),
    };
    let manifest = input
        .get("capability_manifest")
        .and_then(Value::as_str)
        .map(PathBuf::from);
    let no_overlay = input
        .get("no_overlay")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let config = EmbeddedCuaDaemonConfig::new(mode, manifest, no_overlay);
    Ok(match config {
        Ok(config) => json!({
            "accepted": true,
            "serve_args": config.serve_args(Path::new("/tmp/hc-aaaa0000aaaa0000.sock")),
        }),
        Err(_) => json!({"accepted": false, "serve_args": null}),
    })
}

#[test]
fn cua_driver_contract_matches_every_golden_case_twice() -> Result<(), Box<dyn Error>> {
    let fixture: GoldenFixture = serde_json::from_str(include_str!(
        "../../../tests/parity/cua_driver_contract.json"
    ))?;
    assert_eq!(fixture.family, "cua_driver_contract");
    assert_eq!(fixture.upstream_sha, UPSTREAM_SHA);
    assert_eq!(
        fixture.upstream_paths,
        UPSTREAM_PATHS
            .iter()
            .map(|path| (*path).to_owned())
            .collect::<Vec<_>>()
    );
    assert!(fixture.derivation.contains("pinned"));
    assert_ne!(fixture.description.trim(), "");
    assert_eq!(fixture.cases.len(), 36);

    let unique_names = fixture
        .cases
        .iter()
        .map(|case| case.name.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(unique_names.len(), fixture.cases.len());
    for case in &fixture.cases {
        let first = evaluate(case)?;
        let second = evaluate(case)?;
        let first_bytes = serde_json::to_vec(&first)?;
        let second_bytes = serde_json::to_vec(&second)?;
        let expected_bytes = serde_json::to_vec(&case.expected)?;
        assert_eq!(first_bytes, second_bytes, "{} repeat bytes", case.name);
        assert_eq!(first_bytes, expected_bytes, "{} golden bytes", case.name);
        assert_eq!(first, case.expected, "{} golden value", case.name);
    }
    Ok(())
}
