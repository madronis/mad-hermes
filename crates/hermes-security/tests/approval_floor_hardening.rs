//! Regression tests for shell approval-floor quoting, wrapper, and carrier hardening.

use std::error::Error;

use hermes_core::{ApprovalConfig, ApprovalMode};
use hermes_security::approval::{ApprovalDecision, ApprovalEngine, RiskLevel};

type TestResult = Result<(), Box<dyn Error>>;

fn yolo_engine() -> Result<ApprovalEngine, Box<dyn Error>> {
    Ok(ApprovalEngine::new(ApprovalConfig {
        mode: ApprovalMode::Yolo,
        ..ApprovalConfig::default()
    })?)
}

fn assert_denied(engine: &ApprovalEngine, command: &str) {
    let decision = engine.evaluate_command(command);
    assert!(
        matches!(
            &decision,
            ApprovalDecision::Deny {
                risk: RiskLevel::Critical,
                ..
            }
        ),
        "forbidden command was not denied: {command:?} -> {decision:?}"
    );
}

fn assert_not_denied(engine: &ApprovalEngine, command: &str) {
    let decision = engine.evaluate_command(command);
    assert!(
        !matches!(&decision, ApprovalDecision::Deny { .. }),
        "benign command was denied: {command:?} -> {decision:?}"
    );
}

#[test]
fn bash_quote_forms_cannot_hide_forbidden_executables() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        r#"$"rm" -rf /"#,
        r"$'rm' -rf /",
        r"$'\x72\x6d' -rf /",
        r#"$"rm" -rf --no-preserve-root /"#,
        r#"$"dd" if=/dev/zero of=/dev/sda bs=1M"#,
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        r#"$"echo" hello"#,
        r"$'printf' '%s\n' hello",
        r#"$"rm" -rf /tmp/build"#,
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn builtin_wrapper_recurses_into_forbidden_floor() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        "builtin rm -rf /",
        "builtin -- rm -rf /",
        "builtin command rm -rf /",
        "builtin eval 'rm -rf /'",
        "builtin exec sh -c 'rm -rf /'",
        "env FOO=1 builtin command rm -rf /",
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        "builtin true",
        "builtin echo hello",
        "builtin -- printf '%s\\n' hello",
        "builtin command printf '%s\\n' hello",
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn shell_option_operands_do_not_hide_command_payloads() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        "bash --init-file /dev/null -c 'rm -rf /'",
        "bash --rcfile /dev/null -c 'rm -rf /'",
        "bash --init-command 'echo ready' -c 'rm -rf /'",
        "bash -o errexit -c 'rm -rf /'",
        "bash +o errexit -c 'rm -rf /'",
        "bash -oerrexit -c 'rm -rf /'",
        "bash -O extglob -c 'rm -rf /'",
        "bash -Oextglob -c 'rm -rf /'",
        "bash -c -Oextglob 'rm -rf /'",
        "bash -c -oerrexit 'rm -rf /'",
        "bash --noprofile -c 'rm -rf /'",
        "bash --command 'rm -rf /'",
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        "bash --init-file /dev/null -c 'echo hello'",
        "bash --rcfile /dev/null -c 'printf ok'",
        "bash -o errexit -c 'true'",
        "bash -oerrexit -c 'true'",
        "bash -O extglob -c 'echo hello'",
        "bash --noprofile -c 'echo hello'",
        "bash -c -o errexit -- echo hello",
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn dd_targets_cover_device_families_without_device_io() -> TestResult {
    let engine = yolo_engine()?;
    for target in [
        "/dev/mmcblk0",
        "/dev/loop0",
        "/dev/md0",
        "/dev/dm-0",
        "/dev/ram0",
        "/dev/zram0",
        "/dev/nvme0n1",
        "/dev/sda",
        "/dev/vda",
        "/dev/xvda",
        "/dev/hda",
        "/dev/disk0",
        "/dev/rdisk0",
        "/dev/mapper/vg-root",
        "/dev/disk/by-id/disk",
        "/dev/disk/by-uuid/1234",
    ] {
        let command = format!("dd if=/dev/zero of={target} bs=1M");
        assert_denied(&engine, &command);
    }
    for target in ["/dev/null", "/dev/zero", "/dev/stdout", "/dev/random"] {
        let command = format!("dd if=/dev/zero of={target} bs=1M count=1");
        assert_not_denied(&engine, &command);
    }
    assert_denied(&engine, "dd if=/dev/zero of=/dev/../dev/mmcblk0 bs=1M");
    Ok(())
}

#[test]
fn rm_brace_expansion_cannot_hide_root_or_home_targets() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        "rm -rf --no-preserve-root /{.,./}",
        "rm -rf /{a,}",
        "rm -rf /{,tmp}",
        "rm -rf ~/{.,foo}",
        "rm -rf $HOME/{..,cache}",
        "rm -rf ${HOME}/{.,foo}",
        "rm -rf /{a,}/{b,}",
        "rm -rf /{a,{b,}}",
        "rm -rf /{a,}/..",
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        "rm -rf /tmp/{a,b}",
        "rm -rf ./build/{a,b}",
        "rm -rf '/{.,./}'",
        "rm -rf \"$HOME\"/project/{a,b}",
        "rm -rf ~/project/{.,build}",
        "rm -rf /tmp/{a..c}",
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn quoted_at_expands_each_positional_argument_separately() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        // `"$@"`/`"${@}"` keep one word per positional argument, so the
        // destructive operands cannot collapse into a single rm operand.
        r#"sh -c 'rm "$@"' _ -rf --no-preserve-root /"#,
        r#"sh -c '"$@"' _ rm -rf --no-preserve-root /"#,
        r#"sh -c 'rm "${@}"' _ -rf --no-preserve-root /"#,
        // Unquoted forms split into separate, escaped words as well.
        r"sh -c 'rm $@' _ -rf --no-preserve-root /",
        r"sh -c 'rm $@' _ '-rf --no-preserve-root /'",
        r"sh -c '$@' _ rm -rf --no-preserve-root /",
        // xargs and find -exec feed the same positional substitution path.
        r#"printf "%s\n" -rf --no-preserve-root / | xargs sh -c 'rm "$@"' _"#,
        r#"printf "%s\n" -rf --no-preserve-root / | xargs sh -c 'rm "${@}"' _"#,
        r#"printf "%s\n" rm -rf --no-preserve-root / | xargs sh -c '"$@"' _"#,
        r#"xargs sh -c 'rm "$@"' _ <<< '-rf --no-preserve-root /'"#,
        r#"find / -maxdepth 0 -exec sh -c 'rm "$@"' _ -rf --no-preserve-root {} +"#,
        r#"find / -maxdepth 0 -exec sh -c '"$@"' _ rm -rf --no-preserve-root {} +"#,
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        // Benign control: echo receives each positional argument as data.
        r#"sh -c 'echo "$@"' _ hello world"#,
        // `"$*"` remains one joined word, so rm sees one non-target operand.
        r#"sh -c 'rm "$*"' _ -rf --no-preserve-root /"#,
        r#"sh -c 'printf "%s\n" "$*"' _ hello world"#,
        // Expansion results are re-escaped instead of being reparsed as syntax.
        "sh -c 'echo \"$@\"' _ '\"; rm -rf --no-preserve-root /; echo \"'",
        r#"sh -c 'echo "$@"' _ '$(rm -rf --no-preserve-root /)'"#,
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn xargs_and_find_positional_arguments_reach_shell_carriers() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        "sh -c 'rm -rf \"$1\"' _ /",
        "sh -c 'rm -rf \"$@\"' _ /",
        "sh -c 'rm -rf \"$*\"' _ /",
        "sh -c 'rm -rf \"${1}\"' _ /",
        "sh -c 'rm -rf \"$0\"' /",
        "xargs sh -c 'rm -rf \"$1\"' _ /",
        "xargs sh -c 'rm -rf \"$@\"' _ /",
        "xargs sh -c 'rm -rf \"$*\"' _ /",
        "echo / | xargs sh -c 'rm -rf \"$1\"' _",
        "echo / | xargs sh -c 'rm -rf \"$@\"' _",
        "xargs sh -c 'rm -rf \"$1\"' _ <<< '/'",
        "xargs sh -c 'rm -rf \"$@\"' _ <<< '/'",
        "xargs -I{} sh -c 'rm -rf \"$1\"' _ {} <<< '/'",
        "find / -exec sh -c 'rm -rf \"$1\"' _ {} +",
        "find / -exec sh -c 'rm -rf \"$@\"' _ {} +",
        "find / -exec sh -c 'rm -rf \"$0\"' {} +",
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        "sh -c 'printf \"%s\\n\" \"$1\"' _ /tmp/file",
        "echo /tmp/file | xargs sh -c 'echo \"$1\"' _",
        "find . -exec sh -c 'printf \"%s\\n\" \"$1\"' _ {} +",
        "find . -exec echo {} +",
        "xargs echo <<< '/'",
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn unquoted_positionals_and_xargs_unquoting_cannot_hide_rm_targets() -> TestResult {
    let engine = yolo_engine()?;
    // An unquoted indexed positional must field split, and unquoted `$@`/`$*`
    // must honor a custom IFS assigned in the payload. xargs must also remove
    // stdin quote characters before handing items to `sh -c`.
    for command in [
        r"sh -c 'rm $1' _ '-rf --no-preserve-root /'",
        r"sh -c 'rm ${1}' _ '-rf --no-preserve-root /'",
        r"sh -c 'IFS=:; rm $@' _ '-rf:--no-preserve-root:/'",
        r"sh -c 'IFS=:; rm $*' _ '-rf:--no-preserve-root:/'",
        r"sh -c 'IFS=:; rm $1' _ '-rf:--no-preserve-root:/'",
        r#"printf "%s\n" "'-rf' '--no-preserve-root' '/'" | xargs sh -c 'rm "$@"' _"#,
        r#"printf "%s\n" "\"-rf\" \"--no-preserve-root\" \"/\"" | xargs sh -c 'rm "$@"' _"#,
    ] {
        assert_denied(&engine, command);
    }
    for command in [
        r"sh -c 'IFS=:; echo $@' _ 'a:b:c'",
        r"sh -c 'echo $1' _ 'hello world'",
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn dynamic_ifs_and_quoted_assignment_builtins_cannot_hide_rm_targets() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        // A dynamically assigned IFS must not erase `-rf`, long options, or
        // `/` from the operand before the forbidden floor sees it.
        r"bash -c 'DELIM=:; IFS=$DELIM; rm $@' _ '-rf:--no-preserve-root:/'",
        // A dynamic IFS may be alphanumeric, so the delimiter cannot always be
        // enumerated; destructive carriers must still fail closed.
        r"bash -c 'DELIM=X; IFS=$DELIM; rm $@' _ '-rfX--no-preserve-rootX/'",
        // The assignment word is decoded before matching, so quoted forms
        // after `export`/`declare` are recognized as `IFS=` assignments.
        r#"bash -c 'export "IFS=:"; rm $@' _ '-rf:--no-preserve-root:/'"#,
        r#"bash -c 'export '"'IFS=:'"'; rm $@' _ '-rf:--no-preserve-root:/'"#,
        r#"bash -c 'declare "IFS=:"; rm $1' _ '-rf:--no-preserve-root:/'"#,
    ] {
        assert_denied(&engine, command);
    }
    // Benign control: echo consumes the split fields as data.
    assert_not_denied(
        &engine,
        r"bash -c 'DELIM=:; IFS=$DELIM; echo $@' _ 'hello:world'",
    );
    Ok(())
}

#[test]
fn dynamic_ifs_survives_xargs_and_find_exec_carriers() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        // A piped stdin item reaches the rebuilt `xargs` target, where the
        // dynamic IFS makes the unquoted positional's field boundaries
        // unprovable; the carrier must inherit the fail-closed signal.
        r"printf '%s\n' $'-rfX--no-preserve-rootX/' | xargs bash -c 'D=X; IFS=$D; rm $@' _",
        r"printf '%s\n' $'-rfX--no-preserve-rootX/' | xargs sh -c 'D=X; IFS=$D; rm $@' _",
        // `find -exec ... {} +` feeds the starting path through the same
        // positional substitution path inside the rebuilt payload.
        r"find / -maxdepth 0 -exec bash -c 'D=X; IFS=$D; rm $@' _ {} +",
        r"find / -maxdepth 0 -exec sh -c 'D=X; IFS=$D; rm $@' _ {} +",
    ] {
        assert_denied(&engine, command);
    }
    // Benign consumers keep the dynamic-IFS expansion allowed through the
    // same carriers.
    for command in [
        r"printf '%s\n' $'helloXworld' | xargs bash -c 'D=X; IFS=$D; echo $@' _",
        r"find / -maxdepth 0 -exec bash -c 'D=X; IFS=$D; echo $@' _ {} +",
    ] {
        assert_not_denied(&engine, command);
    }
    Ok(())
}

#[test]
fn ansi_c_ifs_escapes_decode_like_the_main_shell_decoder() -> TestResult {
    let engine = yolo_engine()?;
    for command in [
        // `\E` (ESC) and `\cX` control characters must decode in an `IFS`
        // value exactly like the main shell decoder, so the decoded
        // delimiter splits the operand back into `-rf`, `--no-preserve-root`,
        // and `/`.
        r"bash -c 'export $'\''IFS=\E'\''; rm $@' _ $'-rf\e--no-preserve-root\e/'",
        r"bash -c 'export $'\''IFS=\c:'\''; rm $@' _ $'-rf\c:--no-preserve-root\c:/'",
        // An unrecognized escape marks the whole IFS value dynamic, so the
        // rebuilt payload fails closed instead of keeping a static guess
        // (`\q` keeps its backslash in real bash, splitting on `\` too).
        r"bash -c 'export $'\''IFS=\q'\''; rm $@' _ '-rf\--no-preserve-root\/'",
    ] {
        assert_denied(&engine, command);
    }
    // A decoded escape with a benign consumer stays allowed.
    assert_not_denied(
        &engine,
        r"bash -c 'export $'\''IFS=\E'\''; echo $@' _ $'hello\eworld'",
    );
    Ok(())
}

#[test]
fn positional_substitution_budget_fails_closed() -> TestResult {
    let engine = yolo_engine()?;
    // Repeating `$@` with one large operand amplifies the rebuilt payload far
    // past the forbidden floor byte budget; the rebuild must stop at the cap
    // and the floor must fail closed on the truncated text instead of
    // allocating the full expansion product.
    let large_arg = "a".repeat(8 * 1024);
    let command = format!("sh -c 'echo {}' _ {}", "$@ ".repeat(128), large_arg);
    assert_denied(&engine, &command);
    Ok(())
}
