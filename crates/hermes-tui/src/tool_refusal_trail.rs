//! Tool-trail classification for commands that never executed.
//!
//! Approval denials, timed-out approvals, lifecycle guards, and retried
//! refusals render as blocked. Other tools may legitimately use a `blocked`
//! domain status, such as a successfully blocked Kanban task.

#![forbid(unsafe_code)]

use serde_json::Value;

/// Final presentation of one settled tool call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolTrailStatus {
    /// The command or tool was not executed.
    Blocked,
    /// The tool ran or its domain-level operation succeeded.
    Ran,
}

fn parsed_result(result: &Value) -> Option<Value> {
    let Value::String(text) = result else {
        return Some(result.clone());
    };
    if !text.starts_with('{') {
        return None;
    }
    serde_json::from_str(text)
        .or_else(|_| serde_json::from_str(text.split('\n').next().unwrap_or_default()))
        .ok()
}

fn refusal_note(result: &Value) -> Option<String> {
    let record = parsed_result(result)?;
    let summary = record
        .get("user_summary")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let error = record
        .get("error")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty());
    let status_blocked = record.get("status").and_then(Value::as_str) == Some("blocked");
    let not_executed = record.get("executed").and_then(Value::as_bool) == Some(false);
    let error_blocked = error.is_some_and(|error| {
        error
            .strip_prefix("BLOCKED")
            .is_some_and(|rest| rest.is_empty() || !rest.starts_with(char::is_alphanumeric))
            || error.starts_with("Blocked:")
    });
    if summary.is_none() && !status_blocked && !not_executed && !error_blocked {
        return None;
    }
    summary
        .or_else(|| error.and_then(|error| error.lines().next()))
        .or(Some("blocked"))
        .map(str::to_owned)
}

/// Human-readable refusal copy for terminal-like tools, or `None` for every
/// other tool so domain-level blocked statuses cannot be mislabeled.
#[must_use]
pub fn tool_refusal_note(tool_name: &str, result: &Value) -> Option<String> {
    if matches!(tool_name, "terminal" | "execute_code") {
        refusal_note(result)
    } else {
        None
    }
}

/// Classify a completed tool call for the transcript's success/error mark.
#[must_use]
pub fn tool_trail_status(tool_name: &str, result: &Value) -> ToolTrailStatus {
    if tool_refusal_note(tool_name, result).is_some() {
        ToolTrailStatus::Blocked
    } else {
        ToolTrailStatus::Ran
    }
}

/// Render one compact trail row with the refusal note and a cross for blocked
/// commands, or a check for commands and domain operations that ran.
#[must_use]
pub fn render_tool_trail(tool_name: &str, command: &str, result: &Value) -> String {
    match tool_trail_status(tool_name, result) {
        ToolTrailStatus::Blocked => {
            let note = tool_refusal_note(tool_name, result).unwrap_or_else(|| "blocked".to_owned());
            format!("{command} - {note} ✗")
        }
        ToolTrailStatus::Ran => format!("{command} ✓"),
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used)]
mod tests {
    use serde_json::json;

    use super::*;

    fn timed_out() -> Value {
        json!({
            "output": "",
            "exit_code": -1,
            "error": "BLOCKED: Command timed out without user response. Do NOT retry this command.",
            "status": "blocked",
            "user_summary": "No answer within 20 seconds - the command did not run."
        })
    }

    #[test]
    fn denied_and_timed_out_commands_read_blocked_not_ran() {
        let result = timed_out();
        assert_eq!(
            tool_trail_status("terminal", &result),
            ToolTrailStatus::Blocked
        );
        let row = render_tool_trail("terminal", "rm -rf /srv/data", &result);
        assert!(row.contains("did not run"));
        assert!(row.ends_with('✗'));
        assert_eq!(
            tool_trail_status("terminal", &json!({"output": "data", "exit_code": 0})),
            ToolTrailStatus::Ran
        );
    }

    #[test]
    fn lifecycle_guard_and_missing_workdir_are_refusals() {
        let lifecycle = json!({
            "status": "error",
            "error": "Blocked: command cannot restart, stop, or uninstall the gateway."
        });
        assert_eq!(
            tool_trail_status("execute_code", &lifecycle),
            ToolTrailStatus::Blocked
        );
        assert!(
            tool_refusal_note("terminal", &lifecycle)
                .unwrap()
                .contains("cannot restart")
        );
        let workdir =
            json!({"exit_code": 126, "error": "workdir /gone does not exist", "executed": false});
        assert_eq!(
            tool_trail_status("terminal", &workdir),
            ToolTrailStatus::Blocked
        );
    }

    #[test]
    fn gateway_json_and_retried_suffix_are_understood() {
        let raw = Value::String(format!(
            "{}\n\n[Tool loop warning: 2 failures]",
            timed_out()
        ));
        assert_eq!(
            tool_trail_status("terminal", &raw),
            ToolTrailStatus::Blocked
        );
        let failed = Value::String(json!({"exit_code": 2, "error": Value::Null}).to_string());
        assert_eq!(tool_trail_status("terminal", &failed), ToolTrailStatus::Ran);
    }

    #[test]
    fn kanban_blocked_task_stays_a_success() {
        let result = json!({"ok": true, "task_id": "t1", "status": "blocked"});
        assert_eq!(tool_refusal_note("kanban_block", &result), None);
        assert_eq!(render_tool_trail("kanban_block", "t1", &result), "t1 ✓");
    }
}
