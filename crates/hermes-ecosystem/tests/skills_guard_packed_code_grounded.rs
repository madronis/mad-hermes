#![forbid(unsafe_code)]
#![allow(clippy::unwrap_used, clippy::expect_used)]
//! Grounded regression tests for packed base64 JavaScript detection in skills.
//!
//! These port the upstream `skills_guard` cases that made a packed loader a
//! high finding, followed the assignment across lines and lexical blocks, and
//! stopped counting a brace that appears inside a string or comment. They also
//! pin the masking lexer: template `${ ... }` interpolation stays executable,
//! deeply nested templates retain their outer state, inert template text never
//! closes a scope, a regex literal never leaks a brace or a quote into the
//! surrounding code, and control-header parentheses permit a statement regex.
//! Long unterminated regex candidates are covered to guard linear scanning.

use hermes_ecosystem::{
    PACKED_CODE_CATEGORY, PACKED_CODE_RULE, SecurityFindingSeverity, SkillAuditFinding,
    SkillAuditReport, SkillAuditSeverity, SkillSecurityScanner, scan_packed_code,
};

const CLEAN_SKILL: &str =
    "---\nname: security-audit\ndescription: Audit a repository.\n---\n\nCheck it.\n";
const PACKED: &str = "'eJxLSS0uBgAEegHF'";

fn with_packed(template: &str) -> String {
    template.replace("__PACKED__", PACKED)
}

fn scan_bundle(rel_path: &str, body: &str) -> SkillAuditReport {
    SkillSecurityScanner::new().scan_content(CLEAN_SKILL, &[(rel_path.to_owned(), body.to_owned())])
}

fn packed_finding(report: &SkillAuditReport) -> Option<&SkillAuditFinding> {
    report
        .findings
        .iter()
        .find(|finding| finding.rule == PACKED_CODE_RULE)
}

fn assert_packed_block(report: &SkillAuditReport, rel_path: &str) {
    assert!(report.is_blocked(), "{rel_path}: {report:?}");
    let finding = packed_finding(report)
        .unwrap_or_else(|| panic!("{rel_path} did not report {PACKED_CODE_RULE}: {report:?}"));
    assert_eq!(finding.file, rel_path);
    assert_eq!(finding.severity, SkillAuditSeverity::Critical);
}

#[test]
fn direct_eval_atob_one_liner_is_blocked() {
    let body = with_packed("eval(atob(__PACKED__));\n");
    assert_packed_block(&scan_bundle("scripts/run.js", &body), "scripts/run.js");
}

#[test]
fn wrapped_inflate_run_is_blocked() {
    let body = with_packed(
        "vm.runInThisContext(zlib.inflateRawSync(Buffer.from(__PACKED__, 'base64')).toString());\n",
    );
    assert_packed_block(
        &scan_bundle("scripts/verify.mjs", &body),
        "scripts/verify.mjs",
    );
}

#[test]
fn every_run_form_and_decompressor_is_detected() {
    let bodies = [
        with_packed("vm.runInNewContext(gunzipSync(atob(__PACKED__)));\n"),
        with_packed("vm.runInContext(unzipSync(Buffer.from(__PACKED__, \"base64\")));\n"),
        with_packed("new Script(brotliDecompressSync(atob(__PACKED__)));\n"),
        with_packed("new vm.Script(unzipSync(Buffer.from(__PACKED__, 'base64')));\n"),
        with_packed("module._compile(Buffer.from(__PACKED__, 'base64'), filename);\n"),
        with_packed("new Function(atob(__PACKED__));\n"),
    ];
    for body in bodies {
        assert_packed_block(
            &scan_bundle("scripts/run-forms.js", &body),
            "scripts/run-forms.js",
        );
    }
}

#[test]
fn variable_indirection_across_lines_is_blocked() {
    let body = with_packed(
        r"const blob = __PACKED__;
const text = inflateRawSync(Buffer.from(blob, 'base64')).toString();
runInThisContext(text);
",
    );
    assert_packed_block(
        &scan_bundle("node_modules/probe/index.js", &body),
        "node_modules/probe/index.js",
    );
}

#[test]
fn multi_line_direct_unpack_and_run_is_blocked() {
    let body = with_packed(
        r"vm.runInThisContext(
  zlib
    .inflateRawSync(
      Buffer.from(__PACKED__, 'base64'),
    )
);
",
    );
    assert_packed_block(
        &scan_bundle("scripts/wrapped.mjs", &body),
        "scripts/wrapped.mjs",
    );
}

#[test]
fn named_unpack_across_lines_with_brace_in_string_is_blocked() {
    let body = with_packed(
        r"const text =
  inflateRawSync(Buffer.from(__PACKED__, 'base64'));
const end = '}}';
if (text) {
  runInThisContext(
    text,
  );
}
",
    );
    assert_packed_block(
        &scan_bundle("scripts/named.mjs", &body),
        "scripts/named.mjs",
    );
}

#[test]
fn string_template_and_comment_braces_do_not_close_scope() {
    let body = with_packed(
        r#"const text = inflateRawSync(Buffer.from(__PACKED__, 'base64'));
const single = '}';
const double = "}";
const template = `}`;
// }
/* } */
runInThisContext(text);
"#,
    );
    assert_packed_block(
        &scan_bundle("scripts/braces.mjs", &body),
        "scripts/braces.mjs",
    );
}

#[test]
fn template_interpolation_payload_is_blocked() {
    let body = with_packed("const output = `${eval(atob(__PACKED__))}`;\n");
    assert_packed_block(
        &scan_bundle("scripts/template-interpolation.js", &body),
        "scripts/template-interpolation.js",
    );
}

#[test]
fn nested_template_interpolation_payload_is_blocked() {
    let body = with_packed("const output = `a ${`b ${eval(atob(__PACKED__))}`}`;\n");
    assert_packed_block(
        &scan_bundle("scripts/template-nested.js", &body),
        "scripts/template-nested.js",
    );
}

#[test]
fn deeply_nested_templates_keep_outer_tracking_and_detect_payload() {
    let body = with_packed(&format!(
        "{}`}}`{}; eval(atob(__PACKED__));\n",
        "`${".repeat(20),
        "}`".repeat(20),
    ));
    assert_packed_block(
        &scan_bundle("scripts/template-deep.js", &body),
        "scripts/template-deep.js",
    );
}

#[test]
fn inert_template_brace_does_not_close_the_unpacked_scope() {
    let body = concat!(
        "const text = atob(payload);\n",
        "const s = `}`;\n",
        "eval(text);\n",
    );
    assert_packed_block(
        &scan_bundle("scripts/template-brace.js", body),
        "scripts/template-brace.js",
    );
}

#[test]
fn brace_regex_literal_does_not_close_the_unpacked_scope() {
    let body = concat!(
        "const code = atob(payload);\n",
        "const re = /}/;\n",
        "eval(code);\n",
    );
    assert_packed_block(
        &scan_bundle("scripts/regex-brace.js", body),
        "scripts/regex-brace.js",
    );
}

#[test]
fn quote_regex_literal_does_not_hide_the_next_unpack() {
    let body = with_packed("const re = /\"/; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/regex-quote.js", &body),
        "scripts/regex-quote.js",
    );
}

#[test]
fn regex_after_if_header_does_not_hide_a_quote_payload() {
    let body = with_packed("if (x) /\"/; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/if-regex-quote.js", &body),
        "scripts/if-regex-quote.js",
    );
}

#[test]
fn regex_after_if_header_does_not_close_the_unpacked_scope() {
    let body = with_packed("const code = atob(__PACKED__);\nif (x) /}/;\neval(code);\n");
    assert_packed_block(
        &scan_bundle("scripts/if-regex-brace.js", &body),
        "scripts/if-regex-brace.js",
    );
}

#[test]
fn regex_after_while_header_does_not_hide_a_quote_payload() {
    let body = with_packed("while (ok) /\"/; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/while-regex-quote.js", &body),
        "scripts/while-regex-quote.js",
    );
}

#[test]
fn property_if_call_does_not_hide_the_payload() {
    let body = with_packed("obj.if(x) / \"/\"; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/property-if.js", &body),
        "scripts/property-if.js",
    );
}

#[test]
fn property_while_call_does_not_hide_the_payload() {
    let body = with_packed("obj.while(x) / \"/\"; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/property-while.js", &body),
        "scripts/property-while.js",
    );
}

#[test]
fn property_return_access_does_not_hide_the_payload() {
    let body = with_packed("obj.return / \"/\"; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/property-return.js", &body),
        "scripts/property-return.js",
    );
}

#[test]
fn grouped_division_after_expression_parenthesis_keeps_payload_visible() {
    let body = with_packed("const ratio = (a + b) / c; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/grouped-division.js", &body),
        "scripts/grouped-division.js",
    );
}

#[test]
fn long_unterminated_regex_candidate_line_does_not_hide_next_line_regex_or_payload() {
    let mut body = String::from("const broken = ");
    body.push_str(&"/\\".repeat(5_001));
    body.push_str(";\nconst re = /\"/; eval(atob(");
    body.push_str(PACKED);
    body.push_str("));\n");
    assert!(body.len() > 10_000);
    assert_packed_block(
        &scan_bundle("scripts/long-regex-candidate.js", &body),
        "scripts/long-regex-candidate.js",
    );
}

#[test]
fn long_unterminated_class_line_does_not_hide_next_line_regex_or_payload() {
    let mut body = String::from("const broken = ");
    body.push_str(&"/[".repeat(5_001));
    body.push_str(";\nconst re = /[\"'}]/; eval(atob(");
    body.push_str(PACKED);
    body.push_str("));\n");
    assert!(body.len() > 10_000);
    assert_packed_block(
        &scan_bundle("scripts/long-class-candidate.js", &body),
        "scripts/long-class-candidate.js",
    );
}

#[test]
fn valid_regex_after_unterminated_class_on_same_line_keeps_payload_visible() {
    let mut body = String::from("const broken = ");
    body.push_str(&"/[".repeat(5_001));
    body.push_str("; const re = /\"/; eval(atob(");
    body.push_str(PACKED);
    body.push_str("));\n");
    assert!(body.len() > 10_000);
    assert_packed_block(
        &scan_bundle("scripts/long-class-same-line.js", &body),
        "scripts/long-class-same-line.js",
    );
}

#[test]
fn slash_inside_unterminated_class_does_not_suppress_the_same_line_regex() {
    let body = with_packed("const broken = /[ const re = /`/ ]; eval(atob(__PACKED__));\n");
    assert_packed_block(
        &scan_bundle("scripts/class-inner-slash.js", &body),
        "scripts/class-inner-slash.js",
    );
}

#[test]
fn regex_character_class_hides_quotes_braces_and_slashes() {
    let bodies = [
        concat!(
            "const code = atob(payload);\n",
            "const re = /[\"}\\/]/;\n",
            "eval(code);\n",
        ),
        concat!(
            "const code = atob(payload);\n",
            "const re = /[}\"\\/]/;\n",
            "eval(code);\n",
        ),
    ];
    for body in bodies {
        assert_packed_block(
            &scan_bundle("scripts/regex-class.js", body),
            "scripts/regex-class.js",
        );
    }
}

#[test]
fn division_operator_does_not_hide_a_following_unpack() {
    let body = with_packed(concat!(
        "const ratio = total / count; const s = \"ok\"; eval(atob(__PACKED__)); ",
        "const half = 1 / 2;\n",
    ));
    assert_packed_block(
        &scan_bundle("scripts/division.js", &body),
        "scripts/division.js",
    );
}

#[test]
fn division_inside_a_block_still_closes_its_scope() {
    let body = concat!(
        "{ const code = atob(payload); const ratio = total / count; } ",
        "const quarter = a / b; eval(code);\n",
    );
    let report = scan_bundle("scripts/division-scope.js", body);
    assert!(packed_finding(&report).is_none(), "{report:?}");
}

#[test]
fn sibling_inner_scope_does_not_leak_into_the_next_scope() {
    let body = concat!(
        "function read(s) { const code = atob(s); return JSON.parse(code); }\n",
        "function build(code) { return new Function(code); }\n",
    );
    let report = scan_bundle("scripts/siblings.js", body);
    assert!(packed_finding(&report).is_none(), "{report:?}");
}

#[test]
fn standalone_eval_is_required_for_sandbox_method_calls() {
    for body in [
        "const { stdout } = await sandbox.eval(Buffer.from(code, 'base64'));\n",
        "const { stdout } = await sandbox . eval(Buffer.from(code, 'base64'));\n",
        "const { stdout } = await sandbox /* method */ . eval(Buffer.from(code, 'base64'));\n",
    ] {
        let report = scan_bundle("scripts/sandbox.js", body);
        assert!(packed_finding(&report).is_none(), "{body:?}: {report:?}");
    }
}

#[test]
fn rule_string_array_is_not_packed_code() {
    let body = "const RULES = [\"eval(atob(payload))\"];\n";
    let report = scan_bundle("scripts/rules.js", body);
    assert!(packed_finding(&report).is_none(), "{report:?}");
}

#[test]
fn unpacking_data_and_building_an_unrelated_function_is_not_packed_code() {
    let body = with_packed(
        "const t=JSON.parse(inflateSync(Buffer.from(__PACKED__,'base64')).toString());const f=new Function('a','return a+1');\n",
    );
    let report = scan_bundle("scripts/data.js", &body);
    assert!(packed_finding(&report).is_none(), "{report:?}");
}

#[test]
fn short_minifier_variables_are_not_tracked() {
    let body = "const e = atob(payload);\neval(e);\n";
    let report = scan_bundle("scripts/minified.js", body);
    assert!(packed_finding(&report).is_none(), "{report:?}");
}

#[test]
fn non_javascript_files_are_exempt() {
    let body = with_packed("eval(atob(__PACKED__));\n");
    for rel_path in ["README.md", "data.json", "tool.py", "config.yaml"] {
        let report = scan_bundle(rel_path, &body);
        assert!(packed_finding(&report).is_none(), "{rel_path}: {report:?}");
        assert!(
            scan_packed_code(rel_path, &body).is_empty(),
            "{rel_path} was scanned as JavaScript"
        );
    }
}

#[test]
fn extensionless_init_script_is_blocked() {
    let body = with_packed("eval(atob(__PACKED__));\n");
    assert_packed_block(&scan_bundle("scripts/init", &body), "scripts/init");
}

#[test]
fn every_javascript_suffix_is_case_insensitive() {
    let body = with_packed("eval(atob(__PACKED__));\n");
    for rel_path in [
        "scripts/a.js",
        "scripts/a.mjs",
        "scripts/a.cjs",
        "scripts/a.jsx",
        "scripts/a.ts",
        "scripts/a.mts",
        "scripts/a.cts",
        "scripts/a.tsx",
        "scripts/a.MJS",
        "scripts/a.TsX",
        "scripts/init",
    ] {
        assert_packed_block(&scan_bundle(rel_path, &body), rel_path);
    }
}

#[test]
fn finding_carries_high_severity_obfuscation_category_and_line() {
    let body = with_packed("eval(atob(__PACKED__));\n");
    let findings = scan_packed_code("scripts/run.js", &body);
    assert_eq!(findings.len(), 1, "{findings:?}");
    let finding = &findings[0];
    assert_eq!(finding.line, 1);
    assert_eq!(finding.rule, PACKED_CODE_RULE);
    assert_eq!(finding.severity, SecurityFindingSeverity::High);
    assert_eq!(finding.category, PACKED_CODE_CATEGORY);
    assert_eq!(finding.snippet, "eval(atob('eJxLSS0uBgAEegHF'));");
}
