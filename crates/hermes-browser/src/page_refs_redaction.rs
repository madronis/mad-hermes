//! Bounded, fail-closed display redaction for browser input source snippets.

#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

const MAX_REDACT_INPUT_BYTES: usize = 256 * 1024;
const MAX_REDACT_DEPTH: usize = 32;
const MAX_WALRUS_SCANS: usize = 256;
const MAX_FOR_SCANS: usize = 1_024;
const MAX_BINDING_SPANS: usize = 4_096;
const REDACTED_SNIPPET: &str = "[REDACTED_BROWSER_INPUT]";
const REDACTED_BUDGET: &str = REDACTED_SNIPPET;

type Span = (usize, usize);

#[derive(Default)]
struct Bindings {
    by_name: BTreeMap<String, BTreeSet<Span>>,
    span_count: usize,
    exceeded: bool,
}

impl Bindings {
    fn get(&self, name: &str) -> Option<&BTreeSet<Span>> {
        self.by_name.get(name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct DisplayMask {
    start: usize,
    end: usize,
    replacement: String,
}

/// Mask values typed by browser helper calls in source shown to a person.
///
/// `fill_input`, `fill_ref`, and `type_text` use the same rules: their typed
/// positional argument, `text=` keyword, starred argument, string concatenation,
/// and literals bound to referenced variable names are replaced with `***`.
/// Selectors and refs remain readable. JavaScript `.value = ...` assignments and
/// `Input.insertText` dictionaries are covered too. F-string interpolation is
/// scanned as code, including nested and same-quote forms. Malformed, excessively
/// nested, or oversized snippets fail closed instead of exposing partial parses.
/// The source used for execution must always be the original input, never this
/// display-only rewrite.
#[must_use]
pub fn redact_browser_input(code: &str) -> String {
    if code.len() > MAX_REDACT_INPUT_BYTES
        || code
            .match_indices(":=")
            .take(MAX_WALRUS_SCANS.saturating_add(1))
            .count()
            > MAX_WALRUS_SCANS
        || code
            .match_indices("for")
            .take(MAX_FOR_SCANS.saturating_add(1))
            .count()
            > MAX_FOR_SCANS
        || !valid_source(code)
    {
        return REDACTED_SNIPPET.to_owned();
    }
    let bindings = name_bindings(code);
    if bindings.exceeded {
        return REDACTED_BUDGET.to_owned();
    }
    let mut masks = Vec::new();
    collect_typing_masks(code, &bindings, &mut masks);
    collect_value_assignment_masks(code, &bindings, &mut masks);
    apply_masks(code, masks)
}

fn apply_masks(code: &str, mut masks: Vec<DisplayMask>) -> String {
    masks.sort_by(|left, right| {
        left.start
            .cmp(&right.start)
            .then_with(|| right.end.cmp(&left.end))
    });
    let mut output = String::with_capacity(code.len());
    let mut position = 0_usize;
    for mask in masks {
        if mask.start < position || mask.start > code.len() || mask.end > code.len() {
            continue;
        }
        output.push_str(code.get(position..mask.start).unwrap_or_default());
        output.push_str(&mask.replacement);
        position = mask.end;
    }
    output.push_str(code.get(position..).unwrap_or_default());
    output
}

fn valid_source(code: &str) -> bool {
    valid_region(code, 0, code.len(), 0)
}

fn valid_region(code: &str, start: usize, end: usize, depth: usize) -> bool {
    if depth > MAX_REDACT_DEPTH {
        return false;
    }
    let mut stack = Vec::new();
    let mut index = start;
    while index < end && index < code.len() {
        if let Some(literal) = string_literal_at(code, index, depth) {
            if !literal.terminated || literal.end > end {
                return false;
            }
            if literal
                .expressions
                .iter()
                .any(|&(open, close)| !valid_region(code, open, close, depth + 1))
            {
                return false;
            }
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            return false;
        };
        if character == '#' {
            index = line_end(code, index);
            continue;
        }
        match character {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' if stack.pop() != Some(character) => return false,
            _ => {}
        }
        if stack.len() > MAX_REDACT_DEPTH {
            return false;
        }
        index = next;
    }
    stack.is_empty()
}

fn collect_typing_masks(code: &str, bindings: &Bindings, masks: &mut Vec<DisplayMask>) {
    collect_typing_masks_in(code, 0, code.len(), 0, bindings, masks);
}

fn collect_typing_masks_in(
    code: &str,
    start: usize,
    end: usize,
    depth: usize,
    bindings: &Bindings,
    masks: &mut Vec<DisplayMask>,
) {
    if depth >= MAX_REDACT_DEPTH {
        mask_all_literals(code, masks);
        return;
    }
    let mut index = start;
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            if literal.fstring {
                for (open, close) in literal.expressions {
                    collect_typing_masks_in(code, open, close, depth + 1, bindings, masks);
                }
            }
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            mask_all_literals(code, masks);
            return;
        };
        if character == '#' {
            index = line_end(code, index).min(end);
            continue;
        }
        if is_identifier_start(character) {
            let identifier_end = identifier_end(code, index).min(end);
            let name = code.get(index..identifier_end).unwrap_or_default();
            let following = next_non_space(code, identifier_end);
            if code.as_bytes().get(following) == Some(&b'(')
                && let Some(close) = matching_delimiter(code, following, b'(', b')')
            {
                if matches!(name, "fill_input" | "fill_ref" | "type_text") {
                    let position = usize::from(name != "type_text");
                    mask_typing_call(code, following, close, position, bindings, masks);
                } else if call_mentions_insert_text(code, following, close) {
                    mask_insert_text_call(code, following, close, bindings, masks);
                }
            }
            index = identifier_end.max(next);
            continue;
        }
        index = next;
    }
}

fn mask_typing_call(
    code: &str,
    open: usize,
    close: usize,
    typed_position: usize,
    bindings: &Bindings,
    masks: &mut Vec<DisplayMask>,
) {
    let arguments = split_top_level(code, open.saturating_add(1), close, b',');
    for (index, (start, end)) in arguments.into_iter().enumerate() {
        let content_start = leading_content_start(code, start, end);
        let trimmed = code.get(content_start..end).unwrap_or_default();
        let keyword = top_level_assignment(code, content_start, end)
            .and_then(|assignment| identifier_before(code, assignment));
        let starred = trimmed.starts_with('*');
        if (index == typed_position && keyword.is_none())
            || keyword.as_deref() == Some("text")
            || starred
        {
            mask_expression(
                code,
                content_start,
                end,
                0,
                bindings,
                masks,
                &mut BTreeSet::new(),
            );
        }
        if trimmed.starts_with("**") {
            mask_dict_text(
                code,
                content_start.saturating_add(2),
                end,
                0,
                bindings,
                masks,
                &mut BTreeSet::new(),
            );
        }
    }
}

fn leading_content_start(code: &str, start: usize, end: usize) -> usize {
    let mut index = start;
    while index < end {
        index = next_non_space(code, index).min(end);
        if code.as_bytes().get(index) != Some(&b'#') {
            break;
        }
        index = line_end(code, index).min(end);
    }
    index
}

fn call_mentions_insert_text(code: &str, open: usize, close: usize) -> bool {
    code.get(open..close)
        .is_some_and(|arguments| arguments.contains("insertText"))
}

fn mask_insert_text_call(
    code: &str,
    open: usize,
    close: usize,
    bindings: &Bindings,
    masks: &mut Vec<DisplayMask>,
) {
    for (start, end) in split_top_level(code, open.saturating_add(1), close, b',') {
        let is_method_selector = code
            .get(start..end)
            .is_some_and(|argument| is_quoted_text(argument, "Input.insertText"));
        let assignment = top_level_assignment(code, start, end);
        let keyword = assignment.and_then(|position| identifier_before(code, position));
        if keyword.as_deref() == Some("text") {
            let value_start = assignment.unwrap_or(start).saturating_add(1);
            mask_expression(
                code,
                value_start,
                end,
                0,
                bindings,
                masks,
                &mut BTreeSet::new(),
            );
        } else if !is_method_selector {
            mask_dict_text(code, start, end, 0, bindings, masks, &mut BTreeSet::new());
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn mask_dict_text(
    code: &str,
    start: usize,
    end: usize,
    depth: usize,
    bindings: &Bindings,
    masks: &mut Vec<DisplayMask>,
    visited: &mut BTreeSet<String>,
) {
    if depth >= MAX_REDACT_DEPTH {
        mask_all_literals(code, masks);
        return;
    }
    let Some(raw) = code.get(start..end) else {
        mask_all_literals(code, masks);
        return;
    };
    let trimmed = raw.trim();
    if is_plain_identifier(trimmed) {
        if visited.insert(trimmed.to_owned())
            && let Some(ranges) = bindings.get(trimmed)
        {
            for &(bound_start, bound_end) in ranges {
                mask_dict_text(
                    code,
                    bound_start,
                    bound_end,
                    depth + 1,
                    bindings,
                    masks,
                    visited,
                );
            }
        }
        return;
    }
    let (open, trimmed_end) = trim_range(code, start, end);
    let single_dict = code.as_bytes().get(open) == Some(&b'{')
        && matching_delimiter(code, open, b'{', b'}')
            .is_some_and(|close| close.saturating_add(1) == trimmed_end);
    if !single_dict {
        mask_expression(
            code,
            start,
            end,
            depth + 1,
            bindings,
            masks,
            &mut BTreeSet::new(),
        );
        return;
    }
    let Some(close) = matching_delimiter(code, open, b'{', b'}') else {
        mask_all_literals(code, masks);
        return;
    };
    for (entry_start, entry_end) in split_top_level(code, open.saturating_add(1), close, b',') {
        let Some(colon) = top_level_colon(code, entry_start, entry_end) else {
            if code
                .get(entry_start..entry_end)
                .is_some_and(|entry| entry.trim_start().starts_with("**"))
            {
                let value_start = code
                    .get(entry_start..entry_end)
                    .and_then(|entry| entry.find("**"))
                    .map_or(entry_start, |offset| entry_start.saturating_add(offset + 2));
                mask_dict_text(
                    code,
                    value_start,
                    entry_end,
                    depth + 1,
                    bindings,
                    masks,
                    visited,
                );
            }
            continue;
        };
        let key = code.get(entry_start..colon).map_or_default(str::trim);
        if key == "text" || is_quoted_text(key, "text") {
            mask_expression(
                code,
                colon.saturating_add(1),
                entry_end,
                depth + 1,
                bindings,
                masks,
                &mut BTreeSet::new(),
            );
        }
    }
}

fn is_quoted_text(input: &str, expected: &str) -> bool {
    let input = input.trim();
    let prefix_stripped = input
        .trim_start_matches(['f', 'F', 'r', 'R', 'b', 'B', 'u', 'U'])
        .trim_start_matches(['f', 'F', 'r', 'R', 'b', 'B', 'u', 'U']);
    ["'''", "\"\"\"", "'", "\"", "`"].into_iter().any(|quote| {
        prefix_stripped
            .strip_prefix(quote)
            .and_then(|value| value.strip_suffix(quote))
            == Some(expected)
    })
}

#[allow(clippy::too_many_arguments)]
fn mask_expression(
    code: &str,
    start: usize,
    end: usize,
    depth: usize,
    bindings: &Bindings,
    masks: &mut Vec<DisplayMask>,
    visited: &mut BTreeSet<String>,
) {
    if depth >= MAX_REDACT_DEPTH {
        mask_all_literals(code, masks);
        return;
    }
    let mut index = start;
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            let literal_end = literal.end;
            let fstring = literal.fstring;
            if literal.start < end {
                masks.push(DisplayMask {
                    start: literal.start,
                    end: literal_end.min(end),
                    replacement: literal.replacement,
                });
            }
            if fstring {
                for (open, close) in literal.expressions {
                    mask_expression(code, open, close, depth + 1, bindings, masks, visited);
                }
            }
            index = literal_end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            mask_all_literals(code, masks);
            return;
        };
        if character == '#' {
            index = line_end(code, index).min(end);
            continue;
        }
        if is_identifier_start(character) {
            let identifier_end = identifier_end(code, index).min(end);
            let name = code.get(index..identifier_end).unwrap_or_default();
            if visited.insert(name.to_owned())
                && let Some(ranges) = bindings.get(name)
            {
                for &(bound_start, bound_end) in ranges {
                    mask_expression(
                        code,
                        bound_start,
                        bound_end,
                        depth + 1,
                        bindings,
                        masks,
                        visited,
                    );
                }
            }
            index = identifier_end.max(next);
            continue;
        }
        index = next;
    }
}

fn mask_all_literals(code: &str, masks: &mut Vec<DisplayMask>) {
    let mut index = 0_usize;
    while index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            masks.push(DisplayMask {
                start: literal.start,
                end: literal.end,
                replacement: literal.replacement,
            });
            index = literal.end.max(advance(code, index));
        } else {
            index = advance(code, index);
        }
    }
}

fn collect_value_assignment_masks(code: &str, bindings: &Bindings, masks: &mut Vec<DisplayMask>) {
    let mut search = 0_usize;
    while let Some(found) = code.get(search..).and_then(|rest| rest.find(".value")) {
        let start = search.saturating_add(found).saturating_add(".value".len());
        let assignment = next_non_space(code, start);
        if code.as_bytes().get(assignment) != Some(&b'=')
            || code.as_bytes().get(assignment.saturating_add(1)) == Some(&b'=')
        {
            search = start;
            continue;
        }
        let value_start = next_non_space(code, assignment.saturating_add(1));
        let end = statement_end(code, value_start);
        mask_expression(
            code,
            value_start,
            end,
            0,
            bindings,
            masks,
            &mut BTreeSet::new(),
        );
        search = end.max(start);
        if search >= code.len() {
            break;
        }
    }
}

fn name_bindings(code: &str) -> Bindings {
    let mut bindings = Bindings::default();
    collect_statement_bindings(code, &mut bindings);
    if !bindings.exceeded {
        collect_walrus_bindings(code, 0, code.len(), 0, &mut bindings);
    }
    if !bindings.exceeded {
        collect_for_bindings(code, 0, code.len(), 0, &mut bindings);
    }
    if !bindings.exceeded {
        collect_function_parameter_bindings(code, &mut bindings);
    }
    bindings
}

fn collect_statement_bindings(code: &str, bindings: &mut Bindings) {
    let mut statement_start = 0_usize;
    let mut index = 0_usize;
    let mut stack = Vec::new();
    while index < code.len() && !bindings.exceeded {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            return;
        };
        match character {
            '#' => index = line_end(code, index),
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' => {
                stack.pop();
            }
            '\r' | '\n' | ';' if stack.is_empty() => {
                bind_statement(code, statement_start, index, bindings);
                statement_start = next;
            }
            _ => {}
        }
        if character != '#' {
            index = next;
        }
    }
    if !bindings.exceeded {
        bind_statement(code, statement_start, code.len(), bindings);
    }
}

fn bind_statement(code: &str, start: usize, end: usize, bindings: &mut Bindings) {
    let start = leading_content_start(code, start, end);
    let (start, end) = trim_range(code, start, end);
    if start >= end {
        return;
    }
    let statement = code.get(start..end).unwrap_or_default();
    if statement.starts_with("def ") || statement.starts_with("async def ") {
        return;
    }
    if statement.starts_with("with ") || statement.starts_with("async with ") {
        bind_with_statement(code, start, end, bindings);
    }
    let assignment_start = compound_body_start(code, start, end).unwrap_or(start);
    let assignments = assignment_chain(code, assignment_start, end);
    let Some(&first) = assignments.first() else {
        return;
    };
    if assignments.len() == 1 {
        let (target_start, target_end) = assignment_target(code, assignment_start, first);
        bind_target_value(code, target_start, target_end, first + 1, end, bindings);
        return;
    }
    let value_start = assignments.last().copied().unwrap_or(first) + 1;
    let mut target_start = assignment_start;
    for assignment in assignments {
        let (lhs_start, target_end) = assignment_target(code, target_start, assignment);
        for target in target_names(code, lhs_start, target_end) {
            insert_binding(bindings, &target.name, value_start, end);
            if bindings.exceeded {
                return;
            }
        }
        target_start = assignment.saturating_add(1);
    }
}

fn compound_body_start(code: &str, start: usize, end: usize) -> Option<usize> {
    let statement = code.get(start..end).unwrap_or_default();
    let compound = ["if ", "for ", "elif ", "with ", "async for ", "async with "]
        .into_iter()
        .any(|prefix| statement.starts_with(prefix))
        || statement.starts_with("try:")
        || statement.starts_with("else:");
    if compound {
        top_level_colon(code, start, end).map(|colon| colon.saturating_add(1))
    } else {
        None
    }
}

fn assignment_chain(code: &str, start: usize, end: usize) -> Vec<usize> {
    let mut output = Vec::new();
    let mut index = start;
    while index < end {
        if let Some(found) = top_level_assignment(code, index, end) {
            output.push(found);
            index = found.saturating_add(1);
        } else {
            break;
        }
    }
    output
}

fn assignment_target(code: &str, start: usize, assignment: usize) -> Span {
    let (start, mut end) = trim_range(code, start, assignment);
    while let Some(character) = code.get(..end).and_then(|prefix| prefix.chars().last())
        && matches!(
            character,
            '+' | '-' | '*' | '/' | '%' | '@' | '&' | '|' | '^' | '<' | '>'
        )
    {
        end = end.saturating_sub(character.len_utf8());
    }
    trim_range(code, start, end)
}

fn bind_with_statement(code: &str, start: usize, end: usize, bindings: &mut Bindings) {
    let statement = code.get(start..end).unwrap_or_default();
    let context_start = if statement.starts_with("async with ") {
        start + "async with ".len()
    } else {
        start + "with ".len()
    };
    let Some(as_position) = find_keyword(code, context_start, end, "as") else {
        return;
    };
    let target_start = as_position + 2;
    let target_end = top_level_colon(code, target_start, end).unwrap_or(end);
    let value_end = as_position;
    bind_target_value(
        code,
        target_start,
        target_end,
        context_start,
        value_end,
        bindings,
    );
}

fn bind_target_value(
    code: &str,
    target_start: usize,
    target_end: usize,
    value_start: usize,
    value_end: usize,
    bindings: &mut Bindings,
) {
    let targets = target_names(code, target_start, target_end);
    if targets.is_empty() {
        return;
    }
    let values = expression_items(code, value_start, value_end);
    if targets.len() == 1 && values.len() == 1 {
        insert_binding(bindings, &targets[0].name, values[0].0, values[0].1);
        return;
    }
    let paired = targets.len() == values.len() && targets.iter().all(|target| !target.starred);
    if paired {
        for (target, value) in targets.iter().zip(values) {
            insert_binding(bindings, &target.name, value.0, value.1);
            if bindings.exceeded {
                return;
            }
        }
    } else {
        for target in &targets {
            insert_binding(bindings, &target.name, value_start, value_end);
            if bindings.exceeded {
                return;
            }
        }
    }
}

#[derive(Debug)]
struct Target {
    name: String,
    starred: bool,
}

fn target_names(code: &str, start: usize, end: usize) -> Vec<Target> {
    let (start, end) = strip_outer_group(code, start, end);
    let mut targets = Vec::new();
    for (item_start, item_end) in split_top_level(code, start, end, b',') {
        let (mut item_start, item_end) = trim_range(code, item_start, item_end);
        item_start = declaration_target_start(code, item_start, item_end);
        if item_start >= item_end {
            continue;
        }
        let starred = code.as_bytes().get(item_start) == Some(&b'*');
        if starred {
            item_start = item_start.saturating_add(1);
        }
        let grouped = strip_outer_group(code, item_start, item_end);
        if grouped != (item_start, item_end) {
            let mut nested = target_names(code, grouped.0, grouped.1);
            if starred {
                for target in &mut nested {
                    target.starred = true;
                }
            }
            targets.extend(nested);
            continue;
        }
        let name_end = top_level_colon(code, item_start, item_end).unwrap_or(item_end);
        let name = code.get(item_start..name_end).map_or_default(str::trim);
        if is_plain_identifier(name) {
            targets.push(Target {
                name: name.to_owned(),
                starred,
            });
        }
    }
    targets
}

fn declaration_target_start(code: &str, start: usize, end: usize) -> usize {
    let start = leading_content_start(code, start, end);
    let statement = code.get(start..end).unwrap_or_default();
    for keyword in ["const", "let", "var"] {
        if statement
            .strip_prefix(keyword)
            .and_then(|rest| rest.chars().next())
            .is_some_and(char::is_whitespace)
        {
            return next_non_space(code, start.saturating_add(keyword.len())).min(end);
        }
    }
    start
}

fn expression_items(code: &str, start: usize, end: usize) -> Vec<Span> {
    let (start, end) = strip_outer_group(code, start, end);
    split_top_level(code, start, end, b',')
        .into_iter()
        .map(|(start, end)| trim_range(code, start, end))
        .filter(|(start, end)| start < end)
        .collect()
}

fn strip_outer_group(code: &str, start: usize, end: usize) -> Span {
    let (start, end) = trim_range(code, start, end);
    let Some(open) = code
        .get(start..end)
        .and_then(|value| value.as_bytes().first())
    else {
        return (start, end);
    };
    let closing = match open {
        b'(' => b')',
        b'[' => b']',
        _ => return (start, end),
    };
    let Some(close) = matching_delimiter(code, start, *open, closing) else {
        return (start, end);
    };
    if close + 1 == end {
        trim_range(code, start + 1, close)
    } else {
        (start, end)
    }
}

fn insert_binding(bindings: &mut Bindings, name: &str, start: usize, end: usize) {
    if bindings.exceeded || start >= end || !is_plain_identifier(name) {
        return;
    }
    let span = (start, end);
    if bindings
        .by_name
        .get(name)
        .is_some_and(|spans| spans.contains(&span))
    {
        return;
    }
    if bindings.span_count >= MAX_BINDING_SPANS {
        bindings.exceeded = true;
        return;
    }
    if bindings
        .by_name
        .entry(name.to_owned())
        .or_default()
        .insert(span)
    {
        bindings.span_count = bindings.span_count.saturating_add(1);
    }
}

fn collect_walrus_bindings(
    code: &str,
    start: usize,
    end: usize,
    depth: usize,
    bindings: &mut Bindings,
) {
    if depth >= MAX_REDACT_DEPTH {
        bindings.exceeded = true;
        return;
    }
    let mut index = start;
    while index < end && index < code.len() && !bindings.exceeded {
        if let Some(literal) = string_literal(code, index) {
            for (open, close) in literal.expressions {
                collect_walrus_bindings(code, open, close, depth + 1, bindings);
            }
            index = literal.end.max(advance(code, index));
            continue;
        }
        if code.as_bytes().get(index..index.saturating_add(2)) == Some(b":=")
            && let Some(name) = identifier_before(code, index)
        {
            let value_end = expression_end(code, index + 2);
            insert_binding(bindings, &name, index + 2, value_end);
        }
        index = advance(code, index);
    }
}

fn collect_for_bindings(
    code: &str,
    start: usize,
    end: usize,
    depth: usize,
    bindings: &mut Bindings,
) {
    if depth >= MAX_REDACT_DEPTH {
        bindings.exceeded = true;
        return;
    }
    let mut index = start;
    while index < end && index < code.len() && !bindings.exceeded {
        if let Some(literal) = string_literal(code, index) {
            for (open, close) in literal.expressions {
                collect_for_bindings(code, open, close, depth + 1, bindings);
            }
            index = literal.end.max(advance(code, index));
            continue;
        }
        if let Some(name_end) = identifier_at(code, index, "for") {
            let target_start = name_end;
            if let Some(in_position) = find_keyword(code, target_start, end, "in") {
                let value_start = in_position + 2;
                let value_end = for_value_end(code, value_start, end);
                bind_target_value(
                    code,
                    target_start,
                    in_position,
                    value_start,
                    value_end,
                    bindings,
                );
            }
            index = name_end;
            continue;
        }
        if code.as_bytes().get(index) == Some(&b'#') {
            index = line_end(code, index);
        } else {
            index = advance(code, index);
        }
    }
}

fn find_keyword(code: &str, start: usize, end: usize, keyword: &str) -> Option<usize> {
    let mut index = start;
    let mut stack = Vec::new();
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let (character, next) = character_at(code, index)?;
        if matches!(character, '\r' | '\n') && stack.is_empty() {
            return None;
        }
        if stack.is_empty()
            && let Some(keyword_end) = identifier_at(code, index, keyword)
        {
            return Some(keyword_end - keyword.len());
        }
        if keyword == "in" && stack.is_empty() && identifier_at(code, index, "for").is_some() {
            return None;
        }
        match character {
            '#' => return None,
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' => {
                stack.pop()?;
            }
            _ => {}
        }
        index = next;
    }
    None
}

fn for_value_end(code: &str, start: usize, end: usize) -> usize {
    let mut index = start;
    let mut stack = Vec::new();
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            return index;
        };
        if stack.is_empty() {
            if matches!(character, ':' | '\r' | '\n' | ';') {
                return index;
            }
            if identifier_at(code, index, "if").is_some()
                || identifier_at(code, index, "for").is_some()
            {
                return index;
            }
        }
        match character {
            '#' => return index,
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' if stack.pop().is_none() => return index,
            _ => {}
        }
        index = next;
    }
    end.min(code.len())
}

fn identifier_at(code: &str, start: usize, expected: &str) -> Option<usize> {
    let (character, _) = character_at(code, start)?;
    if !is_identifier_start(character) {
        return None;
    }
    let end = identifier_end(code, start);
    (code.get(start..end) == Some(expected)).then_some(end)
}

#[derive(Debug)]
struct FunctionParameter {
    name: String,
    default: Option<Span>,
}

fn collect_function_parameter_bindings(code: &str, bindings: &mut Bindings) {
    let definitions = function_definitions(code);
    if !definitions.is_empty() {
        collect_function_calls(code, 0, code.len(), 0, &definitions, bindings);
    }
}

fn collect_function_calls(
    code: &str,
    start: usize,
    end: usize,
    depth: usize,
    definitions: &BTreeMap<String, Vec<FunctionParameter>>,
    bindings: &mut Bindings,
) {
    if depth >= MAX_REDACT_DEPTH {
        bindings.exceeded = true;
        return;
    }
    let mut index = start;
    while index < end && index < code.len() && !bindings.exceeded {
        if let Some(literal) = string_literal(code, index) {
            if literal.fstring {
                for (open, close) in literal.expressions {
                    collect_function_calls(code, open, close, depth + 1, definitions, bindings);
                }
            }
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            bindings.exceeded = true;
            return;
        };
        if character == '#' {
            index = line_end(code, index).min(end);
            continue;
        }
        if !is_identifier_start(character) {
            index = next;
            continue;
        }
        let name_end = identifier_end(code, index).min(end);
        let name = code.get(index..name_end).unwrap_or_default();
        let open = next_non_space(code, name_end);
        if let Some(parameters) = definitions.get(name)
            && code.as_bytes().get(open) == Some(&b'(')
            && let Some(close) = matching_delimiter(code, open, b'(', b')')
        {
            bind_function_arguments(code, open, close, parameters, bindings);
        }
        index = name_end.max(next);
    }
}

fn function_definitions(code: &str) -> BTreeMap<String, Vec<FunctionParameter>> {
    let mut definitions = BTreeMap::new();
    let mut index = 0_usize;
    while index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        if code.as_bytes().get(index) == Some(&b'#') {
            index = line_end(code, index);
            continue;
        }
        if let Some(def_end) = identifier_at(code, index, "def") {
            let name_start = next_non_space(code, def_end);
            let name_end = identifier_end(code, name_start);
            let name = code.get(name_start..name_end).unwrap_or_default();
            let open = next_non_space(code, name_end);
            if is_plain_identifier(name)
                && code.as_bytes().get(open) == Some(&b'(')
                && let Some(close) = matching_delimiter(code, open, b'(', b')')
            {
                let parameters = split_top_level(code, open + 1, close, b',')
                    .into_iter()
                    .filter_map(|(start, end)| function_parameter(code, start, end))
                    .collect();
                definitions.insert(name.to_owned(), parameters);
            }
        }
        index = advance(code, index);
    }
    definitions
}

fn function_parameter(code: &str, start: usize, end: usize) -> Option<FunctionParameter> {
    let start = leading_content_start(code, start, end);
    let (start, end) = trim_range(code, start, end);
    let assignment = top_level_assignment(code, start, end).unwrap_or(end);
    let colon = top_level_colon(code, start, assignment).unwrap_or(assignment);
    let name = code.get(start..colon).map_or_default(str::trim);
    let name = name.trim_start_matches(['*', '/']);
    is_plain_identifier(name).then(|| FunctionParameter {
        name: name.to_owned(),
        default: (assignment < end).then_some((assignment.saturating_add(1), end)),
    })
}

fn bind_function_arguments(
    code: &str,
    open: usize,
    close: usize,
    parameters: &[FunctionParameter],
    bindings: &mut Bindings,
) {
    for parameter in parameters {
        if let Some((start, end)) = parameter.default {
            insert_binding(bindings, &parameter.name, start, end);
            if bindings.exceeded {
                return;
            }
        }
    }
    for (start, end) in split_top_level(code, open + 1, close, b',') {
        if trim_range(code, start, end).0 >= trim_range(code, start, end).1 {
            continue;
        }
        let assignment = top_level_assignment(code, start, end);
        let value_start = assignment.map_or(start, |position| position + 1);
        for parameter in parameters {
            insert_binding(bindings, &parameter.name, value_start, end);
            if bindings.exceeded {
                return;
            }
        }
    }
}

fn expression_end(code: &str, start: usize) -> usize {
    bounded_expression_end(code, start, true)
}

fn statement_end(code: &str, start: usize) -> usize {
    bounded_expression_end(code, start, false)
}

fn bounded_expression_end(code: &str, start: usize, stop_at_comma: bool) -> usize {
    let mut index = start;
    let mut stack = Vec::new();
    while index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            return index;
        };
        if character == '#' && stack.is_empty() {
            return index;
        }
        match character {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' => {
                if stack.pop().is_none() {
                    return index;
                }
            }
            '\r' | '\n' | ';' if stack.is_empty() => return index,
            ',' if stack.is_empty() && stop_at_comma => return index,
            _ => {}
        }
        index = next;
    }
    code.len()
}

fn split_top_level(code: &str, start: usize, end: usize, separator: u8) -> Vec<Span> {
    let mut output = Vec::new();
    let mut stack = Vec::new();
    let mut part = start;
    let mut index = start;
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let Some((character, next)) = character_at(code, index) else {
            break;
        };
        if character == '#' {
            index = line_end(code, index).min(end);
            continue;
        }
        match character {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' => {
                stack.pop();
            }
            _ => {}
        }
        if character == char::from(separator) && stack.is_empty() {
            output.push((part, index));
            part = next;
        }
        index = next;
    }
    output.push((part, end.min(code.len())));
    output
}

fn top_level_assignment(code: &str, start: usize, end: usize) -> Option<usize> {
    let mut stack = Vec::new();
    let mut index = start;
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let (character, next) = character_at(code, index)?;
        if character == '#' {
            index = line_end(code, index).min(end);
            continue;
        }
        match character {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' => {
                stack.pop();
            }
            '=' if stack.is_empty() && is_assignment_equal(code, index, next) => {
                return Some(index);
            }
            _ => {}
        }
        index = next;
    }
    None
}

fn is_assignment_equal(code: &str, index: usize, after: usize) -> bool {
    if code.as_bytes().get(after) == Some(&b'=') {
        return false;
    }
    let Some(prefix) = code.get(..index) else {
        return false;
    };
    let mut preceding = prefix.chars().rev();
    let Some(previous) = preceding.next() else {
        return true;
    };
    if matches!(previous, '=' | '!' | ':') {
        return false;
    }
    if matches!(previous, '<' | '>') {
        return preceding.next() == Some(previous);
    }
    true
}

fn top_level_colon(code: &str, start: usize, end: usize) -> Option<usize> {
    let mut stack = Vec::new();
    let mut index = start;
    while index < end && index < code.len() {
        if let Some(literal) = string_literal(code, index) {
            index = literal.end.max(advance(code, index));
            continue;
        }
        let (character, next) = character_at(code, index)?;
        if character == '#' {
            index = line_end(code, index).min(end);
            continue;
        }
        match character {
            '(' => stack.push(')'),
            '[' => stack.push(']'),
            '{' => stack.push('}'),
            ')' | ']' | '}' => {
                stack.pop();
            }
            ':' if stack.is_empty() => return Some(index),
            _ => {}
        }
        index = next;
    }
    None
}

fn identifier_before(code: &str, end: usize) -> Option<String> {
    let prefix = code.get(..end)?;
    let mut finish = end;
    for (index, character) in prefix.char_indices().rev() {
        if character.is_whitespace() {
            finish = index;
        } else {
            break;
        }
    }
    let mut start = finish;
    for (index, character) in code.get(..finish)?.char_indices().rev() {
        if is_identifier_part(character) {
            start = index;
        } else {
            break;
        }
    }
    if start == finish {
        return None;
    }
    code.get(start..finish).map(str::to_owned)
}

fn trim_range(code: &str, start: usize, end: usize) -> Span {
    let Some(raw) = code.get(start..end) else {
        return (start, end);
    };
    let trimmed_start = raw.trim_start();
    let actual_start = start.saturating_add(raw.len().saturating_sub(trimmed_start.len()));
    let trimmed = trimmed_start.trim_end();
    let actual_end = actual_start.saturating_add(trimmed.len());
    (actual_start, actual_end)
}

fn next_non_space(code: &str, mut index: usize) -> usize {
    while code
        .as_bytes()
        .get(index)
        .is_some_and(u8::is_ascii_whitespace)
    {
        index = index.saturating_add(1);
    }
    index
}

fn line_end(code: &str, start: usize) -> usize {
    code.get(start..)
        .and_then(|rest| rest.find(['\r', '\n']))
        .map_or(code.len(), |offset| start.saturating_add(offset))
}

fn matching_delimiter(code: &str, open: usize, opening: u8, closing: u8) -> Option<usize> {
    matching_delimiter_at(code, open, opening, closing, 0)
}

fn matching_delimiter_at(
    code: &str,
    open: usize,
    opening: u8,
    closing: u8,
    depth: usize,
) -> Option<usize> {
    if depth > MAX_REDACT_DEPTH {
        return None;
    }
    let mut nesting = 0_usize;
    let mut index = open;
    while index < code.len() {
        if let Some(literal) = string_literal_at(code, index, depth) {
            if !literal.terminated {
                return None;
            }
            index = literal.end.max(advance(code, index));
            continue;
        }
        let (character, next) = character_at(code, index)?;
        if character == '#' {
            index = line_end(code, index);
            continue;
        }
        if character == char::from(opening) {
            nesting = nesting.saturating_add(1);
            if nesting > MAX_REDACT_DEPTH {
                return None;
            }
        } else if character == char::from(closing) {
            nesting = nesting.checked_sub(1)?;
            if nesting == 0 {
                return Some(index);
            }
        }
        index = next;
    }
    None
}

fn character_at(code: &str, index: usize) -> Option<(char, usize)> {
    let character = code.get(index..)?.char_indices().next()?.1;
    Some((character, index.saturating_add(character.len_utf8())))
}

fn advance(code: &str, index: usize) -> usize {
    character_at(code, index).map_or(index.saturating_add(1), |(_, next)| next)
}

fn is_identifier_start(character: char) -> bool {
    character.is_alphabetic() || character == '_'
}

fn is_identifier_part(character: char) -> bool {
    character.is_alphanumeric() || character == '_'
}

fn identifier_end(code: &str, start: usize) -> usize {
    let Some(raw) = code.get(start..) else {
        return start;
    };
    for (offset, character) in raw.char_indices() {
        if !is_identifier_part(character) {
            return start.saturating_add(offset);
        }
    }
    code.len()
}

fn is_plain_identifier(input: &str) -> bool {
    let mut characters = input.chars();
    characters.next().is_some_and(is_identifier_start) && characters.all(is_identifier_part)
}

#[derive(Debug)]
struct ParsedLiteral {
    start: usize,
    end: usize,
    replacement: String,
    terminated: bool,
    fstring: bool,
    expressions: Vec<Span>,
}

fn string_literal(code: &str, start: usize) -> Option<ParsedLiteral> {
    string_literal_at(code, start, 0)
}

struct LiteralStart {
    prefix: String,
    quote: &'static str,
    quote_start: usize,
}

fn literal_start(code: &str, start: usize) -> Option<LiteralStart> {
    let bytes = code.as_bytes();
    let first = *bytes.get(start)?;
    if !matches!(
        first,
        b'\'' | b'"' | b'`' | b'\\' | b'f' | b'F' | b'r' | b'R' | b'b' | b'B' | b'u' | b'U'
    ) {
        return None;
    }
    let mut quote_start = start;
    if matches!(first, b'f' | b'F' | b'r' | b'R' | b'b' | b'B' | b'u' | b'U') {
        let mut prefixes = 0_usize;
        while prefixes < 2
            && matches!(
                bytes.get(quote_start),
                Some(b'f' | b'F' | b'r' | b'R' | b'b' | b'B' | b'u' | b'U')
            )
        {
            prefixes = prefixes.saturating_add(1);
            quote_start = quote_start.saturating_add(1);
        }
    }
    let prefix = code.get(start..quote_start)?.to_owned();
    let tail = code.get(quote_start..)?;
    let quote = if tail.starts_with("\\'") {
        "\\'"
    } else if tail.starts_with("\\\"") {
        "\\\""
    } else if tail.starts_with("\\`") {
        "\\`"
    } else if tail.starts_with("'''") {
        "'''"
    } else if tail.starts_with("\"\"\"") {
        "\"\"\""
    } else {
        match bytes.get(quote_start) {
            Some(b'\'') => "'",
            Some(b'"') => "\"",
            Some(b'`') => "`",
            _ => return None,
        }
    };
    Some(LiteralStart {
        prefix,
        quote,
        quote_start,
    })
}

fn string_literal_at(code: &str, start: usize, depth: usize) -> Option<ParsedLiteral> {
    let LiteralStart {
        prefix,
        quote,
        quote_start,
    } = literal_start(code, start)?;
    let fstring = prefix.bytes().any(|byte| matches!(byte, b'f' | b'F'))
        && matches!(quote, "'" | "\"" | "'''" | "\"\"\"");
    let replacement = format!("{prefix}{quote}***{quote}");
    let quote_length = quote.len();
    let multiline = quote_length == 3;
    if depth > MAX_REDACT_DEPTH {
        return Some(parsed_literal(
            start,
            code.len(),
            replacement,
            false,
            fstring,
            Vec::new(),
        ));
    }
    let mut index = quote_start.saturating_add(quote_length);
    let mut expressions = Vec::new();
    while index < code.len() {
        if code.get(index..)?.starts_with(quote) {
            let end = index.saturating_add(quote_length);
            return Some(parsed_literal(
                start,
                end,
                replacement,
                true,
                fstring,
                expressions,
            ));
        }
        let (character, next) = character_at(code, index)?;
        if matches!(character, '\r' | '\n') && !multiline {
            return Some(parsed_literal(
                start,
                index,
                replacement,
                false,
                fstring,
                expressions,
            ));
        }
        if character == '\\' {
            index = character_at(code, next).map_or(next, |(_, after)| after);
            continue;
        }
        if fstring && character == '{' {
            if character_at(code, next).is_some_and(|(next_character, _)| next_character == '{') {
                index = character_at(code, next).map_or(next, |(_, after)| after);
                continue;
            }
            let Some(close) = matching_delimiter_at(code, index, b'{', b'}', depth + 1) else {
                return Some(parsed_literal(
                    start,
                    code.len(),
                    replacement,
                    false,
                    fstring,
                    expressions,
                ));
            };
            expressions.push((index.saturating_add(1), close));
            index = close.saturating_add(1);
            continue;
        }
        index = next;
    }
    Some(parsed_literal(
        start,
        code.len(),
        replacement,
        false,
        fstring,
        expressions,
    ))
}

fn parsed_literal(
    start: usize,
    end: usize,
    replacement: String,
    terminated: bool,
    fstring: bool,
    expressions: Vec<Span>,
) -> ParsedLiteral {
    ParsedLiteral {
        start,
        end,
        replacement,
        terminated,
        fstring,
        expressions,
    }
}
