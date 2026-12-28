//! Ranked fuzzy matching for model catalogs.
//!
//! Matching remains subsequence-based. Ranking evaluates the greedy leftmost
//! alignment and alignments beginning at every occurrence of the query's
//! leading alphanumeric run, keeping the best. A model name the user actually
//! typed therefore wins over an accidental scatter through provider prefixes.

#![forbid(unsafe_code)]

/// Score a complete model-search query against one candidate.
///
/// Space-separated query tokens are ANDed. Dash, underscore, and dot are folded
/// to spaces on both sides. Returns `None` unless every token is a subsequence;
/// an empty query scores zero. Higher scores rank first.
#[must_use]
pub fn fuzzy_model_score(candidate: &str, query: &str) -> Option<f64> {
    let candidate = search_fold(candidate);
    let query = search_fold(query);
    let mut total = 0.0;
    let mut token_count = 0_usize;
    for token in query.split_whitespace() {
        total += token_score(&candidate, token)?;
        token_count = token_count.saturating_add(1);
    }
    (token_count == 0 || total.is_finite()).then_some(total)
}

/// Return candidate indices in descending fuzzy rank, preserving input order
/// when scores tie. Nonmatching candidates are omitted in the same way as an
/// ordinary subsequence filter; only their order changes.
#[must_use]
pub fn rank_model_indices<T: AsRef<str>>(models: &[T], query: &str) -> Vec<usize> {
    let mut ranked = models
        .iter()
        .enumerate()
        .filter_map(|(index, model)| {
            fuzzy_model_score(model.as_ref(), query).map(|score| (index, score))
        })
        .collect::<Vec<_>>();
    ranked.sort_by(|left, right| right.1.total_cmp(&left.1).then(left.0.cmp(&right.0)));
    ranked.into_iter().map(|(index, _score)| index).collect()
}

/// Return matching model labels with the best-ranked labels first.
#[must_use]
pub fn rank_models<'a, T: AsRef<str>>(models: &'a [T], query: &str) -> Vec<&'a str> {
    rank_model_indices(models, query)
        .into_iter()
        .filter_map(|index| models.get(index).map(AsRef::as_ref))
        .collect()
}

fn search_fold(text: &str) -> String {
    text.chars()
        .flat_map(char::to_lowercase)
        .map(|character| {
            if matches!(character, '-' | '_' | '.') {
                ' '
            } else {
                character
            }
        })
        .collect()
}

fn token_score(candidate: &str, token: &str) -> Option<f64> {
    let target = candidate.chars().collect::<Vec<_>>();
    let query = token.chars().collect::<Vec<_>>();
    let greedy = align_from(&target, &query, 0)?;
    let mut best = score_positions(candidate, &target, &greedy);
    let anchor_len = query
        .iter()
        .take_while(|character| character.is_ascii_alphabetic())
        .count();
    let anchor_len = if anchor_len >= 2 {
        anchor_len
    } else {
        query.len()
    };
    let anchor = &query[..anchor_len.min(query.len())];
    let mut start = find_sequence(&target, anchor, 0);
    while let Some(anchor_start) = start {
        let Some(positions) = align_from(&target, &query, anchor_start) else {
            break;
        };
        best = best.max(score_positions(candidate, &target, &positions));
        start = find_sequence(&target, anchor, anchor_start.saturating_add(1));
    }
    Some(best)
}

fn align_from(target: &[char], query: &[char], start: usize) -> Option<Vec<usize>> {
    let mut positions = Vec::with_capacity(query.len());
    let mut search_from = start;
    for character in query {
        let relative = target
            .get(search_from..)?
            .iter()
            .position(|candidate| candidate == character)?;
        let position = search_from + relative;
        positions.push(position);
        search_from = position.saturating_add(1);
    }
    Some(positions)
}

fn find_sequence(target: &[char], needle: &[char], start: usize) -> Option<usize> {
    if needle.is_empty() {
        return Some(start.min(target.len()));
    }
    if start >= target.len() || needle.len() > target.len() {
        return None;
    }
    (start..=target.len().saturating_sub(needle.len()))
        .find(|start| target.get(*start..start.saturating_add(needle.len())) == Some(needle))
}

#[allow(clippy::cast_precision_loss)]
fn score_positions(candidate: &str, target: &[char], positions: &[usize]) -> f64 {
    let mut score = 0.0;
    let mut previous = None;
    let characters = candidate.chars().collect::<Vec<_>>();
    for &position in positions {
        score += 1.0;
        if previous == position.checked_sub(1) {
            score += 5.0;
        } else if let Some(previous) = previous {
            let gap = position.saturating_sub(previous).saturating_sub(1).min(10);
            score -= 0.5 * gap as f64;
        }
        if position == 0 || is_boundary(&characters, position) {
            score += 3.0;
        }
        previous = Some(position);
    }
    let contiguous_prefix = positions.len() > 1
        && positions
            .iter()
            .enumerate()
            .all(|(index, position)| *position == index);
    if contiguous_prefix {
        score += 10.0;
    }
    let last_is_end = positions
        .last()
        .is_some_and(|last| last + 1 == target.len());
    if last_is_end && positions.len() > 1 {
        score += 4.0;
    }
    score - target.len() as f64 * 0.01
}

fn is_boundary(target: &[char], position: usize) -> bool {
    if position == 0 {
        return true;
    }
    let Some(previous) = target.get(position - 1) else {
        return false;
    };
    if previous.is_whitespace() || matches!(previous, '-' | '_' | '.' | '/' | ':') {
        return true;
    }
    let Some(current) = target.get(position) else {
        return false;
    };
    previous.is_lowercase() && current.is_uppercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn named_model_and_versioned_query_outrank_greedy_scatter() {
        let catalog = [
            "qwen/qwen3-coder-plus",
            "cohere/command-a-plus",
            "anthropic/claude-sonnet-5.5",
            "anthropic/claude-opus-5.5",
        ];
        for query in ["opus", "opus55"] {
            assert_eq!(
                rank_models(&catalog, query).first().copied(),
                Some("anthropic/claude-opus-5.5"),
                "{query}"
            );
        }
    }

    #[test]
    fn matching_membership_and_separator_folding_stay_unchanged() {
        let catalog = ["provider/claude-opus-5_5", "provider/gpt-4o"];
        assert_eq!(
            rank_models(&catalog, "OPUS.55"),
            ["provider/claude-opus-5_5"]
        );
        assert_eq!(rank_models(&catalog, "missing"), Vec::<&str>::new());
        assert!(fuzzy_model_score("gpt-4o", "zzz").is_none());
    }

    #[test]
    fn ties_keep_catalog_order_and_empty_query_keeps_every_model() {
        let catalog = ["same", "same", "other"];
        assert_eq!(rank_model_indices(&catalog, "same"), vec![0, 1]);
        assert_eq!(rank_model_indices(&catalog, ""), vec![0, 1, 2]);
    }
}
