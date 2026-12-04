//! Text cleaning, similarity and line voting from `hardsub_ocr.py`.

use std::collections::BTreeSet;
use std::sync::LazyLock;

use crate::similarity;
use regex::Regex;

pub const SIMILAR_RATIO: f64 = 0.85;
pub const LOOSE_RATIO: f64 = 0.6;
pub const LINE_RATIO: f64 = 0.7;

static JUNK_BRACKET: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r"[（(\[【][^）)\]】]*[|\d][^）)\]】]*[）)\]】]"));
static WHITESPACE: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"\s+"));
static LEADING_CAPS: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r"^(?:[A-Z]{2,}(?:\s+[A-Z]{2,}){0,2})\s+([A-Z][a-z])"));
static ASCII_LETTERS: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[A-Za-z]"));
static DIGIT: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"\d"));
static TAIL_FRAGMENT: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r"(\w+)?([.!?])\s+[a-z]{1,5}$"));
static DIALOGUE_WORD: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[A-Za-z']+"));
static TERMINAL_ANY: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[.!?…]"));
pub(crate) static TERMINAL_END: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r#"[.!?…]["')\]]?$"#));
pub(crate) static WORD_RUN: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[A-Za-z]+"));
static CODE_DIGITS: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"^\d{3,}$"));

const ABBREVIATIONS: &[&str] = &["mr", "mrs", "ms", "dr", "st", "jr", "sr", "vs", "mt", "no"];
const TRIM_TOKENS: &str = ".,:;!?\"'()[]";

pub(crate) fn casefold(text: &str) -> String {
    caseless::default_case_fold_str(text)
}

/// Single-line OCR denoise: junk brackets, leading all-caps fragments,
/// echoed one-letter readings, and lowercase tail fragments.
pub fn clean_line(text: &str) -> String {
    let collapsed = WHITESPACE.replace_all(text, " ");
    let mut text = JUNK_BRACKET.replace_all(&collapsed, " ").trim().to_string();
    text = LEADING_CAPS.replace(&text, "$1").to_string();

    let tokens: Vec<&str> = text.split(' ').collect();
    let mut kept: Vec<&str> = Vec::new();
    for (index, token) in tokens.iter().enumerate() {
        if token.chars().count() == 1
            && token.chars().all(char::is_alphabetic)
            && token.chars().all(char::is_lowercase)
            && *token != "a"
        {
            let before = index.checked_sub(1).map(|i| tokens[i]).unwrap_or("");
            let after = tokens.get(index + 1).copied().unwrap_or("");
            let last = before.chars().next_back().map(|c| casefold(&c.to_string()));
            let first = after.chars().next().map(|c| casefold(&c.to_string()));
            let folded = casefold(token);
            if last.as_deref() == Some(folded.as_str()) || first.as_deref() == Some(folded.as_str())
            {
                continue;
            }
        }
        kept.push(token);
    }
    let mut text = kept.join(" ").trim().to_string();

    if let Some(tail) = TAIL_FRAGMENT.captures(&text)
        // Punctuation is the non-optional group 2, so it exists on every match.
        && let Some(punctuation) = tail.get(2)
    {
        let before = &text[..punctuation.start()];
        let abbreviation = tail
            .get(1)
            .map(|group| casefold(group.as_str()))
            .unwrap_or_default();
        if !before.ends_with('.')
            && !before.ends_with('…')
            && !ABBREVIATIONS.contains(&abbreviation.as_str())
        {
            text.truncate(punctuation.end());
        }
    }

    let letter_count = ASCII_LETTERS.find_iter(&text).count();
    if letter_count >= 2 || DIGIT.is_match(&text) {
        text
    } else {
        String::new()
    }
}

/// `[^a-z0-9]` removed after Unicode default case folding.
#[must_use]
pub fn letters(text: &str) -> String {
    casefold(text)
        .chars()
        .filter(|c| c.is_ascii_lowercase() || c.is_ascii_digit())
        .collect()
}

/// `difflib.SequenceMatcher(None, a, b).ratio()` on cleaned letters.
///
/// OCR lines are far below difflib's 200-element autojunk threshold, so the
/// no-autojunk matcher in [`crate::similarity`] is equivalent here.
#[must_use]
pub fn ratio(a: &str, b: &str) -> f64 {
    let a: Vec<char> = letters(a).chars().collect();
    let b: Vec<char> = letters(b).chars().collect();
    similarity::ratio(&a, &b)
}

/// One side is a truncated reading of the other (fade in/out).
#[must_use]
pub fn truncated(a: &str, b: &str) -> bool {
    let (left, right) = (letters(a), letters(b));
    if left.is_empty() || right.is_empty() {
        return false;
    }
    let (short, full) = if left.len() <= right.len() {
        (left, right)
    } else {
        (right, left)
    };
    full.starts_with(&short) && full.len() - short.len() <= 3.max(short.len() / 4)
}

#[must_use]
pub fn same_line(a: &str, b: &str) -> bool {
    truncated(a, b)
        || (!letters(a).is_empty() && !letters(b).is_empty() && ratio(a, b) >= LINE_RATIO)
}

/// A line that reads like dialogue: lowercase present and a sentence or a
/// speaker dash.
pub fn dialogue_line(text: &str) -> bool {
    if !text.chars().any(char::is_lowercase) {
        return false;
    }
    let words = DIALOGUE_WORD.find_iter(text).count();
    words >= 2 || TERMINAL_ANY.is_match(text) || text.trim_start().starts_with('-')
}

pub(crate) fn code_token(token: &str) -> bool {
    let chars: Vec<char> = token.chars().collect();
    let mixed = chars.len() >= 4
        && chars
            .iter()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '·' | '-'))
        && chars.iter().any(|c| c.is_ascii_alphabetic())
        && chars.iter().any(|c| c.is_ascii_digit());
    mixed || CODE_DIGITS.is_match(token)
}

pub(crate) fn token_text(token: &str) -> &str {
    token.trim_matches(|c: char| TRIM_TOKENS.contains(c))
}

/// Scene text sharing the frame with dialogue: all-caps short strings,
/// identifiers, isolated short words without terminal punctuation.
pub fn scene_line(text: &str) -> bool {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    if text.trim_start().starts_with('-') {
        return false;
    }
    if tokens.len() <= 3 && tokens.iter().any(|token| code_token(token_text(token))) {
        return true;
    }
    let terminal = TERMINAL_ANY.is_match(text);
    if !text.chars().any(char::is_lowercase) && tokens.len() <= 3 && !terminal {
        return true;
    }
    tokens.len() == 1 && !terminal && letters(text).chars().count() <= 5
}

fn contained(short: &[String], full: &[String]) -> bool {
    !short.is_empty()
        && short.len() < full.len()
        && short
            .iter()
            .any(|line| dialogue_line(line) && !scene_line(line))
        && short
            .iter()
            .all(|line| full.iter().any(|other| same_line(line, other)))
}

/// Whether two neighbouring frames read the same caption.
#[must_use]
pub fn same_caption(a: &[String], b: &[String], band_changed: Option<f64>) -> bool {
    let joined_a = a.join(" ");
    let joined_b = b.join(" ");
    if letters(&joined_a) == letters(&joined_b) || contained(a, b) || contained(b, a) {
        return true;
    }
    if a.len() == b.len() && a.iter().zip(b).all(|(left, right)| truncated(left, right)) {
        return true;
    }
    let similarity = ratio(&joined_a, &joined_b);
    if let Some(changed) = band_changed {
        return if changed >= crate::gray::BAND_CHANGE {
            false
        } else {
            similarity >= LOOSE_RATIO
        };
    }
    similarity > SIMILAR_RATIO
}

fn round_n(value: f64, digits: usize) -> f64 {
    format!("{value:.digits$}").parse().unwrap_or(value)
}

/// Reading with the largest total similarity; ties break on frequency, then
/// on untruncated length.
fn medoid(texts: &[String]) -> String {
    let mut counts: Vec<(String, usize)> = Vec::new();
    for text in texts {
        match counts.iter_mut().find(|(known, _)| known == text) {
            Some((_, count)) => *count += 1,
            None => counts.push((text.clone(), 1)),
        }
    }
    let mut best: Option<(String, (f64, usize, usize))> = None;
    for (text, count) in &counts {
        let total: f64 = counts
            .iter()
            .map(|(other, times)| ratio(text, other) * *times as f64)
            .sum();
        let score = (round_n(total, 6), *count, letters(text).chars().count());
        if best.as_ref().is_none_or(|(_, current)| score > *current) {
            best = Some((text.clone(), score));
        }
    }
    best.map(|(text, _)| text).unwrap_or_default()
}

struct Cluster {
    members: Vec<String>,
    frames: BTreeSet<usize>,
    positions: Vec<f64>,
    text: String,
}

/// Per-line voting across non-empty frame readings; outputs the medoid text.
#[must_use]
pub fn consensus(readings: &[Vec<String>]) -> String {
    let frames: Vec<&Vec<String>> = readings.iter().filter(|lines| !lines.is_empty()).collect();
    if frames.is_empty() {
        return String::new();
    }

    let mut clusters: Vec<Cluster> = Vec::new();
    for (frame_index, lines) in frames.iter().enumerate() {
        for (position, line) in lines.iter().enumerate() {
            let found = clusters.iter().position(|cluster| {
                !cluster.frames.contains(&frame_index) && same_line(line, &cluster.members[0])
            });
            let cluster = match found {
                Some(index) => &mut clusters[index],
                None => {
                    clusters.push(Cluster {
                        members: Vec::new(),
                        frames: BTreeSet::new(),
                        positions: Vec::new(),
                        text: String::new(),
                    });
                    // Just pushed, so non-empty.
                    match clusters.last_mut() {
                        Some(cluster) => cluster,
                        None => continue,
                    }
                }
            };
            cluster.members.push(line.clone());
            cluster.frames.insert(frame_index);
            cluster
                .positions
                .push(position as f64 / (lines.len().max(1) - 1).max(1) as f64);
        }
    }
    for cluster in &mut clusters {
        cluster.text = medoid(&cluster.members);
    }

    let need = frames.len() as f64 / 2.0;
    let mut kept: Vec<&Cluster> = clusters
        .iter()
        .filter(|cluster| {
            cluster.frames.len() as f64 >= need
                || (cluster.frames.len() >= 2 && dialogue_line(&cluster.text))
        })
        .collect();
    if kept.is_empty() {
        // Keep the first cluster on a tie.
        let mut best = &clusters[0];
        for cluster in &clusters[1..] {
            if cluster.frames.len() > best.frames.len() {
                best = cluster;
            }
        }
        kept.push(best);
    }
    if kept.iter().any(|cluster| dialogue_line(&cluster.text)) {
        let filtered: Vec<&Cluster> = kept
            .iter()
            .copied()
            .filter(|cluster| !scene_line(&cluster.text))
            .collect();
        if !filtered.is_empty() {
            kept = filtered;
        }
    }
    kept.sort_by(|left, right| {
        let mean = |cluster: &Cluster| {
            cluster.positions.iter().sum::<f64>() / cluster.positions.len() as f64
        };
        mean(left)
            .partial_cmp(&mean(right))
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    kept.iter()
        .map(|cluster| cluster.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
}
