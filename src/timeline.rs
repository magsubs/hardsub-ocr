//! Subtitle cue cleaning, short-cue coalescing, sentence resegmentation, and
//! dangling-fragment merging.

use std::cmp::Ordering;
use std::sync::LazyLock;

use regex::Regex;

use crate::cue::{Cue, CueKind, byte_of_char, char_len, char_slice, round2};

const REPEAT_GAP: f64 = 0.6;
const REPEAT_MAX_SPAN: f64 = 4.0;

const MIN_CUE_SEC: f64 = 0.6;
const TARGET_CUE_SEC: f64 = 0.8;
const SHORT_JOIN_GAP: f64 = 0.15;
const FLASH_FLOOR_S: f64 = 0.3;

const BLOCK_GAP: f64 = 1.2;
const SENT_MAX_CHARS: usize = 96;

const FRAGMENT_MAX_WORDS: usize = 3;
const FRAGMENT_JOIN_GAP: f64 = 1.0;
const FRAGMENT_MERGED_MAX_SEC: f64 = 7.0;
const FRAGMENT_TIGHT_GAP: f64 = 0.3;
const FRAGMENT_TIGHT_MAX_SEC: f64 = 3.0;
const FRAGMENT_TIGHT_MAX_WORDS: usize = 12;

/// Probed durations are often rounded down; clamp cues slightly past the end.
const CLAMP_MARGIN: f64 = 0.5;

static HOH_PURE: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r"^\s*(?:[\[(（【][^\]）】)]*[\]）】)][\s,]*)+\s*$"));
static HOH_MUSIC: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"♪[^♪\n]*♪?"));
static HOH_BARE: LazyLock<Regex> = LazyLock::new(|| {
    crate::static_regex(
        r"(?i)^\s*(?:music|instrumental|applause|laughter|cheering|音楽|音乐|掌声|笑声)\s*[.!]?\s*$",
    )
});
static HOH_KEYWORDS: LazyLock<Regex> = LazyLock::new(|| {
    crate::static_regex(concat!(
        r"[\[(（【]\s*(?:music|crowd|speaking \w+",
        r"|laugh(?:s|ing|ter)?|chuckl(?:e|es|ing)",
        r"|scream(?:s|ing)?|shout(?:s|ing)?|yell(?:s|ing)?",
        r"|cry(?:ing|ies)?|sob(?:s|bing)?|weep(?:s|ing)?",
        r"|sigh(?:s|ing)?|gasp(?:s|ing)?|groan(?:s|ing)?|grunt(?:s|ing)?",
        r"|pant(?:s|ing)?|exhal(?:e|es|ing)|inhal(?:e|es|ing)",
        r"|whisper(?:s|ing)?|mumbl(?:e|es|ing)|stammer(?:s|ing)?",
        r"|applau(?:se|ds|ding)|cheer(?:s|ing)?|clap(?:s|ping)?",
        r"|chant(?:s|ing)?|hum(?:s|ming)?|sing(?:s|ing)?|song",
        r"|음악|비명|웃음|박수|한숨|신음|울음|기침|숨소리",
        r"|音楽|悲鳴|笑い|拍手|ため息|音楽演奏",
        r"|音乐|掌声|笑声|尖叫|叹气|哭声|咳嗽)\s*[\]）】)]"
    ))
});
static HOH_CAPS: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r"^\s*[\[(（【][A-Z][A-Z\s',.\-]*[\]）】)]"));
static SPEAKER_PREFIX: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"^\s*>>\s*"));
static MARKUP: LazyLock<Regex> = LazyLock::new(|| {
    crate::static_regex(r"</?[a-zA-Z][^>]{0,60}>|<\d{2}:\d{2}(?::\d{2})?[.,]\d{3}>")
});
static SPEAKER_LABEL: LazyLock<Regex> = LazyLock::new(|| {
    crate::static_regex(
        r"^(?P<dash>\s*-\s*)?(?P<label>[A-Z][A-Za-z.'’\-]{0,14}(?:\s+[A-Z][A-Za-z.'’\-]{0,14})?)\s*:\s+",
    )
});
static SENTENCE_END: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r#"[.!?…]["')\]]*$"#));
static SOFT_END: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[,;:…—-]\s*$"));
static SENT_UNIT: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r#"[.!?…]+["')\]]*(?:\s+|$)"#));
static HAS_PUNCT: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[.!?…,]"));
static COMMA_SPLIT: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r",\s+"));
static ABBREV_TAIL: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r#"(?:^|[\s("'])([A-Za-z]{1,5})\.$"#));
static SPACELESS_SCRIPT: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[぀-ヿ㐀-鿿]"));
static WORD_PATTERN: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"\w+(?:['’]\w+)?"));
static MUSIC_ANNOTATION: LazyLock<Regex> = LazyLock::new(|| {
    crate::static_regex(r"(?i)\[(?:singing|sung|song|music|instrumental|background music)\]|[♪♫♬]")
});
static WHITESPACE: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"\s+"));
static WHITESPACE2: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"\s{2,}"));
static LOWERCASE_START: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"^[a-z]"));
static US_DOT: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"(?i)(?:^|\s)U\.$"));
static US_DOTS: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"(?i)(?:^|\s)U\.S\.$"));
static US_S_DOT: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"(?i)S\."));
static CONTRACTION: LazyLock<Regex> = LazyLock::new(|| {
    crate::static_regex(r"^(?:i|you|we|they|he|she|it|that|there|here|let)['’](?:s|m|re|ve|ll|d)$")
});

const NOT_SPEAKER: &[&str] = &[
    "warning",
    "note",
    "notice",
    "attention",
    "caution",
    "chapter",
    "part",
    "episode",
    "season",
    "volume",
    "act",
    "today",
    "tomorrow",
    "yesterday",
    "tonight",
    "now",
    "next",
    "later",
    "meanwhile",
    "then",
    "look",
    "listen",
    "wait",
    "please",
    "remember",
    "rule",
    "question",
    "answer",
    "truth",
    "problem",
    "ok",
    "okay",
    "yes",
    "no",
    "god",
    "dear",
    "the",
    "a",
    "an",
    "and",
    "but",
    "so",
    "because",
];

const DANGLING_WORDS: &[&str] = &[
    "a", "an", "the", "and", "or", "but", "of", "to", "for", "from", "with", "in", "on", "at",
    "by", "into", "about", "as", "than", "that", "who", "which", "when", "where", "whose", "my",
    "your", "his", "her", "our", "their", "its", "this", "these", "those",
];

const ABBREVIATIONS: &[&str] = &[
    "dr", "mr", "mrs", "ms", "prof", "sgt", "lt", "capt", "col", "gen", "rev", "hon",
];

const CONTINUATION_VERBS: &[&str] = &[
    "am", "is", "are", "was", "were", "be", "been", "being", "do", "does", "did", "have", "has",
    "had", "can", "could", "will", "would", "should", "must", "might", "may",
];

fn strip_speaker_label(text: &str) -> String {
    let Some(caps) = SPEAKER_LABEL.captures(text) else {
        return text.to_string();
    };
    let label = caps.name("label").map(|m| m.as_str()).unwrap_or("");
    if label.split_whitespace().any(|word| {
        let normalized = word
            .trim_matches(|ch: char| matches!(ch, '.' | '\'' | '’' | '-'))
            .to_lowercase();
        NOT_SPEAKER.contains(&normalized.as_str())
    }) {
        return text.to_string();
    }
    // The iterator only yields matched capture sets, so group 0 always exists.
    let Some(whole) = caps.get(0) else {
        return text.to_string();
    };
    let rest = &text[whole.end()..];
    if rest.is_empty() {
        return text.to_string();
    }
    if rest.chars().next().is_some_and(|ch| ch.is_ascii_digit()) {
        return text.to_string();
    }
    if caps.name("dash").is_some() {
        format!("- {rest}")
    } else {
        rest.to_string()
    }
}

/// Removes hard-of-hearing annotations; a cue with only annotations becomes empty.
pub fn strip_hoh(text: &str) -> String {
    let without_markup = MARKUP.replace_all(text, "");
    let without_prefix = SPEAKER_PREFIX.replace(&without_markup, "");
    let stripped = strip_speaker_label(without_prefix.trim());
    if HOH_PURE.is_match(&stripped) || HOH_BARE.is_match(&stripped) {
        return String::new();
    }
    let without_music = HOH_MUSIC.replace_all(&stripped, "");
    let without_keywords = HOH_KEYWORDS.replace_all(&without_music, "");
    let cleaned = HOH_CAPS.replace_all(&without_keywords, "");
    if cleaned == stripped {
        return stripped;
    }
    WHITESPACE2
        .replace_all(&cleaned, " ")
        .trim_matches(|ch: char| matches!(ch, ' ' | ',' | ';'))
        .to_string()
}

fn collapse_repeats(cues: Vec<Cue>) -> Vec<Cue> {
    let mut out: Vec<Cue> = Vec::with_capacity(cues.len());
    for cue in cues {
        if let Some(previous) = out.last_mut()
            && previous.text.to_lowercase() == cue.text.to_lowercase()
            && cue.start - previous.end < REPEAT_GAP
        {
            let merged = cue.end.min(previous.start + REPEAT_MAX_SPAN);
            previous.end = round2(previous.end.max(merged));
            continue;
        }
        out.push(cue);
    }
    out
}

fn join_cue_text(left: &str, right: &str) -> String {
    format!("{} {}", left.trim_end(), right.trim_start())
        .trim()
        .to_string()
}

fn safe_continuation(left: &str, right: &str) -> bool {
    if LOWERCASE_START.is_match(right.trim_start()) {
        return true;
    }
    SOFT_END.is_match(left.trim_end())
}

fn coalesce_short_cues(cues: Vec<Cue>, limit: Option<f64>) -> Vec<Cue> {
    let mut out: Vec<Cue> = Vec::with_capacity(cues.len());
    let mut index = 0;
    while index < cues.len() {
        let mut cue = cues[index].clone();
        if cue.end - cue.start >= MIN_CUE_SEC {
            out.push(cue);
            index += 1;
            continue;
        }

        let next = cues.get(index + 1).cloned();
        if let Some(previous) = out.last_mut()
            && cue.start - previous.end <= SHORT_JOIN_GAP
            && safe_continuation(&previous.text, &cue.text)
        {
            previous.end = cue.end;
            previous.text = join_cue_text(&previous.text, &cue.text);
            index += 1;
            continue;
        }

        let mut max_end = limit.unwrap_or(cue.start + TARGET_CUE_SEC);
        if let Some(next) = &next {
            max_end = max_end.min(next.start - 0.05);
        }
        let extended_to = (cue.start + TARGET_CUE_SEC).min(max_end);
        if extended_to - cue.start >= MIN_CUE_SEC {
            cue.end = round2(cue.end.max(extended_to));
            out.push(cue);
            index += 1;
            continue;
        }

        if let Some(next) = &next
            && next.start - cue.end <= SHORT_JOIN_GAP
            && safe_continuation(&cue.text, &next.text)
        {
            cue.end = next.end;
            cue.text = join_cue_text(&cue.text, &next.text);
            out.push(cue);
            index += 2;
            continue;
        }

        if cue.end - cue.start < FLASH_FLOOR_S
            && let Some(previous) = out.last_mut()
            && safe_continuation(&previous.text, &cue.text)
        {
            previous.end = cue.end;
            previous.text = join_cue_text(&previous.text, &cue.text);
            index += 1;
            continue;
        }

        out.push(cue);
        index += 1;
    }
    out
}

fn fix_overlap(cues: &mut [Cue]) {
    for index in 0..cues.len().saturating_sub(1) {
        if cues[index].end > cues[index + 1].start {
            cues[index].end = round2(cues[index + 1].start);
        }
    }
}

fn contraction_continues(left: &str, right: &str) -> bool {
    CONTRACTION.is_match(left.trim().to_lowercase().as_str())
        && LOWERCASE_START.is_match(right.trim_start())
}

fn flow_blocks(cues: &[Cue]) -> Vec<Vec<Cue>> {
    let mut blocks: Vec<Vec<Cue>> = Vec::new();
    for cue in cues {
        // Every block is created with `push(vec![cue.clone()])`, so it is never empty.
        let gap = blocks
            .last()
            .and_then(|block| block.last().map(|last| cue.start - last.end))
            .unwrap_or(f64::INFINITY);
        let contraction = blocks.last().is_some_and(|block| {
            block
                .last()
                .is_some_and(|last| contraction_continues(&last.text, &cue.text))
        });
        let joins = blocks.last().is_some() && (gap <= BLOCK_GAP || (contraction && gap <= 2.2));
        if joins {
            if let Some(block) = blocks.last_mut() {
                block.push(cue.clone());
            }
        } else {
            blocks.push(vec![cue.clone()]);
        }
    }
    blocks
}

fn last_word(text: &str) -> Option<String> {
    let words: Vec<String> = WORD_PATTERN
        .find_iter(text)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    words.last().cloned()
}

fn joinable(left: &str, right: &str) -> bool {
    let left = left.trim_end();
    let right = right.trim_start();
    if SENTENCE_END.is_match(left) {
        return true;
    }
    if SOFT_END.is_match(left) && LOWERCASE_START.is_match(right) {
        return true;
    }
    if LOWERCASE_START.is_match(right) && HAS_PUNCT.is_match(right) {
        return true;
    }
    if contraction_continues(left, right) {
        return true;
    }

    let words: Vec<String> = WORD_PATTERN
        .find_iter(left)
        .map(|m| m.as_str().to_lowercase())
        .collect();
    let right_first = WORD_PATTERN
        .find(right)
        .map(|m| m.as_str().to_lowercase())
        .unwrap_or_default();
    if words.len() <= 3 && CONTINUATION_VERBS.contains(&right_first.as_str()) {
        return true;
    }
    if words.len() == 1
        && ["is", "are", "was", "were", "am"].contains(&words[0].as_str())
        && ["that", "this", "these", "those"].contains(&right_first.as_str())
    {
        return true;
    }
    let standalone = ["and", "but", "or", "the"];
    match words.last() {
        Some(last) if DANGLING_WORDS.contains(&last.as_str()) && !right_first.is_empty() => {
            words.len() > 1 || standalone.contains(&last.as_str())
        }
        _ => false,
    }
}

fn is_abbrev_dot(text: &str, end: usize) -> bool {
    let prefix = &text[..end];
    if US_DOT.is_match(prefix) {
        return US_S_DOT.is_match(&text[end..]);
    }
    if US_DOTS.is_match(prefix) {
        return true;
    }
    ABBREV_TAIL
        .captures(prefix)
        .and_then(|caps| caps.get(1))
        .map(|word| ABBREVIATIONS.contains(&word.as_str().to_lowercase().as_str()))
        .unwrap_or(false)
}

/// Sentence spans in character indices; no character is dropped.
fn sentence_spans(text: &str) -> Vec<(usize, usize)> {
    let mut spans = Vec::new();
    let mut start_byte = 0;
    for matched in SENT_UNIT.find_iter(text) {
        let unit = text[matched.start()..matched.end()].trim();
        if unit == "." && matched.end() < text.len() && is_abbrev_dot(text, matched.start() + 1) {
            continue;
        }
        if !text[start_byte..matched.end()].trim().is_empty() {
            spans.push((
                char_len(&text[..start_byte]),
                char_len(&text[..matched.end()]),
            ));
        }
        start_byte = matched.end();
    }
    if !text[start_byte..].trim().is_empty() {
        spans.push((char_len(&text[..start_byte]), char_len(text)));
    }
    spans
}

fn split_long_span(text: &str, span: (usize, usize)) -> Vec<(usize, usize)> {
    let (start, end) = span;
    if char_len(char_slice(text, start, end).trim()) <= SENT_MAX_CHARS {
        return vec![span];
    }
    let start_byte = byte_of_char(text, start);
    let end_byte = byte_of_char(text, end);
    let mut cuts: Vec<usize> = COMMA_SPLIT
        .find_iter(&text[start_byte..end_byte])
        .filter_map(|matched| {
            let absolute = start_byte + matched.end();
            (absolute > start_byte && absolute < end_byte).then(|| char_len(&text[..absolute]))
        })
        .collect();
    if cuts.is_empty() {
        return vec![span];
    }
    let middle = (start as f64 + end as f64) / 2.0;
    cuts.sort_by(|a, b| {
        let da = (*a as f64 - middle).abs();
        let db = (*b as f64 - middle).abs();
        da.partial_cmp(&db).unwrap_or(Ordering::Equal)
    });
    let cut = cuts[0];
    if cut <= start || cut >= end {
        return vec![span];
    }
    let mut out = split_long_span(text, (start, cut));
    out.extend(split_long_span(text, (cut, end)));
    out
}

struct ClockSegment {
    c0: usize,
    c1: usize,
    t0: f64,
    t1: f64,
}

fn char_clock(block: &[Cue], texts: &[&str]) -> impl Fn(usize) -> f64 {
    let mut segments = Vec::with_capacity(block.len() * 2);
    let mut position = 0;
    for (index, (cue, text)) in block.iter().zip(texts).enumerate() {
        let width = char_len(text);
        segments.push(ClockSegment {
            c0: position,
            c1: position + width,
            t0: cue.start,
            t1: cue.end,
        });
        position += width;
        if index + 1 < block.len() {
            segments.push(ClockSegment {
                c0: position,
                c1: position + 1,
                t0: cue.end,
                t1: block[index + 1].start,
            });
            position += 1;
        }
    }
    move |char_position: usize| {
        for segment in &segments {
            if char_position <= segment.c1 {
                let width = segment.c1 - segment.c0;
                if width == 0 {
                    return segment.t0;
                }
                let ratio = ((char_position - segment.c0) as f64 / width as f64).clamp(0.0, 1.0);
                return segment.t0 + (segment.t1 - segment.t0) * ratio;
            }
        }
        segments.last().map(|segment| segment.t1).unwrap_or(0.0)
    }
}

fn resegment_run(run: &[Cue]) -> Vec<Cue> {
    if run.len() < 2 {
        return run.to_vec();
    }
    let texts: Vec<&str> = run.iter().map(|cue| cue.text.trim()).collect();
    let joined = texts.join(" ");
    let mut spans = Vec::new();
    for span in sentence_spans(&joined) {
        spans.extend(split_long_span(&joined, span));
    }
    let parts: Vec<String> = spans
        .iter()
        .map(|(start, end)| strip_speaker_label(char_slice(&joined, *start, *end).trim()))
        .collect();
    if parts == texts {
        return run.to_vec();
    }

    let clock = char_clock(run, &texts);
    let mut out = Vec::with_capacity(spans.len());
    for (index, (start, end)) in spans.iter().enumerate() {
        let cue_start = if index == 0 {
            run[0].start
        } else {
            clock(*start)
        };
        let cue_end = if index == spans.len() - 1 {
            run[run.len() - 1].end
        } else {
            let trimmed = char_slice(&joined, *start, *end).trim_end();
            clock(start + char_len(trimmed))
        };
        let cue_start = round2(cue_start);
        out.push(Cue {
            start: cue_start,
            end: round2(cue_end.max(cue_start + 0.05)),
            text: parts[index].clone(),
            kind: CueKind::Dialogue,
            music_marker: false,
            review_issue: None,
        });
    }
    out
}

fn resegment(cues: Vec<Cue>) -> Vec<Cue> {
    let mut out = Vec::new();
    for block in flow_blocks(&cues) {
        let Some(first) = block.first() else {
            continue;
        };
        let mut run: Vec<Cue> = vec![first.clone()];
        // `run` starts with `block[0]` and the loop only pushes, so it is non-empty.
        for cue in block.iter().skip(1) {
            if run
                .last()
                .is_some_and(|last| joinable(&last.text, &cue.text))
            {
                run.push(cue.clone());
                continue;
            }
            out.extend(resegment_run(&run));
            run = vec![cue.clone()];
        }
        out.extend(resegment_run(&run));
    }
    out
}

fn fragment_words(text: &str) -> usize {
    if SPACELESS_SCRIPT.is_match(text) {
        let letters = text.chars().filter(|ch| ch.is_alphanumeric()).count();
        return (letters / 2).max(1);
    }
    WORD_PATTERN.find_iter(text).count()
}

fn fragment_continues(left: &str, right: &str) -> bool {
    let left = left.trim();
    let right = right.trim();
    if left.is_empty() || right.is_empty() || SENTENCE_END.is_match(left) {
        return false;
    }
    if right.starts_with(['-', '–', '—']) {
        return false;
    }
    let first = right.chars().find(|ch| ch.is_alphabetic());
    let Some(first) = first else {
        return true;
    };
    if first.is_lowercase() {
        return true;
    }
    let letters: Vec<char> = right.chars().filter(|ch| ch.is_alphabetic()).collect();
    if letters.len() > 1 && letters.iter().all(|ch| ch.is_uppercase()) {
        return true;
    }
    if SOFT_END.is_match(left) {
        return true;
    }
    last_word(left).is_some_and(|word| DANGLING_WORDS.contains(&word.as_str()))
}

/// Merges dangling fragments into neighbours, returning the cues and merge count.
#[must_use]
pub fn merge_dangling_fragments(cues: &[Cue]) -> (Vec<Cue>, usize) {
    let mut out: Vec<Cue> = cues.to_vec();
    let mut merged = 0;
    let mut index = 0;
    while index + 1 < out.len() {
        let left = out[index].clone();
        let right = out[index + 1].clone();
        let gap = right.start - left.end;
        let words = (fragment_words(&left.text), fragment_words(&right.text));
        let fragment = words.0.min(words.1) <= FRAGMENT_MAX_WORDS;
        let same_kind = left.kind == right.kind && !left.music_marker && !right.music_marker;
        let text = join_cue_text(&left.text, &right.text);
        let span = right.end - left.start;
        let tight = gap <= FRAGMENT_TIGHT_GAP
            && span <= FRAGMENT_TIGHT_MAX_SEC
            && words.0 + words.1 <= FRAGMENT_TIGHT_MAX_WORDS;
        let accepts = same_kind
            && (-0.05..=FRAGMENT_JOIN_GAP).contains(&gap)
            && ((fragment && span <= FRAGMENT_MERGED_MAX_SEC) || tight)
            && char_len(&text) <= SENT_MAX_CHARS
            && fragment_continues(&left.text, &right.text);
        if accepts {
            let review_issue = [left.review_issue.as_deref(), right.review_issue.as_deref()]
                .into_iter()
                .flatten()
                .collect::<Vec<_>>();
            let review_issue = (!review_issue.is_empty()).then(|| review_issue.join("；"));
            out[index] = Cue {
                start: left.start,
                end: right.end,
                text,
                kind: left.kind,
                music_marker: false,
                review_issue,
            };
            out.remove(index + 1);
            merged += 1;
            index = index.saturating_sub(1);
            continue;
        }
        index += 1;
    }
    (out, merged)
}

pub fn has_music_annotation(text: &str) -> bool {
    MUSIC_ANNOTATION.is_match(text)
}

pub fn strip_music_annotation(text: &str) -> String {
    WHITESPACE
        .replace_all(&MUSIC_ANNOTATION.replace_all(text, ""), " ")
        .trim()
        .to_string()
}

#[must_use]
pub fn retain_music_annotations(cues: &[Cue]) -> Vec<Cue> {
    cues.iter()
        .map(|cue| Cue {
            music_marker: has_music_annotation(&cue.text),
            ..cue.clone()
        })
        .collect()
}

/// Sorts, strips annotations, folds repeats, clamps to duration, fixes overlap,
/// resegments, and coalesces short cues. Order is part of the contract.
#[must_use]
pub fn cleanup(cues: &[Cue], duration: Option<f64>) -> Vec<Cue> {
    let mut cleaned: Vec<Cue> = cues
        .iter()
        .filter_map(|cue| {
            let text = strip_hoh(&cue.text);
            (!text.is_empty()).then(|| Cue {
                text,
                ..cue.clone()
            })
        })
        .collect();
    cleaned.sort_by(|a, b| a.start.partial_cmp(&b.start).unwrap_or(Ordering::Equal));
    cleaned = collapse_repeats(cleaned);

    let limit = duration
        .filter(|value| *value > 0.0)
        .map(|value| round2((value - CLAMP_MARGIN).max(0.0)));
    if let Some(limit) = limit {
        cleaned.retain_mut(|cue| {
            if cue.start >= limit {
                return false;
            }
            cue.end = round2(cue.end.min(limit));
            true
        });
    }

    fix_overlap(&mut cleaned);
    cleaned.retain(|cue| cue.end - cue.start > 0.05 && !cue.text.is_empty());
    let mut resegmented = resegment(cleaned);
    resegmented = coalesce_short_cues(resegmented, limit);
    fix_overlap(&mut resegmented);
    resegmented
}
