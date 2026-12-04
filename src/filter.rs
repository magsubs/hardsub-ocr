//! Non-dialogue filtering and English hard-subtitle ASR fill.

use std::collections::{BTreeSet, HashSet};
use std::sync::LazyLock;

use crate::cue::Cue;
use regex::Regex;

use crate::text::{TERMINAL_END, WORD_RUN, casefold, code_token, ratio, token_text};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NonDialogueReason {
    Empty,
    Code,
    Signage,
}

impl NonDialogueReason {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Empty => "empty",
            Self::Code => "code",
            Self::Signage => "signage",
        }
    }
}

fn numeric(token: &str) -> bool {
    !token.is_empty() && token.chars().all(char::is_numeric)
}

/// Boat names, plates, device IDs and signage are not dialogue.
pub fn non_dialogue_reason(text: &str, mixed_case_track: bool) -> Option<NonDialogueReason> {
    let tokens: Vec<&str> = text
        .split_whitespace()
        .map(token_text)
        .filter(|token| !token.is_empty())
        .collect();
    if tokens.is_empty() {
        return Some(NonDialogueReason::Empty);
    }
    let has_lower = text.chars().any(char::is_lowercase);
    let terminal = TERMINAL_END.is_match(text.trim());
    // Identifiers: mixed letters/digits (`EP-81933566`, `BT·082VN`), or a
    // whole cue of digits/single letters. Numbered dialogue stays.
    let mixed_code = tokens
        .iter()
        .any(|token| code_token(token) && !numeric(token));
    let bare = tokens
        .iter()
        .all(|token| numeric(token) || token.chars().count() == 1);
    if !terminal && tokens.len() <= 3 && (mixed_code || bare) {
        return Some(NonDialogueReason::Code);
    }
    if mixed_case_track && !has_lower && tokens.len() <= 2 && !terminal {
        return Some(NonDialogueReason::Signage);
    }
    None
}

/// Drops non-dialogue cues. Track case style is inferred from sentence-like
/// cues, but identifiers/signage must not define that style.
#[must_use]
pub fn drop_non_dialogue(cues: Vec<Cue>) -> Vec<Cue> {
    if cues.is_empty() {
        return cues;
    }
    let sentences: Vec<&Cue> = cues
        .iter()
        .filter(|cue| WORD_RUN.find_iter(&cue.text).count() >= 3)
        .collect();
    let sentences = if sentences.is_empty() {
        cues.iter().collect()
    } else {
        sentences
    };
    let lowercase = sentences
        .iter()
        .filter(|cue| cue.text.chars().any(char::is_lowercase))
        .count();
    let mixed = lowercase as f64 >= 0.6 * sentences.len() as f64;
    cues.into_iter()
        .filter(|cue| non_dialogue_reason(&cue.text, mixed).is_none())
        .collect()
}

const EN_WORDS_TEXT: &str = "
a about all am an and are as at be but can come did do does don't for from get go
good got have he her here hey hi him his how i i'm if in is it it's just know let's
like me my no not now of oh ok okay on one our out please right she so sorry that
the them there they this to too up us was we well what when where who why will with
yeah yes you your";

static EN_WORDS: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| EN_WORDS_TEXT.split_whitespace().collect());
static ROMANCE_HOMOGRAPHS: LazyLock<HashSet<&'static str>> =
    LazyLock::new(|| ["a", "no", "me", "he", "do", "on", "so", "as", "us"].into());
static WORDS: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"[^\W\d_]+(?:'[^\W\d_]+)?"));

pub const ENGLISH_FUNCTION_SHARE: f64 = 0.25;

fn words(text: &str) -> Vec<String> {
    WORDS
        .find_iter(&casefold(text))
        .map(|found| found.as_str().to_string())
        .collect()
}

fn english_cue(text: &str) -> bool {
    let words = words(text);
    let hits: Vec<&String> = words
        .iter()
        .filter(|word| EN_WORDS.contains(word.as_str()))
        .collect();
    !words.is_empty()
        && !text.chars().any(|c| c.is_alphabetic() && (c as u32) > 127)
        && hits
            .iter()
            .any(|word| !ROMANCE_HOMOGRAPHS.contains(word.as_str()))
        && hits.len() as f64 >= ENGLISH_FUNCTION_SHARE * words.len() as f64
}

/// Keeps only ASR fill for genuinely missing English dialogue.
#[must_use]
pub fn asr_fill_cues(asr: &[Cue], ocr: &[Cue]) -> Vec<Cue> {
    if asr.is_empty() || ocr.is_empty() {
        return asr.to_vec();
    }
    let all_words: Vec<String> = asr.iter().flat_map(|cue| words(&cue.text)).collect();
    let english_track = all_words
        .iter()
        .filter(|word| EN_WORDS.contains(word.as_str()))
        .count() as f64
        >= ENGLISH_FUNCTION_SHARE * all_words.len().max(1) as f64;
    asr.iter()
        .filter(|cue| {
            let foreign = !english_track && !english_cue(&cue.text);
            let echo = ocr.iter().any(|other| {
                ratio(&other.text, &cue.text) >= 0.6
                    && ((other.start - cue.end).abs() < 2.5 || (cue.start - other.end).abs() < 2.5)
            });
            !foreign && !echo
        })
        .cloned()
        .collect()
}

const CTA_WORDS: &[&str] = &[
    "like",
    "likes",
    "subscribe",
    "sub",
    "share",
    "click",
    "video",
    "follow",
    "channel",
    "support",
    "watch",
    "thanks",
    "thank",
];
const SPEECH_WORDS: &[&str] = &[
    "i", "you", "we", "they", "he", "she", "it", "me", "my", "your", "our", "his", "her", "am",
    "are", "is", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should",
    "please", "what", "why", "where", "when", "who", "how", "don't", "doesn't", "didn't", "can't",
    "won't", "never", "not",
];

static SPEECH_WORD: LazyLock<Regex> =
    LazyLock::new(|| crate::static_regex(r"[A-Za-z]+(?:['’][A-Za-z]+)?"));
static CODE_RUN: LazyLock<Regex> = LazyLock::new(|| crate::static_regex(r"\b[A-Z0-9]{5,}\b"));

/// True when OCR text looks like spoken dialogue rather than a title card,
/// an identifier code or a call-to-action watermark.
#[must_use]
pub fn dialogue_like_ocr_cue(text: &str) -> bool {
    if CODE_RUN.find_iter(&text.to_uppercase()).any(|run| {
        run.as_str().chars().any(|c| c.is_ascii_alphabetic())
            && run.as_str().chars().any(|c| c.is_ascii_digit())
    }) {
        return false;
    }
    let words: Vec<String> = SPEECH_WORD
        .find_iter(&casefold(text))
        .map(|found| found.as_str().to_string())
        .collect();
    if !(3..=20).contains(&words.len()) {
        return false;
    }
    let cta_hits: BTreeSet<&str> = words
        .iter()
        .map(String::as_str)
        .filter(|word| CTA_WORDS.contains(word))
        .collect();
    if cta_hits.len() >= 2
        || cta_hits
            .iter()
            .any(|word| matches!(*word, "subscribe" | "sub" | "share" | "click"))
    {
        return false;
    }
    let speech_hits = words
        .iter()
        .filter(|word| SPEECH_WORDS.contains(&word.as_str()))
        .count();
    let terminal = TERMINAL_END.is_match(text.trim());
    speech_hits >= 2 || (speech_hits >= 1 && terminal)
}
