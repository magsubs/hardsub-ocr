//! Cue model shared by track parsers and timeline cleaning.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum CueKind {
    #[default]
    Dialogue,
    Lyric,
}

impl CueKind {
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Dialogue => "dialogue",
            Self::Lyric => "lyric",
        }
    }
}

/// One subtitle cue in source-video seconds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cue {
    /// Serialized as `from`.
    #[serde(rename = "from")]
    pub start: f64,
    #[serde(rename = "to")]
    pub end: f64,
    pub text: String,
    #[serde(default, skip_serializing_if = "is_dialogue")]
    pub kind: CueKind,
    #[serde(default, skip_serializing_if = "is_false")]
    pub music_marker: bool,
    #[serde(
        rename = "_review_issue",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub review_issue: Option<String>,
}

impl Cue {
    pub fn new(start: f64, end: f64, text: impl Into<String>) -> Self {
        Self {
            start,
            end,
            text: text.into(),
            kind: CueKind::Dialogue,
            music_marker: false,
            review_issue: None,
        }
    }

    #[must_use]
    pub fn is_dialogue(&self) -> bool {
        self.kind == CueKind::Dialogue
    }
}

fn is_dialogue(kind: &CueKind) -> bool {
    *kind == CueKind::Dialogue
}

fn is_false(value: &bool) -> bool {
    !*value
}

/// Python `round(x, 2)` rounds the exact binary value half-to-even.
/// Scaling by 100 first changes that (`2.675 * 100` becomes exactly `267.5`),
/// so round through the correctly-rounded decimal formatter instead.
#[must_use]
pub fn round2(value: f64) -> f64 {
    format!("{value:.2}").parse().unwrap_or(value)
}

#[must_use]
pub fn char_len(text: &str) -> usize {
    text.chars().count()
}

pub(crate) fn byte_of_char(text: &str, char_index: usize) -> usize {
    text.char_indices()
        .nth(char_index)
        .map(|(byte, _)| byte)
        .unwrap_or(text.len())
}

pub(crate) fn char_slice(text: &str, start: usize, end: usize) -> &str {
    let from = byte_of_char(text, start);
    let to = byte_of_char(text, end);
    &text[from..to]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn serializes_from_and_to() {
        let cue = Cue::new(1.0, 2.5, "hello");
        let json = serde_json::to_value(&cue).unwrap();
        assert_eq!(json["from"], 1.0);
        assert_eq!(json["to"], 2.5);
        assert_eq!(json["text"], "hello");
        assert!(json.get("kind").is_none());
        assert!(json.get("_review_issue").is_none());
    }

    #[test]
    fn rounds_like_python() {
        assert_eq!(round2(1.005), 1.0);
        // 1.015 is stored as 1.0149999…; Python round() also yields 1.01.
        assert_eq!(round2(1.015), 1.01);
        assert_eq!(round2(2.675), 2.67);
    }
}
