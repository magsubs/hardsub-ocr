//! Engine-agnostic OCR observations → per-frame text lines.
//!
//! Engines filter confidence and sort top-to-bottom before the pure
//! pipeline sees them; this adapter does the same for any OCR backend.

use std::cmp::Ordering;

use crate::cue::Cue;

use crate::gray::BandTrack;
use crate::merge::merge_frames;

/// Minimum recognizer confidence for a line to count.
pub const MIN_CONF: f64 = 0.45;

#[derive(Debug, Clone, PartialEq)]
pub struct OcrLine {
    pub text: String,
    /// Top-to-bottom position in the cropped frame; smaller is higher.
    pub y: f64,
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FrameObservation {
    pub at: f64,
    pub lines: Vec<OcrLine>,
}

/// Drops low-confidence/empty readings and orders lines top-to-bottom.
#[must_use]
pub fn lines_from_observations(lines: &[OcrLine]) -> Vec<String> {
    let mut kept: Vec<(f64, String)> = lines
        .iter()
        .filter(|line| line.confidence >= MIN_CONF)
        .filter_map(|line| {
            let text = line.text.trim();
            (!text.is_empty()).then(|| (line.y, text.to_string()))
        })
        .collect();
    kept.sort_by(|left, right| left.0.partial_cmp(&right.0).unwrap_or(Ordering::Equal));
    kept.into_iter().map(|(_, text)| text).collect()
}

/// Full deterministic pipeline for engine observations.
#[must_use]
pub fn merge_observations(
    frames: &[FrameObservation],
    duration: f64,
    step: f64,
    band: Option<&BandTrack>,
) -> Vec<Cue> {
    let seq: Vec<(f64, Vec<String>)> = frames
        .iter()
        .map(|frame| (frame.at, lines_from_observations(&frame.lines)))
        .collect();
    merge_frames(&seq, duration, step, band)
}
