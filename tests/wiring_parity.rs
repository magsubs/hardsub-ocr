//! Golden tests for frame OCR assembly and ASR fill.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;

use hardsub_ocr::{
    AsrFill, Cue, FrameObservation, OcrLine, Region, frame_ocr_cues_from_observations, spans_for,
};
use serde::Deserialize;

const EPS: f64 = 1e-9;

#[derive(Deserialize)]
struct Fixtures {
    frame_ocr: Vec<FrameCase>,
    asr_fill: Vec<FillCase>,
}

#[derive(Deserialize)]
struct BandData {
    times: Vec<f64>,
    pixels: Vec<usize>,
    change: Vec<f64>,
}

#[derive(Deserialize, Clone, Debug)]
struct CueCase {
    #[serde(rename = "from")]
    start: f64,
    to: f64,
    text: String,
    #[serde(default)]
    _review_issue: Option<String>,
}

impl CueCase {
    fn cue(&self) -> Cue {
        let mut cue = Cue::new(self.start, self.to, &self.text);
        cue.review_issue = self._review_issue.clone();
        cue
    }
}

#[derive(Deserialize)]
struct FrameCase {
    name: String,
    duration: f64,
    step: f64,
    region: String,
    intervals: Option<Vec<(f64, f64)>>,
    band: Option<BandData>,
    readings: Vec<(f64, Vec<String>)>,
    output: Vec<CueCase>,
}

#[derive(Deserialize)]
struct FillCase {
    name: String,
    duration: f64,
    step: f64,
    region: String,
    intervals: Option<Vec<(f64, f64)>>,
    band: Option<BandData>,
    readings: Vec<(f64, Vec<String>)>,
    asr: Vec<CueCase>,
    english: bool,
    output: Vec<CueCase>,
}

fn fixtures() -> Fixtures {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/wiring.json");
    serde_json::from_str(&fs::read_to_string(path).expect("fixture")).expect("fixture JSON")
}

fn observations(readings: &[(f64, Vec<String>)]) -> Vec<FrameObservation> {
    readings
        .iter()
        .map(|(at, lines)| FrameObservation {
            at: *at,
            lines: lines
                .iter()
                .enumerate()
                .map(|(index, text)| OcrLine {
                    text: text.clone(),
                    y: index as f64,
                    confidence: 1.0,
                })
                .collect(),
        })
        .collect()
}

fn band(data: &BandData) -> hardsub_ocr::BandTrack {
    hardsub_ocr::BandTrack {
        times: data.times.clone(),
        pixels: data.pixels.clone(),
        change: data.change.clone(),
    }
}

fn assert_cues(actual: &[Cue], expected: &[CueCase], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: count");
    for (index, (cue, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (cue.start - expected.start).abs() < EPS,
            "{context}[{index}] from {} != {}",
            cue.start,
            expected.start
        );
        assert!(
            (cue.end - expected.to).abs() < EPS,
            "{context}[{index}] to {} != {}",
            cue.end,
            expected.to
        );
        assert_eq!(cue.text, expected.text, "{context}[{index}] text");
        assert_eq!(
            cue.review_issue, expected._review_issue,
            "{context}[{index}] issue"
        );
    }
}

#[test]
fn frame_ocr_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.frame_ocr {
        assert!(Region::from_name(&case.region).is_some());
        let spans = spans_for(case.intervals.as_deref(), case.duration, case.step);
        let band = case.band.as_ref().map(band);
        let cues = frame_ocr_cues_from_observations(
            &observations(&case.readings),
            &spans,
            case.duration,
            case.step,
            band.as_ref(),
            None,
        );
        assert_cues(&cues, &case.output, &case.name);
    }
}

#[test]
fn asr_fill_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.asr_fill {
        assert!(Region::from_name(&case.region).is_some());
        let spans = spans_for(case.intervals.as_deref(), case.duration, case.step);
        let band = case.band.as_ref().map(band);
        let asr: Vec<Cue> = case.asr.iter().map(CueCase::cue).collect();
        let cues = frame_ocr_cues_from_observations(
            &observations(&case.readings),
            &spans,
            case.duration,
            case.step,
            band.as_ref(),
            Some(AsrFill {
                asr: &asr,
                english: case.english,
            }),
        );
        assert_cues(&cues, &case.output, &case.name);
    }
}
