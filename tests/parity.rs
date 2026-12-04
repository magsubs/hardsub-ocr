//! Golden tests for the deterministic half of hard-subtitle OCR.
//!
//! Fixtures are frozen JSON in `tests/fixtures/ocr.json`, originally generated
//! from a reference implementation. These tests never call ffmpeg or a model.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::fs;

use hardsub_ocr::Cue;
use hardsub_ocr::{
    BAND_H, BAND_W, BandSpan, BandTrack, FrameObservation, GrayFrame, OcrLine, Region, RgbFrame,
    SCAN_FPS, SCAN_Y0, SCAN_Y1, TOP_FRAME_W, TOP_SCAN_Y0, TOP_SCAN_Y1, asr_fill_cues, band_track,
    clean_line, consensus, cues_from_readings, drop_non_dialogue, frames_from_bytes, hardsub_rows,
    hardsub_top, lines_from_observations, merge_frames, merge_observations, merge_spans,
    plan_frames, scan_segments, scan_window, spans_for,
};
use serde::Deserialize;

const EPS: f64 = 1e-9;

#[derive(Deserialize)]
struct FilterCase {
    band: String,
    scan: String,
    top: String,
}

#[derive(Deserialize)]
struct Fixtures {
    filters: FilterCase,
    frame_plan: Vec<FramePlanCase>,
    merge_spans: Vec<MergeSpansCase>,
    band_scan: Vec<BandScanCase>,
    band_track: Vec<BandTrackCase>,
    hardsub_top: Vec<HardsubTopCase>,
    merge: Vec<MergeCase>,
    consensus: Vec<ConsensusCase>,
    clean: Vec<CleanCase>,
    non_dialogue: Vec<NonDialogueCase>,
    asr_fill: Vec<AsrFillCase>,
    extract: Vec<ExtractCase>,
}

#[derive(Deserialize)]
struct SpanPlanCase {
    seek: Option<String>,
    duration: String,
    count: usize,
}

#[derive(Deserialize)]
struct FramePlanCase {
    name: String,
    spans: Vec<(f64, f64)>,
    step: f64,
    region: String,
    filter: String,
    span_plans: Vec<SpanPlanCase>,
    labels: Vec<f64>,
}

#[derive(Deserialize)]
struct MergeSpansCase {
    name: String,
    intervals: Vec<(f64, f64)>,
    duration: f64,
    gap: f64,
    output: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
struct ScanFrameCase {
    rows: Vec<usize>,
    #[serde(default)]
    bright: Option<usize>,
}

#[derive(Deserialize)]
struct BandScanCase {
    name: String,
    thr: u8,
    min_px: usize,
    frames: Vec<ScanFrameCase>,
    output: Vec<(f64, f64)>,
}

#[derive(Deserialize)]
struct Rect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    value: u8,
}

#[derive(Deserialize)]
struct BandSpanCase {
    start: f64,
    frames: Vec<Vec<Rect>>,
}

#[derive(Deserialize, Clone)]
struct BandTrackCaseData {
    times: Vec<f64>,
    pixels: Vec<usize>,
    change: Vec<f64>,
}

impl BandTrackCaseData {
    fn track(&self) -> BandTrack {
        BandTrack {
            times: self.times.clone(),
            pixels: self.pixels.clone(),
            change: self.change.clone(),
        }
    }
}

#[derive(Deserialize)]
struct BandTrackCase {
    name: String,
    spans: Vec<BandSpanCase>,
    output: Option<BandTrackCaseData>,
}

#[derive(Deserialize)]
struct RgbRect {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
    r: u8,
    g: u8,
    b: u8,
}

#[derive(Deserialize)]
struct HardsubTopCase {
    name: String,
    a: f64,
    b: f64,
    thr: u8,
    min_px: usize,
    frames: Vec<Vec<RgbRect>>,
    row_hits: Vec<Vec<usize>>,
    y0: usize,
    top: Option<usize>,
    scan_start: String,
    scan_duration: String,
}

#[derive(Deserialize, Clone, Debug)]
struct CueCase {
    #[serde(rename = "from")]
    start: f64,
    to: f64,
    text: String,
}

impl CueCase {
    fn cue(&self) -> Cue {
        Cue::new(self.start, self.to, &self.text)
    }
}

#[derive(Deserialize)]
struct MergeCase {
    name: String,
    step: f64,
    duration: f64,
    band: Option<BandTrackCaseData>,
    seq: Vec<(f64, Vec<String>)>,
    output: Vec<CueCase>,
}

#[derive(Deserialize)]
struct ConsensusCase {
    name: String,
    readings: Vec<Vec<String>>,
    text: String,
}

#[derive(Deserialize)]
struct CleanCase {
    input: String,
    output: String,
}

#[derive(Deserialize)]
struct NonDialogueCase {
    name: String,
    cues: Vec<CueCase>,
    kept: Vec<CueCase>,
}

#[derive(Deserialize)]
struct AsrFillCase {
    name: String,
    asr: Vec<CueCase>,
    ocr: Vec<CueCase>,
    kept: Vec<CueCase>,
}

#[derive(Deserialize)]
struct ExtractCase {
    name: String,
    duration: f64,
    step: f64,
    region: String,
    intervals: Option<Vec<(f64, f64)>>,
    band: Option<BandTrackCaseData>,
    readings: Vec<(f64, Vec<String>)>,
    spans: Vec<(f64, f64)>,
    observed_region: String,
    output: Vec<CueCase>,
}

fn fixtures() -> Fixtures {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/ocr.json");
    serde_json::from_str(&fs::read_to_string(path).expect("fixture file")).expect("fixture JSON")
}

fn assert_close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() < EPS,
        "{context}: {actual} != {expected}"
    );
}

fn assert_pairs(actual: &[(f64, f64)], expected: &[(f64, f64)], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: pair count");
    for (index, ((left, right), (expected_left, expected_right))) in
        actual.iter().zip(expected).enumerate()
    {
        assert_close(*left, *expected_left, &format!("{context}[{index}] start"));
        assert_close(*right, *expected_right, &format!("{context}[{index}] end"));
    }
}

fn assert_cues(actual: &[Cue], expected: &[CueCase], context: &str) {
    assert_eq!(actual.len(), expected.len(), "{context}: cue count");
    for (index, (cue, expected)) in actual.iter().zip(expected).enumerate() {
        assert_close(
            cue.start,
            expected.start,
            &format!("{context}[{index}] from"),
        );
        assert_close(cue.end, expected.to, &format!("{context}[{index}] to"));
        assert_eq!(cue.text, expected.text, "{context}[{index}] text");
    }
}

fn scan_frame(spec: &ScanFrameCase) -> GrayFrame {
    let height = SCAN_Y1 - SCAN_Y0;
    let width = 1920;
    let bright = spec.bright.unwrap_or(80);
    let mut pixels = vec![0_u8; width * height];
    for &row in &spec.rows {
        for value in &mut pixels[row * width..row * width + bright] {
            *value = 255;
        }
    }
    GrayFrame::new(width, height, pixels).expect("scan frame")
}

fn band_frame(rects: &[Rect]) -> GrayFrame {
    let mut pixels = vec![0_u8; BAND_W * BAND_H];
    for rect in rects {
        for y in rect.y..rect.y + rect.h {
            for x in rect.x..rect.x + rect.w {
                pixels[y * BAND_W + x] = rect.value;
            }
        }
    }
    GrayFrame::new(BAND_W, BAND_H, pixels).expect("band frame")
}

fn rgb_frame(rects: &[RgbRect]) -> RgbFrame {
    let height = TOP_SCAN_Y1 - TOP_SCAN_Y0;
    let mut pixels = vec![0_u8; TOP_FRAME_W * height * 3];
    for rect in rects {
        for y in rect.y..rect.y + rect.h {
            for x in rect.x..rect.x + rect.w {
                let index = (y * TOP_FRAME_W + x) * 3;
                pixels[index] = rect.r;
                pixels[index + 1] = rect.g;
                pixels[index + 2] = rect.b;
            }
        }
    }
    RgbFrame::new(TOP_FRAME_W, height, pixels).expect("rgb frame")
}

fn assert_track(actual: &BandTrack, expected: &BandTrackCaseData, context: &str) {
    assert_eq!(
        actual.times.len(),
        expected.times.len(),
        "{context}: time count"
    );
    assert_eq!(actual.pixels, expected.pixels, "{context}: pixel areas");
    assert_eq!(
        actual.change.len(),
        expected.change.len(),
        "{context}: change count"
    );
    for (index, (value, expected)) in actual.times.iter().zip(&expected.times).enumerate() {
        assert_close(*value, *expected, &format!("{context}.times[{index}]"));
    }
    for (index, (value, expected)) in actual.change.iter().zip(&expected.change).enumerate() {
        assert!(
            (value - expected).abs() < 1e-12,
            "{context}.change[{index}]: {value} != {expected}"
        );
    }
}

#[test]
fn filter_strings_match_golden() {
    let fixtures = fixtures();
    assert_eq!(
        hardsub_ocr::band_filter(Region::Bottom),
        fixtures.filters.band,
        "band filter"
    );
    assert_eq!(
        hardsub_ocr::scan_filter(),
        fixtures.filters.scan,
        "scan filter"
    );
    assert_eq!(
        hardsub_ocr::rgb_top_filter(),
        fixtures.filters.top,
        "top filter"
    );
}

#[test]
fn frame_plan_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.frame_plan {
        let region = Region::from_name(&case.region).expect("known region");
        let plan = plan_frames(&case.spans, case.step, region);
        assert_eq!(plan.filter, case.filter, "{}: filter", case.name);
        assert_eq!(
            plan.spans.len(),
            case.span_plans.len(),
            "{}: span count",
            case.name
        );
        let mut labels = Vec::new();
        for (index, (span, expected)) in plan.spans.iter().zip(&case.span_plans).enumerate() {
            assert_eq!(
                span.count, expected.count,
                "{} span {index}: count",
                case.name
            );
            assert_eq!(
                span.seek_arg.as_deref(),
                expected.seek.as_deref(),
                "{} span {index}: seek",
                case.name
            );
            assert_eq!(
                span.duration_arg, expected.duration,
                "{} span {index}: duration",
                case.name
            );
            labels.extend(&span.samples);
        }
        assert_eq!(labels.len(), case.labels.len(), "{}: labels", case.name);
        for (index, (value, expected)) in labels.iter().zip(&case.labels).enumerate() {
            assert_close(*value, *expected, &format!("{} labels[{index}]", case.name));
        }
    }
}

#[test]
fn merge_spans_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.merge_spans {
        let output = merge_spans(&case.intervals, case.duration, case.gap);
        assert_pairs(&output, &case.output, &case.name);
    }
}

#[test]
fn band_scan_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.band_scan {
        let frames: Vec<GrayFrame> = case.frames.iter().map(scan_frame).collect();
        let output = scan_segments(&frames, case.thr, case.min_px, SCAN_FPS);
        assert_pairs(&output, &case.output, &case.name);
    }
}

#[test]
fn band_track_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.band_track {
        let spans: Vec<BandSpan> = case
            .spans
            .iter()
            .map(|span| BandSpan {
                start: span.start,
                frames: span.frames.iter().map(|rects| band_frame(rects)).collect(),
            })
            .collect();
        let actual = band_track(&spans);
        match (&actual, &case.output) {
            (Some(actual), Some(expected)) => assert_track(actual, expected, &case.name),
            (None, None) => {}
            _ => panic!("{}: band track presence differs", case.name),
        }
    }
}

#[test]
fn hardsub_top_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.hardsub_top {
        let frames: Vec<RgbFrame> = case.frames.iter().map(|rects| rgb_frame(rects)).collect();
        let rows = hardsub_rows(&frames, case.thr, case.min_px);
        let actual: Vec<Vec<usize>> = rows
            .iter()
            .map(|row| {
                row.iter()
                    .enumerate()
                    .filter(|(_, value)| **value)
                    .map(|(index, _)| index)
                    .collect()
            })
            .collect();
        assert_eq!(actual, case.row_hits, "{}: row hits", case.name);
        assert_eq!(
            hardsub_top(&frames, case.y0, case.thr, case.min_px),
            case.top,
            "{}: top",
            case.name
        );
        let window = scan_window(case.a, case.b);
        assert_eq!(
            window.start_arg(),
            case.scan_start,
            "{}: scan start",
            case.name
        );
        assert_eq!(
            window.duration_arg(),
            case.scan_duration,
            "{}: scan duration",
            case.name
        );
        assert_eq!(case.y0, TOP_SCAN_Y0, "{}: y0", case.name);
    }
}

#[test]
fn consensus_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.consensus {
        assert_eq!(
            consensus(&case.readings),
            case.text,
            "{}: consensus",
            case.name
        );
    }
}

#[test]
fn clean_line_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.clean {
        assert_eq!(
            clean_line(&case.input),
            case.output,
            "clean {:?}",
            case.input
        );
    }
}

#[test]
fn non_dialogue_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.non_dialogue {
        let cues: Vec<Cue> = case.cues.iter().map(CueCase::cue).collect();
        let kept = drop_non_dialogue(cues);
        assert_cues(&kept, &case.kept, &case.name);
    }
}

#[test]
fn asr_fill_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.asr_fill {
        let asr: Vec<Cue> = case.asr.iter().map(CueCase::cue).collect();
        let ocr: Vec<Cue> = case.ocr.iter().map(CueCase::cue).collect();
        let kept = asr_fill_cues(&asr, &ocr);
        assert_cues(&kept, &case.kept, &case.name);
    }
}

#[test]
fn merge_frames_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.merge {
        let band = case.band.as_ref().map(BandTrackCaseData::track);
        let cues = merge_frames(&case.seq, case.duration, case.step, band.as_ref());
        assert_cues(&cues, &case.output, &case.name);
    }
}

#[test]
fn extract_pipeline_matches_golden() {
    let fixtures = fixtures();
    for case in &fixtures.extract {
        let region = Region::from_name(&case.region).unwrap_or(Region::Bottom);
        assert_eq!(region.name(), case.observed_region, "{}: region", case.name);
        let spans = spans_for(case.intervals.as_deref(), case.duration, case.step);
        assert_pairs(&spans, &case.spans, &case.name);
        let band = case.band.as_ref().map(BandTrackCaseData::track);
        let cues = cues_from_readings(
            &case.readings,
            &spans,
            case.duration,
            case.step,
            band.as_ref(),
        );
        assert_cues(&cues, &case.output, &case.name);
    }
}

#[test]
fn observations_filter_and_sort() {
    let lines = vec![
        OcrLine {
            text: "  second  ".into(),
            y: 20.0,
            confidence: 0.9,
        },
        OcrLine {
            text: "low".into(),
            y: 5.0,
            confidence: 0.2,
        },
        OcrLine {
            text: "top".into(),
            y: 10.0,
            confidence: 0.45,
        },
        OcrLine {
            text: "   ".into(),
            y: 0.0,
            confidence: 1.0,
        },
    ];
    assert_eq!(lines_from_observations(&lines), vec!["top", "second"]);

    let frames = vec![
        FrameObservation {
            at: 0.0,
            lines: vec![OcrLine {
                text: "Hello there.".into(),
                y: 50.0,
                confidence: 0.9,
            }],
        },
        FrameObservation {
            at: 0.4,
            lines: vec![OcrLine {
                text: "Hello there.".into(),
                y: 50.0,
                confidence: 0.9,
            }],
        },
    ];
    let cues = merge_observations(&frames, 1.0, 0.4, None);
    assert_eq!(cues.len(), 1);
    assert_eq!(cues[0].text, "Hello there.");
}

#[test]
fn frames_from_bytes_ignores_partial_frame() {
    let mut bytes = vec![7_u8; 4];
    bytes.push(1);
    let frames = frames_from_bytes(&bytes, 2, 2);
    assert_eq!(frames.len(), 1);
    assert_eq!(frames[0].pixels, vec![7, 7, 7, 7]);
    assert_eq!(frames_from_bytes(&bytes, 0, 0).len(), 0);
}

#[test]
fn band_track_solidity_gate_and_edges() {
    let track = BandTrack {
        times: vec![0.0, 0.1, 0.2, 0.3],
        pixels: vec![0, 120, 120, 300],
        change: vec![1.0, 1.1, 0.95, 0.4],
    };
    assert_eq!(track.changed(0.0, 0.2), Some(0.0));
    assert_eq!(track.edge(0.0, 0.3), Some(0.1));
    assert_eq!(track.changed(0.2, 0.3), Some(0.0));
    assert_eq!(track.changed(0.3, 0.4), None);
}
