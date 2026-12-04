//! Real PP-OCR inference on a synthetic frame (`tests/fixtures/subtitle_frame.svg`
//! rendered to PNG; no third-party footage).
//!
//! Ignored by default because the first run downloads ~45 MB of weights from
//! Hugging Face and the pipeline tests need ffmpeg. Run explicitly:
//!
//! ```text
//! cargo test --release --test ppocr_real -- --ignored --nocapture
//! ```
//!
//! Set `HARDSUB_OCR_MODELS` to reuse an existing weights directory.

#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use hardsub_ocr::{
    CandleOcrEngine, FrameOcrOptions, ModelPolicy, Region, RgbImage, frame_ocr_cues,
};

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/subtitle_frame.png")
}

fn models_dir() -> PathBuf {
    std::env::var_os("HARDSUB_OCR_MODELS")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("target/ocr-models"))
}

fn engine() -> CandleOcrEngine {
    CandleOcrEngine::load_with(&models_dir(), ModelPolicy::Download).expect("load PP-OCR")
}

#[test]
#[ignore = "downloads PP-OCR weights; needs ffmpeg"]
fn recognizes_synthetic_subtitle_frame() {
    let image = RgbImage::load(&fixture()).unwrap();
    let mut engine = engine();
    let started = Instant::now();
    let lines = engine.read_image(&image).unwrap();
    let elapsed = started.elapsed();
    eprintln!(
        "device={} elapsed={elapsed:?} lines={lines:?}",
        engine.device_name()
    );
    let text = lines
        .iter()
        .map(|line| line.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    assert!(text.contains("going now"), "recognized {text:?}");
    assert!(
        lines.iter().any(|line| line.y > image.height as f64 * 0.66),
        "expected a lower-band line: {lines:?}"
    );
}

#[test]
#[ignore = "downloads PP-OCR weights; needs ffmpeg"]
fn frame_ocr_pipeline_recognizes_synthetic_video() {
    let directory = tempfile::tempdir().unwrap();
    let video = directory.path().join("hardsub.mp4");
    let ffmpeg = hardsub_ocr::media::ffmpeg().expect("ffmpeg");
    let status = Command::new(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-loop", "1", "-i"])
        .arg(fixture())
        .args(["-t", "1.6", "-r", "5", "-pix_fmt", "yuv420p", "-y"])
        .arg(&video)
        .status()
        .expect("run ffmpeg");
    assert!(status.success());

    let mut engine = engine();
    let started = Instant::now();
    let cues = frame_ocr_cues(
        &video,
        1.6,
        Region::Bottom,
        Some(&mut engine),
        &FrameOcrOptions::default(),
        None,
    )
    .unwrap();
    let elapsed = started.elapsed();
    eprintln!("pipeline elapsed={elapsed:?} cues={cues:?}");
    let text = cues
        .iter()
        .map(|cue| cue.text.as_str())
        .collect::<Vec<_>>()
        .join(" | ");
    assert!(text.contains("going now"), "pipeline recognized {text:?}");
}

#[test]
#[ignore = "release benchmark; downloads weights and needs ffmpeg"]
fn benchmark_steady_state() {
    const STEADY_FRAMES: usize = 12;
    let directory = tempfile::tempdir().unwrap();
    let band = directory.path().join("band.png");
    let ffmpeg = hardsub_ocr::media::ffmpeg().expect("ffmpeg");
    let status = Command::new(&ffmpeg)
        .args(["-hide_banner", "-loglevel", "error", "-i"])
        .arg(fixture())
        .args([
            "-vf",
            "crop=iw:ih*0.34:0:ih*0.66,scale=1280:-1",
            "-frames:v",
            "1",
            "-y",
        ])
        .arg(&band)
        .status()
        .expect("run ffmpeg");
    assert!(status.success());

    let load_started = Instant::now();
    let mut engine = engine();
    let load_elapsed = load_started.elapsed();

    for (label, image) in [
        ("full", RgbImage::load(&fixture()).unwrap()),
        ("band", RgbImage::load(&band).unwrap()),
    ] {
        let first_started = Instant::now();
        let first = engine.read_image(&image).unwrap();
        let first_elapsed = first_started.elapsed();
        let steady_started = Instant::now();
        for _ in 0..STEADY_FRAMES {
            let lines = engine.read_image(&image).unwrap();
            assert!(!lines.is_empty(), "{label}: lost the subtitle");
        }
        let steady_elapsed = steady_started.elapsed();
        let ms_per_frame = steady_elapsed.as_secs_f64() * 1000.0 / STEADY_FRAMES as f64;
        let fps = STEADY_FRAMES as f64 / steady_elapsed.as_secs_f64();
        eprintln!(
            "{label} {}x{} first_lines={} model_load={load_elapsed:?} first_frame={first_elapsed:?} steady_frames={STEADY_FRAMES} steady_elapsed={steady_elapsed:?} ms_per_frame={ms_per_frame:.2} fps={fps:.2}",
            image.width,
            image.height,
            first.len(),
        );
    }
}
