//! Engine-agnostic frame OCR pipeline.
//!
//! The engine only turns a sampled JPEG into `OcrLine`s. All plan, voting,
//! band and timeline decisions are deterministic and live here.

use std::fmt;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use crate::cue::Cue;
use crate::timeline::{cleanup, retain_music_annotations};

use crate::decode::band_spans_from_video;
use crate::filter::asr_fill_cues;
use crate::gray::BandTrack;
use crate::merge::{cues_from_readings, merge_cues};
use crate::observe::{FrameObservation, OcrLine, lines_from_observations};
use crate::plan::{BAND_TIMEOUT_S, FramePlan, Region, STEP_S, plan_frames, spans_for};

/// A frame sampler engine. Production callers must provide one; `None` yields
/// `EngineMissing` rather than a fake empty success.
pub trait FrameOcrEngine {
    /// # Errors
    ///
    /// Returns a human-readable failure description. The failure surface is up
    /// to the implementation; the candle engine fails on missing models, SHA-256
    /// mismatches or inference errors.
    fn read(&mut self, frame: &Path) -> Result<Vec<OcrLine>, String>;

    /// Optional zero-disk-redecode fast-path when the caller already decoded RGB.
    fn read_rgb(&mut self, _image: &crate::RgbImage) -> Option<Result<Vec<OcrLine>, String>> {
        None
    }
}

impl<F> FrameOcrEngine for F
where
    F: FnMut(&Path) -> Result<Vec<OcrLine>, String>,
{
    fn read(&mut self, frame: &Path) -> Result<Vec<OcrLine>, String> {
        self(frame)
    }
}

#[derive(Debug, Clone)]
pub struct FrameOcrOptions {
    pub step: f64,
    pub intervals: Option<Vec<(f64, f64)>>,
    pub timeout: Duration,
}

impl Default for FrameOcrOptions {
    fn default() -> Self {
        Self {
            step: STEP_S,
            intervals: None,
            timeout: Duration::from_secs(BAND_TIMEOUT_S),
        }
    }
}

/// Optional ASR fill. `english` selects the English function-word filter;
/// otherwise every ASR cue is treated as a fill candidate.
#[derive(Debug, Clone, Copy)]
pub struct AsrFill<'a> {
    pub asr: &'a [Cue],
    pub english: bool,
}

#[derive(Debug)]
pub enum FrameOcrError {
    /// No engine was supplied; never return empty cues as success.
    EngineMissing,
    FfmpegMissing,
    TempDir(std::io::Error),
    CrossLanguageCalibrationRequiresModel,
}

impl fmt::Display for FrameOcrError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EngineMissing => formatter.write_str("OCR engine missing"),
            Self::FfmpegMissing => formatter.write_str("ffmpeg not found"),
            Self::TempDir(error) => write!(formatter, "temp dir failed: {error}"),
            Self::CrossLanguageCalibrationRequiresModel => {
                formatter.write_str("cross-language OCR calibration requires a model")
            }
        }
    }
}

impl std::error::Error for FrameOcrError {}

fn frames_nearly_identical(a: &crate::RgbImage, b: &crate::RgbImage) -> bool {
    if a.width != b.width
        || a.height != b.height
        || a.pixels.len() != b.pixels.len()
        || a.pixels.is_empty()
    {
        return false;
    }
    let mut sum_diff = 0u64;
    let mut count = 0u64;
    let mut idx = 0usize;
    while idx < a.pixels.len() {
        sum_diff += a.pixels[idx].abs_diff(b.pixels[idx]) as u64;
        count += 1;
        idx += 12;
    }
    (sum_diff as f64 / count as f64) < 3.0
}

fn read_frames(
    video: &Path,
    plan: &FramePlan,
    engine: &mut dyn FrameOcrEngine,
    timeout: Duration,
) -> Result<Vec<FrameObservation>, FrameOcrError> {
    let ffmpeg = crate::media::ffmpeg().ok_or(FrameOcrError::FfmpegMissing)?;
    let temp = tempfile::Builder::new()
        .prefix("hardsub-ocr-")
        .tempdir()
        .map_err(FrameOcrError::TempDir)?;
    let mut observations = Vec::new();
    for (index, span) in plan.spans.iter().enumerate() {
        let pattern = temp.path().join(format!("span-{index:03}-%05d.jpg"));
        let mut command = Command::new(&ffmpeg);
        command.args(["-hide_banner", "-loglevel", "error"]);
        if let Some(seek) = &span.seek_arg {
            command.arg("-ss").arg(seek);
        }
        command.arg("-i").arg(video);
        command.arg("-t").arg(&span.duration_arg);
        command.arg("-vf").arg(&plan.filter);
        command.arg("-frames:v").arg(span.count.to_string());
        command.args(["-q:v", "3", "-y"]);
        command.arg(&pattern);
        let Ok(output) = crate::media::run(&mut command, timeout) else {
            continue;
        };
        if !output.success() {
            continue;
        }
        let mut prev_img: Option<crate::RgbImage> = None;
        let mut prev_lines: Vec<OcrLine> = Vec::new();
        for (sample, at) in span.samples.iter().enumerate() {
            let frame = temp
                .path()
                .join(format!("span-{index:03}-{:05}.jpg", sample + 1));
            let lines = if frame.is_file() {
                if let Ok(img) = crate::RgbImage::load(&frame) {
                    if let Some(prev) = &prev_img
                        && frames_nearly_identical(prev, &img)
                    {
                        prev_lines.clone()
                    } else {
                        let out = engine
                            .read_rgb(&img)
                            .unwrap_or_else(|| engine.read(&frame))
                            .unwrap_or_default();
                        prev_img = Some(img);
                        prev_lines = out.clone();
                        out
                    }
                } else {
                    prev_img = None;
                    prev_lines.clear();
                    engine.read(&frame).unwrap_or_default()
                }
            } else {
                prev_img = None;
                prev_lines.clear();
                Vec::new()
            };
            observations.push(FrameObservation { at: *at, lines });
        }
    }
    Ok(observations)
}

/// Pure pipeline from deterministic observations to final cues.
#[must_use]
pub fn frame_ocr_cues_from_observations(
    observations: &[FrameObservation],
    spans: &[(f64, f64)],
    duration: f64,
    step: f64,
    band: Option<&BandTrack>,
    asr_fill: Option<AsrFill<'_>>,
) -> Vec<Cue> {
    let readings: Vec<(f64, Vec<String>)> = observations
        .iter()
        .map(|frame| (frame.at, lines_from_observations(&frame.lines)))
        .collect();
    let raw = cues_from_readings(&readings, spans, duration, step, band);
    let cleaned = cleanup(&retain_music_annotations(&raw), Some(duration));
    match asr_fill {
        Some(fill) if !cleaned.is_empty() => {
            apply_asr_fill(&cleaned, fill.asr, fill.english, duration)
        }
        _ => cleaned,
    }
}

/// Merges ASR fill cues into OCR cues, then runs timeline cleanup.
#[must_use]
pub fn apply_asr_fill(ocr: &[Cue], asr: &[Cue], english: bool, duration: f64) -> Vec<Cue> {
    let fills = if english {
        asr_fill_cues(asr, ocr)
    } else {
        asr.to_vec()
    };
    cleanup(&merge_cues(ocr, &fills, 0.35), Some(duration))
}

/// Runs frame OCR over `video` and returns timed cues. `engine = None` is a
/// typed failure rather than an empty success.
/// # Errors
///
/// `engine == None` returns `FrameOcrError::EngineMissing`; a missing ffmpeg or a
/// temp-dir failure returns the matching variant. Engine loading is the caller's
/// job. A failed extraction command only skips that span, and a missing frame or
/// failed `engine.read` records an empty observation instead of an error.
pub fn frame_ocr_cues(
    video: &Path,
    duration: f64,
    region: Region,
    engine: Option<&mut dyn FrameOcrEngine>,
    options: &FrameOcrOptions,
    asr_fill: Option<AsrFill<'_>>,
) -> Result<Vec<Cue>, FrameOcrError> {
    let engine = engine.ok_or(FrameOcrError::EngineMissing)?;
    let spans = spans_for(options.intervals.as_deref(), duration, options.step);
    let plan = plan_frames(&spans, options.step, region);
    let observations = read_frames(video, &plan, engine, options.timeout)?;
    let band = if !observations.is_empty() && options.step < 1.0 {
        band_spans_from_video(video, &spans, region)
    } else {
        None
    };
    Ok(frame_ocr_cues_from_observations(
        &observations,
        &spans,
        duration,
        options.step,
        band.as_ref(),
        asr_fill,
    ))
}

#[cfg(test)]
mod tests {
    use super::frames_nearly_identical;
    use crate::RgbImage;

    #[test]
    fn frames_nearly_identical_detects_static_vs_subtitle_change() {
        let a = RgbImage {
            width: 64,
            height: 32,
            pixels: vec![20u8; 64 * 32 * 3],
        };
        let mut b = a.clone();
        b.pixels[0] = 22;
        assert!(frames_nearly_identical(&a, &b));

        let mut c = a.clone();
        for px in &mut c.pixels[64 * 16 * 3..] {
            *px = 230;
        }
        assert!(!frames_nearly_identical(&a, &c));
    }
}
