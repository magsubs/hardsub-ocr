//! Frame sampling plan, identical to `hardsub_ocr.read_frames`.
//!
//! The filter string carries `round=up` on purpose. With ffmpeg's default
//! rounding the sample lands about half an output frame after the nominal
//! timestamp (measured +0.16 s at 2.5 fps), which made every OCR cue start
//! ~0.2 s early. Labels below stay on the nominal grid.

use crate::cue::round2;

pub const STEP_S: f64 = 0.4;
pub const BAND_FPS: f64 = 10.0;
pub const BAND_W: usize = 480;
pub const BAND_H: usize = 90;
pub const SCAN_FPS: f64 = 2.5;
pub const SCAN_Y0: usize = 840;
pub const SCAN_Y1: usize = 1000;
pub const BAND_TIMEOUT_S: u64 = 1800;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Region {
    Bottom,
    Top,
    Center,
}

impl Region {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::Bottom => "bottom",
            Self::Top => "top",
            Self::Center => "center",
        }
    }

    /// `(crop start as a height fraction, crop height fraction)`.
    #[must_use]
    pub fn fractions(self) -> (f64, f64) {
        match self {
            Self::Bottom => (0.66, 0.34),
            Self::Top => (0.0, 0.34),
            Self::Center => (0.30, 0.40),
        }
    }

    #[must_use]
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "bottom" => Some(Self::Bottom),
            "top" => Some(Self::Top),
            "center" => Some(Self::Center),
            _ => None,
        }
    }
}

/// Visual-classifier location → regions to scan; unknown falls back to bottom.
pub fn regions_for(location: Option<&str>) -> Vec<Region> {
    if location == Some("mixed") {
        return vec![Region::Top, Region::Bottom];
    }
    vec![
        location
            .and_then(Region::from_name)
            .unwrap_or(Region::Bottom),
    ]
}

/// `crop=iw:ih*{height:.2f}:0:ih*{y0:.2f}`.
#[must_use]
pub fn crop_filter(region: Region) -> String {
    let (y0, height) = region.fractions();
    format!("crop=iw:ih*{height:.2}:0:ih*{y0:.2}")
}

/// OCR frame filter (`scale=1280:-1`).
#[must_use]
pub fn sample_filter(step: f64, region: Region) -> String {
    format!(
        "fps={:.6}:start_time=0:round=up,{},scale=1280:-1",
        1.0 / step,
        crop_filter(region)
    )
}

/// Subtitle-band luma filter at `BAND_FPS`.
#[must_use]
pub fn band_filter(region: Region) -> String {
    format!(
        "fps={BAND_FPS}:start_time=0:round=up,{},scale={BAND_W}:{BAND_H},format=gray",
        crop_filter(region)
    )
}

/// Full-width luma scan used by `hardsub_segments`.
#[must_use]
pub fn scan_filter() -> String {
    let height = SCAN_Y1 - SCAN_Y0;
    format!(
        "fps={SCAN_FPS}:start_time=0:round=up,scale=1920:1080,\
         crop=1920:{height}:0:{SCAN_Y0},format=gray"
    )
}

#[derive(Debug, Clone, PartialEq)]
pub struct SpanPlan {
    pub start: f64,
    pub end: f64,
    pub count: usize,
    /// Nominal sample labels, `round(start + k * step, 2)`.
    pub samples: Vec<f64>,
    /// `-ss` argument; omitted when `start <= 0`.
    pub seek_arg: Option<String>,
    /// `-t` argument.
    pub duration_arg: String,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FramePlan {
    pub filter: String,
    pub spans: Vec<SpanPlan>,
}

/// One plan per span, exactly the counts and labels `read_frames` records.
#[must_use]
pub fn plan_frames(spans: &[(f64, f64)], step: f64, region: Region) -> FramePlan {
    let spans = spans
        .iter()
        .map(|&(start, end)| {
            let count = (((end - start) / step).ceil() as usize).max(1);
            SpanPlan {
                start,
                end,
                count,
                samples: (0..count)
                    .map(|k| round2(start + k as f64 * step))
                    .collect(),
                seek_arg: (start > 0.0).then(|| format!("{start:.3}")),
                duration_arg: format!("{:.3}", end - start),
            }
        })
        .collect();
    FramePlan {
        filter: sample_filter(step, region),
        spans,
    }
}

/// Normalize, clamp to duration and merge touching ranges; bad values skipped.
#[must_use]
pub fn merge_spans(intervals: &[(f64, f64)], duration: f64, gap: f64) -> Vec<(f64, f64)> {
    let mut ranges: Vec<(f64, f64)> = intervals
        .iter()
        .filter(|(start, end)| {
            start.is_finite() && end.is_finite() && start < end && *end > 0.0 && *start < duration
        })
        .map(|&(start, end)| (start.max(0.0), end.min(duration)))
        .collect();
    ranges.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let mut merged: Vec<(f64, f64)> = Vec::new();
    for (start, end) in ranges {
        match merged.last_mut() {
            Some(last) if start <= last.1 + gap => last.1 = last.1.max(end),
            _ => merged.push((start, end)),
        }
    }
    merged.retain(|(start, end)| start < end);
    merged
}

/// Scanned spans: explicit intervals merged with `gap = step`, else the whole video.
#[must_use]
pub fn spans_for(intervals: Option<&[(f64, f64)]>, duration: f64, step: f64) -> Vec<(f64, f64)> {
    match intervals {
        Some(intervals) => merge_spans(intervals, duration, step),
        None => vec![(0.0, duration)],
    }
}
