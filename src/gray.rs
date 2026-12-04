//! Luma pixel statistics from `hardsub_ocr.band_track` and
//! `hardsub_layout.hardsub_segments`.

use crate::plan::BAND_FPS;

pub const BAND_CHANGE: f64 = 0.9;
pub const BAND_SOLID_PX: usize = 150;
pub const BAND_MIN_PX: usize = 40;
pub use crate::plan::{BAND_H, BAND_W, SCAN_FPS, SCAN_Y0, SCAN_Y1};

/// One decoded `format=gray` frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrayFrame {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl GrayFrame {
    #[must_use]
    pub fn new(width: usize, height: usize, pixels: Vec<u8>) -> Option<Self> {
        (pixels.len() == width * height).then_some(Self {
            width,
            height,
            pixels,
        })
    }
}

/// Frames decoded for one band span; `start` is the span's seek time.
#[derive(Debug, Clone, PartialEq)]
pub struct BandSpan {
    pub start: f64,
    pub frames: Vec<GrayFrame>,
}

/// `(y >= 200) & near(dark)` where `dark = y <= 70` and `near` is 4-neighbour.
#[must_use]
pub fn band_mask(frame: &GrayFrame) -> Vec<bool> {
    let (width, height) = (frame.width, frame.height);
    let dark: Vec<bool> = frame.pixels.iter().map(|&value| value <= 70).collect();
    let mut near = dark.clone();
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            if dark[index] {
                continue;
            }
            near[index] = (y > 0 && dark[index - width])
                || (y + 1 < height && dark[index + width])
                || (x > 0 && dark[index - 1])
                || (x + 1 < width && dark[index + 1]);
        }
    }
    frame
        .pixels
        .iter()
        .enumerate()
        .map(|(index, &value)| value >= 200 && near[index])
        .collect()
}

#[derive(Debug, Clone, PartialEq)]
pub struct BandTrack {
    pub times: Vec<f64>,
    pub pixels: Vec<usize>,
    pub change: Vec<f64>,
}

impl BandTrack {
    /// Largest change in `(after, upto]` where both masks are solid; `None`
    /// when no band frame falls in the window.
    #[must_use]
    pub fn changed(&self, after: f64, upto: f64) -> Option<f64> {
        let mut found = false;
        let mut best = 0.0_f64;
        for (index, &time) in self.times.iter().enumerate() {
            if !(time > after && time <= upto) {
                continue;
            }
            found = true;
            if index > 0
                && self.pixels[index].min(self.pixels[index - 1]) >= BAND_SOLID_PX
                && self.change[index] > best
            {
                best = self.change[index];
            }
        }
        found.then_some(best)
    }

    /// Time of the strongest change above `BAND_CHANGE` in `(after, upto]`.
    #[must_use]
    pub fn edge(&self, after: f64, upto: f64) -> Option<f64> {
        let mut best: Option<(f64, f64)> = None;
        for (&time, &change) in self.times.iter().zip(&self.change) {
            if time > after
                && time <= upto
                && change >= BAND_CHANGE
                && best.is_none_or(|(_, score)| change > score)
            {
                best = Some((time, change));
            }
        }
        best.map(|(time, _)| time)
    }
}

/// Python `round(value, 3)` through the correctly rounded decimal formatter.
pub(crate) fn round3(value: f64) -> f64 {
    format!("{value:.3}").parse().unwrap_or(value)
}

/// Builds the per-frame mask statistics. `previous` deliberately carries
/// across spans.
#[must_use]
pub fn band_track(spans: &[BandSpan]) -> Option<BandTrack> {
    let first = spans.iter().find_map(|span| span.frames.first())?;
    let (width, height) = (first.width, first.height);
    let mut track = BandTrack {
        times: Vec::new(),
        pixels: Vec::new(),
        change: Vec::new(),
    };
    for span in spans {
        let mut previous: Option<(usize, Vec<bool>)> = None;
        for (index, frame) in span.frames.iter().enumerate() {
            if frame.width != width || frame.height != height {
                return None;
            }
            let mask = band_mask(frame);
            let area = mask.iter().filter(|&&value| value).count();
            let score = match &previous {
                None => 1.0,
                Some((previous_area, previous_mask)) => {
                    let changed = mask
                        .iter()
                        .zip(previous_mask)
                        .filter(|(left, right)| left != right)
                        .count();
                    let denominator = area.max(*previous_area).max(BAND_MIN_PX);
                    changed as f64 / denominator as f64
                }
            };
            track
                .times
                .push(round3(span.start + index as f64 / BAND_FPS));
            track.pixels.push(area);
            track.change.push(score);
            previous = Some((area, mask));
        }
    }
    (!track.times.is_empty()).then_some(track)
}

/// `(frame > thr).sum(axis=2) > min_px` for any row.
#[must_use]
pub fn scan_frame_hit(frame: &GrayFrame, thr: u8, min_px: usize) -> bool {
    let (width, height) = (frame.width, frame.height);
    (0..height).any(|row| {
        frame.pixels[row * width..(row + 1) * width]
            .iter()
            .filter(|&&value| value > thr)
            .count()
            > min_px
    })
}

/// Runs of hit frames → half-open time intervals at `fps`.
#[must_use]
pub fn scan_segments(frames: &[GrayFrame], thr: u8, min_px: usize, fps: f64) -> Vec<(f64, f64)> {
    let mut segments = Vec::new();
    let mut start: Option<usize> = None;
    for (index, hit) in frames
        .iter()
        .map(|frame| scan_frame_hit(frame, thr, min_px))
        .chain(std::iter::once(false))
        .enumerate()
    {
        if hit && start.is_none() {
            start = Some(index);
        } else if !hit && let Some(first) = start.take() {
            segments.push((first as f64 / fps, index as f64 / fps));
        }
    }
    segments
}
