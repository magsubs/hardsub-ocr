//! RGB measurement of the top edge of a burnt-in subtitle band.
//!
//! White and yellow hard subtitles need colour; the luma `GrayFrame` path
//! cannot represent yellow. This module stays pure and leaves decoding to the
//! adapter.

/// Full-frame width the scan pipeline normalizes to.
pub const TOP_FRAME_W: usize = 1920;
/// Scan band `y0` (inclusive) and `y1` (exclusive) in 1080p coordinates.
pub const TOP_SCAN_Y0: usize = 760;
pub const TOP_SCAN_Y1: usize = 1050;
pub const WHITE: u8 = 245;
pub const MIN_PX: usize = 50;

const YELLOW_RED: u8 = 180;
const YELLOW_GREEN: u8 = 160;
const YELLOW_BLUE: u8 = 100;

/// One decoded `format=rgb24` frame.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbFrame {
    pub width: usize,
    pub height: usize,
    /// Interleaved RGB bytes: `((row * width) + x) * 3`.
    pub pixels: Vec<u8>,
}

impl RgbFrame {
    #[must_use]
    pub fn new(width: usize, height: usize, pixels: Vec<u8>) -> Option<Self> {
        (pixels.len() == width * height * 3).then_some(Self {
            width,
            height,
            pixels,
        })
    }
}

/// Per-row white/yellow text masks for one frame.
#[must_use]
pub fn row_masks(frame: &RgbFrame, thr: u8, min_px: usize) -> Vec<bool> {
    let width = frame.width;
    let wide = 0.4 * width as f64;
    let yellow_min = 8.max(min_px / 5);
    (0..frame.height)
        .map(|row| {
            let mut white = 0;
            let mut yellow = 0;
            for x in 0..width {
                let index = (row * width + x) * 3;
                let (red, green, blue) = (
                    frame.pixels[index],
                    frame.pixels[index + 1],
                    frame.pixels[index + 2],
                );
                if red > thr && green > thr && blue > thr {
                    white += 1;
                }
                if red > YELLOW_RED && green > YELLOW_GREEN && blue < YELLOW_BLUE {
                    yellow += 1;
                }
            }
            (white > min_px && (white as f64) < wide)
                || (yellow > yellow_min && (yellow as f64) < wide)
        })
        .collect()
}

/// Row masks for a segment's frames.
#[must_use]
pub fn hardsub_rows(frames: &[RgbFrame], thr: u8, min_px: usize) -> Vec<Vec<bool>> {
    frames
        .iter()
        .map(|frame| row_masks(frame, thr, min_px))
        .collect()
}

/// Smallest measured top edge in a segment, or `None` when no frame has a
/// rising edge. Row 0 is never a top: a bright picture can press into the
/// band top, so only `rows[j] & !rows[j - 1]` counts.
#[must_use]
pub fn hardsub_top(frames: &[RgbFrame], y0: usize, thr: u8, min_px: usize) -> Option<usize> {
    let mut top: Option<usize> = None;
    for rows in hardsub_rows(frames, thr, min_px) {
        for index in 1..rows.len() {
            if rows[index] && !rows[index - 1] {
                let candidate = y0 + index;
                top = Some(top.map_or(candidate, |current| current.min(candidate)));
                break;
            }
        }
    }
    top
}

/// Scan window for one segment: inset by 0.05 s when long enough, and decode
/// at least 0.4 s.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScanWindow {
    pub start: f64,
    pub end: f64,
    pub duration: f64,
}

impl ScanWindow {
    /// `-ss` argument, formatted with two decimals.
    #[must_use]
    pub fn start_arg(&self) -> String {
        format!("{:.2}", self.start)
    }

    /// `-t` argument, formatted with two decimals.
    #[must_use]
    pub fn duration_arg(&self) -> String {
        format!("{:.2}", self.duration)
    }
}

#[must_use]
pub fn scan_window(a: f64, b: f64) -> ScanWindow {
    let (start, end) = if b - a > 0.3 {
        (a + 0.05, b - 0.05)
    } else {
        (a, b)
    };
    ScanWindow {
        start,
        end,
        duration: 0.4_f64.max(end - start),
    }
}
