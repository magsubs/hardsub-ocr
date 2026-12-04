//! Thin ffmpeg rawvideo adapter; all decisions live in the pure modules.

use std::io;
use std::path::Path;
use std::process::Command;
use std::time::Duration;

use crate::gray::{BandSpan, BandTrack, GrayFrame, band_track, scan_segments};
use crate::plan::{BAND_H, BAND_TIMEOUT_S, BAND_W, Region, SCAN_FPS, band_filter, scan_filter};
use crate::rgb::{RgbFrame, TOP_FRAME_W, TOP_SCAN_Y0, TOP_SCAN_Y1, hardsub_top, scan_window};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedGray {
    pub frames: Vec<GrayFrame>,
    /// False when ffmpeg exited non-zero (partial output may still be present).
    pub success: bool,
}

/// Splits fixed-size luma frames; a trailing partial frame is ignored.
#[must_use]
pub fn frames_from_bytes(bytes: &[u8], width: usize, height: usize) -> Vec<GrayFrame> {
    let size = width * height;
    if size == 0 {
        return Vec::new();
    }
    // `chunks_exact(size)` yields exactly `size` bytes per chunk, so `new` never returns None.
    bytes
        .chunks_exact(size)
        .filter_map(|chunk| GrayFrame::new(width, height, chunk.to_vec()))
        .collect()
}

/// # Errors
///
/// Returns `std::io::Error` when ffmpeg is not found (`ErrorKind::NotFound`) or
/// when spawning, waiting, killing or reading the child fails. A timeout is
/// **not** an error: the result is `Ok` with `success == false` and possibly
/// incomplete frames, so callers must check `DecodedGray::success`.
pub fn decode_gray_frames(
    video: &Path,
    start: Option<f64>,
    duration: Option<f64>,
    filter: &str,
    width: usize,
    height: usize,
    timeout: Duration,
) -> io::Result<DecodedGray> {
    let ffmpeg = crate::media::ffmpeg()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "ffmpeg not found"))?;
    let mut command = Command::new(ffmpeg);
    command.args(["-v", "error"]);
    if let Some(start) = start.filter(|start| *start > 0.0) {
        command.arg("-ss").arg(format!("{start:.3}"));
    }
    command.arg("-i").arg(video);
    if let Some(duration) = duration {
        command.arg("-t").arg(format!("{duration:.3}"));
    }
    command.args(["-vf", filter, "-f", "rawvideo", "-"]);
    let output = crate::media::run(&mut command, timeout)?;
    Ok(DecodedGray {
        frames: frames_from_bytes(&output.stdout, width, height),
        success: output.success(),
    })
}

/// Band track over `spans`: one decode per span, `None` on any decode failure.
#[must_use]
pub fn band_spans_from_video(
    video: &Path,
    spans: &[(f64, f64)],
    region: Region,
) -> Option<BandTrack> {
    let mut decoded = Vec::new();
    for &(start, end) in spans {
        let output = decode_gray_frames(
            video,
            Some(start),
            Some(end - start),
            &band_filter(region),
            BAND_W,
            BAND_H,
            Duration::from_secs(BAND_TIMEOUT_S),
        )
        .ok()?;
        if !output.success {
            return None;
        }
        decoded.push(BandSpan {
            start,
            frames: output.frames,
        });
    }
    band_track(&decoded)
}

/// Coarse hard-subtitle scan: parse whatever ffmpeg produced, even on
/// non-zero exit, and turn frame hits into time ranges.
/// # Errors
///
/// Same as [`decode_gray_frames`]: only a missing ffmpeg or a child-process/pipe
/// failure is `Err`; a timeout returns `Ok` with `success == false`.
pub fn scan_segments_from_video(
    video: &Path,
    thr: u8,
    min_px: usize,
    timeout: Duration,
) -> io::Result<Vec<(f64, f64)>> {
    let output = decode_gray_frames(
        video,
        None,
        None,
        &scan_filter(),
        1920,
        crate::plan::SCAN_Y1 - crate::plan::SCAN_Y0,
        timeout,
    )?;
    Ok(scan_segments(&output.frames, thr, min_px, SCAN_FPS))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DecodedRgb {
    pub frames: Vec<RgbFrame>,
    /// False when ffmpeg exited non-zero (partial output may still be present).
    pub success: bool,
}

/// Splits fixed-size interleaved RGB frames; a trailing partial frame is ignored.
#[must_use]
pub fn frames_from_rgb_bytes(bytes: &[u8], width: usize, height: usize) -> Vec<RgbFrame> {
    let size = width * height * 3;
    if size == 0 {
        return Vec::new();
    }
    // `chunks_exact(size)` yields exactly `size` bytes per chunk, so `new` never returns None.
    bytes
        .chunks_exact(size)
        .filter_map(|chunk| RgbFrame::new(width, height, chunk.to_vec()))
        .collect()
}

/// RGB decode of one segment: always `-ss`, two-decimal `-ss`/`-t`, RGB24.
/// # Errors
///
/// Same failure modes as [`decode_gray_frames`]: ffmpeg missing or the process
/// runner failing. A timeout is still `Ok` with `success == false`.
pub fn decode_rgb_frames(
    video: &Path,
    start: f64,
    duration: f64,
    filter: &str,
    width: usize,
    height: usize,
    timeout: Duration,
) -> io::Result<DecodedRgb> {
    let ffmpeg = crate::media::ffmpeg()
        .ok_or_else(|| io::Error::new(io::ErrorKind::NotFound, "ffmpeg not found"))?;
    let mut command = Command::new(ffmpeg);
    command.args(["-v", "error"]);
    command.arg("-ss").arg(format!("{start:.2}"));
    command.arg("-i").arg(video);
    command.arg("-t").arg(format!("{duration:.2}"));
    command.args(["-vf", filter, "-f", "rawvideo", "-"]);
    let output = crate::media::run(&mut command, timeout)?;
    Ok(DecodedRgb {
        frames: frames_from_rgb_bytes(&output.stdout, width, height),
        success: output.success(),
    })
}

/// ffmpeg filter for the 760..1050 RGB scan band (1080p coordinates).
#[must_use]
pub fn rgb_top_filter() -> String {
    let band = TOP_SCAN_Y1 - TOP_SCAN_Y0;
    format!(
        "fps={SCAN_FPS}:start_time=0:round=up,scale=1920:1080,\
         crop=1920:{band}:0:{TOP_SCAN_Y0},format=rgb24"
    )
}

/// Decode one segment `[a, b]` of `video` and measure its subtitle top edge.
/// # Errors
///
/// Propagates [`decode_rgb_frames`] errors (ffmpeg missing, child-process or pipe
/// failure). A timeout yields `Ok` with incomplete frames.
pub fn hardsub_top_from_video(
    video: &Path,
    a: f64,
    b: f64,
    thr: u8,
    min_px: usize,
    timeout: Duration,
) -> io::Result<Option<usize>> {
    let window = scan_window(a, b);
    let output = decode_rgb_frames(
        video,
        window.start,
        window.duration,
        &rgb_top_filter(),
        TOP_FRAME_W,
        TOP_SCAN_Y1 - TOP_SCAN_Y0,
        timeout,
    )?;
    Ok(hardsub_top(&output.frames, TOP_SCAN_Y0, thr, min_px))
}
