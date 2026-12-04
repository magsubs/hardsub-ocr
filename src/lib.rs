//! Burnt-in (hard) subtitle extraction from video, with a pure-Rust PP-OCRv5
//! engine on [candle](https://github.com/huggingface/candle).
//!
//! The crate has two halves:
//!
//! - **Deterministic pipeline**: frame planning over video intervals, luma
//!   subtitle-band statistics, multi-frame text voting, cue merging and
//!   dialogue filters. It is engine-agnostic: anything implementing
//!   [`FrameOcrEngine`] can feed it.
//! - **[`CandleOcrEngine`]**: PP-OCRv5 mobile detection + recognition
//!   implemented directly on candle (Metal on macOS, CPU elsewhere), using the
//!   official PaddlePaddle safetensors weights downloaded on first use.
//!
//! Frames are extracted with an external `ffmpeg` binary.
//!
//! ```no_run
//! use std::path::Path;
//! use hardsub_ocr::{CandleOcrEngine, FrameOcrOptions, Region, frame_ocr_cues};
//!
//! let mut engine = CandleOcrEngine::load(Path::new("models"))?;
//! let cues = frame_ocr_cues(
//!     Path::new("movie.mp4"),
//!     120.0,
//!     Region::Bottom,
//!     Some(&mut engine),
//!     &FrameOcrOptions::default(),
//!     None,
//! )?;
//! for cue in cues {
//!     println!("{:.2} --> {:.2} {}", cue.start, cue.end, cue.text);
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

pub mod cue;
pub mod decode;
pub mod engine;
pub mod filter;
pub mod gray;
pub mod media;
pub mod merge;
pub mod observe;
pub mod plan;
pub mod ppocr;
pub mod rgb;
pub mod similarity;
pub mod text;
pub mod timeline;

pub use cue::{Cue, CueKind, round2};
pub use ppocr::{CandleOcrEngine, ModelPolicy, OcrEngineError, RgbImage};

pub use decode::{
    DecodedGray, DecodedRgb, band_spans_from_video, decode_gray_frames, decode_rgb_frames,
    frames_from_bytes, frames_from_rgb_bytes, hardsub_top_from_video, rgb_top_filter,
    scan_segments_from_video,
};
pub use engine::{
    AsrFill, FrameOcrEngine, FrameOcrError, FrameOcrOptions, apply_asr_fill, frame_ocr_cues,
    frame_ocr_cues_from_observations,
};
pub use filter::{
    ENGLISH_FUNCTION_SHARE, NonDialogueReason, asr_fill_cues, dialogue_like_ocr_cue,
    drop_non_dialogue, non_dialogue_reason,
};
pub use gray::{
    BAND_CHANGE, BAND_H, BAND_MIN_PX, BAND_SOLID_PX, BAND_W, BandSpan, BandTrack, GrayFrame,
    SCAN_FPS, SCAN_Y0, SCAN_Y1, band_mask, band_track, scan_frame_hit, scan_segments,
};
pub use merge::merge_cues;
pub use merge::{cues_from_readings, merge_frames, with_span_gaps};
pub use observe::{
    FrameObservation, MIN_CONF, OcrLine, lines_from_observations, merge_observations,
};
pub use plan::{
    BAND_FPS, BAND_TIMEOUT_S, FramePlan, Region, STEP_S, SpanPlan, band_filter, crop_filter,
    merge_spans, plan_frames, regions_for, sample_filter, scan_filter, spans_for,
};
pub use rgb::{
    MIN_PX, RgbFrame, ScanWindow, TOP_FRAME_W, TOP_SCAN_Y0, TOP_SCAN_Y1, WHITE, hardsub_rows,
    hardsub_top, row_masks, scan_window,
};
pub use text::{
    LINE_RATIO, LOOSE_RATIO, SIMILAR_RATIO, clean_line, consensus, dialogue_line, letters, ratio,
    same_caption, same_line, scene_line, truncated,
};
pub use timeline::cleanup;

/// Compiles a regex literal that is known to be valid at build time.
#[allow(clippy::expect_used)]
pub(crate) fn static_regex(pattern: &str) -> regex::Regex {
    regex::Regex::new(pattern).expect("static regex literal is valid")
}
