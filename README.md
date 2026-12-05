# hardsub-ocr

Extract burnt-in ("hard") subtitles from video into timed cues, with a
**pure-Rust PP-OCRv5** detector + recognizer running on
[candle](https://github.com/huggingface/candle).

- **OCR engine**: PP-OCRv5 *mobile* text detection (PP-LCNetV3 + DB) and
  recognition (PP-LCNetV3 + SVTR + CTC) implemented directly as candle modules.
  Runs on Metal on macOS (with a CPU fallback) and on CPU elsewhere.
- **Video pipeline**: samples frames over the intervals you choose, tracks the
  subtitle band in luma to find when a caption appears/changes/disappears,
  votes text across frames, merges duplicates, and drops non-dialogue text
  (codes, signage, title cards, call-to-action watermarks). Output is a list of
  `Cue { start, end, text }` in source-video seconds.
- **Engine-agnostic core**: the planning/voting/merging half does not depend on
  the OCR model. Anything implementing `FrameOcrEngine` can drive it.

## How it differs from ONNX-based crates

Crates such as [`oar-ocr`](https://crates.io/crates/oar-ocr) and
[`paddle-ocr-rs`](https://crates.io/crates/paddle-ocr-rs) run PaddleOCR models
through ONNX Runtime and cover more of the PaddleOCR model zoo and document
OCR tasks. This crate makes a narrower trade-off:

- No ONNX Runtime or other native ML library: the networks are written in Rust
  on candle, so the build is `cargo build` plus candle's own backends.
- Weights are the official PaddlePaddle **safetensors** releases on Hugging
  Face, loaded directly (no model conversion step).
- The focus is video subtitles: frame sampling, band tracking, temporal voting
  and cue timing, not general document layout.

If you need many model variants, table/layout analysis or ONNX-based
deployment, those crates are likely a better fit.

## Usage

```toml
[dependencies]
hardsub-ocr = { git = "https://github.com/magsubs/hardsub-ocr" }
```

```rust,no_run
use std::path::Path;
use hardsub_ocr::{CandleOcrEngine, FrameOcrOptions, Region, frame_ocr_cues};

// Downloads ~45 MB of weights into `models/` on first use (SHA-256 verified).
let mut engine = CandleOcrEngine::load(Path::new("models"))?;

let duration = 120.0; // seconds; probe it with ffprobe
let cues = frame_ocr_cues(
    Path::new("movie.mp4"),
    duration,
    Region::Bottom,          // or Region::Top / Region::Center
    Some(&mut engine),
    &FrameOcrOptions {
        intervals: Some(vec![(10.0, 40.0)]), // only scan these spans (None = whole video)
        ..FrameOcrOptions::default()
    },
    None,                    // optional ASR cues to fill gaps
)?;
for cue in cues {
    println!("{:.2} --> {:.2}  {}", cue.start, cue.end, cue.text);
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

Single images: `engine.read_image(&RgbImage::load(path)?)` returns `OcrLine`s
(text, vertical position, confidence).

Offline use: put the three files listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) into a directory and call
`CandleOcrEngine::load_offline(dir)`.

### Environment variables

| Variable | Effect |
|---|---|
| `HARDSUB_OCR_DEVICE=cpu\|metal` | Force a device (default: Metal on macOS if available, else CPU). |
| `HARDSUB_OCR_FFMPEG=/path/to/ffmpeg` | ffmpeg binary to use (default: `ffmpeg` on `PATH`). |
| `HARDSUB_OCR_ROTATE180=1` | Re-run recognition on a 180°-rotated crop when confidence < 0.9. |
| `HARDSUB_OCR_METAL_DW=0` | Disable the custom Metal depthwise-conv kernel (macOS). |

## Requirements

- Rust 1.88+ (edition 2024).
- `ffmpeg` on `PATH` (or `HARDSUB_OCR_FFMPEG`) for anything that reads video.
- Network access on first model load, unless you pre-populate the models
  directory and use `load_offline`.

## Limitations

- Only the PP-OCRv5 **mobile** det/rec models; no server models, no text-line
  orientation classifier (see `HARDSUB_OCR_ROTATE180`).
- Detection boxes are axis-aligned; rotated or curved text is not rectified.
- Heuristics (band position, dialogue filters, text voting) are tuned for
  horizontal subtitles in the bottom/top third of 16:9 video. The non-dialogue
  and ASR-fill filters are tuned for English/Latin-script subtitles.
- Accelerated only on Apple Metal; CUDA is not wired up.
- Not published to crates.io yet; API may change.

## Testing

```bash
cargo test                                   # deterministic tests, no model, no ffmpeg
cargo test --release --test ppocr_real -- --ignored --nocapture   # real model + ffmpeg
```

The real-model tests use a synthetic frame (`tests/fixtures/subtitle_frame.svg`).
Measured once on an Apple Silicon Mac (release build, this repo's test
`benchmark_steady_state`): 1280x245 subtitle band ≈ 66 ms/frame on Metal;
the single-frame test took ≈ 0.77 s on CPU (including the first-frame warm-up).
Treat these as anecdotal, not a benchmark.

## License

Except for `src/ppocr/`, this crate is licensed under either of
[Apache License 2.0](LICENSE-APACHE) or [MIT license](LICENSE-MIT) at your
option.

`src/ppocr/` (the PP-OCRv5 network and pre/post-processing) is a derivative of
PaddlePaddle PaddleOCR/PaddleX Apache-2.0 code and is licensed under
**Apache-2.0 only**. The downloaded model weights are Apache-2.0 as well. The
crate's SPDX expression is therefore `(MIT OR Apache-2.0) AND Apache-2.0`; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## 中文说明

`hardsub-ocr` 从视频中提取烧录（硬）字幕，输出带时间轴的字幕条目。
OCR 部分是用 Rust 在 candle 上重新实现的 PP-OCRv5 mobile 检测 + 识别网络，
不依赖 ONNX Runtime；macOS 上走 Metal，其他平台走 CPU。权重首次使用时从
PaddlePaddle 官方 Hugging Face 仓库下载（Apache-2.0，固定 revision 并校验
SHA-256），仓库本身不包含权重。抽帧依赖系统 `ffmpeg`。视频侧包括按区间抽帧、
字幕带亮度跟踪、多帧文本投票、去重合并以及非对白文本过滤。
目前只支持 mobile 模型、横排字幕，过滤规则主要针对英文/拉丁字母字幕。
