// SPDX-License-Identifier: Apache-2.0
// Derived from PaddlePaddle PaddleOCR/PaddleX (Apache-2.0); licensed under Apache-2.0 only,
// unlike the rest of this crate. See THIRD_PARTY_NOTICES.md.

//! Candle PP-OCRv5 mobile detector + recognizer behind `FrameOcrEngine`.
//!
//! Models are the official Apache-2.0 safetensors published by PaddlePaddle on
//! Hugging Face. Weights are cached in a caller-chosen directory, verified by
//! SHA-256, and loaded with candle only: no ONNX runtime, no system OCR.

mod det;
mod lcnet;
#[cfg(target_os = "macos")]
mod metal_dw;
mod nn;
mod rec;

use std::collections::HashMap;
use std::fmt;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{LazyLock, Mutex};
use std::time::Duration;

use candle_core::{Device, Tensor};
use sha2::{Digest, Sha256};

use crate::engine::FrameOcrEngine;
use crate::observe::{MIN_CONF, OcrLine};

/// Line grouping / filtering constants (RapidOCR-style adapter).
const ROW_TOLERANCE: f64 = 18.0;
const TOP_MARGIN: f64 = 30.0;
/// RapidOCR's default 180° classifier threshold (`cls_thresh`).
const CLS_CONFIDENCE: f32 = 0.9;

/// Default detector long side (`DetResizeForTest(resize_long=960)`).
pub const DET_LONG_SIDE: usize = det::DET_LIMIT;

const DET_FILE: &str = "pp-ocrv5-mobile-det.safetensors";
const REC_FILE: &str = "pp-ocrv5-mobile-rec.safetensors";
const CHARSET_FILE: &str = "pp-ocrv5-mobile-rec-charset.json";

struct Asset {
    file: &'static str,
    url: &'static str,
    sha256: &'static str,
}

/// Apache-2.0 weights published by PaddlePaddle on Hugging Face, pinned to a
/// repository revision and verified by SHA-256.
const ASSETS: [Asset; 3] = [
    Asset {
        file: DET_FILE,
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_safetensors/resolve/c5041d225cf951ff06900ab81a3c7d543c45e2ad/model.safetensors",
        sha256: "c49eea87d579f931c79bf29ac1ffb1b3166f86f6811b8e46b982bb66e3f0f287",
    },
    Asset {
        file: REC_FILE,
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_safetensors/resolve/485a9a9781535ad477de3b1eea5f96a2e7300d8d/model.safetensors",
        sha256: "0bce74901be5dc8aef6d62a09eef40e46d9687fe7b087b37639e80f5d80219a3",
    },
    Asset {
        file: CHARSET_FILE,
        url: "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_rec_safetensors/resolve/485a9a9781535ad477de3b1eea5f96a2e7300d8d/preprocessor_config.json",
        sha256: "66c17f46fe813495d27e2c246de2256b5d7388780b8c87861f0fb47c5043427f",
    },
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelPolicy {
    /// Download missing assets on first use.
    Download,
    /// Never touch the network; report the exact missing files instead.
    Offline,
}

#[derive(Debug)]
pub enum OcrEngineError {
    MissingModels {
        dir: PathBuf,
        files: Vec<String>,
    },
    DigestMismatch {
        path: PathBuf,
        expected: String,
        actual: String,
    },
    Download {
        url: String,
        message: String,
    },
    Io {
        path: PathBuf,
        source: std::io::Error,
    },
    Weights(String),
    Image(String),
    Device(String),
    Inference(String),
    Charset(String),
}

impl fmt::Display for OcrEngineError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingModels { dir, files } => write!(
                formatter,
                "OCR models missing in {} (offline mode): {}",
                dir.display(),
                files.join("; ")
            ),
            Self::DigestMismatch {
                path,
                expected,
                actual,
            } => write!(
                formatter,
                "OCR model {} has SHA-256 {actual}, expected {expected}",
                path.display()
            ),
            Self::Download { url, message } => write!(formatter, "downloading {url}: {message}"),
            Self::Io { path, source } => write!(formatter, "{}: {source}", path.display()),
            Self::Weights(message) => write!(formatter, "OCR weights: {message}"),
            Self::Image(message) => write!(formatter, "OCR image: {message}"),
            Self::Device(message) => write!(formatter, "OCR device: {message}"),
            Self::Inference(message) => write!(formatter, "OCR inference: {message}"),
            Self::Charset(message) => write!(formatter, "OCR charset: {message}"),
        }
    }
}

impl std::error::Error for OcrEngineError {}

impl From<candle_core::Error> for OcrEngineError {
    fn from(error: candle_core::Error) -> Self {
        Self::Inference(error.to_string())
    }
}

impl From<OcrEngineError> for String {
    fn from(error: OcrEngineError) -> Self {
        error.to_string()
    }
}

/// Interleaved RGB8 pixels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RgbImage {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<u8>,
}

impl RgbImage {
    /// # Errors
    ///
    /// Returns `OcrEngineError::Image` when width or height is 0 or the buffer is
    /// not `width * height * 3` bytes.
    pub fn from_rgb(width: usize, height: usize, pixels: Vec<u8>) -> Result<Self, OcrEngineError> {
        if width == 0 || height == 0 || pixels.len() != width * height * 3 {
            return Err(OcrEngineError::Image(format!(
                "invalid RGB buffer: {width}x{height}, {} bytes",
                pixels.len()
            )));
        }
        Ok(Self {
            width,
            height,
            pixels,
        })
    }

    /// # Errors
    ///
    /// Opening or format probing fails → `OcrEngineError::Io`; decoding fails →
    /// `OcrEngineError::Image`. Non-RGB images are converted, not rejected.
    pub fn load(path: &Path) -> Result<Self, OcrEngineError> {
        let reader = image::ImageReader::open(path)
            .map_err(|error| OcrEngineError::Io {
                path: path.to_path_buf(),
                source: error,
            })?
            .with_guessed_format()
            .map_err(|error| OcrEngineError::Io {
                path: path.to_path_buf(),
                source: error,
            })?;
        let decoded = reader
            .decode()
            .map_err(|error| OcrEngineError::Image(format!("{}: {error}", path.display())))?;
        let rgb = decoded.to_rgb8();
        let (width, height) = rgb.dimensions();
        Self::from_rgb(width as usize, height as usize, rgb.into_raw())
    }

    fn crop(&self, x0: usize, y0: usize, x1: usize, y1: usize) -> Self {
        let width = x1 - x0;
        let height = y1 - y0;
        let mut pixels = Vec::with_capacity(width * height * 3);
        for y in y0..y1 {
            let start = (y * self.width + x0) * 3;
            pixels.extend_from_slice(&self.pixels[start..start + width * 3]);
        }
        Self {
            width,
            height,
            pixels,
        }
    }

    fn rotate180(&self) -> Self {
        let mut pixels = Vec::with_capacity(self.pixels.len());
        for pixel in self.pixels.as_chunks::<3>().0.iter().rev() {
            pixels.extend_from_slice(pixel);
        }
        Self {
            width: self.width,
            height: self.height,
            pixels,
        }
    }
}

pub struct CandleOcrEngine {
    det: det::DetModel,
    rec: rec::RecModel,
    characters: Vec<String>,
    device: Device,
    device_name: &'static str,
}

impl CandleOcrEngine {
    /// Loads models from `models_dir`, downloading missing assets.
    /// # Errors
    ///
    /// Uses `ModelPolicy::Download`. Creating the directory, verifying SHA-256 or
    /// downloading fails → `Io`/`DigestMismatch`/`Download`; an invalid
    /// `HARDSUB_OCR_DEVICE` or an unavailable forced Metal device → `Device`;
    /// weight loading → `Weights`; charset reading/parsing → `Io`/`Charset`.
    /// Without the env var, an unavailable Metal device falls back to CPU.
    pub fn load(models_dir: &Path) -> Result<Self, OcrEngineError> {
        Self::load_with(models_dir, ModelPolicy::Download)
    }

    /// Loads models from `models_dir` without any network access.
    /// # Errors
    ///
    /// Same as [`CandleOcrEngine::load`], but missing models are an error.
    pub fn load_offline(models_dir: &Path) -> Result<Self, OcrEngineError> {
        Self::load_with(models_dir, ModelPolicy::Offline)
    }

    /// # Errors
    ///
    /// Same failure points as [`CandleOcrEngine::load`]; `policy` decides whether
    /// missing models are downloaded.
    pub fn load_with(models_dir: &Path, policy: ModelPolicy) -> Result<Self, OcrEngineError> {
        ensure_models(models_dir, policy)?;
        let (device, device_name) = select_device()?;
        tracing::info!(
            device = device_name,
            dir = %models_dir.display(),
            "loaded candle PP-OCR models"
        );
        let det_weights = Weights::load(&models_dir.join(DET_FILE), &device)?;
        let det = det::DetModel::load(&det_weights)?;
        drop(det_weights);
        let rec_weights = Weights::load(&models_dir.join(REC_FILE), &device)?;
        let rec = rec::RecModel::load(&rec_weights)?;
        drop(rec_weights);
        let characters = load_characters(&models_dir.join(CHARSET_FILE))?;
        Ok(Self {
            det,
            rec,
            characters,
            device,
            device_name,
        })
    }

    #[must_use]
    pub fn device_name(&self) -> &'static str {
        self.device_name
    }

    /// Reuses one loaded model set across calls in the same process; the
    /// engine carries no per-frame state, the mutex only serializes Metal use.
    /// A different `models_dir` rebuilds the engine.
    /// # Errors
    ///
    /// A poisoned cache mutex → `OcrEngineError::Weights`; a reload after
    /// `models_dir` changes propagates `load_with` errors. The closure itself
    /// cannot make this function return `Err`.
    pub fn with_cached<R>(
        models_dir: &Path,
        policy: ModelPolicy,
        f: impl FnOnce(&mut CandleOcrEngine) -> R,
    ) -> Result<R, OcrEngineError> {
        static ENGINE: LazyLock<Mutex<Option<(PathBuf, CandleOcrEngine)>>> =
            LazyLock::new(|| Mutex::new(None));
        let mut guard = ENGINE
            .lock()
            .map_err(|_| OcrEngineError::Weights("PP-OCR engine cache poisoned".to_string()))?;
        let reuse = matches!(guard.as_ref(), Some((dir, _)) if dir == models_dir);
        if !reuse {
            *guard = Some((
                models_dir.to_path_buf(),
                Self::load_with(models_dir, policy)?,
            ));
        }
        // The engine was just loaded into `guard` above.
        let Some((_, engine)) = guard.as_mut() else {
            return Err(OcrEngineError::Inference(
                "engine missing after load".to_string(),
            ));
        };
        Ok(f(engine))
    }

    fn rotate180_enabled() -> bool {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| std::env::var("HARDSUB_OCR_ROTATE180").as_deref() == Ok("1"))
    }

    /// Runs detection and recognition on one frame.
    /// # Errors
    ///
    /// Any candle failure in detection or recognition →
    /// `OcrEngineError::Inference`. Image dimensions are validated by
    /// [`RgbImage::from_rgb`].
    pub fn read_image(&mut self, image: &RgbImage) -> Result<Vec<OcrLine>, OcrEngineError> {
        let (input, det_width, det_height) = det::det_tensor(image, &self.device)?;
        let probabilities = self.det.forward(&input)?;
        let (_, _, height, width) = probabilities.dims4()?;
        let flat = probabilities
            .flatten_all()?
            .to_vec1::<f32>()
            .map_err(OcrEngineError::from)?;
        let boxes = det::db_boxes(&flat, width, height, &det::DB_PARAMS);
        let scale_x = image.width as f64 / det_width as f64;
        let scale_y = image.height as f64 / det_height as f64;
        let mut recognized = Vec::new();
        for text_box in boxes {
            let x0 = (text_box.x0 * scale_x).floor().max(0.0) as usize;
            let y0 = (text_box.y0 * scale_y).floor().max(0.0) as usize;
            let x1 = ((text_box.x1 * scale_x).ceil() as usize).min(image.width);
            let y1 = ((text_box.y1 * scale_y).ceil() as usize).min(image.height);
            if x1 <= x0 + 1 || y1 <= y0 + 1 {
                continue;
            }
            let crop = image.crop(x0, y0, x1, y1);
            let (mut text, mut confidence) = self.recognize(&crop)?;
            // RapidOCR enables its 180° classifier by default (cls_thresh 0.9).
            // The PP-OCRv5 mobile safetensors set ships no cls weights, so the
            // equivalent decision is a second recognition pass on the rotated
            // crop when the upright reading is below the same threshold.
            if confidence < CLS_CONFIDENCE && Self::rotate180_enabled() {
                let (rotated_text, rotated_confidence) = self.recognize(&crop.rotate180())?;
                if rotated_confidence > confidence {
                    text = rotated_text;
                    confidence = rotated_confidence;
                }
            }
            let text = text.trim().to_string();
            let center_y = (y0 + y1) as f64 / 2.0;
            if !accept_line(&text, confidence, y0 as f64) {
                continue;
            }
            recognized.push(Recognized {
                left: x0 as f64,
                center_y,
                text,
                confidence,
            });
        }
        #[cfg(target_os = "macos")]
        if std::env::var_os("HARDSUB_OCR_PROFILE").is_some() {
            let (nanos, calls) = metal_dw::sync_stats();
            eprintln!(
                "metal sync calls={calls} total={:.1}ms per={:.3}ms",
                nanos as f64 / 1e6,
                if calls == 0 {
                    0.0
                } else {
                    nanos as f64 / 1e6 / calls as f64
                }
            );
        }
        Ok(group_rows(recognized))
    }

    fn recognize(&self, crop: &RgbImage) -> Result<(String, f32), OcrEngineError> {
        let (input, _) = rec::rec_tensor(crop, &self.device)?;
        let probabilities = self.rec.forward(&input)?;
        let steps = probabilities.dim(1)?;
        let classes = probabilities.dim(2)?;
        let probs = probabilities.reshape((steps, classes))?;
        let ids = probs.argmax(1)?.to_vec1::<u32>()?;
        let vals = probs.max(1)?.to_vec1::<f32>()?;
        let (indexes, confidence) = rec::ctc_greedy_argmax(&ids, &vals);
        Ok((rec::decode_text(&self.characters, &indexes), confidence))
    }

    /// # Errors
    ///
    /// Propagates [`RgbImage::load`] I/O/decoding errors and [`Self::read_image`]
    /// inference errors.
    pub fn read_file(&mut self, path: &Path) -> Result<Vec<OcrLine>, OcrEngineError> {
        let image = RgbImage::load(path)?;
        self.read_image(&image)
    }
}

impl FrameOcrEngine for CandleOcrEngine {
    fn read(&mut self, frame: &Path) -> Result<Vec<OcrLine>, String> {
        self.read_file(frame).map_err(|error| error.to_string())
    }

    fn read_rgb(&mut self, image: &RgbImage) -> Option<Result<Vec<OcrLine>, String>> {
        Some(self.read_image(image).map_err(|error| error.to_string()))
    }
}

struct Recognized {
    left: f64,
    center_y: f64,
    text: String,
    confidence: f32,
}

/// True when `text` contains two consecutive ASCII letters.
fn has_two_letters(text: &str) -> bool {
    text.as_bytes()
        .windows(2)
        .any(|pair| pair[0].is_ascii_alphabetic() && pair[1].is_ascii_alphabetic())
}

/// Per-detection filter (confidence / top margin / Latin letters).
fn accept_line(text: &str, confidence: f32, top: f64) -> bool {
    (confidence as f64) >= MIN_CONF
        && !text.is_empty()
        && top >= TOP_MARGIN
        && has_two_letters(text)
}

/// Groups detections that share a visual row (within 18 px of the row's
/// first center) and joins their texts left to right.
fn group_rows(mut items: Vec<Recognized>) -> Vec<OcrLine> {
    items.sort_by(|left, right| {
        left.center_y
            .partial_cmp(&right.center_y)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(
                left.left
                    .partial_cmp(&right.left)
                    .unwrap_or(std::cmp::Ordering::Equal),
            )
    });
    let mut rows: Vec<(f64, Vec<Recognized>)> = Vec::new();
    for item in items {
        match rows
            .iter_mut()
            .find(|(center_y, _)| (item.center_y - *center_y).abs() < ROW_TOLERANCE)
        {
            Some((_, row)) => row.push(item),
            None => rows.push((item.center_y, vec![item])),
        }
    }
    rows.into_iter()
        .map(|(center_y, mut row)| {
            row.sort_by(|left, right| {
                left.left
                    .partial_cmp(&right.left)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            let text = row
                .iter()
                .map(|item| item.text.trim())
                .filter(|text| !text.is_empty())
                .collect::<Vec<_>>()
                .join(" ");
            let confidence = if row.is_empty() {
                0.0
            } else {
                (row.iter().map(|item| item.confidence).sum::<f32>() / row.len() as f32) as f64
            };
            OcrLine {
                text,
                y: center_y,
                confidence,
            }
        })
        .filter(|line| !line.text.is_empty())
        .collect()
}

fn select_device() -> Result<(Device, &'static str), OcrEngineError> {
    match std::env::var("HARDSUB_OCR_DEVICE").as_deref() {
        Ok("cpu") => {
            tracing::info!("OCR device forced to CPU by HARDSUB_OCR_DEVICE");
            return Ok((Device::Cpu, "cpu"));
        }
        #[cfg(target_os = "macos")]
        Ok("metal") => {
            let device = Device::new_metal(0).map_err(|error| {
                OcrEngineError::Device(format!("HARDSUB_OCR_DEVICE=metal: {error}"))
            })?;
            return Ok((device, "metal"));
        }
        Ok(other) => {
            return Err(OcrEngineError::Device(format!(
                "HARDSUB_OCR_DEVICE={other} is not cpu or metal"
            )));
        }
        Err(_) => {}
    }
    #[cfg(target_os = "macos")]
    {
        match Device::new_metal(0) {
            Ok(device) => return Ok((device, "metal")),
            Err(error) => {
                tracing::warn!(%error, "Metal unavailable; using CPU (explicit fallback)");
            }
        }
    }
    Ok((Device::Cpu, "cpu"))
}

impl Weights {
    fn load(path: &Path, device: &Device) -> Result<Self, OcrEngineError> {
        let tensors = candle_core::safetensors::load(path, device)
            .map_err(|error| OcrEngineError::Weights(format!("{}: {error}", path.display())))?;
        Ok(Self { tensors })
    }

    fn get(&self, name: &str, shape: &[usize]) -> Result<Tensor, OcrEngineError> {
        let tensor = self
            .tensors
            .get(name)
            .ok_or_else(|| OcrEngineError::Weights(format!("missing tensor {name}")))?;
        if tensor.dims() != shape {
            return Err(OcrEngineError::Weights(format!(
                "tensor {name} has shape {:?}, expected {shape:?}",
                tensor.dims()
            )));
        }
        Ok(tensor.clone())
    }
}

struct Weights {
    tensors: HashMap<String, Tensor>,
}

fn load_characters(path: &Path) -> Result<Vec<String>, OcrEngineError> {
    let text = std::fs::read_to_string(path).map_err(|error| OcrEngineError::Io {
        path: path.to_path_buf(),
        source: error,
    })?;
    let value: serde_json::Value = serde_json::from_str(&text)
        .map_err(|error| OcrEngineError::Charset(format!("{}: {error}", path.display())))?;
    let list = value
        .get("character_list")
        .and_then(serde_json::Value::as_array)
        .ok_or_else(|| {
            OcrEngineError::Charset(format!("{}: missing character_list", path.display()))
        })?;
    list.iter()
        .enumerate()
        .map(|(index, entry)| {
            entry
                .as_str()
                .map(str::to_string)
                .ok_or_else(|| OcrEngineError::Charset(format!("entry {index} is not a string")))
        })
        .collect()
}

fn ensure_models(dir: &Path, policy: ModelPolicy) -> Result<(), OcrEngineError> {
    std::fs::create_dir_all(dir).map_err(|error| OcrEngineError::Io {
        path: dir.to_path_buf(),
        source: error,
    })?;
    let mut missing = Vec::new();
    for asset in &ASSETS {
        let path = dir.join(asset.file);
        if path.is_file() {
            let actual = sha256_file(&path)?;
            if actual != asset.sha256 {
                return Err(OcrEngineError::DigestMismatch {
                    path,
                    expected: asset.sha256.to_string(),
                    actual,
                });
            }
        } else {
            missing.push(asset);
        }
    }
    if missing.is_empty() {
        return Ok(());
    }
    if policy == ModelPolicy::Offline {
        return Err(OcrEngineError::MissingModels {
            dir: dir.to_path_buf(),
            files: missing
                .iter()
                .map(|asset| format!("{} ({})", asset.file, asset.url))
                .collect(),
        });
    }
    for asset in missing {
        download(asset, dir)?;
    }
    Ok(())
}

fn download(asset: &Asset, dir: &Path) -> Result<(), OcrEngineError> {
    let destination = dir.join(asset.file);
    let temporary = dir.join(format!(".{}.{}.tmp", asset.file, std::process::id()));
    let client = reqwest::blocking::Client::builder()
        .timeout(Duration::from_secs(900))
        .build()
        .map_err(|error| OcrEngineError::Download {
            url: asset.url.to_string(),
            message: error.to_string(),
        })?;
    let mut response = client
        .get(asset.url)
        .send()
        .map_err(|error| OcrEngineError::Download {
            url: asset.url.to_string(),
            message: error.to_string(),
        })?;
    if !response.status().is_success() {
        return Err(OcrEngineError::Download {
            url: asset.url.to_string(),
            message: format!("HTTP {}", response.status()),
        });
    }
    let mut file = std::fs::File::create(&temporary).map_err(|error| OcrEngineError::Io {
        path: temporary.clone(),
        source: error,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = response
            .read(&mut buffer)
            .map_err(|error| OcrEngineError::Download {
                url: asset.url.to_string(),
                message: error.to_string(),
            })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
        std::io::Write::write_all(&mut file, &buffer[..read]).map_err(|error| {
            OcrEngineError::Io {
                path: temporary.clone(),
                source: error,
            }
        })?;
    }
    drop(file);
    let actual = format!("{:x}", hasher.finalize());
    if actual != asset.sha256 {
        let _ = std::fs::remove_file(&temporary);
        return Err(OcrEngineError::DigestMismatch {
            path: temporary,
            expected: asset.sha256.to_string(),
            actual,
        });
    }
    std::fs::rename(&temporary, &destination).map_err(|error| OcrEngineError::Io {
        path: destination,
        source: error,
    })
}

fn sha256_file(path: &Path) -> Result<String, OcrEngineError> {
    let mut file = std::fs::File::open(path).map_err(|error| OcrEngineError::Io {
        path: path.to_path_buf(),
        source: error,
    })?;
    let mut hasher = Sha256::new();
    let mut buffer = vec![0u8; 64 * 1024];
    loop {
        let read = file.read(&mut buffer).map_err(|error| OcrEngineError::Io {
            path: path.to_path_buf(),
            source: error,
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// Single-pass fused bilinear resize + channel-first normalization.
pub(super) fn resize_to_chw(
    image: &RgbImage,
    width: usize,
    height: usize,
    mean: [f32; 3],
    std: [f32; 3],
    order: [usize; 3],
) -> Vec<f32> {
    let plane = width * height;
    let mut output = vec![0f32; 3 * plane];
    if width == 0 || height == 0 || image.width == 0 || image.height == 0 {
        return output;
    }
    let scale_x = image.width as f32 / width as f32;
    let scale_y = image.height as f32 / height as f32;
    let max_x = (image.width - 1) as f32;
    let max_y = (image.height - 1) as f32;
    let x_table: Vec<(usize, usize, f32)> = (0..width)
        .map(|x| {
            let source_x = (x as f32 + 0.5) * scale_x - 0.5;
            let x0f = source_x.floor();
            let wx = source_x - x0f;
            let x0 = x0f.clamp(0.0, max_x) as usize;
            let x1 = (x0 + 1).min(image.width - 1);
            (x0 * 3, x1 * 3, wx)
        })
        .collect();
    let inv_std = [
        1.0 / (255.0 * std[0]),
        1.0 / (255.0 * std[1]),
        1.0 / (255.0 * std[2]),
    ];
    let offset = [-mean[0] / std[0], -mean[1] / std[1], -mean[2] / std[2]];
    let row_stride = image.width * 3;
    let pixels = &image.pixels;
    for y in 0..height {
        let source_y = (y as f32 + 0.5) * scale_y - 0.5;
        let y0f = source_y.floor();
        let wy = source_y - y0f;
        let inv_wy = 1.0 - wy;
        let y0 = y0f.clamp(0.0, max_y) as usize;
        let y1 = (y0 + 1).min(image.height - 1);
        let row0 = y0 * row_stride;
        let row1 = y1 * row_stride;
        let dst_row = y * width;
        for (x, &(x0_3, x1_3, wx)) in x_table.iter().enumerate() {
            let inv_wx = 1.0 - wx;
            let tl = row0 + x0_3;
            let tr = row0 + x1_3;
            let bl = row1 + x0_3;
            let br = row1 + x1_3;
            for c in 0..3 {
                let ch = order[c];
                let top = pixels[tl + ch] as f32 * inv_wx + pixels[tr + ch] as f32 * wx;
                let bottom = pixels[bl + ch] as f32 * inv_wx + pixels[br + ch] as f32 * wx;
                let val = top * inv_wy + bottom * wy;
                output[c * plane + dst_row + x] = val * inv_std[c] + offset[c];
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn row_grouping_joins_same_line_boxes() {
        let lines = group_rows(vec![
            Recognized {
                left: 200.0,
                center_y: 101.0,
                text: "WORLD".into(),
                confidence: 0.9,
            },
            Recognized {
                left: 20.0,
                center_y: 100.0,
                text: "HELLO".into(),
                confidence: 0.8,
            },
            Recognized {
                left: 30.0,
                center_y: 160.0,
                text: "SECOND".into(),
                confidence: 0.7,
            },
        ]);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].text, "HELLO WORLD");
        assert!((lines[0].confidence - 0.85).abs() < 1e-6);
        assert_eq!(lines[1].text, "SECOND");
        assert!(lines[0].y < lines[1].y);
    }

    #[test]
    fn bilinear_resize_keeps_a_solid_image() {
        let image = RgbImage::from_rgb(2, 2, [10u8, 20, 30].repeat(4)).unwrap();
        let resized = resize_to_chw(&image, 5, 3, [0.0; 3], [1.0 / 255.0; 3], [0, 1, 2]);
        assert!(resized.iter().all(|value| (*value - 10.0).abs() < 1e-4
            || (*value - 20.0).abs() < 1e-4
            || (*value - 30.0).abs() < 1e-4));
        assert_eq!(resized.len(), 5 * 3 * 3);
    }

    #[test]
    fn crop_reads_rows_in_order() {
        let image = RgbImage::from_rgb(3, 2, (0..18).map(|value| value as u8).collect()).unwrap();
        let crop = image.crop(1, 1, 3, 2);
        assert_eq!((crop.width, crop.height), (2, 1));
        assert_eq!(crop.pixels, vec![12, 13, 14, 15, 16, 17]);
    }

    #[test]
    fn accept_line_mirrors_rapidocr_wrapper() {
        assert!(accept_line("POWER RANGERS", 0.99, 100.0));
        assert!(accept_line("POWER RANGERS", 0.5, 30.0));
        assert!(!accept_line("POWER RANGERS", 0.44, 100.0));
        assert!(!accept_line("POWER RANGERS", 0.99, 29.9));
        assert!(!accept_line("字幕", 0.99, 100.0));
        assert!(!accept_line("A", 0.99, 100.0));
        assert!(!accept_line("   ", 0.99, 100.0));
    }

    #[test]
    fn offline_mode_lists_missing_assets() {
        let dir = tempfile::tempdir().unwrap();
        let error = match CandleOcrEngine::load_offline(dir.path()) {
            Ok(_) => panic!("offline load must fail without models"),
            Err(error) => error,
        };
        let message = error.to_string();
        assert!(message.contains(DET_FILE), "{message}");
        assert!(message.contains(REC_FILE), "{message}");
        assert!(message.contains(CHARSET_FILE), "{message}");
    }
}
