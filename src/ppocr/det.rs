// SPDX-License-Identifier: Apache-2.0
// Derived from PaddlePaddle PaddleOCR/PaddleX (Apache-2.0); licensed under Apache-2.0 only,
// unlike the rest of this crate. See THIRD_PARTY_NOTICES.md.

//! PP-OCRv5 mobile text detector: PP-LCNetV3 + RSEFPN + DB head, plus the
//! deterministic DB postprocess (threshold → components → unclip).
//!
//! Reference: PaddleX `pp_ocrv5_mobile_det.py` / `pplcnetv3.py` and the model
//! repository's `inference.yml` (thresh 0.3, box_thresh 0.6, unclip 1.5).

use candle_core::{Result as CandleResult, Tensor};

use super::Weights;
use super::lcnet::{Backbone, BlockCfg, stage};
use super::nn::{BatchNorm, Conv, ConvTranspose, global_pool, upsample2};

/// `DetResizeForTest(resize_long=960)`.
pub(super) const DET_LIMIT: usize = 960;
/// ImageNet statistics in the detector's BGR channel order.
const DET_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const DET_STD: [f32; 3] = [0.229, 0.224, 0.225];
/// The official processor normalizes RGB and then swaps to BGR.
const DET_ORDER: [usize; 3] = [2, 1, 0];

const DET_STAGES: &[&[BlockCfg]] = &[
    &[stage(3, 16, 32, (1, 1), false, true)],
    &[
        stage(3, 32, 48, (2, 2), false, false),
        stage(3, 48, 48, (1, 1), false, true),
    ],
    &[
        stage(3, 48, 96, (2, 2), false, false),
        stage(3, 96, 96, (1, 1), false, true),
    ],
    &[
        stage(3, 96, 192, (2, 2), false, false),
        stage(5, 192, 192, (1, 1), false, true),
        stage(5, 192, 192, (1, 1), false, true),
        stage(5, 192, 192, (1, 1), false, true),
        stage(5, 192, 192, (1, 1), false, true),
    ],
    &[
        stage(5, 192, 384, (2, 2), true, false),
        stage(5, 384, 384, (1, 1), true, true),
        stage(5, 384, 384, (1, 1), false, true),
        stage(5, 384, 384, (1, 1), false, true),
    ],
];

pub(super) struct DetModel {
    backbone: Backbone,
    projections: Vec<Conv>,
    neck: Neck,
    head: Head,
}

impl DetModel {
    pub(super) fn load(weights: &Weights) -> Result<Self, super::OcrEngineError> {
        let stages: Vec<Vec<BlockCfg>> = DET_STAGES
            .iter()
            .map(|stage| {
                stage
                    .iter()
                    .map(|cfg| BlockCfg {
                        kernel: cfg.kernel,
                        in_channels: cfg.in_channels,
                        out_channels: cfg.out_channels,
                        stride: cfg.stride,
                        squeeze_excitation: cfg.squeeze_excitation,
                        activate: cfg.activate,
                    })
                    .collect()
            })
            .collect();
        let backbone = Backbone::load(weights, "model.backbone.encoder", &stages, 16)?;
        let projected = [12, 18, 42, 360];
        let inputs = [48, 96, 192, 384];
        let projections = projected
            .iter()
            .zip(inputs)
            .enumerate()
            .map(|(index, (&out_channels, in_channels))| {
                Conv::load(
                    weights,
                    &format!("model.layer.{index}"),
                    (out_channels, in_channels, (1, 1)),
                    (0, 0),
                    (1, 1),
                    1,
                    true,
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        let neck = Neck::load(weights)?;
        let head = Head::load(weights)?;
        Ok(Self {
            backbone,
            projections,
            neck,
            head,
        })
    }

    /// Returns the sigmoid probability map at the detector input resolution.
    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let features = self.backbone.forward(input)?;
        let mut projected = Vec::with_capacity(self.projections.len());
        for (projection, feature) in self.projections.iter().zip(features.iter().skip(1)) {
            projected.push(projection.forward(feature)?);
        }
        self.head.forward(&self.neck.forward(&projected)?)
    }
}

struct Neck {
    insert: Vec<ResidualSqueezeExcitation>,
    input: Vec<ResidualSqueezeExcitation>,
}

impl Neck {
    fn load(weights: &Weights) -> Result<Self, super::OcrEngineError> {
        let mut insert = Vec::with_capacity(4);
        for (index, in_channels) in [12usize, 18, 42, 360].into_iter().enumerate() {
            insert.push(ResidualSqueezeExcitation::load(
                weights,
                &format!("model.neck.insert_conv.{index}"),
                in_channels,
                96,
                (1, 1),
            )?);
        }
        let input = (0..4)
            .map(|index| {
                ResidualSqueezeExcitation::load(
                    weights,
                    &format!("model.neck.input_conv.{index}"),
                    96,
                    24,
                    (3, 3),
                )
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self { insert, input })
    }

    fn forward(&self, features: &[Tensor]) -> CandleResult<Tensor> {
        let mut fused = Vec::with_capacity(4);
        for (conv, feature) in self.insert.iter().zip(features) {
            fused.push(conv.forward(feature)?);
        }
        for index in (0..3).rev() {
            let upsampled = upsample2(&fused[index + 1])?;
            fused[index] = (&fused[index] + upsampled)?;
        }
        let mut processed = Vec::with_capacity(4);
        for (index, (conv, feature)) in self.input.iter().zip(fused.iter()).enumerate() {
            let mut hidden = conv.forward(feature)?;
            for _ in 0..index {
                hidden = upsample2(&hidden)?;
            }
            processed.push(hidden);
        }
        let reversed: Vec<Tensor> = processed.into_iter().rev().collect();
        Tensor::cat(&reversed.iter().collect::<Vec<_>>(), 1)
    }
}

/// In the detector neck the squeeze-excitation branch is added to the input
/// conv instead of multiplying it: `x + x * clip(0.2 * z + 0.5)`.
struct ResidualSqueezeExcitation {
    in_conv: Conv,
    conv1: Conv,
    conv2: Conv,
}

impl ResidualSqueezeExcitation {
    fn load(
        weights: &Weights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel: (usize, usize),
    ) -> Result<Self, super::OcrEngineError> {
        let reduced = out_channels / 4;
        Ok(Self {
            in_conv: Conv::load(
                weights,
                &format!("{prefix}.in_conv"),
                (out_channels, in_channels, kernel),
                (kernel.0 / 2, kernel.1 / 2),
                (1, 1),
                1,
                false,
            )?,
            conv1: Conv::load(
                weights,
                &format!("{prefix}.squeeze_excitation_block.conv1"),
                (reduced, out_channels, (1, 1)),
                (0, 0),
                (1, 1),
                1,
                true,
            )?,
            conv2: Conv::load(
                weights,
                &format!("{prefix}.squeeze_excitation_block.conv2"),
                (out_channels, reduced, (1, 1)),
                (0, 0),
                (1, 1),
                1,
                true,
            )?,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let hidden = self.in_conv.forward(input)?;
        let scale = global_pool(&hidden)?;
        let scale = self.conv1.forward(&scale)?.relu()?;
        let scale = self.conv2.forward(&scale)?;
        let scale = (scale * 0.2)?;
        let scale = (scale + 0.5)?.clamp(0.0, 1.0)?;
        &hidden + hidden.broadcast_mul(&scale)?
    }
}

struct Head {
    conv_down: Conv,
    conv_up: ConvTranspose,
    conv_final: ConvTranspose,
}

impl Head {
    fn load(weights: &Weights) -> Result<Self, super::OcrEngineError> {
        let mut conv_down = Conv::load(
            weights,
            "head.conv_down.convolution",
            (24, 96, (3, 3)),
            (1, 1),
            (1, 1),
            1,
            false,
        )?;
        let conv_down_norm = BatchNorm::load(weights, "head.conv_down.norm", 24)?;
        conv_down_norm.fold_into(&mut conv_down)?;
        let mut conv_up =
            ConvTranspose::load(weights, "head.conv_up.convolution", (24, 24, 2), 2, true)?;
        let conv_up_norm = BatchNorm::load(weights, "head.conv_up.norm", 24)?;
        conv_up_norm.fold_into_transpose(&mut conv_up)?;
        let conv_final = ConvTranspose::load(weights, "head.conv_final", (24, 1, 2), 2, true)?;
        Ok(Self {
            conv_down,
            conv_up,
            conv_final,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let hidden = self.conv_down.forward(input)?.relu()?;
        let hidden = self.conv_up.forward(&hidden)?.relu()?;
        let hidden = self.conv_final.forward(&hidden)?;
        candle_nn::ops::sigmoid(&hidden)
    }
}

/// Paddle DB postprocess parameters from the detector's `inference.yml`.
#[derive(Debug, Clone, Copy)]
pub(super) struct DbParams {
    pub threshold: f32,
    pub box_threshold: f32,
    pub unclip_ratio: f32,
    pub max_candidates: usize,
    pub min_size: f32,
}

pub(super) const DB_PARAMS: DbParams = DbParams {
    threshold: 0.3,
    box_threshold: 0.6,
    unclip_ratio: 1.5,
    max_candidates: 1000,
    min_size: 3.0,
};

/// One unclipped axis-aligned text box in detector-input coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct DbBox {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub score: f32,
}

/// Connected components of the thresholded probability map, each unclipped by
/// `area * ratio / perimeter` — the rectangle form of pyclipper's offset.
pub(super) fn db_boxes(
    probabilities: &[f32],
    width: usize,
    height: usize,
    params: &DbParams,
) -> Vec<DbBox> {
    assert_eq!(probabilities.len(), width * height);
    let mut visited = vec![false; width * height];
    let mut candidates: Vec<DbBox> = Vec::new();
    let mut stack = Vec::new();
    for start in 0..width * height {
        if visited[start] || probabilities[start] <= params.threshold {
            continue;
        }
        visited[start] = true;
        stack.push(start);
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        let mut count = 0usize;
        let mut sum = 0f32;
        while let Some(index) = stack.pop() {
            let x = index % width;
            let y = index / width;
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
            count += 1;
            sum += probabilities[index];
            for dy in -1i32..=1 {
                for dx in -1i32..=1 {
                    let nx = x as i32 + dx;
                    let ny = y as i32 + dy;
                    if nx < 0 || ny < 0 || nx >= width as i32 || ny >= height as i32 {
                        continue;
                    }
                    let next = ny as usize * width + nx as usize;
                    if !visited[next] && probabilities[next] > params.threshold {
                        visited[next] = true;
                        stack.push(next);
                    }
                }
            }
        }
        let box_width = (x1 - x0) as f64;
        let box_height = (y1 - y0) as f64;
        if box_width < params.min_size as f64 || box_height < params.min_size as f64 {
            continue;
        }
        let score = sum / count as f32;
        if score < params.box_threshold {
            continue;
        }
        let area = box_width * box_height;
        let perimeter = 2.0 * (box_width + box_height);
        let offset = area * params.unclip_ratio as f64 / perimeter;
        let expanded = DbBox {
            x0: x0 as f64 - offset,
            y0: y0 as f64 - offset,
            x1: x1 as f64 + offset,
            y1: y1 as f64 + offset,
            score,
        };
        let expanded_width = expanded.x1 - expanded.x0;
        let expanded_height = expanded.y1 - expanded.y0;
        if expanded_width < (params.min_size + 2.0) as f64
            || expanded_height < (params.min_size + 2.0) as f64
        {
            continue;
        }
        candidates.push(expanded);
    }
    candidates.sort_by(|left, right| {
        let left_area = (left.x1 - left.x0) * (left.y1 - left.y0);
        let right_area = (right.x1 - right.x0) * (right.y1 - right.y0);
        right_area
            .partial_cmp(&left_area)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    candidates.truncate(params.max_candidates);
    candidates
}

/// Bilinear resize to the detector size, returning `[3, height, width]`.
///
/// Mirrors the official processor: `limit_type=max`, then round both sides to a
/// multiple of 32 (32 minimum).
pub(super) fn det_tensor(
    image: &super::RgbImage,
    device: &candle_core::Device,
) -> CandleResult<(Tensor, usize, usize)> {
    let (height, width) = (image.height, image.width);
    let ratio = if height.max(width) > DET_LIMIT {
        DET_LIMIT as f32 / height.max(width) as f32
    } else {
        1.0
    };
    let resized_height = (height as f32 * ratio) as usize;
    let resized_width = (width as f32 * ratio) as usize;
    let resized_height = ((resized_height as f32 / 32.0).round() as usize * 32).max(32);
    let resized_width = ((resized_width as f32 / 32.0).round() as usize * 32).max(32);
    let data = super::resize_to_chw(
        image,
        resized_width,
        resized_height,
        DET_MEAN,
        DET_STD,
        DET_ORDER,
    );
    let tensor = Tensor::from_vec(data, (1, 3, resized_height, resized_width), device)?;
    Ok((tensor, resized_width, resized_height))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_boxes_finds_and_unclips_a_component() {
        // 40x30 map with a 10x6 high-probability rectangle at (5, 4).
        let (width, height) = (40usize, 30usize);
        let mut probabilities = vec![0f32; width * height];
        for y in 4..10 {
            for x in 5..15 {
                probabilities[y * width + x] = 0.9;
            }
        }
        let boxes = db_boxes(&probabilities, width, height, &DB_PARAMS);
        assert_eq!(boxes.len(), 1);
        let found = boxes[0];
        // The reference computes area/perimeter from the contour geometry:
        // x spans 5..=14 (width 9) and y spans 4..=9 (height 5).
        let area = 9.0 * 5.0;
        let offset = area * 1.5 / (2.0 * 14.0);
        assert!((found.x0 - (5.0 - offset)).abs() < 1e-6);
        assert!((found.y0 - (4.0 - offset)).abs() < 1e-6);
        assert!((found.x1 - (14.0 + offset)).abs() < 1e-6);
        assert!((found.y1 - (9.0 + offset)).abs() < 1e-6);
        assert!(found.score > 0.89);
    }

    #[test]
    fn db_boxes_skips_low_scores_and_small_components() {
        let (width, height) = (16usize, 16usize);
        let mut probabilities = vec![0f32; width * height];
        // Two-pixel dot below the box threshold.
        probabilities[3 * width + 3] = 0.31;
        probabilities[4 * width + 3] = 0.31;
        assert!(db_boxes(&probabilities, width, height, &DB_PARAMS).is_empty());
        // Big blob with a low mean probability is rejected too.
        for y in 2..12 {
            for x in 2..12 {
                probabilities[y * width + x] = 0.31;
            }
        }
        assert!(db_boxes(&probabilities, width, height, &DB_PARAMS).is_empty());
    }
}
