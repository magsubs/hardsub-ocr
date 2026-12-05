// SPDX-License-Identifier: Apache-2.0
// Derived from PaddlePaddle PaddleOCR/PaddleX (Apache-2.0); licensed under Apache-2.0 only,
// unlike the rest of this crate. See THIRD_PARTY_NOTICES.md.

//! PP-OCRv5 mobile recognizer: PP-LCNetV3 + a two-block SVTR encoder + CTC.
//!
//! Reference: PaddleX `pp_ocrv5_mobile_rec.py`, `pp_ocrv5_server_rec.py` and the
//! model's `preprocessor_config.json` (`size: 48x320`, `character_list`).

use candle_core::{Result as CandleResult, Tensor};

use super::Weights;
use super::lcnet::{Backbone, BlockCfg, stage};
use super::nn::{BatchNorm, Conv, LayerNorm, Linear};

pub(super) const REC_HEIGHT: usize = 48;
const REC_BASE_WIDTH: usize = 320;
const REC_MAX_WIDTH: usize = 3200;
const HEADS: usize = 8;
const HIDDEN: usize = 120;
const LAYER_NORM_EPS: f32 = 1e-6;

const REC_STAGES: &[BlockCfg] = &[
    stage(3, 16, 32, (1, 1), false, true),
    stage(3, 32, 64, (1, 1), false, true),
    stage(3, 64, 64, (1, 1), false, true),
    stage(3, 64, 128, (2, 1), false, true),
    stage(3, 128, 128, (1, 1), false, true),
    stage(3, 128, 240, (1, 2), false, true),
    stage(5, 240, 240, (1, 1), false, true),
    stage(5, 240, 240, (1, 1), false, true),
    stage(5, 240, 240, (1, 1), false, true),
    stage(5, 240, 240, (1, 1), false, true),
    stage(5, 240, 480, (2, 1), true, true),
    stage(5, 480, 480, (1, 1), true, true),
    stage(5, 480, 480, (2, 1), false, true),
    stage(5, 480, 480, (1, 1), false, true),
];

/// Stage boundaries: [stage1], [stage2], [stage3], [stage4 x5], [stage5 x4].
const REC_BLOCKS: &[usize] = &[1, 2, 2, 5, 4];

pub(super) struct RecModel {
    backbone: Backbone,
    head: RecHead,
}

impl RecModel {
    pub(super) fn load(weights: &Weights) -> Result<Self, super::OcrEngineError> {
        let mut stages = Vec::with_capacity(REC_BLOCKS.len());
        let mut offset = 0;
        for &count in REC_BLOCKS {
            stages.push(REC_STAGES[offset..offset + count].to_vec());
            offset += count;
        }
        let backbone = Backbone::load(weights, "model.backbone.encoder", &stages, 16)?;
        Ok(Self {
            backbone,
            head: RecHead::load(weights)?,
        })
    }

    /// `[1, width / 8, classes]` softmax probabilities.
    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let features = self.backbone.forward(input)?;
        // The backbone always yields at least one stage.
        let Some(last) = features.last() else {
            return Err(candle_core::Error::Msg(
                "backbone produced no stages".to_string(),
            ));
        };
        let pooled = last.avg_pool2d_with_stride((3, 2), (3, 2))?;
        self.head.forward(&pooled)
    }
}

struct RecHead {
    conv: Vec<ConvBnSilu>,
    blocks: Vec<SvtrBlock>,
    norm: LayerNorm,
    output: Linear,
}

impl RecHead {
    fn load(weights: &Weights) -> Result<Self, super::OcrEngineError> {
        let conv = vec![
            ConvBnSilu::load(
                weights,
                "head.encoder.conv_block.0",
                (60, 480),
                (1, 3),
                (0, 1),
            )?,
            ConvBnSilu::load(
                weights,
                "head.encoder.conv_block.1",
                (120, 60),
                (1, 1),
                (0, 0),
            )?,
            ConvBnSilu::load(
                weights,
                "head.encoder.conv_block.2",
                (480, 120),
                (1, 1),
                (0, 0),
            )?,
            ConvBnSilu::load(
                weights,
                "head.encoder.conv_block.3",
                (60, 960),
                (1, 3),
                (0, 1),
            )?,
            ConvBnSilu::load(
                weights,
                "head.encoder.conv_block.4",
                (120, 60),
                (1, 1),
                (0, 0),
            )?,
        ];
        let mut blocks = Vec::with_capacity(2);
        for index in 0..2 {
            blocks.push(SvtrBlock::load(
                weights,
                &format!("head.encoder.svtr_block.{index}"),
            )?);
        }
        Ok(Self {
            conv,
            blocks,
            norm: LayerNorm::load(weights, "head.encoder.norm", HIDDEN, LAYER_NORM_EPS)?,
            output: Linear::load(weights, "head.head", (18385, HIDDEN), true)?,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let residual = input.clone();
        let hidden = self.conv[0].forward(input)?;
        let hidden = self.conv[1].forward(&hidden)?;
        let (batch, channels, height, width) = hidden.dims4()?;
        let mut hidden = hidden.flatten(2, 3)?.transpose(1, 2)?;
        for block in &self.blocks {
            hidden = block.forward(&hidden)?;
        }
        let hidden = self.norm.forward(&hidden)?;
        let hidden = hidden.reshape((batch, height, width, channels))?;
        let hidden = hidden.permute((0, 3, 1, 2))?;
        let hidden = self.conv[2].forward(&hidden)?;
        let hidden = Tensor::cat(&[&residual, &hidden], 1)?;
        let hidden = self.conv[3].forward(&hidden)?;
        let hidden = self.conv[4].forward(&hidden)?;
        let hidden = hidden.squeeze(2)?.transpose(1, 2)?;
        let logits = self.output.forward(&hidden)?;
        candle_nn::ops::softmax_last_dim(&logits)
    }
}

struct ConvBnSilu {
    conv: Conv,
}

impl ConvBnSilu {
    fn load(
        weights: &Weights,
        prefix: &str,
        (out_channels, in_channels): (usize, usize),
        kernel: (usize, usize),
        padding: (usize, usize),
    ) -> Result<Self, super::OcrEngineError> {
        let mut conv = Conv::load(
            weights,
            &format!("{prefix}.convolution"),
            (out_channels, in_channels, kernel),
            padding,
            (1, 1),
            1,
            false,
        )?;
        let norm = BatchNorm::load(weights, &format!("{prefix}.normalization"), out_channels)?;
        norm.fold_into(&mut conv)?;
        Ok(Self { conv })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        self.conv.forward(input)?.silu()
    }
}

struct SvtrBlock {
    norm1: LayerNorm,
    attention: Attention,
    norm2: LayerNorm,
    fc1: Linear,
    fc2: Linear,
}

impl SvtrBlock {
    fn load(weights: &Weights, prefix: &str) -> Result<Self, super::OcrEngineError> {
        Ok(Self {
            norm1: LayerNorm::load(
                weights,
                &format!("{prefix}.layer_norm1"),
                HIDDEN,
                LAYER_NORM_EPS,
            )?,
            attention: Attention::load(weights, &format!("{prefix}.self_attn"))?,
            norm2: LayerNorm::load(
                weights,
                &format!("{prefix}.layer_norm2"),
                HIDDEN,
                LAYER_NORM_EPS,
            )?,
            fc1: Linear::load(weights, &format!("{prefix}.mlp.fc1"), (240, HIDDEN), true)?,
            fc2: Linear::load(weights, &format!("{prefix}.mlp.fc2"), (HIDDEN, 240), true)?,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let residual = input;
        let hidden = self.norm1.forward(input)?;
        let hidden = self.attention.forward(&hidden)?;
        let hidden = (residual + hidden)?;
        let residual = &hidden;
        let hidden = self.norm2.forward(&hidden)?;
        let hidden = self.fc1.forward(&hidden)?.silu()?;
        let hidden = self.fc2.forward(&hidden)?;
        residual + hidden
    }
}

struct Attention {
    qkv: Linear,
    projection: Linear,
    scale: f64,
}

impl Attention {
    fn load(weights: &Weights, prefix: &str) -> Result<Self, super::OcrEngineError> {
        Ok(Self {
            qkv: Linear::load(
                weights,
                &format!("{prefix}.qkv"),
                (3 * HIDDEN, HIDDEN),
                true,
            )?,
            projection: Linear::load(
                weights,
                &format!("{prefix}.projection"),
                (HIDDEN, HIDDEN),
                true,
            )?,
            scale: ((HIDDEN / HEADS) as f64).powf(-0.5),
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let (batch, length, _) = input.dims3()?;
        let head_dim = HIDDEN / HEADS;
        let qkv = self.qkv.forward(input)?;
        let qkv = qkv.reshape((batch, length, 3, HEADS, head_dim))?;
        let qkv = qkv.permute((2, 0, 3, 1, 4))?;
        let query = qkv.get(0)?;
        let key = qkv.get(1)?;
        let value = qkv.get(2)?;
        let attention = query.matmul(&key.transpose(2, 3)?)?;
        let attention = (attention * self.scale)?;
        let attention = candle_nn::ops::softmax_last_dim(&attention)?;
        let output = attention.matmul(&value)?;
        let output = output.permute((0, 2, 1, 3))?;
        let output = output.reshape((batch, length, HIDDEN))?;
        self.projection.forward(&output)
    }
}

/// Resize a detected line to `48 x width`, normalized to `[-1, 1]` and padded
/// on the right. Width mirrors Paddle's `RecResizeImg` (at least 320, dynamic).
pub(super) fn rec_tensor(
    crop: &super::RgbImage,
    device: &candle_core::Device,
) -> CandleResult<(Tensor, usize)> {
    let ratio = crop.width as f32 / crop.height as f32;
    let max_wh_ratio = (REC_BASE_WIDTH as f32 / REC_HEIGHT as f32).max(ratio);
    let mut width = (REC_HEIGHT as f32 * max_wh_ratio) as usize;
    let mut resized_width = (REC_HEIGHT as f32 * ratio).ceil() as usize;
    if width > REC_MAX_WIDTH {
        width = REC_MAX_WIDTH;
    }
    if resized_width > width {
        resized_width = width;
    }
    let resized = super::resize_to_chw(
        crop,
        resized_width,
        REC_HEIGHT,
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [0, 1, 2],
    );
    let mut data = vec![0f32; 3 * REC_HEIGHT * width];
    for channel in 0..3 {
        for y in 0..REC_HEIGHT {
            let src = channel * REC_HEIGHT * resized_width + y * resized_width;
            let dst = channel * REC_HEIGHT * width + y * width;
            data[dst..dst + resized_width].copy_from_slice(&resized[src..src + resized_width]);
        }
    }
    let tensor = Tensor::from_vec(data, (1, 3, REC_HEIGHT, width), device)?;
    Ok((tensor, width))
}

/// Greedy CTC decode: argmax per step, collapse repeats, drop the blank class.
/// Greedy CTC collapse from GPU-computed `(argmax, max)` per step.
pub(super) fn ctc_greedy_argmax(ids: &[u32], vals: &[f32]) -> (Vec<usize>, f32) {
    let mut indexes = Vec::new();
    let mut confidence = 0f32;
    let mut previous = usize::MAX;
    for (&id, &val) in ids.iter().zip(vals.iter()) {
        let best = id as usize;
        if best != 0 && best != previous {
            indexes.push(best);
            confidence += val;
        }
        previous = best;
    }
    if indexes.is_empty() {
        return (indexes, 0.0);
    }
    let mean_confidence = confidence / indexes.len() as f32;
    (indexes, mean_confidence)
}

/// Maps class indexes to the recognizer's character list (index 0 is blank).
pub(super) fn decode_text(characters: &[String], indexes: &[usize]) -> String {
    let mut text = String::new();
    for &index in indexes {
        if index == 0 {
            continue;
        }
        if let Some(character) = characters.get(index) {
            text.push_str(character);
        }
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctc_collapses_repeats_and_skips_blanks() {
        let ids = [1, 1, 3, 0, 2];
        let vals = [0.9, 0.8, 1.0, 1.0, 0.7];
        let (indexes, confidence) = ctc_greedy_argmax(&ids, &vals);
        assert_eq!(indexes, vec![1, 3, 2]);
        assert!((confidence - (0.9 + 1.0 + 0.7) / 3.0).abs() < 1e-6);
    }

    #[test]
    fn ctc_empty_is_zero_confidence() {
        let (indexes, confidence) = ctc_greedy_argmax(&[0], &[1.0]);
        assert!(indexes.is_empty());
        assert_eq!(confidence, 0.0);
    }
}
