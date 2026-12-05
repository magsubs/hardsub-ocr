// SPDX-License-Identifier: Apache-2.0
// Derived from PaddlePaddle PaddleOCR/PaddleX (Apache-2.0); licensed under Apache-2.0 only,
// unlike the rest of this crate. See THIRD_PARTY_NOTICES.md.

//! PP-LCNetV3 backbone, ported from PaddleX `pplcnetv3.py`.
//!
//! Every block is a re-parameterizable layer: four symmetric convolutions, an
//! optional 1x1 convolution and an optional identity batchnorm are summed, then
//! scaled by a learnable affine before the activation. Detection uses plain
//! integer strides; recognition uses asymmetric `(height, width)` strides.

use candle_core::{Result as CandleResult, Tensor};

use super::OcrEngineError;
use super::Weights;
use super::nn::{BatchNorm, Conv, global_pool, hardsigmoid, hardswish};

#[derive(Clone)]
pub(super) struct BlockCfg {
    pub kernel: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    pub stride: (usize, usize),
    pub squeeze_excitation: bool,
    /// Paddle applies the activation unless `stride` is the integer 2. Its
    /// asymmetric list strides therefore keep the activation.
    pub activate: bool,
}

/// Shorthand: `stage(kernel, in, out, stride, se, activate)`, same field order as `BlockCfg`.
pub(super) const fn stage(
    kernel: usize,
    in_channels: usize,
    out_channels: usize,
    stride: (usize, usize),
    squeeze_excitation: bool,
    activate: bool,
) -> BlockCfg {
    BlockCfg {
        kernel,
        in_channels,
        out_channels,
        stride,
        squeeze_excitation,
        activate,
    }
}

pub(super) struct Backbone {
    stem: Conv,
    stages: Vec<Vec<DepthwiseSeparable>>,
}

impl Backbone {
    pub(super) fn load(
        weights: &Weights,
        prefix: &str,
        stages: &[Vec<BlockCfg>],
        stem_out: usize,
    ) -> Result<Self, OcrEngineError> {
        let stem_prefix = format!("{prefix}.convolution");
        let mut stem = Conv::load(
            weights,
            &format!("{stem_prefix}.convolution"),
            (stem_out, 3, (3, 3)),
            (1, 1),
            (2, 2),
            1,
            false,
        )?;
        let stem_norm =
            BatchNorm::load(weights, &format!("{stem_prefix}.normalization"), stem_out)?;
        stem_norm.fold_into(&mut stem)?;
        let mut blocks = Vec::with_capacity(stages.len());
        for (stage_index, stage) in stages.iter().enumerate() {
            let mut layers = Vec::with_capacity(stage.len());
            for (layer_index, cfg) in stage.iter().enumerate() {
                let block_prefix = format!("{prefix}.blocks.{stage_index}.layers.{layer_index}");
                layers.push(DepthwiseSeparable::load(weights, &block_prefix, cfg)?);
            }
            blocks.push(layers);
        }
        Ok(Self {
            stem,
            stages: blocks,
        })
    }

    /// Runs every stage and returns the output after each one.
    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Vec<Tensor>> {
        let mut hidden = self.stem.forward(input)?;
        let mut outputs = Vec::with_capacity(self.stages.len());
        for stage in &self.stages {
            for layer in stage {
                hidden = layer.forward(&hidden)?;
            }
            outputs.push(hidden.clone());
        }
        Ok(outputs)
    }
}

struct DepthwiseSeparable {
    depthwise: RepLayer,
    squeeze_excitation: Option<SqueezeExcitation>,
    pointwise: RepLayer,
}

impl DepthwiseSeparable {
    fn load(weights: &Weights, prefix: &str, cfg: &BlockCfg) -> Result<Self, OcrEngineError> {
        let depthwise_prefix = format!("{prefix}.depthwise_convolution");
        let depthwise = RepLayer::load(
            weights,
            &depthwise_prefix,
            cfg.in_channels,
            cfg.in_channels,
            cfg.kernel,
            cfg.stride,
            cfg.in_channels,
            cfg.activate,
        )?;
        let squeeze_excitation = cfg
            .squeeze_excitation
            .then(|| {
                SqueezeExcitation::load(
                    weights,
                    &format!("{prefix}.squeeze_excitation_module"),
                    cfg.in_channels,
                )
            })
            .transpose()?;
        let pointwise = RepLayer::load(
            weights,
            &format!("{prefix}.pointwise_convolution"),
            cfg.in_channels,
            cfg.out_channels,
            1,
            (1, 1),
            1,
            true,
        )?;
        Ok(Self {
            depthwise,
            squeeze_excitation,
            pointwise,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let hidden = self.depthwise.forward(input)?;
        let hidden = match &self.squeeze_excitation {
            Some(squeeze_excitation) => squeeze_excitation.forward(&hidden)?,
            None => hidden,
        };
        self.pointwise.forward(&hidden)
    }
}

struct SqueezeExcitation {
    conv1: Conv,
    conv2: Conv,
}

impl SqueezeExcitation {
    fn load(weights: &Weights, prefix: &str, channels: usize) -> Result<Self, OcrEngineError> {
        let reduced = channels / 4;
        Ok(Self {
            conv1: Conv::load(
                weights,
                &format!("{prefix}.convolutions.0"),
                (reduced, channels, (1, 1)),
                (0, 0),
                (1, 1),
                1,
                true,
            )?,
            conv2: Conv::load(
                weights,
                &format!("{prefix}.convolutions.2"),
                (channels, reduced, (1, 1)),
                (0, 0),
                (1, 1),
                1,
                true,
            )?,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let scale = global_pool(input)?;
        let scale = self.conv1.forward(&scale)?.relu()?;
        let scale = self.conv2.forward(&scale)?;
        input.broadcast_mul(&hardsigmoid(&scale)?)
    }
}

struct RepLayer {
    fused: Conv,
    act_scale: f64,
    act_bias: f64,
    activate: bool,
}

impl RepLayer {
    #[allow(clippy::too_many_arguments)]
    fn load(
        weights: &Weights,
        prefix: &str,
        in_channels: usize,
        out_channels: usize,
        kernel: usize,
        stride: (usize, usize),
        groups: usize,
        activate: bool,
    ) -> Result<Self, OcrEngineError> {
        let identity = (out_channels == in_channels && stride == (1, 1))
            .then(|| BatchNorm::load(weights, &format!("{prefix}.identity"), in_channels))
            .transpose()?;
        let conv_small = (kernel > 1)
            .then(|| {
                let mut conv = Conv::load(
                    weights,
                    &format!("{prefix}.conv_small_symmetric.convolution"),
                    (out_channels, in_channels / groups, (1, 1)),
                    (0, 0),
                    stride,
                    groups,
                    false,
                )?;
                let norm = BatchNorm::load(
                    weights,
                    &format!("{prefix}.conv_small_symmetric.normalization"),
                    out_channels,
                )?;
                norm.fold_into(&mut conv)?;
                Ok::<_, OcrEngineError>(conv)
            })
            .transpose()?;
        let mut branches = Vec::with_capacity(4);
        for branch in 0..4 {
            let mut conv = Conv::load(
                weights,
                &format!("{prefix}.conv_symmetric.{branch}.convolution"),
                (out_channels, in_channels / groups, (kernel, kernel)),
                (kernel / 2, kernel / 2),
                stride,
                groups,
                false,
            )?;
            let norm = BatchNorm::load(
                weights,
                &format!("{prefix}.conv_symmetric.{branch}.normalization"),
                out_channels,
            )?;
            norm.fold_into(&mut conv)?;
            branches.push(conv);
        }
        let lab_scale = weights
            .get(&format!("{prefix}.lab.scale"), &[1])?
            .to_vec1::<f32>()?[0] as f64;
        let lab_bias = weights
            .get(&format!("{prefix}.lab.bias"), &[1])?
            .to_vec1::<f32>()?[0] as f64;

        // Structural re-parameterization: collapse 4 symmetric branches + optional
        // 1x1 conv_small + optional identity BN + lab affine into a single Conv.
        let mut weight = branches[0].weight().clone();
        let mut bias = branches[0]
            .bias()
            .ok_or_else(|| candle_core::Error::Msg("missing branch bias".to_string()))?
            .clone();
        for branch in &branches[1..] {
            weight = (&weight + branch.weight())?;
            let b = branch
                .bias()
                .ok_or_else(|| candle_core::Error::Msg("missing branch bias".to_string()))?;
            bias = (&bias + b)?;
        }
        let pad = kernel / 2;
        if let Some(small) = &conv_small {
            let small_w = if pad > 0 {
                small
                    .weight()
                    .pad_with_zeros(2, pad, pad)?
                    .pad_with_zeros(3, pad, pad)?
            } else {
                small.weight().clone()
            };
            weight = (&weight + &small_w)?;
            if let Some(small_b) = small.bias() {
                bias = (&bias + small_b)?;
            }
        }
        if let Some(id_bn) = &identity {
            let in_per_group = in_channels / groups;
            let scale_vec = id_bn.scale().reshape((out_channels,))?.to_vec1::<f32>()?;
            let mut id_w = vec![0.0_f32; out_channels * in_per_group * kernel * kernel];
            let center = pad * kernel + pad;
            if groups == out_channels && in_per_group == 1 {
                for (c, &s) in scale_vec.iter().enumerate() {
                    id_w[c * kernel * kernel + center] = s;
                }
            } else if groups == 1 {
                for (c, &s) in scale_vec.iter().enumerate() {
                    id_w[(c * out_channels + c) * kernel * kernel + center] = s;
                }
            } else {
                return Err(OcrEngineError::from(candle_core::Error::Msg(format!(
                    "unsupported RepLayer identity groups={groups}"
                ))));
            }
            let id_tensor = Tensor::from_vec(
                id_w,
                (out_channels, in_per_group, kernel, kernel),
                weight.device(),
            )?;
            weight = (&weight + &id_tensor)?;
            bias = (&bias + &id_bn.shift().reshape((out_channels,))?)?;
        }
        let weight = weight.affine(lab_scale, 0.0)?;
        let bias = bias.affine(lab_scale, lab_bias)?;
        let fused = Conv::from_parts(weight, Some(bias), (pad, pad), stride, groups);

        Ok(Self {
            fused,
            act_scale: weights
                .get(&format!("{prefix}.act.lab.scale"), &[1])?
                .to_vec1::<f32>()?[0] as f64,
            act_bias: weights
                .get(&format!("{prefix}.act.lab.bias"), &[1])?
                .to_vec1::<f32>()?[0] as f64,
            activate,
        })
    }

    fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let output = self.fused.forward(input)?;
        if self.activate {
            hardswish(&output)?.affine(self.act_scale, self.act_bias)
        } else {
            Ok(output)
        }
    }
}
