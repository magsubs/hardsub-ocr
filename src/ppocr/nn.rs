// SPDX-License-Identifier: Apache-2.0
// Derived from PaddlePaddle PaddleOCR/PaddleX (Apache-2.0); licensed under Apache-2.0 only,
// unlike the rest of this crate. See THIRD_PARTY_NOTICES.md.

//! Minimal candle layers used by the PP-OCR models.
//!
//! Only inference is required, so batchnorms are folded into a per-channel
//! affine at load time and every convolution keeps Paddle's weight layout
//! (`[out, in / groups, k, k]`).

use candle_core::{Result as CandleResult, Tensor};

use super::{OcrEngineError, Weights};

pub(super) struct BatchNorm {
    scale: Tensor,
    shift: Tensor,
}

impl BatchNorm {
    pub(super) fn load(
        weights: &Weights,
        prefix: &str,
        channels: usize,
    ) -> Result<Self, OcrEngineError> {
        let gamma = weights.get(&format!("{prefix}.weight"), &[channels])?;
        let beta = weights.get(&format!("{prefix}.bias"), &[channels])?;
        let mean = weights.get(&format!("{prefix}.running_mean"), &[channels])?;
        let variance = weights.get(&format!("{prefix}.running_var"), &[channels])?;
        let scale = (&gamma / (&variance + 1e-5)?.sqrt()?)?;
        let shift = (&beta - (&mean * &scale)?)?;
        Ok(Self {
            scale: scale.reshape((1, channels, 1, 1))?,
            shift: shift.reshape((1, channels, 1, 1))?,
        })
    }

    pub(super) fn scale(&self) -> &Tensor {
        &self.scale
    }

    pub(super) fn shift(&self) -> &Tensor {
        &self.shift
    }

    /// Inference-only: `bn(conv(x))` becomes `conv'(x)` with scaled weights.
    pub(super) fn fold_into(&self, conv: &mut Conv) -> CandleResult<()> {
        let channels = self.scale.elem_count();
        let scale = self.scale.reshape((channels, 1, 1, 1))?;
        conv.weight = conv.weight.broadcast_mul(&scale)?;
        let shift = self.shift.reshape((channels,))?;
        conv.bias = Some(match &conv.bias {
            Some(bias) => bias.broadcast_add(&shift)?,
            None => shift,
        });
        Ok(())
    }

    pub(super) fn fold_into_transpose(&self, conv: &mut ConvTranspose) -> CandleResult<()> {
        conv.weight = conv.weight.broadcast_mul(&self.scale)?;
        let shift = self.shift.reshape((self.shift.elem_count(),))?;
        conv.bias = Some(match &conv.bias {
            Some(bias) => bias.broadcast_add(&shift)?,
            None => shift,
        });
        Ok(())
    }
}

pub(super) struct Conv {
    weight: Tensor,
    bias: Option<Tensor>,
    padding: (usize, usize),
    stride: (usize, usize),
    groups: usize,
    depthwise: bool,
}

impl Conv {
    pub(super) fn load(
        weights: &Weights,
        prefix: &str,
        (out_channels, in_per_group, kernel): (usize, usize, (usize, usize)),
        padding: (usize, usize),
        stride: (usize, usize),
        groups: usize,
        bias: bool,
    ) -> Result<Self, OcrEngineError> {
        let weight = weights.get(
            &format!("{prefix}.weight"),
            &[out_channels, in_per_group, kernel.0, kernel.1],
        )?;
        let bias = if bias {
            Some(weights.get(&format!("{prefix}.bias"), &[out_channels])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            padding,
            stride,
            groups,
            depthwise: groups == out_channels && in_per_group == 1,
        })
    }

    pub(super) fn weight(&self) -> &Tensor {
        &self.weight
    }

    pub(super) fn bias(&self) -> Option<&Tensor> {
        self.bias.as_ref()
    }

    pub(super) fn from_parts(
        weight: Tensor,
        bias: Option<Tensor>,
        padding: (usize, usize),
        stride: (usize, usize),
        groups: usize,
    ) -> Self {
        let dims = weight.dims();
        let depthwise = dims.len() == 4 && groups == dims[0] && dims[1] == 1;
        Self {
            weight,
            bias,
            padding,
            stride,
            groups,
            depthwise,
        }
    }

    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        #[cfg(target_os = "macos")]
        if self.depthwise
            && let Some(output) =
                super::metal_dw::depthwise(input, &self.weight, self.padding, self.stride)?
        {
            return match &self.bias {
                Some(bias) => output.broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?),
                None => Ok(output),
            };
        }
        // Grouped conv on candle's Metal backend is dispatched per group, which
        // makes PP-LCNet's depthwise stack dominate runtime. Shift-and-multiply
        // is one large elementwise op per kernel tap instead.
        if self.depthwise && self.stride == (1, 1) {
            let output = self.depthwise_conv(input)?;
            return match &self.bias {
                Some(bias) => output.broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?),
                None => Ok(output),
            };
        }
        // 1x1 conv on Metal otherwise goes through candle's im2col path; a
        // single matrix multiply is the same arithmetic without the expand.
        if self.groups == 1 && self.stride == (1, 1) && self.padding == (0, 0) {
            let kernel = self.weight.dims();
            if kernel[2] == 1
                && kernel[3] == 1
                && let Some(output) = self.pointwise_conv(input)?
            {
                return match &self.bias {
                    Some(bias) => {
                        output.broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?)
                    }
                    None => Ok(output),
                };
            }
        }
        // Candle convolutions only take a scalar stride and padding; PP-OCR's
        // asymmetric values are emulated by padding explicitly and subsampling
        // the stride-1 result, which is equivalent for `padding = k / 2`.
        let input = if self.padding.0 != self.padding.1 {
            let mut padded = input.clone();
            if self.padding.0 > 0 {
                padded = padded.pad_with_zeros(2, self.padding.0, self.padding.0)?;
            }
            if self.padding.1 > 0 {
                padded = padded.pad_with_zeros(3, self.padding.1, self.padding.1)?;
            }
            padded
        } else {
            input.clone()
        };
        let padding = if self.padding.0 == self.padding.1 {
            self.padding.0
        } else {
            0
        };
        let output = match self.stride {
            (height, width) if height == width => {
                input.conv2d(&self.weight, padding, height, 1, self.groups)?
            }
            (height, width) => {
                let full = input.conv2d(&self.weight, padding, 1, 1, self.groups)?;
                subsample(&full, height, width)?
            }
        };
        match &self.bias {
            Some(bias) => output.broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?),
            None => Ok(output),
        }
    }

    fn pointwise_conv(&self, input: &Tensor) -> CandleResult<Option<Tensor>> {
        let (batch, channels, height, width) = input.dims4()?;
        if batch != 1 {
            return Ok(None);
        }
        let out_channels = self.weight.dims()[0];
        let flat = input.reshape((channels, height * width))?;
        let weight = self.weight.reshape((out_channels, channels))?;
        let output = weight
            .matmul(&flat)?
            .reshape((1, out_channels, height, width))?;
        Ok(Some(output))
    }

    fn depthwise_conv(&self, input: &Tensor) -> CandleResult<Tensor> {
        #[cfg(target_os = "macos")]
        if let Some(output) =
            super::metal_dw::depthwise(input, &self.weight, self.padding, self.stride)?
        {
            return Ok(output);
        }
        let mut padded = input.clone();
        if self.padding.0 > 0 {
            padded = padded.pad_with_zeros(2, self.padding.0, self.padding.0)?;
        }
        if self.padding.1 > 0 {
            padded = padded.pad_with_zeros(3, self.padding.1, self.padding.1)?;
        }
        let dims = self.weight.dims();
        let (channels, kernel_h, kernel_w) = (dims[0], dims[2], dims[3]);
        let padded_dims = padded.dims();
        let (out_h, out_w) = (padded_dims[2] + 1 - kernel_h, padded_dims[3] + 1 - kernel_w);
        self.depthwise_shift(&padded, channels, kernel_h, kernel_w, out_h, out_w)
    }

    fn depthwise_shift(
        &self,
        padded: &Tensor,
        channels: usize,
        kernel_h: usize,
        kernel_w: usize,
        out_h: usize,
        out_w: usize,
    ) -> CandleResult<Tensor> {
        let mut acc: Option<Tensor> = None;
        for ky in 0..kernel_h {
            for kx in 0..kernel_w {
                let patch = padded.narrow(2, ky, out_h)?.narrow(3, kx, out_w)?;
                let tap = self
                    .weight
                    .narrow(2, ky, 1)?
                    .narrow(3, kx, 1)?
                    .reshape((1, channels, 1, 1))?;
                let term = patch.broadcast_mul(&tap)?;
                acc = Some(match acc {
                    Some(sum) => (&sum + &term)?,
                    None => term,
                });
            }
        }
        // `acc` is assigned at least once in the loop.
        match acc {
            Some(acc) => Ok(acc),
            None => Err(candle_core::Error::Msg(
                "empty kernel in depthwise_shift".to_string(),
            )),
        }
    }
}

fn subsample(input: &Tensor, height: usize, width: usize) -> CandleResult<Tensor> {
    let mut output = input.clone();
    for (dim, step) in [(2usize, height), (3usize, width)] {
        if step <= 1 {
            continue;
        }
        let len = output.dim(dim)?;
        let indexes: Vec<u32> = (0..len).step_by(step).map(|index| index as u32).collect();
        let indexes = Tensor::from_vec(indexes, len.div_ceil(step), input.device())?;
        output = output.index_select(&indexes, dim)?;
    }
    Ok(output)
}

pub(super) struct ConvTranspose {
    weight: Tensor,
    bias: Option<Tensor>,
    stride: usize,
}

impl ConvTranspose {
    pub(super) fn load(
        weights: &Weights,
        prefix: &str,
        (in_channels, out_channels, kernel): (usize, usize, usize),
        stride: usize,
        bias: bool,
    ) -> Result<Self, OcrEngineError> {
        let weight = weights.get(
            &format!("{prefix}.weight"),
            &[in_channels, out_channels, kernel, kernel],
        )?;
        let bias = if bias {
            Some(weights.get(&format!("{prefix}.bias"), &[out_channels])?)
        } else {
            None
        };
        Ok(Self {
            weight,
            bias,
            stride,
        })
    }

    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let output = input.conv_transpose2d(&self.weight, 0, 0, self.stride, 1)?;
        match &self.bias {
            Some(bias) => output.broadcast_add(&bias.reshape((1, bias.elem_count(), 1, 1))?),
            None => Ok(output),
        }
    }
}

pub(super) struct Linear {
    weight: Tensor,
    bias: Option<Tensor>,
}

impl Linear {
    pub(super) fn load(
        weights: &Weights,
        prefix: &str,
        (out_features, in_features): (usize, usize),
        bias: bool,
    ) -> Result<Self, OcrEngineError> {
        let weight = weights.get(&format!("{prefix}.weight"), &[out_features, in_features])?;
        let bias = if bias {
            Some(weights.get(&format!("{prefix}.bias"), &[out_features])?)
        } else {
            None
        };
        Ok(Self { weight, bias })
    }

    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        let output = input.broadcast_matmul(&self.weight.t()?)?;
        match &self.bias {
            Some(bias) => output.broadcast_add(bias),
            None => Ok(output),
        }
    }
}

pub(super) struct LayerNorm {
    weight: Tensor,
    bias: Tensor,
    eps: f32,
}

impl LayerNorm {
    pub(super) fn load(
        weights: &Weights,
        prefix: &str,
        channels: usize,
        eps: f32,
    ) -> Result<Self, OcrEngineError> {
        Ok(Self {
            weight: weights.get(&format!("{prefix}.weight"), &[channels])?,
            bias: weights.get(&format!("{prefix}.bias"), &[channels])?,
            eps,
        })
    }

    pub(super) fn forward(&self, input: &Tensor) -> CandleResult<Tensor> {
        candle_nn::ops::layer_norm(&input.contiguous()?, &self.weight, &self.bias, self.eps)
    }
}

pub(super) fn hardswish(input: &Tensor) -> CandleResult<Tensor> {
    input * ((input + 3.0)?.clamp(0.0, 6.0)? / 6.0)?
}

pub(super) fn hardsigmoid(input: &Tensor) -> CandleResult<Tensor> {
    (input + 3.0)?.clamp(0.0, 6.0)? / 6.0
}

pub(super) fn global_pool(input: &Tensor) -> CandleResult<Tensor> {
    input.mean_keepdim(2)?.mean_keepdim(3)
}

pub(super) fn upsample2(input: &Tensor) -> CandleResult<Tensor> {
    let (height, width) = (input.dim(2)?, input.dim(3)?);
    input.upsample_nearest2d(height * 2, width * 2)
}
