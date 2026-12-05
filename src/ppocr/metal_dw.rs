// SPDX-License-Identifier: Apache-2.0
// Derived from PaddlePaddle PaddleOCR/PaddleX (Apache-2.0); licensed under Apache-2.0 only,
// unlike the rest of this crate. See THIRD_PARTY_NOTICES.md.

//! Depthwise conv on Metal via a one-pass kernel (spike, opt-in).
//!
//! Candle runs grouped convolutions as one conv per group, which dominates
//! PP-LCNet time. The Metal backend and buffer types are public, so we compile
//! a small kernel once and dispatch it against the existing shared buffers.

use std::sync::{Mutex, OnceLock};

use candle_core::{DType, Device, Error, Result, Storage, Tensor};
use candle_metal_kernels::metal::{Buffer, ComputePipeline};
use objc2_metal::MTLSize;

const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;

struct DWParams {
    uint channels;
    uint height;
    uint width;
    uint out_height;
    uint out_width;
    uint kernel_h;
    uint kernel_w;
    uint pad_h;
    uint pad_w;
    uint stride_h;
    uint stride_w;
};

kernel void dw_conv_f32(
    const device float* x [[buffer(0)]],
    const device float* w [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant DWParams& p [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    uint ox = gid.x, oy = gid.y, c = gid.z;
    if (ox >= p.out_width || oy >= p.out_height || c >= p.channels) return;
    float acc = 0.0f;
    for (uint ky = 0; ky < p.kernel_h; ++ky) {
        int iy = int(oy * p.stride_h) + int(ky) - int(p.pad_h);
        if (iy < 0 || iy >= int(p.height)) continue;
        for (uint kx = 0; kx < p.kernel_w; ++kx) {
            int ix = int(ox * p.stride_w) + int(kx) - int(p.pad_w);
            if (ix < 0 || ix >= int(p.width)) continue;
            uint xi = (c * p.height + uint(iy)) * p.width + uint(ix);
            uint wi = (c * p.kernel_h + ky) * p.kernel_w + kx;
            acc += x[xi] * w[wi];
        }
    }
    y[(c * p.out_height + oy) * p.out_width + ox] = acc;
}
"#;

#[repr(C)]
struct DwParams {
    channels: u32,
    height: u32,
    width: u32,
    out_height: u32,
    out_width: u32,
    kernel_h: u32,
    kernel_w: u32,
    pad_h: u32,
    pad_w: u32,
    stride_h: u32,
    stride_w: u32,
}

static PIPELINE: Mutex<Option<ComputePipeline>> = Mutex::new(None);

fn metal_dw_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("HARDSUB_OCR_METAL_DW").as_deref() != Ok("0"))
}

pub(super) fn sync_stats() -> (u64, usize) {
    (0, 0)
}

fn pipeline(device: &Device) -> Result<ComputePipeline> {
    let mut guard = PIPELINE
        .lock()
        .map_err(|_| Error::Msg("metal depthwise pipeline lock poisoned".to_string()))?;
    if let Some(pipeline) = guard.as_ref() {
        return Ok(pipeline.clone());
    }
    let metal = device
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let library = metal
        .metal_device()
        .new_library_with_source(SOURCE, None)
        .map_err(|error| Error::Msg(format!("metal compile: {error}")))?;
    let function = library
        .get_function("dw_conv_f32", None)
        .map_err(|error| Error::Msg(format!("metal function: {error}")))?;
    let pipeline = metal
        .metal_device()
        .new_compute_pipeline_state_with_function(&function)
        .map_err(|error| Error::Msg(format!("metal pipeline: {error}")))?;
    *guard = Some(pipeline.clone());
    Ok(pipeline)
}

fn metal_buffer(tensor: &Tensor) -> Result<Buffer> {
    let (storage, _) = tensor.storage_and_layout();
    match &*storage {
        Storage::Metal(storage) => Ok(storage.buffer().clone()),
        _ => Err(Error::Msg(
            "depthwise kernel requires Metal storage".to_string(),
        )),
    }
}

fn contiguous(tensor: &Tensor) -> bool {
    let layout = tensor.layout();
    layout.is_contiguous() && layout.start_offset() == 0
}

/// Returns `Ok(None)` when the request is not a supported depthwise case.
pub fn depthwise(
    input: &Tensor,
    weight: &Tensor,
    pad: (usize, usize),
    stride: (usize, usize),
) -> Result<Option<Tensor>> {
    if !metal_dw_enabled() {
        return Ok(None);
    }
    if stride.0 == 0
        || stride.1 == 0
        || input.dtype() != DType::F32
        || !matches!(input.device(), Device::Metal(_))
    {
        return Ok(None);
    }
    if !contiguous(input) || !contiguous(weight) {
        return Ok(None);
    }
    let (batch, channels, height, width) = input.dims4()?;
    let (out_channels, in_per_group, kernel_h, kernel_w) = weight.dims4()?;
    if batch != 1 || out_channels != channels || in_per_group != 1 {
        return Ok(None);
    }
    if height + 2 * pad.0 < kernel_h || width + 2 * pad.1 < kernel_w {
        return Ok(None);
    }
    let out_height = (height + 2 * pad.0 - kernel_h) / stride.0 + 1;
    let out_width = (width + 2 * pad.1 - kernel_w) / stride.1 + 1;
    let output = Tensor::zeros(
        (1, channels, out_height, out_width),
        DType::F32,
        input.device(),
    )?;
    let input_buffer = metal_buffer(input)?;
    let weight_buffer = metal_buffer(weight)?;
    let output_buffer = metal_buffer(&output)?;
    let pipeline = pipeline(input.device())?;

    let metal = input
        .device()
        .as_metal_device()
        .map_err(|error| Error::Msg(format!("metal device: {error}")))?;
    let params = DwParams {
        channels: u32::try_from(channels).unwrap_or(u32::MAX),
        height: u32::try_from(height).unwrap_or(u32::MAX),
        width: u32::try_from(width).unwrap_or(u32::MAX),
        out_height: u32::try_from(out_height).unwrap_or(u32::MAX),
        out_width: u32::try_from(out_width).unwrap_or(u32::MAX),
        kernel_h: u32::try_from(kernel_h).unwrap_or(u32::MAX),
        kernel_w: u32::try_from(kernel_w).unwrap_or(u32::MAX),
        pad_h: u32::try_from(pad.0).unwrap_or(u32::MAX),
        pad_w: u32::try_from(pad.1).unwrap_or(u32::MAX),
        stride_h: u32::try_from(stride.0).unwrap_or(u32::MAX),
        stride_w: u32::try_from(stride.1).unwrap_or(u32::MAX),
    };
    let encoder = metal.command_encoder()?;
    encoder.set_compute_pipeline_state(&pipeline);
    encoder.as_ref().set_buffer(0, Some(&input_buffer), 0);
    encoder.as_ref().set_buffer(1, Some(&weight_buffer), 0);
    encoder.as_ref().set_buffer(2, Some(&output_buffer), 0);
    encoder.as_ref().set_bytes(3, &params);
    encoder.as_ref().dispatch_threads(
        MTLSize {
            width: out_width,
            height: out_height,
            depth: channels,
        },
        MTLSize {
            width: 16,
            height: 16,
            depth: 1,
        },
    );
    drop(encoder);
    Ok(Some(output))
}
