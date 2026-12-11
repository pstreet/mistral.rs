//! Random GGUF experts and the CPU and GPU references the slot tests compare against.

use std::sync::Arc;

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{GgufMatMul, QuantMethod, QuantMethodConfig};

use super::backends::FastExpertsWeights;
use super::forward::{MoEForward, MoEForwardConfig, MoEForwardShape};
use super::hot_cache::HotSources;
use crate::layers::Activation;

#[derive(Clone, Copy)]
pub(super) struct Dims {
    pub(super) experts: usize,
    pub(super) topk: usize,
    pub(super) inter: usize,
    pub(super) hidden: usize,
}

// One Q4_K super-block per row.
pub(super) const SMALL: Dims = Dims {
    experts: 8,
    topk: 2,
    inter: 256,
    hidden: 256,
};

pub(super) const QWEN3_30B_A3B: Dims = Dims {
    experts: 128,
    topk: 8,
    inter: 768,
    hidden: 2048,
};

impl Dims {
    pub(super) fn config(self) -> MoEForwardConfig {
        MoEForwardConfig {
            num_experts: self.experts,
            num_experts_per_tok: self.topk,
            act: Activation::Silu,
        }
    }
}

/// Random `[experts, n, k]` gate, up and down stacks in RAM of `dtypes`.
pub(super) fn sources_of(d: Dims, dtypes: [GgmlDType; 3]) -> Result<HotSources> {
    let stack = |n: usize, k: usize, dtype: GgmlDType| -> Result<Arc<dyn QuantMethod>> {
        let w = Tensor::randn(0f32, 0.05, (d.experts, n, k), &Device::Cpu)?;
        let q = QTensor::quantize_onto(&w, dtype, &Device::Cpu)?;
        Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(q),
            b: None,
        })?))
    };
    Ok(HotSources {
        gate: stack(d.inter, d.hidden, dtypes[0])?,
        up: stack(d.inter, d.hidden, dtypes[1])?,
        down: stack(d.hidden, d.inter, dtypes[2])?,
    })
}

pub(super) fn sources(d: Dims) -> Result<HotSources> {
    sources_of(d, [GgmlDType::Q4K; 3])
}

pub(super) struct Routed {
    pub(super) xs: Tensor,
    pub(super) ids: Tensor,
    pub(super) weights: Tensor,
}

impl Routed {
    /// F32 rows on `device` routed to `ids` (`topk` per token) with weights 1/2, 1/3, ...
    pub(super) fn new(d: Dims, ids: Vec<u32>, device: &Device) -> Result<Self> {
        let tokens = ids.len() / d.topk;
        let weights: Vec<f32> = (0..ids.len())
            .map(|i| 1.0 / (2 + i % d.topk) as f32)
            .collect();
        Ok(Self {
            xs: Tensor::randn(0f32, 1.0, (1, tokens, d.hidden), device)?,
            ids: Tensor::from_vec(ids, (tokens, d.topk), device)?,
            weights: Tensor::from_vec(weights, (tokens, d.topk), device)?,
        })
    }
}

/// `tokens` rows, each routed to `topk` distinct experts spread over all of them.
pub(super) fn routed(d: Dims, tokens: usize, device: &Device) -> Result<Routed> {
    let stride = d.experts / d.topk;
    let ids = (0..tokens)
        .flat_map(|t| (0..d.topk).map(move |j| ((13 * t + j * stride) % d.experts) as u32))
        .collect();
    Routed::new(d, ids, device)
}

pub(super) fn cold(sources: &HotSources) -> FastExpertsWeights {
    FastExpertsWeights {
        fused_gate_proj: sources.gate.clone(),
        fused_up_proj: sources.up.clone(),
        fused_down_proj: sources.down.clone(),
        sharded: false,
    }
}

/// The routed experts on the CPU (AVX-VNNI indexed GEMV), as `--n-cpu-moe` runs them.
pub(super) fn on_cpu(d: Dims, cold: &FastExpertsWeights, r: &Routed) -> Result<Tensor> {
    let xs = r.xs.to_device(&Device::Cpu)?;
    let (b, s, h) = xs.dims3()?;
    let shape = MoEForwardShape::new(b, s, h);
    let xs_flat = xs.reshape(shape.flat())?;
    let forward = MoEForward {
        xs: &xs,
        xs_flat: &xs_flat,
        topk_weights: &r.weights.to_device(&Device::Cpu)?,
        topk_ids: &r.ids.to_device(&Device::Cpu)?,
        original_dtype: DType::F32,
        shape,
        lora: None,
    };
    cold.forward_gather(&forward, d.config())?
        .to_dtype(DType::F32)
}

/// The experts copied whole to `device`.
pub(super) fn resident(sources: &HotSources, device: &Device) -> Result<FastExpertsWeights> {
    let upload = |method: &Arc<dyn QuantMethod>| -> Result<Arc<dyn QuantMethod>> {
        let q = method.get_qtensor().expect("GGUF experts");
        let storage = candle_core::quantized::QStorage::from_data(q.data()?, device, q.dtype())?;
        Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight: Arc::new(QTensor::new(storage, q.shape())?),
            b: None,
        })?))
    };
    Ok(FastExpertsWeights {
        fused_gate_proj: upload(&sources.gate)?,
        fused_up_proj: upload(&sources.up)?,
        fused_down_proj: upload(&sources.down)?,
        sharded: false,
    })
}

/// The same experts kept whole on the GPU, through the HIP MoE kernels that slots use.
pub(super) fn on_gpu(d: Dims, sources: &HotSources, r: &Routed) -> Result<Tensor> {
    on_resident(d, &resident(sources, r.xs.device())?, r)
}

/// The routed experts of `resident` on the GPU.
pub(super) fn on_resident(d: Dims, resident: &FastExpertsWeights, r: &Routed) -> Result<Tensor> {
    let (b, s, h) = r.xs.dims3()?;
    let shape = MoEForwardShape::new(b, s, h);
    let xs_flat = r.xs.reshape(shape.flat())?;
    let forward = MoEForward {
        xs: &r.xs,
        xs_flat: &xs_flat,
        topk_weights: &r.weights,
        topk_ids: &r.ids,
        original_dtype: DType::F32,
        shape,
        lora: None,
    };
    resident
        .forward_impl(&forward, d.config())?
        .reshape(shape.flat())?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)
}

/// RMS error over the reference's RMS: one outlier row of the random draw does not decide it.
pub(super) fn relative(a: &Tensor, reference: &Tensor) -> Result<f32> {
    let rms = |t: &Tensor| -> Result<f32> { t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>() };
    Ok(rms(&(a - reference)?)? / rms(reference)?)
}

/// Median wall time of `runs` calls after one warmup call.
pub(super) fn median_ms(runs: usize, run: &dyn Fn() -> Result<Tensor>) -> Result<f64> {
    run()?;
    let mut ms = Vec::with_capacity(runs);
    for _ in 0..runs {
        let started = std::time::Instant::now();
        run()?;
        ms.push(started.elapsed().as_secs_f64() * 1e3);
    }
    ms.sort_by(f64::total_cmp);
    Ok(ms[runs / 2])
}
