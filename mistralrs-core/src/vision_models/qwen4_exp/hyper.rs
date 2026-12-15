use std::sync::Arc;

use candle_core::{DType, Result, Tensor, D};
use mistralrs_quant::{QuantMethod, ReplicatedLayer, ShardedVarBuilder};

use super::config::TextConfig;

/// Low-rank gated mixer over the `hc` residual streams; it stands in for every layernorm.
pub(super) struct GatedResidual {
    // (1 + w) in f32, [hc * hidden]
    pub(super) norm_weight: Tensor,
    down: DownProjection,
    up: Arc<dyn QuantMethod>,
    hc: usize,
    lowrank: usize,
    hidden: usize,
    eps: f64,
}

/// The projections of a mixer's normed input: the low-rank down projection and, for the mixers of
/// a block, the injection logits.
enum DownProjection {
    Split {
        down: Arc<dyn QuantMethod>,
        inject: Option<Arc<dyn QuantMethod>>,
    },
    // [hc * hidden -> lowrank + hc] as the GGUF stores them: the down rows, then the inject rows.
    Merged(Arc<dyn QuantMethod>),
}

impl GatedResidual {
    pub(super) fn load(cfg: &TextConfig, vb: ShardedVarBuilder, with_inject: bool) -> Result<Self> {
        let hc_hidden = cfg.hc_hidden_size();
        let norm_weight = (vb
            .pp("hc_norm")
            .get(hc_hidden, "weight")?
            .to_dtype(DType::F32)?
            + 1.0)?;
        let down = if with_inject && vb.contains_tensor("input_mix_weight_down_inject.weight") {
            DownProjection::Merged(ReplicatedLayer::new(
                hc_hidden,
                cfg.hc_lowrank + cfg.hc_count,
                &cfg.quantization_config,
                false,
                vb.pp("input_mix_weight_down_inject"),
            )?)
        } else {
            DownProjection::Split {
                down: ReplicatedLayer::new(
                    hc_hidden,
                    cfg.hc_lowrank,
                    &cfg.quantization_config,
                    false,
                    vb.pp("input_mix_weight_down"),
                )?,
                inject: with_inject
                    .then(|| {
                        ReplicatedLayer::new(
                            hc_hidden,
                            cfg.hc_count,
                            &cfg.quantization_config,
                            false,
                            vb.pp("block_inject_weight"),
                        )
                    })
                    .transpose()?,
            }
        };
        let up = ReplicatedLayer::new(
            cfg.hc_lowrank,
            hc_hidden,
            &cfg.quantization_config,
            false,
            vb.pp("input_mix_weight_up"),
        )?;
        Ok(Self {
            norm_weight,
            down,
            up,
            hc: cfg.hc_count,
            lowrank: cfg.hc_lowrank,
            hidden: cfg.hidden_size,
            eps: cfg.rms_norm_eps,
        })
    }

    pub(super) fn norm(&self, res: &Tensor) -> Result<Tensor> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if crate::cuda::qwen4_exp::runs_on(res.device()) {
            return crate::cuda::qwen4_exp::hc_norm(res, &self.norm_weight, self.hc, self.eps);
        }
        grouped_rms_norm(res, &self.norm_weight, self.hc, self.eps)
    }

    /// The block input: mean over streams of `xn * sigmoid(up(silu(down(xn) / hc)))`.
    pub(super) fn mix(&self, xn: &Tensor) -> Result<Tensor> {
        let lo = match &self.down {
            DownProjection::Split { down, .. } => down.forward(xn)?,
            DownProjection::Merged(merged) => {
                merged.forward(xn)?.narrow(D::Minus1, 0, self.lowrank)?
            }
        };
        self.mix_lowrank(xn, &candle_nn::ops::silu(&(lo / self.hc as f64)?)?)
    }

    /// `mix` and `inject` of `xn`, from one matmul when the down and inject weights are merged.
    pub(super) fn mix_inject(&self, xn: &Tensor) -> Result<(Tensor, Tensor)> {
        let DownProjection::Merged(merged) = &self.down else {
            return Ok((self.mix(xn)?, self.inject(xn)?));
        };
        let both = merged.forward(xn)?;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if crate::cuda::qwen4_exp::runs_on(xn.device()) {
            let (act, inject) = crate::cuda::qwen4_exp::hc_lowrank(&both, self.lowrank, self.hc)?;
            return Ok((self.mix_lowrank(xn, &act)?, inject));
        }
        let lo = both.narrow(D::Minus1, 0, self.lowrank)?;
        let act = candle_nn::ops::silu(&(lo / self.hc as f64)?)?;
        let inject = both
            .narrow(D::Minus1, self.lowrank, self.hc)?
            .contiguous()?;
        Ok((self.mix_lowrank(xn, &act)?, inject))
    }

    /// The block input of `xn` from its low-rank activation `act`.
    fn mix_lowrank(&self, xn: &Tensor, act: &Tensor) -> Result<Tensor> {
        let gate = self.up.forward(act)?;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if crate::cuda::qwen4_exp::runs_on(xn.device()) {
            return crate::cuda::qwen4_exp::hc_mix(xn, &gate, self.hc);
        }
        let mut shape = xn.dims().to_vec();
        let last = shape.len() - 1;
        shape[last] = self.hc;
        shape.push(self.hidden);
        let gated = (xn * candle_nn::ops::sigmoid(&gate)?)?.reshape(shape)?;
        gated
            .to_dtype(DType::F32)?
            .mean(D::Minus2)?
            .to_dtype(xn.dtype())
    }

    /// Raw per-stream injection logits `[.., hc]`.
    pub(super) fn inject(&self, xn: &Tensor) -> Result<Tensor> {
        match &self.down {
            DownProjection::Split { inject, .. } => inject
                .as_ref()
                .expect("final hyper-connection mixer has no injection")
                .forward(xn),
            DownProjection::Merged(merged) => merged
                .forward(xn)?
                .narrow(D::Minus1, self.lowrank, self.hc)?
                .contiguous(),
        }
    }

    /// `res + out * 2 * sigmoid(inject / hc)` per stream, plus the grouped norm `next` needs.
    pub(super) fn combine(
        &self,
        res: &Tensor,
        out: &Tensor,
        inject: &Tensor,
        next: Option<&GatedResidual>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let next = next.filter(|next| next.norm_weight.device().same_device(res.device()));
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if crate::cuda::qwen4_exp::runs_on(res.device()) {
            return crate::cuda::qwen4_exp::hc_combine(
                res,
                out,
                inject,
                next.map(|next| &next.norm_weight),
                self.hc,
                self.eps,
            );
        }
        let dims = res.dims().to_vec();
        let mut stream_shape = dims.clone();
        let last = stream_shape.len() - 1;
        stream_shape[last] = self.hc;
        stream_shape.push(self.hidden);
        let weights =
            (candle_nn::ops::sigmoid(&(inject.to_dtype(DType::F32)? / self.hc as f64)?)? * 2.0)?;
        let injection = out
            .to_dtype(DType::F32)?
            .unsqueeze(D::Minus2)?
            .broadcast_mul(&weights.unsqueeze(D::Minus1)?)?;
        let res = (res.to_dtype(DType::F32)?.reshape(stream_shape)? + injection)?
            .reshape(dims)?
            .to_dtype(res.dtype())?;
        let xn = next.map(|next| next.norm(&res)).transpose()?;
        Ok((res, xn))
    }
}

/// RMSNorm of each `hidden`-wide group of the last dim, times a per-group weight.
pub(super) fn grouped_rms_norm(
    x: &Tensor,
    weight: &Tensor,
    groups: usize,
    eps: f64,
) -> Result<Tensor> {
    let dims = x.dims().to_vec();
    let width = dims[dims.len() - 1];
    let hidden = width / groups;
    let mut grouped = dims.clone();
    let last = grouped.len() - 1;
    grouped[last] = groups;
    grouped.push(hidden);
    let xf = x.to_dtype(DType::F32)?.reshape(grouped)?;
    let inv = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    let normed = xf.broadcast_mul(&inv)?.reshape(dims)?;
    normed
        .broadcast_mul(&weight.to_device(x.device())?)?
        .to_dtype(x.dtype())
}

#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
mod tests {
    use candle_core::{DType, Result, Tensor};

    use super::grouped_rms_norm;

    fn max_diff(a: &Tensor, b: &Tensor) -> Result<f32> {
        (a.to_dtype(DType::F32)? - b.to_dtype(DType::F32)?)?
            .abs()?
            .flatten_all()?
            .max(0)?
            .to_scalar::<f32>()
    }

    #[test]
    fn fused_hyper_connection_kernels_match_reference() -> Result<()> {
        let device = crate::cuda::qwen4_exp::test_device()?;
        let (tokens, hc, hidden) = (5, 4, 96);
        let res =
            Tensor::randn(0f32, 1.0, (tokens, hc * hidden), &device)?.to_dtype(DType::BF16)?;
        let weight = Tensor::randn(1f32, 0.1, hc * hidden, &device)?;
        let eps = 1e-6;

        let fused = crate::cuda::qwen4_exp::hc_norm(&res, &weight, hc, eps)?;
        let reference = grouped_rms_norm(&res, &weight, hc, eps)?;
        assert!(max_diff(&fused, &reference)? < 0.05);

        let gate =
            Tensor::randn(0f32, 1.0, (tokens, hc * hidden), &device)?.to_dtype(DType::BF16)?;
        let mixed = crate::cuda::qwen4_exp::hc_mix(&fused, &gate, hc)?;
        let reference = (fused.to_dtype(DType::F32)?
            * candle_nn::ops::sigmoid(&gate.to_dtype(DType::F32)?)?)?
        .reshape((tokens, hc, hidden))?
        .mean(1)?;
        assert!(max_diff(&mixed, &reference)? < 0.02);

        let out = Tensor::randn(0f32, 1.0, (tokens, hidden), &device)?.to_dtype(DType::BF16)?;
        let inject = Tensor::randn(0f32, 1.0, (tokens, hc), &device)?.to_dtype(DType::BF16)?;
        let (combined, next) =
            crate::cuda::qwen4_exp::hc_combine(&res, &out, &inject, Some(&weight), hc, eps)?;
        let w = (candle_nn::ops::sigmoid(&(inject.to_dtype(DType::F32)? / hc as f64)?)? * 2.0)?;
        let reference = (res.to_dtype(DType::F32)?.reshape((tokens, hc, hidden))?
            + out
                .to_dtype(DType::F32)?
                .unsqueeze(1)?
                .broadcast_mul(&w.unsqueeze(2)?)?)?
        .reshape((tokens, hc * hidden))?;
        assert!(max_diff(&combined, &reference)? < 0.05);
        let next_reference = grouped_rms_norm(&combined, &weight, hc, eps)?;
        assert!(max_diff(&next.unwrap(), &next_reference)? < 0.05);
        Ok(())
    }

    #[test]
    fn fused_lowrank_matches_candle_ops_exactly() -> Result<()> {
        let device = crate::cuda::qwen4_exp::test_device()?;
        let (tokens, lowrank, hc) = (3, 256, 4);
        let both =
            (Tensor::randn(0f32, 3.0, (tokens, lowrank + hc), &device)?).to_dtype(DType::BF16)?;
        let (act, inject) = crate::cuda::qwen4_exp::hc_lowrank(&both, lowrank, hc)?;
        let lo = both.narrow(1, 0, lowrank)?;
        let act_ref = candle_nn::ops::silu(&(lo / hc as f64)?)?;
        assert_eq!(max_diff(&act, &act_ref)?, 0.0);
        assert_eq!(max_diff(&inject, &both.narrow(1, lowrank, hc)?)?, 0.0);

        Ok(())
    }
}
