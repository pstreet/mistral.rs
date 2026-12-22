use candle_core::{DType, Device, Result, Tensor, D};
#[cfg(feature = "cuda")]
use mistralrs_quant::QuantizedActivation;
use mistralrs_quant::ShardedVarBuilder;

use super::config::GdnGateActivation;
#[cfg(feature = "cuda")]
use crate::cuda::gdn::GdnFp8OutputSpec;

pub struct RmsNormGated {
    pub weight: Tensor,
    eps: f64,
    activation: GdnGateActivation,
}

impl RmsNormGated {
    #[cfg(test)]
    pub(crate) fn from_parts(weight: Tensor, eps: f64) -> Self {
        Self {
            weight,
            eps,
            activation: GdnGateActivation::Silu,
        }
    }

    pub fn new(
        size: usize,
        eps: f64,
        activation: GdnGateActivation,
        vb: ShardedVarBuilder,
        isq_target_device: Option<&Device>,
    ) -> Result<Self> {
        let mut weight = vb.get(size, "weight")?;
        if let Some(target_dev) = isq_target_device {
            weight = weight.to_device(target_dev)?;
        }
        Ok(Self {
            weight,
            eps,
            activation,
        })
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn eps(&self) -> f64 {
        self.eps
    }

    pub(crate) fn activation(&self) -> GdnGateActivation {
        self.activation
    }

    pub fn forward(&self, x: &Tensor, gate: &Tensor) -> Result<Tensor> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if crate::cuda::gdn::gdn_device_supported(x.device())
            && (2..=4).contains(&x.rank())
            && (2..=4).contains(&gate.rank())
            && gate.elem_count() == x.elem_count()
            && x.dim(D::Minus1)? == self.weight.elem_count()
            && gate.dtype() == x.dtype()
            && self.weight.dtype() == x.dtype()
            && matches!(x.dtype(), DType::F16 | DType::BF16)
        {
            return crate::cuda::gdn::rmsnorm_gated_cuda(
                x,
                gate,
                &self.weight,
                self.eps,
                self.activation,
            );
        }

        let dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let gate = gate.reshape(x.shape().clone())?.to_dtype(DType::F32)?;
        let gate = match self.activation {
            GdnGateActivation::Silu => candle_nn::ops::silu(&gate)?,
            GdnGateActivation::Sigmoid => candle_nn::ops::sigmoid(&gate)?,
        };
        let variance = x.sqr()?.mean_keepdim(D::Minus1)?;
        let normed = x.broadcast_div(&(variance + self.eps)?.sqrt()?)?;
        let out = normed
            .broadcast_mul(&self.weight.to_dtype(DType::F32)?)?
            .broadcast_mul(&gate)?;
        out.to_dtype(dtype)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn forward_quantized(
        &self,
        x: &Tensor,
        gate: &Tensor,
        spec: &GdnFp8OutputSpec,
        num_v_heads: usize,
        head_v_dim: usize,
    ) -> Result<QuantizedActivation> {
        crate::cuda::gdn::rmsnorm_gated_quantized_cuda(
            x,
            gate,
            &self.weight,
            self.eps,
            self.activation,
            spec,
            num_v_heads,
            head_v_dim,
        )
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    use super::*;

    /// The HIP gated RMSNorm kernel against the CPU fallback, for both gate activations.
    #[test]
    fn hip_gated_norm_matches_cpu() -> Result<()> {
        let (cpu, hip) = (Device::Cpu, Device::new_hip(0)?);
        let x = Tensor::randn(0f32, 1., (3, 32, 128), &cpu)?;
        let gate = Tensor::randn(0f32, 2., (3, 32, 128), &cpu)?;
        let weight = Tensor::randn(1f32, 0.1, 128, &cpu)?;
        for activation in [GdnGateActivation::Silu, GdnGateActivation::Sigmoid] {
            for (dtype, bound) in [(DType::F16, 2e-2), (DType::BF16, 6e-2)] {
                let run = |device: &Device| {
                    let norm = RmsNormGated {
                        weight: weight.to_dtype(dtype)?.to_device(device)?,
                        eps: 1e-6,
                        activation,
                    };
                    let on = |t: &Tensor| t.to_dtype(dtype)?.to_device(device);
                    norm.forward(&on(&x)?, &on(&gate)?)?
                        .to_dtype(DType::F32)?
                        .to_device(&cpu)
                };
                let diff = (run(&hip)? - run(&cpu)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                println!("{activation:?} {dtype:?}: max_abs_diff {diff:e}");
                assert!(diff < bound, "{activation:?} {dtype:?}: {diff}");
            }
        }
        Ok(())
    }
}
