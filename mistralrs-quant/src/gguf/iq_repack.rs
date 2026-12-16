//! IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS keep their blocks on HIP devices, whose MMVQ, MMQ and MoE
//! kernels serve them. Any other i-quant bound for a GPU (all of them on CUDA, whose decode path
//! dequantizes) is dequantized on the CPU and requantized to a type the kernels and the dequant
//! paths serve: Q4_K for the 4-bit ones, Q8_0 for the lower-bit ones (a 4-bit grid would add more
//! error than they carry). CPU tensors keep their native blocks.

use std::borrow::Cow;

use candle_core::{
    quantized::{
        k_quants::{BlockQ4K, BlockQ8_0, GgmlType},
        GgmlDType, QStorage, QTensor,
    },
    CpuStorage, Device, Result,
};
use rayon::prelude::*;

use super::archive::qtensor_from_gguf_data;

/// Blocks per rayon task.
const CHUNK_BLOCKS: usize = 4096;

/// Whether `device` runs IQ3_XXS, IQ3_S, IQ4_NL and IQ4_XS blocks as they are.
pub fn gpu_serves_i_quants(device: &Device) -> bool {
    #[cfg(feature = "rocm")]
    return device.is_hip();
    #[cfg(not(feature = "rocm"))]
    {
        let _ = device;
        false
    }
}

/// The type an i-quant tensor with rows of `row_len` elements is stored as on a GPU, `native` when
/// that GPU serves the i-quants with kernels (`gpu_serves_i_quants`).
pub fn repack_target(dtype: GgmlDType, row_len: usize, native: bool) -> GgmlDType {
    match dtype {
        GgmlDType::IQ3XXS | GgmlDType::IQ3S | GgmlDType::IQ4NL | GgmlDType::IQ4XS if native => {
            dtype
        }
        GgmlDType::IQ4XS => GgmlDType::Q4K,
        GgmlDType::IQ4NL if row_len.is_multiple_of(256) => GgmlDType::Q4K,
        _ => GgmlDType::Q8_0,
    }
}

/// `data` holds whole, aligned `dtype` blocks of a tensor of shape `dims`.
pub(super) fn repack(
    dtype: GgmlDType,
    data: &[u8],
    dims: Vec<usize>,
    device: &Device,
) -> Result<QTensor> {
    let target = repack_target(dtype, dims.last().copied().unwrap_or(0), false);
    crate::log::once_log_info(format!(
        "GGUF {dtype:?} tensors have no GPU kernels: repacking them to {target:?}."
    ));
    let values = dequantize(dtype, data)?;
    let cpu = match target {
        GgmlDType::Q4K => quantize::<BlockQ4K>(&values, dims.clone())?,
        _ => quantize::<BlockQ8_0>(&values, dims.clone())?,
    };
    qtensor_from_gguf_data(target, &cpu.data()?, dims, device)
}

fn dequantize(dtype: GgmlDType, data: &[u8]) -> Result<Vec<f32>> {
    let parts = data
        .par_chunks(CHUNK_BLOCKS * dtype.type_size())
        .map(|bytes| {
            let elems = bytes.len() / dtype.type_size() * dtype.block_size();
            match dtype.from_data(Cow::Borrowed(bytes)).dequantize(elems)? {
                CpuStorage::F32(values) => Ok(values),
                _ => candle_core::bail!("{dtype:?} did not dequantize to F32"),
            }
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(parts.concat())
}

fn quantize<T: GgmlType + Send + Sync + 'static>(xs: &[f32], dims: Vec<usize>) -> Result<QTensor> {
    let mut blocks = vec![T::zeros(); xs.len() / T::BLCK_SIZE];
    blocks
        .par_chunks_mut(CHUNK_BLOCKS)
        .zip(xs.par_chunks(CHUNK_BLOCKS * T::BLCK_SIZE))
        .for_each(|(ys, xs)| T::from_float(xs, ys));
    QTensor::new(QStorage::Cpu(Box::new(blocks)), dims)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{GgufMatMul, QuantMethod};
    use candle_core::{DType, Tensor};

    const ROWS: usize = 64;
    const COLS: usize = 512;

    fn device() -> Result<Device> {
        #[cfg(feature = "rocm")]
        return Device::new_hip(0);
        #[cfg(not(feature = "rocm"))]
        Ok(Device::Cpu)
    }

    /// Random `dtype` blocks for a `[ROWS, COLS]` weight, every f16 block scale set to 0.01.
    fn random_iq(dtype: GgmlDType) -> Vec<u8> {
        let mut lcg = 0x5eed_u64 + dtype.type_size() as u64;
        let len = ROWS * COLS / dtype.block_size() * dtype.type_size();
        let mut data: Vec<u8> = (0..len)
            .map(|_| {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (lcg >> 56) as u8
            })
            .collect();
        for block in data.chunks_exact_mut(dtype.type_size()) {
            block[..2].copy_from_slice(&half::f16::from_f32(0.01).to_le_bytes());
        }
        data
    }

    /// `[m, COLS]` activations uniform in [-1, 1), the same on every run: `randn` would make the
    /// error, and so the test, change between runs (the CPU device ignores `set_seed`).
    fn activations(m: usize) -> Result<Tensor> {
        let mut lcg = 0xac7_u64;
        let values: Vec<f32> = (0..m * COLS)
            .map(|_| {
                lcg = lcg
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                (lcg >> 40) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        Tensor::from_vec(values, (m, COLS), &Device::Cpu)
    }

    /// Relative L2 error of the device matmul (repacked or native) against an F64 matmul of the
    /// exact i-quant weights, for `m` activation rows.
    fn device_matmul_error(dtype: GgmlDType, m: usize) -> Result<f64> {
        let data = random_iq(dtype);
        let exact = qtensor_from_gguf_data(dtype, &data, vec![ROWS, COLS], &Device::Cpu)?;
        assert_eq!(
            exact.dtype(),
            dtype,
            "CPU tensors keep their i-quant blocks"
        );
        let w64 = exact.dequantize(&Device::Cpu)?.to_dtype(DType::F64)?;
        let x = activations(m)?;
        let reference = x.to_dtype(DType::F64)?.matmul(&w64.t()?)?;

        let dev = device()?;
        let packed = qtensor_from_gguf_data(dtype, &data, vec![ROWS, COLS], &dev)?;
        let stored = match dev.is_cpu() {
            true => dtype,
            false => repack_target(dtype, COLS, gpu_serves_i_quants(&dev)),
        };
        assert_eq!(packed.dtype(), stored);
        let got = GgufMatMul::from_qtensor(packed, None)
            .forward(&x.to_device(&dev)?)?
            .to_device(&Device::Cpu)?
            .to_dtype(DType::F64)?;
        let err = (got - &reference)?
            .sqr()?
            .sum_all()?
            .to_scalar::<f64>()?
            .sqrt();
        let norm = reference.sqr()?.sum_all()?.to_scalar::<f64>()?.sqrt();
        Ok(err / norm)
    }

    /// M=1 runs the MMVQ kernels on a GPU, M=32 the MMQ ones; on the CPU both take `vec_dot`.
    #[test]
    fn native_i_quants_match_f64_reference() -> Result<()> {
        for dtype in [
            GgmlDType::IQ3XXS,
            GgmlDType::IQ3S,
            GgmlDType::IQ4NL,
            GgmlDType::IQ4XS,
        ] {
            for m in [1, 32] {
                let err = device_matmul_error(dtype, m)?;
                // Only the Q8 rounding of the activations is left.
                assert!(err < 0.02, "{dtype:?} M={m}: relative error {err}");
            }
        }
        Ok(())
    }

    #[test]
    fn iq2_xs_repacked_to_q8_0_matches_f64_reference() -> Result<()> {
        for m in [1, 32] {
            let err = device_matmul_error(GgmlDType::IQ2XS, m)?;
            assert!(err < 0.02, "IQ2_XS M={m}: relative error {err}");
        }
        Ok(())
    }

    #[test]
    fn only_i_quants_without_kernels_are_repacked() {
        for dtype in [
            GgmlDType::IQ3XXS,
            GgmlDType::IQ3S,
            GgmlDType::IQ4NL,
            GgmlDType::IQ4XS,
        ] {
            assert_eq!(repack_target(dtype, 4096, true), dtype);
        }
        assert_eq!(repack_target(GgmlDType::IQ4XS, 4096, false), GgmlDType::Q4K);
        assert_eq!(repack_target(GgmlDType::IQ4NL, 4096, false), GgmlDType::Q4K);
        assert_eq!(repack_target(GgmlDType::IQ4NL, 96, false), GgmlDType::Q8_0);
        for dtype in [
            GgmlDType::IQ2XXS,
            GgmlDType::IQ2XS,
            GgmlDType::IQ2S,
            GgmlDType::IQ3XXS,
            GgmlDType::IQ3S,
            GgmlDType::IQ1S,
            GgmlDType::IQ1M,
        ] {
            assert_eq!(repack_target(dtype, 4096, false), GgmlDType::Q8_0);
        }
        for dtype in [GgmlDType::IQ2XXS, GgmlDType::IQ1S] {
            assert_eq!(repack_target(dtype, 4096, true), GgmlDType::Q8_0);
        }
    }
}
