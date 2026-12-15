//! Custom GEMV (General Matrix-Vector multiplication) for decode-phase inference.
//!
//! This module provides an optimized GEMV kernel that replaces cuBLAS for
//! small output workloads where cuBLAS GEMM overhead is significant.
//!
//! Key optimizations:
//! - Vectorized loads (half2, nv_bfloat162, float2)
//! - __ldg() for read-only cache path (L2 cache handles x reuse)
//! - Warp-level reduction using XOR shuffle
//! - Static shared memory for block-level reduction
//! - Supports batch sizes 1-8 efficiently

#[cfg(any(feature = "cuda", feature = "rocm"))]
mod ffi;

// Dual: the `ffi` decls resolve through the hip companion, so the
// NVIDIA role gets its own entries from the nvcc companion.
#[cfg(all(feature = "cuda", feature = "rocm"))]
mod ffi_cuda;

// The launcher runs on the Cuda role of dual builds and all of
// solo-cuda; both resolve `launch_gemv_*` from the right companion.
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use crate::gemv::ffi as role_ffi;
#[cfg(all(feature = "cuda", feature = "rocm"))]
use crate::gemv::ffi_cuda as role_ffi;

#[cfg(all(feature = "cuda", feature = "rocm"))]
use candle_core::cuda::DeviceId as GemvDeviceId;
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use candle_core::role::backend::DeviceId as GemvDeviceId;
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use candle_core::role::RoleDevice as CudaDevice;
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use candle_core::role::RoleStorage as CudaStorage;
#[cfg(all(feature = "cuda", feature = "rocm"))]
use candle_core::{
    cuda::cudarc::driver::DevicePtrMut, CudaDevice, CudaStorage, DType, Result, Shape, Storage,
    Tensor,
};
#[cfg(all(feature = "cuda", not(feature = "rocm")))]
use candle_core::{role::backend::cudarc::driver::DevicePtrMut, DType, Shape, Storage};
#[cfg(all(
    any(feature = "cuda", feature = "rocm"),
    not(all(feature = "cuda", feature = "rocm"))
))]
use candle_core::{Result, Tensor};

#[cfg(feature = "cuda")]
use crate::utils::{get_cuda_device, slice_ptr};

#[cfg(feature = "cuda")]
use half::{bf16, f16};

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;
#[cfg(feature = "cuda")]
use std::{collections::HashMap, sync::RwLock};

/// Maximum batch size supported by the GEMV kernel
pub const MAX_GEMV_BATCH_SIZE: usize = 8;
#[cfg(any(feature = "cuda", test))]
const MAX_GEMV_OUTPUT_ELEMENTS: usize = 4_096;
#[cfg(any(feature = "cuda", test))]
const SM90_SPLIT_K_MIN_BATCH_REDUCTION: usize = 32_768;
#[cfg(any(feature = "cuda", test))]
const SM90_SPLIT_K_MAX_GEMV_CTA_WAVES: usize = 4;

#[cfg(any(feature = "cuda", test))]
#[derive(Clone, Copy)]
struct GemvDeviceInfo {
    compute_major: i32,
    multiprocessor_count: usize,
}

#[cfg(any(feature = "cuda", test))]
fn should_use_gemv_shape(
    batch_size: usize,
    output_dim: usize,
    input_dim: usize,
    is_bf16: bool,
    device: Option<GemvDeviceInfo>,
) -> bool {
    if batch_size > MAX_GEMV_BATCH_SIZE
        || batch_size.saturating_mul(output_dim) > MAX_GEMV_OUTPUT_ELEMENTS
    {
        return false;
    }
    let Some(device) = device else {
        return true;
    };
    let gemv_cta_waves = output_dim.div_ceil(device.multiprocessor_count);
    let sm90_split_k = device.compute_major == 9
        && is_bf16
        && batch_size == MAX_GEMV_BATCH_SIZE
        && batch_size.saturating_mul(input_dim) >= SM90_SPLIT_K_MIN_BATCH_REDUCTION
        && gemv_cta_waves <= SM90_SPLIT_K_MAX_GEMV_CTA_WAVES;
    !sm90_split_k
}

#[cfg(feature = "cuda")]
static GEMV_DEVICE_INFO: LazyLock<RwLock<HashMap<GemvDeviceId, GemvDeviceInfo>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

#[cfg(feature = "cuda")]
fn gemv_device_info(device: &CudaDevice) -> Option<GemvDeviceInfo> {
    #[cfg(all(feature = "cuda", feature = "rocm"))]
    use candle_core::cuda::cudarc::driver::sys::CUdevice_attribute;
    #[cfg(not(all(feature = "cuda", feature = "rocm")))]
    use candle_core::role::backend::cudarc::driver::sys::CUdevice_attribute;

    if let Some(info) = GEMV_DEVICE_INFO.read().unwrap().get(&device.id()).copied() {
        return Some(info);
    }
    let stream = device.cuda_stream();
    let context = stream.context();
    let compute_major = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .ok()?;
    let multiprocessor_count = context
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)
        .ok()
        .and_then(|count| usize::try_from(count).ok())
        .filter(|&count| count != 0)?;
    let info = GemvDeviceInfo {
        compute_major,
        multiprocessor_count,
    };
    GEMV_DEVICE_INFO.write().unwrap().insert(device.id(), info);
    Some(info)
}

/// Controller for enabling/disabling custom GEMV kernel.
pub struct GemvController {
    enabled: AtomicBool,
}

impl GemvController {
    /// Enable or disable the custom GEMV kernel.
    pub fn set_enabled(&self, value: bool) {
        self.enabled.store(value, Ordering::SeqCst);
    }

    /// Check if the custom GEMV kernel is enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled.load(Ordering::SeqCst)
    }
}

/// Global controller for the custom GEMV kernel.
pub static GEMV_CONTROLLER: LazyLock<GemvController> = LazyLock::new(|| GemvController {
    enabled: AtomicBool::new(true),
});

/// Check if custom GEMV should be used instead of cuBLAS.
///
/// Returns true if:
/// - GEMV is enabled via controller
/// - Tensors are on CUDA device
/// - Batch size is 1-8
/// - The shape and device favor GEMV over a split-K GEMM
/// - Data type is supported (BF16, F16, F32)
/// - K dimension is even (required for vectorized loads)
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub fn should_use_gemv(x: &Tensor, w: &Tensor) -> bool {
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    return GEMV_CONTROLLER.is_enabled() && hip_gemv::eligible(x, w);
    // In dual builds the Device::Cuda match below is the role filter:
    // hip tensors fall through to plain GEMM on the AMD role.
    #[cfg(feature = "cuda")]
    {
        // Check if enabled
        if !GEMV_CONTROLLER.is_enabled() {
            return false;
        }

        let candle_core::Device::Cuda(device) = x.device() else {
            return false;
        };

        // Check batch size (1-8 supported)
        let x_dims = x.dims();
        let batch_size: usize = x_dims[..x_dims.len().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1);
        // Must be supported dtype
        let supported = matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32);
        if !supported {
            return false;
        }

        // Must match dtypes
        if x.dtype() != w.dtype() {
            return false;
        }

        // K must be even for vectorized loads
        let k = x.dim(x.rank() - 1).unwrap_or(0);
        if !k.is_multiple_of(2) {
            return false;
        }

        let output_dim = w.dims().first().copied().unwrap_or(usize::MAX);
        if !should_use_gemv_shape(
            batch_size,
            output_dim,
            k,
            x.dtype() == DType::BF16,
            gemv_device_info(device),
        ) {
            return false;
        }

        // Check that K dimensions match
        let w_k = w.dim(w.rank() - 1).unwrap_or(0);
        if k != w_k {
            return false;
        }

        true
    }
}

/// Fallback for non-GPU builds
#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub fn should_use_gemv(_x: &candle_core::Tensor, _w: &candle_core::Tensor) -> bool {
    false
}

/// Execute custom GEMV: Y = X @ W^T + bias
///
/// # Arguments
/// * `x` - Input tensor [B, K] where B is batch size (1-8)
/// * `w` - Weight matrix tensor [M, K]
/// * `bias` - Optional bias tensor [M]
///
/// # Returns
/// * Output tensor [B, M]
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
pub fn gemv(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    hip_gemv::gemv(x, w, bias)
}

/// gfx1102: a decode-sized hipBLAS GEMM costs ~48 us whatever its size, this kernel 3-8 us.
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
mod hip_gemv {
    use std::ffi::c_void;

    use candle_core::hip_backend::{cudarc::driver::DeviceRepr, CudaDType, CudaStorage};
    use candle_core::{DType, Device, Result, Shape, Storage, Tensor};
    use half::{bf16, f16};

    use super::{ffi, MAX_GEMV_BATCH_SIZE};
    use crate::utils::{hip_slice_ptr_mut_on_stream, hip_slice_ptr_on_stream};

    fn batch_size(x: &Tensor) -> usize {
        x.dims()[..x.rank().saturating_sub(1)]
            .iter()
            .product::<usize>()
            .max(1)
    }

    pub(super) fn eligible(x: &Tensor, w: &Tensor) -> bool {
        let Ok((_, k)) = w.dims2() else {
            return false;
        };
        x.device().is_hip()
            && w.device().same_device(x.device())
            && matches!(x.dtype(), DType::BF16 | DType::F16 | DType::F32)
            && x.dtype() == w.dtype()
            && w.is_contiguous()
            && x.dims().last() == Some(&k)
            // The kernel loads pairs: an odd K misaligns every other row.
            && k % 2 == 0
            && batch_size(x) <= MAX_GEMV_BATCH_SIZE
    }

    pub(super) fn gemv(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
        let (m, k) = w.dims2()?;
        let batch = batch_size(x);
        let mut dims = x.dims().to_vec();
        *dims.last_mut().expect("a linear input has a feature dim") = m;
        let x = x.contiguous()?;
        let bias = bias.map(Tensor::contiguous).transpose()?;
        let (m, k, batch) = (m as i32, k as i32, batch as i32);
        // SAFETY (all three): live HIP storages of the dtype and shapes `eligible` checked.
        match x.dtype() {
            DType::BF16 => run::<bf16>(
                &x,
                w,
                bias.as_ref(),
                dims.into(),
                |[w, x, b, y], hb, s| unsafe {
                    ffi::launch_gemv_bf16(w as _, x as _, b as _, y as _, m, k, batch, hb, s)
                },
            ),
            DType::F16 => run::<f16>(
                &x,
                w,
                bias.as_ref(),
                dims.into(),
                |[w, x, b, y], hb, s| unsafe {
                    ffi::launch_gemv_f16(w as _, x as _, b as _, y as _, m, k, batch, hb, s)
                },
            ),
            DType::F32 => run::<f32>(
                &x,
                w,
                bias.as_ref(),
                dims.into(),
                |[w, x, b, y], hb, s| unsafe {
                    ffi::launch_gemv_f32(w as _, x as _, b as _, y as _, m, k, batch, hb, s)
                },
            ),
            other => candle_core::bail!("gemv does not take {other:?}"),
        }
    }

    /// Calls `launch` with the weight, input, bias (0 when absent) and output pointers, the bias flag and the stream.
    fn run<T: CudaDType + DeviceRepr>(
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        out_shape: Shape,
        launch: impl FnOnce([u64; 4], bool, *mut c_void),
    ) -> Result<Tensor> {
        let Device::Hip(dev) = x.device() else {
            candle_core::bail!("hip gemv takes HIP tensors");
        };
        let stream = dev.cuda_stream();
        let (w_s, w_l) = w.storage_and_layout();
        let Storage::Hip(w_s) = &*w_s else {
            candle_core::bail!("hip gemv takes HIP weights");
        };
        let (w_ptr, _w_guard) =
            hip_slice_ptr_on_stream(w_s.as_cuda_slice::<T>()?, w_l.start_offset(), &stream);
        let (x_s, x_l) = x.storage_and_layout();
        let Storage::Hip(x_s) = &*x_s else {
            candle_core::bail!("hip gemv takes HIP inputs");
        };
        let (x_ptr, _x_guard) =
            hip_slice_ptr_on_stream(x_s.as_cuda_slice::<T>()?, x_l.start_offset(), &stream);
        let bias_parts = bias.map(Tensor::storage_and_layout);
        let (b_ptr, _b_guard) = match &bias_parts {
            Some((b_s, b_l)) => {
                let Storage::Hip(b_s) = &**b_s else {
                    candle_core::bail!("hip gemv takes a HIP bias");
                };
                let (ptr, guard) =
                    hip_slice_ptr_on_stream(b_s.as_cuda_slice::<T>()?, b_l.start_offset(), &stream);
                (ptr, Some(guard))
            }
            None => (0, None),
        };
        // SAFETY: the kernel writes every element before anything reads them.
        let mut y = unsafe { dev.alloc::<T>(out_shape.elem_count())? };
        let (y_ptr, y_guard) = hip_slice_ptr_mut_on_stream(&mut y, 0, &stream);
        launch(
            [w_ptr, x_ptr, b_ptr, y_ptr],
            bias.is_some(),
            stream.cu_stream() as *mut c_void,
        );
        drop(y_guard);
        Ok(Tensor::from((
            Storage::Hip(CudaStorage::wrap_cuda_slice(y, dev.clone())),
            out_shape,
        )))
    }

    #[cfg(test)]
    mod tests {
        use candle_core::{DType, Device, Result, Tensor};

        #[test]
        fn hip_gemv_matches_matmul() -> Result<()> {
            let hip = Device::new_hip(0)?;
            for (m, k, batch) in [(256, 2048, 1), (1, 2048, 1), (512, 2048, 3), (6, 64, 8)] {
                for dtype in [DType::BF16, DType::F16, DType::F32] {
                    let w = (Tensor::randn(0f32, 0.05, (m, k), &Device::Cpu)?).to_dtype(dtype)?;
                    let x = Tensor::randn(0f32, 1.0, (batch, k), &Device::Cpu)?.to_dtype(dtype)?;
                    let b = Tensor::randn(0f32, 1.0, m, &Device::Cpu)?.to_dtype(dtype)?;
                    let (wd, xd, bd) = (w.to_device(&hip)?, x.to_device(&hip)?, b.to_device(&hip)?);
                    assert!(super::eligible(&xd, &wd));
                    let expected = x
                        .to_dtype(DType::F32)?
                        .matmul(&w.to_dtype(DType::F32)?.t()?)?
                        .broadcast_add(&b.to_dtype(DType::F32)?)?;
                    let got = super::gemv(&xd, &wd, Some(&bd))?
                        .to_dtype(DType::F32)?
                        .to_device(&Device::Cpu)?;
                    let err = (got - &expected)?.abs()?.max_all()?.to_scalar::<f32>()?;
                    let scale = expected.abs()?.max_all()?.to_scalar::<f32>()?;
                    // One output rounding of the dtype, relative to the largest output.
                    let tol = match dtype {
                        DType::BF16 => 1e-2,
                        DType::F16 => 2e-3,
                        _ => 1e-5,
                    };
                    assert!(
                        err <= tol * scale.max(1.0),
                        "{dtype:?} {m}x{k} b={batch}: {err} vs {scale}"
                    );
                }
            }
            Ok(())
        }
    }
}
#[cfg(feature = "cuda")]
pub fn gemv(x: &Tensor, w: &Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let dev = get_cuda_device(x)?;

    // Get dimensions
    let (m, k) = w.dims2()?;

    // Calculate batch size from input shape
    let x_dims = x.dims();
    let batch_size: usize = x_dims[..x_dims.len().saturating_sub(1)]
        .iter()
        .product::<usize>()
        .max(1);

    if batch_size > MAX_GEMV_BATCH_SIZE {
        candle_core::bail!(
            "GEMV batch size {} exceeds maximum {}",
            batch_size,
            MAX_GEMV_BATCH_SIZE
        );
    }

    // Check K dimension
    let x_k = x.dim(x.rank() - 1)?;
    if x_k != k {
        candle_core::bail!("GEMV dimension mismatch: x has K={} but W has K={}", x_k, k);
    }

    // Validate bias if present
    if let Some(b) = bias {
        let b_len = b.elem_count();
        if b_len != m {
            candle_core::bail!(
                "GEMV bias dimension mismatch: bias has {} elements but M={}",
                b_len,
                m
            );
        }
    }

    // Output shape matches input batch dims with last dim = M
    let output_shape = {
        let mut shape = x.dims().to_vec();
        *shape.last_mut().unwrap() = m;
        shape
    };

    // Dispatch based on dtype
    match x.dtype() {
        DType::BF16 => gemv_bf16(dev, x, w, bias, batch_size, m, k, &output_shape),
        DType::F16 => gemv_f16(dev, x, w, bias, batch_size, m, k, &output_shape),
        DType::F32 => gemv_f32(dev, x, w, bias, batch_size, m, k, &output_shape),
        dt => candle_core::bail!("GEMV unsupported dtype: {:?}", dt),
    }
}

#[cfg(feature = "cuda")]
fn gemv_bf16(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    let mut y_buf = unsafe { dev.alloc::<bf16>(batch_size * m)? };

    let (w_s, w_l) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        candle_core::bail!("Expected CUDA storage for weights");
    };
    let (w_ptr, _w_guard) = slice_ptr(w_s.as_cuda_slice::<bf16>()?, w_l.start_offset());

    let x_contig;
    let (x_s, x_l) = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x.storage_and_layout()
    } else {
        x_contig = x.contiguous()?;
        x_contig.storage_and_layout()
    };
    let Storage::Cuda(x_s) = &*x_s else {
        candle_core::bail!("Expected CUDA storage for input");
    };
    let (x_ptr, _x_guard) = slice_ptr(x_s.as_cuda_slice::<bf16>()?, x_l.start_offset());

    let stream = dev.cuda_stream();
    let (y_ptr, y_guard) = y_buf.device_ptr_mut(&stream);

    let bias_storage = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, has_bias, _bias_guard) = if let Some((ref b_arc, b_l)) = bias_storage {
        let Storage::Cuda(b_s) = &**b_arc else {
            candle_core::bail!("Expected CUDA storage for bias");
        };
        let (b_ptr, b_guard) = slice_ptr(b_s.as_cuda_slice::<bf16>()?, b_l.start_offset());
        (b_ptr, true, Some(b_guard))
    } else {
        (0u64, false, None)
    };

    unsafe {
        role_ffi::launch_gemv_bf16(
            w_ptr as *const bf16,
            x_ptr as *const bf16,
            bias_ptr as *const bf16,
            y_ptr as *mut bf16,
            m as i32,
            k as i32,
            batch_size as i32,
            has_bias,
            stream.cu_stream() as *mut std::ffi::c_void,
        );
    }

    drop(y_guard);

    let y_storage = CudaStorage::wrap_cuda_slice(y_buf, dev.clone());
    let y = Tensor::from((Storage::Cuda(y_storage), Shape::from(output_shape)));

    Ok(y)
}

#[cfg(feature = "cuda")]
fn gemv_f16(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    let mut y_buf = unsafe { dev.alloc::<f16>(batch_size * m)? };

    let (w_s, w_l) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        candle_core::bail!("Expected CUDA storage for weights");
    };
    let (w_ptr, _w_guard) = slice_ptr(w_s.as_cuda_slice::<f16>()?, w_l.start_offset());

    let x_contig;
    let (x_s, x_l) = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x.storage_and_layout()
    } else {
        x_contig = x.contiguous()?;
        x_contig.storage_and_layout()
    };
    let Storage::Cuda(x_s) = &*x_s else {
        candle_core::bail!("Expected CUDA storage for input");
    };
    let (x_ptr, _x_guard) = slice_ptr(x_s.as_cuda_slice::<f16>()?, x_l.start_offset());

    let stream = dev.cuda_stream();
    let (y_ptr, y_guard) = y_buf.device_ptr_mut(&stream);

    let bias_storage = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, has_bias, _bias_guard) = if let Some((ref b_arc, b_l)) = bias_storage {
        let Storage::Cuda(b_s) = &**b_arc else {
            candle_core::bail!("Expected CUDA storage for bias");
        };
        let (b_ptr, b_guard) = slice_ptr(b_s.as_cuda_slice::<f16>()?, b_l.start_offset());
        (b_ptr, true, Some(b_guard))
    } else {
        (0u64, false, None)
    };

    unsafe {
        role_ffi::launch_gemv_f16(
            w_ptr as *const f16,
            x_ptr as *const f16,
            bias_ptr as *const f16,
            y_ptr as *mut f16,
            m as i32,
            k as i32,
            batch_size as i32,
            has_bias,
            stream.cu_stream() as *mut std::ffi::c_void,
        );
    }

    drop(y_guard);

    let y_storage = CudaStorage::wrap_cuda_slice(y_buf, dev.clone());
    let y = Tensor::from((Storage::Cuda(y_storage), Shape::from(output_shape)));

    Ok(y)
}

#[cfg(feature = "cuda")]
fn gemv_f32(
    dev: &CudaDevice,
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    batch_size: usize,
    m: usize,
    k: usize,
    output_shape: &[usize],
) -> Result<Tensor> {
    let mut y_buf = unsafe { dev.alloc::<f32>(batch_size * m)? };

    let (w_s, w_l) = w.storage_and_layout();
    let Storage::Cuda(w_s) = &*w_s else {
        candle_core::bail!("Expected CUDA storage for weights");
    };
    let (w_ptr, _w_guard) = slice_ptr(w_s.as_cuda_slice::<f32>()?, w_l.start_offset());

    let x_contig;
    let (x_s, x_l) = if batch_size == 1 && x.layout().stride()[x.rank() - 1] == 1 {
        x.storage_and_layout()
    } else {
        x_contig = x.contiguous()?;
        x_contig.storage_and_layout()
    };
    let Storage::Cuda(x_s) = &*x_s else {
        candle_core::bail!("Expected CUDA storage for input");
    };
    let (x_ptr, _x_guard) = slice_ptr(x_s.as_cuda_slice::<f32>()?, x_l.start_offset());

    let stream = dev.cuda_stream();
    let (y_ptr, y_guard) = y_buf.device_ptr_mut(&stream);

    let bias_storage = bias.map(|b| b.storage_and_layout());
    let (bias_ptr, has_bias, _bias_guard) = if let Some((ref b_arc, b_l)) = bias_storage {
        let Storage::Cuda(b_s) = &**b_arc else {
            candle_core::bail!("Expected CUDA storage for bias");
        };
        let (b_ptr, b_guard) = slice_ptr(b_s.as_cuda_slice::<f32>()?, b_l.start_offset());
        (b_ptr, true, Some(b_guard))
    } else {
        (0u64, false, None)
    };

    unsafe {
        role_ffi::launch_gemv_f32(
            w_ptr as *const f32,
            x_ptr as *const f32,
            bias_ptr as *const f32,
            y_ptr as *mut f32,
            m as i32,
            k as i32,
            batch_size as i32,
            has_bias,
            stream.cu_stream() as *mut std::ffi::c_void,
        );
    }

    drop(y_guard);

    let y_storage = CudaStorage::wrap_cuda_slice(y_buf, dev.clone());
    let y = Tensor::from((Storage::Cuda(y_storage), Shape::from(output_shape)));

    Ok(y)
}

#[cfg(not(any(feature = "cuda", feature = "rocm")))]
pub fn gemv(
    _x: &candle_core::Tensor,
    _w: &candle_core::Tensor,
    _bias: Option<&candle_core::Tensor>,
) -> candle_core::Result<candle_core::Tensor> {
    candle_core::bail!("GEMV requires CUDA feature");
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    #[test]
    fn gemv_shape_policy_tracks_output_work() {
        for batch_size in [1, 2, 4, 8] {
            let boundary = MAX_GEMV_OUTPUT_ELEMENTS / batch_size;
            assert!(should_use_gemv_shape(
                batch_size, boundary, 1024, true, None
            ));
            assert!(!should_use_gemv_shape(
                batch_size,
                boundary + 1,
                1024,
                true,
                None
            ));
        }
    }

    #[test]
    fn gemv_shape_policy_keeps_tiny_projections() {
        for batch_size in [1, 2, 4, 8] {
            assert!(should_use_gemv_shape(batch_size, 96, 1024, true, None));
        }
    }

    #[test]
    fn sm90_long_reduction_uses_split_k_gemm_for_small_cta_grids() {
        let sm90 = Some(GemvDeviceInfo {
            compute_major: 9,
            multiprocessor_count: 132,
        });
        assert!(!should_use_gemv_shape(8, 96, 5120, true, sm90));
        assert!(!should_use_gemv_shape(8, 512, 5120, true, sm90));
        assert!(should_use_gemv_shape(4, 96, 5120, true, sm90));
        assert!(should_use_gemv_shape(8, 96, 2048, true, sm90));
        assert!(should_use_gemv_shape(8, 96, 5120, false, sm90));
        assert!(should_use_gemv_shape(
            8,
            96,
            5120,
            true,
            Some(GemvDeviceInfo {
                compute_major: 8,
                multiprocessor_count: 108,
            })
        ));
        assert!(should_use_gemv_shape(
            8,
            96,
            5120,
            true,
            Some(GemvDeviceInfo {
                compute_major: 9,
                multiprocessor_count: 16,
            })
        ));
    }

    #[test]
    fn gemv_shape_policy_rejects_large_and_unsupported_batches() {
        assert!(!should_use_gemv_shape(1, 5_120, 1024, true, None));
        assert!(!should_use_gemv_shape(8, 248_320, 1024, true, None));
        assert!(!should_use_gemv_shape(16, 96, 1024, true, None));
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;
    use candle_core::{cuda::cudarc::driver::sys, Device};
    use std::hint::black_box;

    #[test]
    fn gemv_matches_cpu_reference() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        let x = Tensor::randn(0f32, 1f32, (2, 128), &dev)?.to_dtype(DType::BF16)?;
        let w = Tensor::randn(0f32, 1f32, (96, 128), &dev)?.to_dtype(DType::BF16)?;
        let bias = Tensor::randn(0f32, 1f32, (96,), &dev)?.to_dtype(DType::BF16)?;
        assert!(should_use_gemv(&x, &w));

        let y = gemv(&x, &w, Some(&bias))?.to_dtype(DType::F32)?;

        let cpu = Device::Cpu;
        let x_ref = x.to_device(&cpu)?.to_dtype(DType::F32)?;
        let w_ref = w.to_device(&cpu)?.to_dtype(DType::F32)?;
        let bias_ref = bias.to_device(&cpu)?.to_dtype(DType::F32)?;
        let expected = x_ref.matmul(&w_ref.t()?)?.broadcast_add(&bias_ref);

        let diff = (y.to_device(&cpu)? - expected)?.abs()?;
        let max_diff = diff.max_all()?.to_scalar::<f32>()?;
        assert!(
            max_diff <= 0.1,
            "gemv output diverged from CPU reference: max abs diff {max_diff}"
        );
        Ok(())
    }

    #[test]
    #[cfg(all(feature = "cuda", feature = "rocm"))]
    fn gemv_gate_rejects_hip_role() -> Result<()> {
        let dev = Device::new_hip(0)?;
        let x = Tensor::randn(0f32, 1f32, (2, 128), &dev)?.to_dtype(DType::BF16)?;
        let w = Tensor::randn(0f32, 1f32, (96, 128), &dev)?.to_dtype(DType::BF16)?;
        assert!(!should_use_gemv(&x, &w));
        Ok(())
    }

    const BENCH_BATCH_SIZES: &[usize] = &[1, 2, 4, 8, 16];
    const BENCH_OUTPUT_DIMS: &[usize] = &[
        96, 128, 256, 512, 1_024, 2_048, 4_096, 5_120, 16_384, 248_320,
    ];
    const BENCH_INPUT_DIM: usize = 5_120;
    const BENCH_WARMUP: usize = 5;
    const BENCH_ITERATIONS: usize = 20;
    const GDN_GATE_BENCH_LAYERS: usize = 128;
    const GDN_GATE_OUTPUT_DIM: usize = 96;
    const CORRECTNESS_TOLERANCE: f32 = 32.0;

    fn cuda_error(context: &str, error: impl std::fmt::Display) -> candle_core::Error {
        candle_core::Error::Msg(format!("{context}: {error}"))
    }

    fn benchmark_iterations() -> usize {
        std::env::var("MISTRALRS_GEMV_BENCH_ITERATIONS")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(BENCH_ITERATIONS)
    }

    fn benchmark_batch_size() -> usize {
        std::env::var("MISTRALRS_GEMV_BENCH_BATCH")
            .ok()
            .and_then(|value| value.parse().ok())
            .unwrap_or(MAX_GEMV_BATCH_SIZE)
    }

    fn measure_gpu_us(
        device: &Device,
        iterations: usize,
        mut launch: impl FnMut() -> Result<Tensor>,
    ) -> Result<f64> {
        for _ in 0..BENCH_WARMUP {
            black_box(launch()?);
        }
        device.synchronize()?;

        let cuda = device.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let start = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA start event failed", error))?;
        let mut outputs = Vec::with_capacity(iterations);
        for _ in 0..iterations {
            outputs.push(launch()?);
        }
        let end = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA end event failed", error))?;
        end.synchronize()
            .map_err(|error| cuda_error("CUDA event synchronization failed", error))?;
        black_box(&outputs);

        let elapsed_ms = start
            .elapsed_ms(&end)
            .map_err(|error| cuda_error("CUDA event timing failed", error))?;
        Ok(f64::from(elapsed_ms) * 1_000.0 / iterations as f64)
    }

    fn measure_cuda_graph_us<T>(
        device: &Device,
        iterations: usize,
        capture: impl FnOnce() -> Result<T>,
    ) -> Result<f64> {
        let cuda = device.as_cuda_device()?;
        let stream = cuda.cuda_stream();
        let restore_event_tracking = stream.context().is_event_tracking();
        if restore_event_tracking {
            unsafe { stream.context().disable_event_tracking() };
        }
        if let Err(error) =
            stream.begin_capture_with_mode(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
        {
            if restore_event_tracking {
                unsafe { stream.context().enable_event_tracking() };
            }
            return Err(cuda_error("CUDA graph capture failed", error));
        }
        let captured = capture();
        let graph = stream.end_capture_with_flags(
            sys::CUgraphInstantiate_flags::CUDA_GRAPH_INSTANTIATE_FLAG_AUTO_FREE_ON_LAUNCH,
        );
        if restore_event_tracking {
            unsafe { stream.context().enable_event_tracking() };
        }
        let captured = captured?;
        let graph = graph
            .map_err(|error| cuda_error("CUDA graph instantiation failed", error))?
            .ok_or_else(|| candle_core::Error::msg("CUDA graph capture returned no graph"))?;

        for _ in 0..BENCH_WARMUP {
            graph
                .launch()
                .map_err(|error| cuda_error("CUDA graph launch failed", error))?;
        }
        stream
            .synchronize()
            .map_err(|error| cuda_error("CUDA graph warmup failed", error))?;

        let start = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA start event failed", error))?;
        for _ in 0..iterations {
            graph
                .launch()
                .map_err(|error| cuda_error("CUDA graph launch failed", error))?;
        }
        let end = stream
            .record_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))
            .map_err(|error| cuda_error("CUDA end event failed", error))?;
        end.synchronize()
            .map_err(|error| cuda_error("CUDA event synchronization failed", error))?;
        black_box((&captured, &graph));

        let elapsed_ms = start
            .elapsed_ms(&end)
            .map_err(|error| cuda_error("CUDA event timing failed", error))?;
        Ok(f64::from(elapsed_ms) * 1_000.0 / iterations as f64)
    }

    #[test]
    #[ignore = "reports the CUDA GEMV/GEMM crossover on the installed GPU"]
    fn benchmark_bf16_gemv_gemm_crossover() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let iterations = benchmark_iterations();
        println!("batch,output_dim,input_dim,gemv_us,gemm_us,fastest,selected");

        for &output_dim in BENCH_OUTPUT_DIMS {
            let weight = Tensor::ones((output_dim, BENCH_INPUT_DIM), DType::BF16, &device)?;
            let weight_t = weight.t()?;
            for &batch_size in BENCH_BATCH_SIZES {
                let input = Tensor::ones((batch_size, BENCH_INPUT_DIM), DType::BF16, &device)?;
                let gemm_output = input.matmul(&weight_t)?;
                let gemv_us = if batch_size <= MAX_GEMV_BATCH_SIZE {
                    let gemv_output = gemv(&input, &weight, None)?;
                    let max_diff = (gemv_output.to_dtype(DType::F32)?
                        - gemm_output.to_dtype(DType::F32)?)?
                    .abs()?
                    .max_all()?
                    .to_scalar::<f32>()?;
                    assert!(
                        max_diff <= CORRECTNESS_TOLERANCE,
                        "batch={batch_size} output_dim={output_dim} max_diff={max_diff}"
                    );
                    Some(measure_gpu_us(&device, iterations, || {
                        gemv(&input, &weight, None)
                    })?)
                } else {
                    None
                };
                let gemm_us = measure_gpu_us(&device, iterations, || input.matmul(&weight_t))?;
                let (gemv, fastest) = match gemv_us {
                    Some(gemv_us) => (
                        format!("{gemv_us:.3}"),
                        if gemv_us < gemm_us { "gemv" } else { "gemm" },
                    ),
                    None => ("unsupported".to_string(), "gemm"),
                };
                let selected = if should_use_gemv_shape(
                    batch_size,
                    output_dim,
                    BENCH_INPUT_DIM,
                    true,
                    gemv_device_info(device.as_cuda_device()?),
                ) {
                    "gemv"
                } else {
                    "gemm"
                };
                println!(
                    "{batch_size},{output_dim},{BENCH_INPUT_DIM},{gemv},{gemm_us:.3},{fastest},{selected}"
                );
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "reports the CUDA graph crossover for cold GDN gate projection weights"]
    fn benchmark_bf16_gdn_gate_projection_cuda_graph_crossover() -> Result<()> {
        let device = Device::new_cuda(0)?;
        let iterations = benchmark_iterations();
        let weights = (0..GDN_GATE_BENCH_LAYERS)
            .map(|_| Tensor::ones((GDN_GATE_OUTPUT_DIM, BENCH_INPUT_DIM), DType::BF16, &device))
            .collect::<Result<Vec<_>>>()?;
        device.synchronize()?;

        println!("batch,gemv_us_per_projection,gemm_us_per_projection,fastest");
        let batch_size = benchmark_batch_size();
        let input = Tensor::ones((batch_size, 1, BENCH_INPUT_DIM), DType::BF16, &device)?;
        let gemv_us = measure_cuda_graph_us(&device, iterations, || {
            weights
                .iter()
                .map(|weight| gemv(&input, weight, None))
                .collect::<Result<Vec<_>>>()
        })? / GDN_GATE_BENCH_LAYERS as f64;
        let gemm_us = measure_cuda_graph_us(&device, iterations, || {
            let input = input.reshape((batch_size, BENCH_INPUT_DIM))?;
            weights
                .iter()
                .map(|weight| input.matmul(&weight.t()?))
                .collect::<Result<Vec<_>>>()
        })? / GDN_GATE_BENCH_LAYERS as f64;
        let fastest = if gemv_us < gemm_us { "gemv" } else { "gemm" };
        println!("{batch_size},{gemv_us:.3},{gemm_us:.3},{fastest}");
        Ok(())
    }
}
