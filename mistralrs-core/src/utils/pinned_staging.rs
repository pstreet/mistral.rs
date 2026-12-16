//! Page-locked host memory for the host hops of a decode step: the copies down are enqueued
//! together and waited for once, and the copies up start without staging through pageable memory
//! (a pageable upload blocks the host until the stream has drained). Other devices take the
//! plain copies.

use candle_core::{Device, Result, Tensor};

#[cfg(feature = "rocm")]
use candle_core::hip_backend::cudarc::driver::{sys, CudaStream, DevicePtr, PinnedHostSlice};
#[cfg(feature = "rocm")]
use candle_core::{DType, Storage, WithDType};

// Offsets of the tensors packed in the buffer, and the minimum capacity of a fresh buffer.
#[cfg(feature = "rocm")]
const ALIGN: usize = 256;
#[cfg(feature = "rocm")]
const MIN_BYTES: usize = 1 << 16;
// Room for the hop inputs a decode graph copies down itself: a few tokens of hidden states.
#[cfg(feature = "rocm")]
const CAPTURE_BYTES: usize = 1 << 16;

#[cfg(feature = "rocm")]
struct Buffer {
    slice: PinnedHostSlice<u8>,
    ptr: *mut u8,
    // Bytes at the start of the buffer that uploads may still be reading: they stack up from
    // offset 0 until the stream is next synchronized.
    uploading: usize,
}

// SAFETY: `ptr` is owned by `slice`, which is Send; the Mutex serializes every access.
#[cfg(feature = "rocm")]
unsafe impl Send for Buffer {}

#[derive(Default)]
pub(crate) struct PinnedStaging {
    #[cfg(feature = "rocm")]
    buffer: std::sync::Mutex<Option<Buffer>>,
    // Destination of the copies down recorded in decode graphs, allocated outside any capture.
    #[cfg(feature = "rocm")]
    capture: std::sync::Mutex<Option<Buffer>>,
}

/// Copies down that a decode graph records, ahead of an event the host waits on in a replay.
#[cfg(feature = "rocm")]
pub(crate) struct CapturedDownload {
    event: candle_core::hip_backend::cudarc::driver::CudaEvent,
    parts: Vec<(usize, DType, Vec<usize>)>,
}

#[cfg(feature = "rocm")]
fn stream_of(device: &Device) -> Result<std::sync::Arc<CudaStream>> {
    Ok(device.as_hip_device()?.cuda_stream())
}

impl PinnedStaging {
    /// Copies `tensors`, each contiguous on the same device, to CPU tensors. On HIP: one batch of
    /// async copies into page-locked memory and a single stream synchronization.
    pub(crate) fn download(&self, tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
        #[cfg(feature = "rocm")]
        if tensors.first().is_some_and(|t| t.device().is_hip()) {
            return self.download_hip(tensors);
        }
        tensors.iter().map(|t| t.to_device(&Device::Cpu)).collect()
    }

    /// The CPU tensor `host` on `device`. On HIP the copy runs from page-locked memory behind the
    /// host, which only waits for it when the buffer runs out of room.
    pub(crate) fn upload(&self, host: &Tensor, device: &Device) -> Result<Tensor> {
        #[cfg(feature = "rocm")]
        if device.is_hip() {
            let host = host.contiguous()?;
            let (storage, layout) = host.storage_and_layout();
            let Storage::Cpu(cpu) = &*storage else {
                candle_core::bail!("pinned upload takes a CPU tensor");
            };
            let range = layout.start_offset()..layout.start_offset() + host.elem_count();
            let shape = host.shape().clone();
            return match host.dtype() {
                DType::BF16 => {
                    self.upload_slice(&cpu.as_slice::<half::bf16>()?[range], shape, device)
                }
                DType::F16 => {
                    self.upload_slice(&cpu.as_slice::<half::f16>()?[range], shape, device)
                }
                DType::F32 => self.upload_slice(&cpu.as_slice::<f32>()?[range], shape, device),
                DType::U32 => self.upload_slice(&cpu.as_slice::<u32>()?[range], shape, device),
                other => candle_core::bail!("pinned upload does not take {other:?}"),
            };
        }
        host.to_device(device)
    }

    /// Copies the CPU tensor `host` into `dst`, a contiguous device tensor of the same dtype and
    /// element count. On HIP one copy up from page-locked memory, behind the host.
    pub(crate) fn upload_into(&self, host: &Tensor, dst: &Tensor) -> Result<()> {
        if host.dtype() != dst.dtype() || host.elem_count() != dst.elem_count() {
            candle_core::bail!(
                "pinned upload_into needs a host tensor of the destination's dtype and size"
            );
        }
        #[cfg(feature = "rocm")]
        if dst.device().is_hip() {
            let host = host.contiguous()?;
            let (storage, layout) = host.storage_and_layout();
            let Storage::Cpu(cpu) = &*storage else {
                candle_core::bail!("pinned upload_into takes a CPU tensor");
            };
            let range = layout.start_offset()..layout.start_offset() + host.elem_count();
            return match host.dtype() {
                DType::BF16 => self.copy_into(&cpu.as_slice::<half::bf16>()?[range], dst),
                DType::F32 => self.copy_into(&cpu.as_slice::<f32>()?[range], dst),
                other => candle_core::bail!("pinned upload_into does not take {other:?}"),
            };
        }
        dst.slice_set(&host.to_device(dst.device())?.reshape(dst.shape())?, 0, 0)
    }
}

#[cfg(feature = "rocm")]
impl PinnedStaging {
    /// The buffer, grown to hold `bytes`; uploads still reading the old one finish first.
    fn reserve<'a>(
        guard: &'a mut Option<Buffer>,
        bytes: usize,
        device: &Device,
    ) -> Result<&'a mut Buffer> {
        if guard.as_ref().is_none_or(|b| b.slice.len() < bytes) {
            if guard.as_ref().is_some_and(|b| b.uploading > 0) {
                device.synchronize()?;
            }
            *guard = None;
            *guard = Some(Self::alloc(bytes.max(MIN_BYTES), device)?);
        }
        Ok(guard.as_mut().expect("reserved above"))
    }

    fn alloc(bytes: usize, device: &Device) -> Result<Buffer> {
        let stream = stream_of(device)?;
        let mut slice = unsafe { stream.context().alloc_pinned_cached::<u8>(bytes) }
            .map_err(candle_core::Error::wrap)?;
        let ptr = slice.as_mut_ptr().map_err(candle_core::Error::wrap)?;
        Ok(Buffer {
            slice,
            ptr,
            uploading: 0,
        })
    }

    /// Offsets of `tensors` packed in a buffer, and their total size.
    fn pack(tensors: &[&Tensor]) -> Result<(Vec<usize>, usize)> {
        let device = tensors[0].device();
        let mut offsets = Vec::with_capacity(tensors.len());
        let mut total = 0;
        for t in tensors {
            if !t.is_contiguous() || !t.device().same_device(device) {
                candle_core::bail!("pinned download takes contiguous tensors of one device");
            }
            offsets.push(total);
            total += (t.elem_count() * t.dtype().size_in_bytes()).next_multiple_of(ALIGN);
        }
        Ok((offsets, total))
    }

    /// Allocates the page-locked room decode graphs copy hop inputs into; a capture cannot.
    pub(crate) fn reserve_capture(&self, device: &Device) -> Result<()> {
        let mut guard = self.capture.lock().expect("pinned staging poisoned");
        if guard.is_none() && !crate::utils::gather_guard::is_capturing(device) {
            *guard = Some(Self::alloc(CAPTURE_BYTES, device)?);
        }
        Ok(())
    }

    /// Records in the graph being captured the copies of `tensors` down to page-locked memory and
    /// an event behind them. None when no room was reserved or the tensors do not fit in it.
    pub(crate) fn capture_download(&self, tensors: &[&Tensor]) -> Result<Option<CapturedDownload>> {
        let (offsets, total) = Self::pack(tensors)?;
        let guard = self.capture.lock().expect("pinned staging poisoned");
        let Some(buffer) = guard.as_ref().filter(|b| b.slice.len() >= total) else {
            return Ok(None);
        };
        let stream = stream_of(tensors[0].device())?;
        Self::enqueue_down(buffer.ptr, tensors, &offsets, &stream)?;
        let event = stream
            .context()
            .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
            .map_err(candle_core::Error::wrap)?;
        stream
            .capture_event_record(&event)
            .map_err(candle_core::Error::wrap)?;
        Ok(Some(CapturedDownload {
            event,
            parts: tensors
                .iter()
                .zip(offsets)
                .map(|(t, offset)| (offset, t.dtype(), t.dims().to_vec()))
                .collect(),
        }))
    }

    /// Waits in a replay for the copies `down` recorded and reads them as CPU tensors.
    pub(crate) fn captured(&self, down: &CapturedDownload) -> Result<Vec<Tensor>> {
        down.event.synchronize().map_err(candle_core::Error::wrap)?;
        // The event follows, in stream order, every copy up staged before this replay's graph.
        if let Some(buffer) = self
            .buffer
            .lock()
            .expect("pinned staging poisoned")
            .as_mut()
        {
            buffer.uploading = 0;
        }
        let guard = self.capture.lock().expect("pinned staging poisoned");
        let buffer = guard
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("captured download lost its buffer"))?;
        down.parts
            .iter()
            .map(|(offset, dtype, dims)| {
                let bytes = dims.iter().product::<usize>() * dtype.size_in_bytes();
                // SAFETY: the recorded copies into this range completed at the event above, and
                // the buffer is never freed while the staging lives.
                let data = unsafe { std::slice::from_raw_parts(buffer.ptr.add(*offset), bytes) };
                Tensor::from_raw_buffer(data, *dtype, dims, &Device::Cpu)
            })
            .collect()
    }

    fn download_hip(&self, tensors: &[&Tensor]) -> Result<Vec<Tensor>> {
        let device = tensors[0].device().clone();
        let stream = stream_of(&device)?;
        let (offsets, total) = Self::pack(tensors)?;
        let mut guard = self.buffer.lock().expect("pinned staging poisoned");
        let buffer = Self::reserve(&mut guard, total, &device)?;
        // The copies land after the pending uploads in stream order, so they may overwrite the
        // bytes those uploads read.
        Self::enqueue_down(buffer.ptr, tensors, &offsets, &stream)?;
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        buffer.uploading = 0;
        tensors
            .iter()
            .zip(&offsets)
            .map(|(t, &offset)| {
                let bytes = t.elem_count() * t.dtype().size_in_bytes();
                // SAFETY: the copies into this range completed at the synchronization above.
                let data = unsafe { std::slice::from_raw_parts(buffer.ptr.add(offset), bytes) };
                Tensor::from_raw_buffer(data, t.dtype(), t.dims(), &Device::Cpu)
            })
            .collect()
    }

    /// Enqueues the copies of `tensors` down to `dst` at `offsets`.
    fn enqueue_down(
        dst: *mut u8,
        tensors: &[&Tensor],
        offsets: &[usize],
        stream: &CudaStream,
    ) -> Result<()> {
        for (t, &offset) in tensors.iter().zip(offsets) {
            let elem = t.dtype().size_in_bytes();
            let (storage, layout) = t.storage_and_layout();
            let Storage::Hip(src) = &*storage else {
                candle_core::bail!("pinned download takes HIP tensors");
            };
            let base = match t.dtype() {
                DType::U8 => src.as_cuda_slice::<u8>()?.device_ptr(&stream).0,
                DType::U32 => src.as_cuda_slice::<u32>()?.device_ptr(&stream).0,
                DType::I64 => src.as_cuda_slice::<i64>()?.device_ptr(&stream).0,
                DType::F32 => src.as_cuda_slice::<f32>()?.device_ptr(&stream).0,
                DType::F16 => src.as_cuda_slice::<half::f16>()?.device_ptr(&stream).0,
                DType::BF16 => src.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0,
                other => candle_core::bail!("pinned download does not take {other:?}"),
            };
            // SAFETY: the caller keeps the destination range alive until the copy is waited for.
            let code = unsafe {
                sys::hipMemcpyAsync(
                    dst.add(offset).cast(),
                    (base + (layout.start_offset() * elem) as u64) as *const std::ffi::c_void,
                    t.elem_count() * elem,
                    sys::CU_MEMCPY_DEVICE_TO_HOST,
                    stream.cu_stream(),
                )
            };
            if code != 0 {
                candle_core::bail!("pinned download failed with HIP code {code}");
            }
        }
        Ok(())
    }

    /// Copies `data` into the buffer past every upload still in flight; the copy up that reads it
    /// must be enqueued while `guard` is held.
    fn stage<'a, T: WithDType>(
        guard: &'a mut Option<Buffer>,
        data: &[T],
        device: &Device,
    ) -> Result<&'a [T]> {
        let bytes = std::mem::size_of_val(data);
        if let Some(buffer) = guard.as_mut() {
            if buffer.uploading + bytes > buffer.slice.len() {
                device.synchronize()?;
                buffer.uploading = 0;
            }
        }
        let buffer = Self::reserve(guard, bytes, device)?;
        let offset = buffer.uploading;
        // SAFETY: [offset, offset + bytes) lies in the buffer, past every upload still in flight,
        // and T is plain data.
        let staged = unsafe {
            let dst = buffer.ptr.add(offset);
            std::ptr::copy_nonoverlapping(data.as_ptr().cast::<u8>(), dst, bytes);
            std::slice::from_raw_parts(dst.cast::<T>(), data.len())
        };
        buffer.uploading = (offset + bytes).next_multiple_of(ALIGN);
        Ok(staged)
    }

    fn upload_slice<T: WithDType>(
        &self,
        data: &[T],
        shape: candle_core::Shape,
        device: &Device,
    ) -> Result<Tensor> {
        let mut guard = self.buffer.lock().expect("pinned staging poisoned");
        let staged = Self::stage(&mut guard, data, device)?;
        Tensor::from_slice(staged, shape, device)
    }

    fn copy_into<T: WithDType>(&self, data: &[T], dst: &Tensor) -> Result<()> {
        let device = dst.device();
        let stream = stream_of(device)?;
        let (storage, layout) = dst.storage_and_layout();
        let Storage::Hip(dst_hip) = &*storage else {
            candle_core::bail!("pinned upload_into writes a HIP tensor");
        };
        if !layout.is_contiguous() {
            candle_core::bail!("pinned upload_into writes a contiguous tensor");
        }
        let base = match dst.dtype() {
            DType::BF16 => dst_hip.as_cuda_slice::<half::bf16>()?.device_ptr(&stream).0,
            DType::F32 => dst_hip.as_cuda_slice::<f32>()?.device_ptr(&stream).0,
            other => candle_core::bail!("pinned upload_into does not write {other:?}"),
        };
        let mut guard = self.buffer.lock().expect("pinned staging poisoned");
        let staged = Self::stage(&mut guard, data, device)?;
        // SAFETY: the staged range stays reserved until the stream is next synchronized, and the
        // destination range lies in `dst`'s allocation.
        let code = unsafe {
            sys::hipMemcpyAsync(
                (base + (layout.start_offset() * std::mem::size_of::<T>()) as u64)
                    as *mut std::ffi::c_void,
                staged.as_ptr().cast(),
                std::mem::size_of_val(data),
                sys::CU_MEMCPY_HOST_TO_DEVICE,
                stream.cu_stream(),
            )
        };
        if code != 0 {
            candle_core::bail!("pinned upload_into failed with HIP code {code}");
        }
        Ok(())
    }
}
