//! Experts kept in VRAM as `[slots, n, k]` GGUF stacks that the HIP MoE kernels run with slot ids
//! in place of expert ids. The hot-expert cache and the streamed prefill both hold experts so.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use candle_core::hip_backend::cudarc::driver::{sys, CudaStream, VirtualMemory};
use candle_core::quantized::hip::{QCudaStorage, MATRIX_ROW_PADDING};
use candle_core::quantized::{QStorage, QTensor};
use candle_core::{Device, Result, Tensor};
use mistralrs_quant::QuantMethod;

use super::backends::FastExpertsWeights;
use super::forward::{MoEForward, MoEForwardConfig, MoEForwardShape};
use crate::layers::Activation;
use crate::utils::pinned_staging::PinnedStaging;

/// Bytes of one expert of a `[experts, n, k]` GGUF stack.
pub(super) fn expert_bytes(stack: &QTensor) -> Result<usize> {
    let (_, n, k) = stack.shape().dims3()?;
    let dtype = stack.dtype();
    Ok(n * k / dtype.block_size() * dtype.type_size())
}

/// The RAM experts that slots can hold: GGUF stacks of the types the HIP MoE decode and grouped
/// MMQ kernels both run, gate and up of one type.
pub(super) fn served_sources(
    gate: &Arc<dyn QuantMethod>,
    up: &Arc<dyn QuantMethod>,
    down: &Arc<dyn QuantMethod>,
) -> Option<[Arc<QTensor>; 3]> {
    let stacks = [gate.get_qtensor()?, up.get_qtensor()?, down.get_qtensor()?];
    let served = stacks
        .iter()
        .all(|q| q.device().is_cpu() && mistralrs_quant::supports_mmq(q.dtype()));
    (served && stacks[0].dtype() == stacks[1].dtype()).then_some(stacks)
}

// VRAM granule of elastic slots: at most this much past the last mapped slot of a stack is wasted.
const ELASTIC_CHUNK_BYTES: usize = 1 << 20;

/// One projection of the slots: the blocks of `slots` experts in VRAM.
pub(super) struct SlotStack {
    blocks: Arc<QTensor>,
    pub(super) expert_bytes: usize,
    // Elastic stacks: the address space of every slot, with VRAM behind the leading ones only.
    vram: Option<Mutex<VirtualMemory>>,
    pad_bytes: usize,
}

impl SlotStack {
    /// Zeroed slots shaped like the experts of `source`.
    fn like(source: &QTensor, slots: usize, device: &Device) -> Result<Self> {
        let (_, n, k) = source.shape().dims3()?;
        let expert_bytes = expert_bytes(source)?;
        let storage = candle_core::quantized::QStorage::from_data(
            std::borrow::Cow::Owned(vec![0u8; slots * expert_bytes]),
            device,
            source.dtype(),
        )?;
        Ok(Self {
            blocks: Arc::new(QTensor::new(storage, (slots, n, k))?),
            expert_bytes,
            vram: None,
            pad_bytes: 0,
        })
    }

    /// Slots shaped like the experts of `source` at a fixed address, with zeroed VRAM behind the
    /// first `mapped` of them only: kernels and captured graphs keep the address while
    /// [`SlotStack::map_slots`] moves the end of the VRAM.
    fn elastic(source: &QTensor, slots: usize, mapped: usize, device: &Device) -> Result<Self> {
        let (_, n, k) = source.shape().dims3()?;
        let dtype = source.dtype();
        let expert_bytes = expert_bytes(source)?;
        let pad_bytes = MATRIX_ROW_PADDING * dtype.type_size() / dtype.block_size();
        let hip = device.as_hip_device()?;
        let stream = hip.cuda_stream();
        let vram = VirtualMemory::reserve(
            stream.context().cu_device(),
            slots * expert_bytes + pad_bytes,
            ELASTIC_CHUNK_BYTES,
        )
        .map_err(candle_core::Error::wrap)?;
        let (base, reserved) = (vram.device_ptr(), vram.reserved_bytes());
        // SAFETY: the view never frees; `vram` keeps the range reserved as long as the stack.
        let view = unsafe { stream.upgrade_device_ptr::<u8>(base, reserved) };
        let storage = QStorage::Hip(QCudaStorage::from_slice(
            hip,
            view,
            slots * expert_bytes,
            dtype,
        )?);
        let stack = Self {
            blocks: Arc::new(QTensor::new(storage, (slots, n, k))?),
            expert_bytes,
            vram: Some(Mutex::new(vram)),
            pad_bytes,
        };
        let bytes = stack.map_slots(mapped.max(1))?;
        // Masked pairs of a decode graph read slot 0 with weight 0: it must never hold NaNs.
        let code =
            unsafe { sys::hipMemsetAsync(base as *mut c_void, 0, bytes, stream.cu_stream()) };
        if code != 0 {
            candle_core::bail!("elastic slot zeroing failed with HIP code {code}");
        }
        stream.synchronize().map_err(candle_core::Error::wrap)?;
        Ok(stack)
    }

    /// Puts VRAM behind the first `slots` slots (and their row padding) of an elastic stack and
    /// releases the rest; returns the bytes now mapped. Nothing queued or running may read a slot
    /// it releases.
    fn map_slots(&self, slots: usize) -> Result<usize> {
        let Some(vram) = &self.vram else {
            return Ok(self.blocks.storage_size_in_bytes());
        };
        let mut vram = vram.lock().unwrap();
        vram.map_to(slots * self.expert_bytes + self.pad_bytes)
            .map_err(candle_core::Error::wrap)?;
        Ok(vram.mapped_bytes())
    }

    fn method(&self) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(mistralrs_quant::GgufMatMul::new(
            mistralrs_quant::QuantMethodConfig::Gguf {
                q_weight: self.blocks.clone(),
                b: None,
            },
        )?))
    }

    /// Enqueues on `stream` a copy of `count` experts' blocks from `src` into slots `slot..`.
    ///
    /// # Safety
    /// `src` must hold `count * expert_bytes` bytes of the `kind` side until the copy completes.
    pub(super) unsafe fn copy_in(
        &self,
        slot: usize,
        count: usize,
        src: *const c_void,
        kind: i32,
        stream: &CudaStream,
    ) -> Result<()> {
        let dst = self.blocks.device_ptr()?.add(slot * self.expert_bytes);
        let code = sys::hipMemcpyAsync(
            dst as *mut c_void,
            src,
            count * self.expert_bytes,
            kind,
            stream.cu_stream(),
        );
        if code != 0 {
            candle_core::bail!("expert slot copy failed with HIP code {code}");
        }
        Ok(())
    }
}

/// The routed pairs a step serves from slots: token row, slot and routing weight of each.
#[derive(Default)]
pub(super) struct SlotPairs {
    pub(super) tokens: Vec<u32>,
    pub(super) slots: Vec<u32>,
    pub(super) weights: Vec<f32>,
}

impl SlotPairs {
    pub(super) fn push(&mut self, token: u32, slot: u32, weight: f32) {
        self.tokens.push(token);
        self.slots.push(slot);
        self.weights.push(weight);
    }
}

/// Gate, up and down slots of the same experts, and the experts layer that runs them.
pub(super) struct SlotSet {
    pub(super) stacks: [SlotStack; 3],
    weights: FastExpertsWeights,
    pub(super) slots: usize,
}

impl SlotSet {
    pub(super) fn like(sources: &[Arc<QTensor>; 3], slots: usize, device: &Device) -> Result<Self> {
        let stacks = [
            SlotStack::like(&sources[0], slots, device)?,
            SlotStack::like(&sources[1], slots, device)?,
            SlotStack::like(&sources[2], slots, device)?,
        ];
        Self::over(stacks, slots)
    }

    /// Elastic slots: address space for `slots`, VRAM for the first `mapped` (see
    /// [`SlotSet::map_slots`]).
    pub(super) fn elastic(
        sources: &[Arc<QTensor>; 3],
        slots: usize,
        mapped: usize,
        device: &Device,
    ) -> Result<Self> {
        let stacks = [
            SlotStack::elastic(&sources[0], slots, mapped, device)?,
            SlotStack::elastic(&sources[1], slots, mapped, device)?,
            SlotStack::elastic(&sources[2], slots, mapped, device)?,
        ];
        Self::over(stacks, slots)
    }

    /// Moves the end of the VRAM of elastic slots to `slots` (at least one: masked pairs read slot
    /// 0); returns the bytes now mapped. Nothing queued or running may read a slot it releases.
    pub(super) fn map_slots(&self, slots: usize) -> Result<usize> {
        let mut bytes = 0;
        for stack in &self.stacks {
            bytes += stack.map_slots(slots.max(1))?;
        }
        Ok(bytes)
    }

    fn over(stacks: [SlotStack; 3], slots: usize) -> Result<Self> {
        let weights = FastExpertsWeights {
            fused_gate_proj: stacks[0].method()?,
            fused_up_proj: stacks[1].method()?,
            fused_down_proj: stacks[2].method()?,
            sharded: false,
        };
        Ok(Self {
            stacks,
            weights,
            slots,
        })
    }

    /// The weighted sum over its routed slots of every row of `xs_flat` (`[tokens, hidden]`), with
    /// `slot_ids` and `weights` of shape `[tokens, topk]`: the path the resident experts take.
    pub(super) fn routed(
        &self,
        xs_flat: &Tensor,
        slot_ids: &Tensor,
        weights: &Tensor,
        act: Activation,
    ) -> Result<Tensor> {
        let (tokens, hidden) = xs_flat.dims2()?;
        let shape = MoEForwardShape::new(1, tokens, hidden);
        let xs = xs_flat.reshape(shape.output())?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat,
            topk_weights: weights,
            topk_ids: slot_ids,
            original_dtype: xs_flat.dtype(),
            shape,
            lora: None,
        };
        let config = MoEForwardConfig {
            num_experts: self.slots,
            num_experts_per_tok: slot_ids.dim(1)?,
            act,
        };
        self.weights
            .forward_impl(&forward, config)?
            .reshape((tokens, hidden))?
            .to_dtype(xs_flat.dtype())
    }

    /// Weighted output rows of `pairs` and their token rows in `xs_flat`: every pair is a top-1
    /// routing to its slot, through the fused MMVQ decode for short batches and the grouped MMQ
    /// for long ones (`prefill`), as the resident experts run.
    pub(super) fn rows(
        &self,
        xs_flat: &Tensor,
        prefill: bool,
        act: Activation,
        pairs: SlotPairs,
        staging: &PinnedStaging,
    ) -> Result<(Tensor, Tensor)> {
        let (n, hidden) = (pairs.tokens.len(), xs_flat.dim(1)?);
        let (dev, cpu) = (xs_flat.device(), &candle_core::Device::Cpu);
        let idx = staging.upload(&Tensor::from_vec(pairs.tokens, n, cpu)?, dev)?;
        let slot_ids = staging.upload(&Tensor::from_vec(pairs.slots, (n, 1), cpu)?, dev)?;
        let weights = staging.upload(&Tensor::from_vec(pairs.weights, (n, 1), cpu)?, dev)?;
        let pair_xs = xs_flat.index_select(&idx, 0)?;
        let shape = if prefill {
            MoEForwardShape::new(1, n, hidden)
        } else {
            MoEForwardShape::new(n, 1, hidden)
        };
        let xs = pair_xs.reshape(shape.output())?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &pair_xs,
            topk_weights: &weights,
            topk_ids: &slot_ids,
            original_dtype: xs_flat.dtype(),
            shape,
            lora: None,
        };
        let config = MoEForwardConfig {
            num_experts: self.slots,
            num_experts_per_tok: 1,
            act,
        };
        let rows = self
            .weights
            .forward_impl(&forward, config)?
            .reshape((n, hidden))?
            .to_dtype(xs_flat.dtype())?;
        Ok((idx, rows))
    }
}
