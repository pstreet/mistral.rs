use std::sync::{mpsc, Arc, Mutex, OnceLock};

#[cfg(feature = "rocm")]
use super::slots::{SlotPairs, SlotSet};
#[cfg(feature = "rocm")]
use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Result, Tensor};

use mistralrs_quant::QuantMethod;

use crate::layers::Activation;

const HOT_ADMISSION_USES: u32 = 2;
// Fills one layer's step may start: each queues an expert upload on the serving stream.
const HOT_FILLS_PER_STEP: usize = 4;
// Routing counts halve every this many steps of a layer, so admissions weigh recent use.
const HOT_COUNT_HALF_LIFE_STEPS: u64 = 32;
// The remap values a fill uploads (unmapped 0.0, slot id, mapped 1.0), after the expert blocks.
#[cfg(feature = "rocm")]
const REMAP_VALUES_BYTES: usize = 16;

/// MoE blocks served (at least partly) from the hot slots, for the parity test.
#[cfg(test)]
pub(crate) static HOT_FORWARDS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

pub(super) struct HotSources {
    pub(super) gate: Arc<dyn QuantMethod>,
    pub(super) up: Arc<dyn QuantMethod>,
    pub(super) down: Arc<dyn QuantMethod>,
}

#[derive(Clone)]
enum HotSlot {
    Empty,
    Filling,
    Filled,
}

struct HotState {
    slot_kind: Vec<HotSlot>,
    slot_expert: Vec<u32>,
    slot_of_expert: Vec<Option<u32>>,
    last_used: Vec<u64>,
    use_count: Vec<u32>,
    tick: u64,
    routed_steps: u64,
    // Slots 0..cap take experts; an elastic cache moves it, the others keep every slot.
    cap: usize,
}

impl HotState {
    fn publish(&mut self, slot: usize, expert: usize) {
        self.slot_kind[slot] = HotSlot::Filled;
        self.slot_expert[slot] = expert as u32;
        self.slot_of_expert[expert] = Some(slot as u32);
    }

    /// Whether a fill of `expert` into `slot` still has its slot: a resize may have emptied it,
    /// or emptied it and handed it to another expert, since the fill was queued.
    fn awaits(&self, slot: usize, expert: usize) -> bool {
        slot < self.cap
            && matches!(self.slot_kind[slot], HotSlot::Filling)
            && self.slot_expert[slot] as usize == expert
    }

    /// Empties the slots from `cap` on and stops admitting into them.
    #[cfg(feature = "rocm")]
    fn shrink_to(&mut self, cap: usize) {
        for slot in cap..self.cap {
            let expert = self.slot_expert[slot];
            if expert != u32::MAX
                && self.slot_of_expert[expert as usize].map(|s| s as usize) == Some(slot)
            {
                self.slot_of_expert[expert as usize] = None;
            }
            self.slot_kind[slot] = HotSlot::Empty;
            self.slot_expert[slot] = u32::MAX;
            self.last_used[slot] = 0;
        }
        self.cap = cap;
    }
}

/// The only expert-weight storage of the cache: slot s is row s of every stack. Fills write in
/// place under the state lock, so serving never re-copies weights.
enum SlotStore {
    /// Dequantized gate|up and down; one bmm over all slots serves a step.
    Bf16 { gate_up: Tensor, down: Tensor },
    /// The experts' GGUF blocks as they are, run by the GPU MoE kernels with slot ids as expert
    /// ids. Q4_K holds 3.5x the BF16 slots in the same VRAM.
    #[cfg(feature = "rocm")]
    Quantized(QuantizedSlots),
}

/// Quantized slots and the `[experts, n, k]` stacks in RAM they are filled from.
#[cfg(feature = "rocm")]
struct QuantizedSlots {
    set: SlotSet,
    sources: [Arc<QTensor>; 3],
    remap: SlotRemap,
}

/// Which slot holds each expert, on the device for the decode graphs: `slot[e]` is the slot of
/// expert e and `hot[e]` is 1.0 while that slot holds it, 0.0 otherwise.
#[cfg(feature = "rocm")]
struct SlotRemap {
    slot: Tensor,
    hot: Tensor,
}

#[cfg(feature = "rocm")]
impl SlotRemap {
    fn new(experts: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            slot: Tensor::zeros(experts, DType::U32, device)?,
            hot: Tensor::zeros(experts, DType::F32, device)?,
        })
    }

    /// Enqueues on `stream` the copy of the `count` 4-byte entries at `src` into `table` from entry
    /// `index` on.
    ///
    /// # Safety
    /// `src` must hold `count` entries and stay valid until the copy completes.
    unsafe fn set(
        table: &Tensor,
        index: usize,
        src: *const u8,
        count: usize,
        stream: &candle_core::hip_backend::cudarc::driver::CudaStream,
    ) -> Result<()> {
        use candle_core::hip_backend::cudarc::driver::{sys, DevicePtr};

        let (storage, layout) = table.storage_and_layout();
        let candle_core::Storage::Hip(dst) = &*storage else {
            candle_core::bail!("the slot remap table must live on the GPU");
        };
        let base = match table.dtype() {
            DType::U32 => dst.as_cuda_slice::<u32>()?.device_ptr(stream).0,
            DType::F32 => dst.as_cuda_slice::<f32>()?.device_ptr(stream).0,
            other => candle_core::bail!("slot remap entries are 4 bytes, not {other:?}"),
        };
        let code = sys::hipMemcpyAsync(
            (base + ((layout.start_offset() + index) * 4) as u64) as *mut std::ffi::c_void,
            src.cast(),
            4 * count,
            sys::CU_MEMCPY_HOST_TO_DEVICE,
            stream.cu_stream(),
        );
        if code != 0 {
            candle_core::bail!("slot remap update failed with HIP code {code}");
        }
        Ok(())
    }

    /// Rewrites both tables from `state` and waits for the whole device: unmapped experts get slot
    /// 0 (always backed) with a 0.0 mask, so no graph replayed after this reads another slot of
    /// them, and none replayed before still runs.
    fn upload(
        &self,
        state: &HotState,
        stream: &candle_core::hip_backend::cudarc::driver::CudaStream,
    ) -> Result<()> {
        let slot = state
            .slot_of_expert
            .iter()
            .map(|slot| slot.unwrap_or(0))
            .collect::<Vec<u32>>();
        let hot = state
            .slot_of_expert
            .iter()
            .map(|slot| if slot.is_some() { 1f32 } else { 0f32 })
            .collect::<Vec<f32>>();
        // SAFETY: both sources outlive the stream synchronization below.
        unsafe {
            Self::set(&self.slot, 0, slot.as_ptr().cast(), slot.len(), stream)?;
            Self::set(&self.hot, 0, hot.as_ptr().cast(), hot.len(), stream)?;
        }
        stream
            .context()
            .synchronize()
            .map_err(candle_core::Error::wrap)
    }
}

/// Page-locked copy of one expert's blocks, reused by every fill of the cache worker.
#[cfg(feature = "rocm")]
struct FillStaging {
    buf: candle_core::hip_backend::cudarc::driver::PinnedHostSlice<u8>,
    ptr: *mut u8,
    // Recorded after the uploads from `buf`; waited for before the next fill writes into it.
    uploaded: Option<candle_core::hip_backend::cudarc::driver::CudaEvent>,
}

#[cfg(feature = "rocm")]
thread_local! {
    static FILL_STAGING: std::cell::RefCell<Option<FillStaging>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(feature = "rocm")]
impl QuantizedSlots {
    /// Copies the expert's blocks of each projection into the worker's page-locked buffer, off the
    /// state lock: the reads of a cold mmap page never stall serving.
    fn stage(
        &self,
        expert: usize,
        device: &Device,
        staging: &mut Option<FillStaging>,
    ) -> Result<()> {
        let bytes = self.remap_values_offset() + REMAP_VALUES_BYTES;
        if let Some(uploaded) = staging.as_mut().and_then(|s| s.uploaded.take()) {
            uploaded.synchronize().map_err(candle_core::Error::wrap)?;
        }
        if staging.as_ref().is_none_or(|s| s.buf.len() < bytes) {
            let stream = device.as_hip_device()?.cuda_stream();
            let mut buf = unsafe { stream.context().alloc_pinned_cached::<u8>(bytes) }
                .map_err(candle_core::Error::wrap)?;
            let ptr = buf.as_mut_ptr().map_err(candle_core::Error::wrap)?;
            *staging = Some(FillStaging {
                buf,
                ptr,
                uploaded: None,
            });
        }
        let staging = staging.as_mut().expect("allocated above");
        let mut offset = 0;
        for (source, stack) in self.sources.iter().zip(&self.set.stacks) {
            let data = source.data()?;
            let start = expert * stack.expert_bytes;
            // SAFETY: the buffer holds every projection of one expert and no upload reads it.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data[start..start + stack.expert_bytes].as_ptr(),
                    staging.ptr.add(offset),
                    stack.expert_bytes,
                );
            }
            offset += stack.expert_bytes;
        }
        Ok(())
    }

    /// Offset of the remap values in the fill staging buffer, past the expert's blocks.
    fn remap_values_offset(&self) -> usize {
        let bytes: usize = self.set.stacks.iter().map(|stack| stack.expert_bytes).sum();
        bytes.next_multiple_of(REMAP_VALUES_BYTES)
    }

    /// Enqueues the uploads of the staged `expert` into `slot` on the serving stream, `evicted`
    /// unmapped before its blocks are overwritten and `expert` mapped once its blocks are in: a
    /// graph replayed in between serves neither of them from this slot.
    fn write(
        &self,
        slot: usize,
        expert: usize,
        evicted: Option<usize>,
        device: &Device,
        staging: &mut FillStaging,
    ) -> Result<()> {
        use candle_core::hip_backend::cudarc::driver::sys;

        let stream = device.as_hip_device()?.cuda_stream();
        let values = self.remap_values_offset();
        // SAFETY: the staging buffer holds REMAP_VALUES_BYTES past `values`; the uploads below read
        // them before the event recorded at the end, which the next fill waits for.
        unsafe {
            let tail = staging.ptr.add(values);
            tail.cast::<f32>().write_unaligned(0.0);
            tail.add(4).cast::<u32>().write_unaligned(slot as u32);
            tail.add(8).cast::<f32>().write_unaligned(1.0);
            if let Some(evicted) = evicted {
                SlotRemap::set(&self.remap.hot, evicted, tail, 1, &stream)?;
            }
        }
        let mut offset = 0;
        for stack in &self.set.stacks {
            // SAFETY: the staged expert stays in the buffer until the event recorded below.
            unsafe {
                stack.copy_in(
                    slot,
                    1,
                    staging.ptr.add(offset) as *const std::ffi::c_void,
                    sys::CU_MEMCPY_HOST_TO_DEVICE,
                    &stream,
                )?;
            }
            offset += stack.expert_bytes;
        }
        // SAFETY: as above.
        unsafe {
            let tail = staging.ptr.add(values);
            SlotRemap::set(&self.remap.slot, expert, tail.add(4), 1, &stream)?;
            SlotRemap::set(&self.remap.hot, expert, tail.add(8), 1, &stream)?;
        }
        staging.uploaded = Some(
            stream
                .record_event(None)
                .map_err(candle_core::Error::wrap)?,
        );
        Ok(())
    }
}

/// The RAM experts the quantized slots can serve; None keeps BF16 slots.
#[cfg(feature = "rocm")]
fn quantized_sources(device: &Device, sources: &HotSources) -> Option<[Arc<QTensor>; 3]> {
    device
        .is_hip()
        .then(|| super::slots::served_sources(&sources.gate, &sources.up, &sources.down))
        .flatten()
}

/// VRAM of one slot: the three projections of one expert in the slot storage.
fn slot_bytes(
    #[cfg(feature = "rocm")] quantized: Option<&[Arc<QTensor>; 3]>,
    inter: usize,
    hidden: usize,
) -> Result<usize> {
    #[cfg(feature = "rocm")]
    if let Some(stacks) = quantized {
        return stacks.iter().map(|q| super::slots::expert_bytes(q)).sum();
    }
    Ok(6 * inter * hidden)
}

struct HotShared {
    state: Mutex<HotState>,
    store: SlotStore,
    sources: HotSources,
    device: Device,
    inter: usize,
    hidden: usize,
    slots: usize,
    #[cfg(feature = "rocm")]
    slot_bytes: usize,
    num_experts: usize,
}

struct FillJob {
    shared: Arc<HotShared>,
    slot: usize,
    expert: usize,
    evicted: Option<usize>,
}

// The cache worker owns everything that must never touch the serving
// thread: admission policy (use counts) from deferred per-step routing
// snapshots, and slot fills (dequant or staging + upload). Serving sends each
// step's CPU-resident ids here; the worker reads them at its own pace.
enum CacheMsg {
    Route {
        shared: Arc<HotShared>,
        ids: Vec<u32>,
    },
    Fill(FillJob),
}

fn cache_sender() -> &'static mpsc::Sender<CacheMsg> {
    static SENDER: OnceLock<mpsc::Sender<CacheMsg>> = OnceLock::new();
    SENDER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<CacheMsg>();
        std::thread::spawn(move || {
            for msg in rx {
                match msg {
                    CacheMsg::Route {
                        shared,
                        ids: ids_host,
                    } => {
                        let mut state = shared.state.lock().unwrap();
                        state.tick += 1;
                        let tick = state.tick;
                        for &e in &ids_host {
                            if let Some(slot) = state.slot_of_expert[e as usize] {
                                state.last_used[slot as usize] = tick;
                            }
                        }
                        state.routed_steps += 1;
                        if state.routed_steps.is_multiple_of(HOT_COUNT_HALF_LIFE_STEPS) {
                            state.use_count.iter_mut().for_each(|count| *count /= 2);
                        }
                        for &e in &ids_host {
                            state.use_count[e as usize] =
                                state.use_count[e as usize].saturating_add(1);
                        }
                        let cache = HotExpertCache {
                            shared: shared.clone(),
                        };
                        cache.admit(&mut state, &ids_host);
                    }
                    CacheMsg::Fill(job) => {
                        crate::phase_profile::count_fill();
                        if let Err(err) = run_fill(&job) {
                            tracing::error!("expert hot cache fill failed: {err}");
                            let mut state = job.shared.state.lock().unwrap();
                            let slot = job.slot;
                            if state.awaits(slot, job.expert) {
                                state.slot_of_expert[job.expert] = None;
                                state.slot_kind[slot] = HotSlot::Empty;
                                state.slot_expert[slot] = u32::MAX;
                            }
                        }
                    }
                }
            }
        });
        tx
    })
}

// Every write lands on the device stream under the state lock, so a concurrent step either sees
// the previous slot contents (the slot is Filling: no pair maps to it) or the new ones.
fn run_fill(job: &FillJob) -> Result<()> {
    // Work queued on a capturing stream from this thread would land in the graph: wait out captures.
    let _device_work = crate::pipeline::cuda_graph::enter_cuda_graph_step_window();
    let shared = &job.shared;
    let (device, inter, hidden) = (&shared.device, shared.inter, shared.hidden);
    let (slot, expert) = (job.slot, job.expert);
    match &shared.store {
        SlotStore::Bf16 { gate_up, down } => {
            let sources = &shared.sources;
            let gate = sources
                .gate
                .dequantize_expert_rows(expert, inter, hidden, device)?
                .expect("gguf experts keep quantized storage");
            let up = sources
                .up
                .dequantize_expert_rows(expert, inter, hidden, device)?
                .expect("gguf experts keep quantized storage");
            let down_rows = sources
                .down
                .dequantize_expert_rows(expert, hidden, inter, device)?
                .expect("gguf experts keep quantized storage");
            let expert_gate_up = Tensor::cat(&[gate, up], 0)?.unsqueeze(0)?.contiguous()?;
            let expert_down = down_rows.unsqueeze(0)?.contiguous()?;
            let mut state = shared.state.lock().unwrap();
            if !state.awaits(slot, expert) {
                return Ok(());
            }
            gate_up.slice_set(&expert_gate_up, 0, slot)?;
            down.slice_set(&expert_down, 0, slot)?;
            state.publish(slot, expert);
        }
        #[cfg(feature = "rocm")]
        SlotStore::Quantized(quantized) => FILL_STAGING.with(|staging| -> Result<()> {
            let mut staging = staging.borrow_mut();
            quantized.stage(expert, device, &mut staging)?;
            let mut state = shared.state.lock().unwrap();
            if !state.awaits(slot, expert) {
                return Ok(());
            }
            let staging = staging.as_mut().expect("staged above");
            quantized.write(slot, expert, job.evicted, device, staging)?;
            state.publish(slot, expert);
            Ok(())
        })?,
    }
    Ok(())
}

pub(super) struct HotExpertCache {
    shared: Arc<HotShared>,
}

/// The routing of one step, read on the host, and the device hidden states the hot pairs take.
pub(super) struct HotStep<'a> {
    pub xs_flat: &'a Tensor,
    pub staging: &'a crate::utils::pinned_staging::PinnedStaging,
    pub ids: &'a [u32],
    pub weights: &'a [f32],
    pub topk: usize,
    pub prefill: bool,
    pub act: Activation,
}

/// A routed (token, expert) pair served from a slot.
#[derive(Clone, Copy)]
struct HotPair {
    pair: usize,
    slot: u32,
}

/// The VRAM budget of one layer's cache and the expert dimensions it serves.
#[derive(Clone, Copy)]
pub(super) struct HotCacheShape {
    pub layer_bytes: usize,
    // Bound of an elastic cache: its slots fit here, `layer_bytes` of them get VRAM at first.
    pub max_layer_bytes: usize,
    pub num_experts: usize,
    pub inter: usize,
    pub hidden: usize,
}

impl HotExpertCache {
    /// None when `layer_bytes` of VRAM hold no slot of the storage these experts get.
    pub(super) fn new(
        shape: HotCacheShape,
        device: &Device,
        sources: HotSources,
    ) -> Result<Option<Self>> {
        let gpu_role = {
            #[cfg(feature = "rocm")]
            {
                device.is_cuda() || device.is_hip()
            }
            #[cfg(not(feature = "rocm"))]
            {
                device.is_cuda()
            }
        };
        if !gpu_role {
            candle_core::bail!("expert hot cache requires a GPU");
        }
        #[cfg(feature = "rocm")]
        let quantized = quantized_sources(device, &sources);
        Self::build(
            shape,
            device,
            sources,
            #[cfg(feature = "rocm")]
            quantized,
            #[cfg(feature = "rocm")]
            crate::moe::elastic::enabled(),
        )
    }

    /// An elastic cache (quantized slots only) reserves address space for the slots of
    /// `max_layer_bytes` and backs those of `layer_bytes`; the VRAM controller moves the boundary.
    fn build(
        shape: HotCacheShape,
        device: &Device,
        sources: HotSources,
        #[cfg(feature = "rocm")] quantized: Option<[Arc<QTensor>; 3]>,
        #[cfg(feature = "rocm")] elastic: bool,
    ) -> Result<Option<Self>> {
        let HotCacheShape {
            layer_bytes,
            max_layer_bytes,
            num_experts,
            inter,
            hidden,
        } = shape;
        let slot_bytes = slot_bytes(
            #[cfg(feature = "rocm")]
            quantized.as_ref(),
            inter,
            hidden,
        )?;
        #[cfg(feature = "rocm")]
        let elastic = elastic && quantized.is_some();
        #[cfg(not(feature = "rocm"))]
        let elastic = false;
        let budget = if elastic {
            max_layer_bytes
        } else {
            layer_bytes
        };
        let Some(slots) = crate::moe::cpu_moe::hot_slots(budget, slot_bytes, num_experts) else {
            return Ok(None);
        };
        let cap = if elastic {
            (layer_bytes / slot_bytes).min(slots)
        } else {
            slots
        };
        #[cfg(feature = "rocm")]
        let store = match quantized {
            Some(sources) => SlotStore::Quantized(QuantizedSlots {
                set: if elastic {
                    SlotSet::elastic(&sources, slots, cap, device)?
                } else {
                    SlotSet::like(&sources, slots, device)?
                },
                sources,
                remap: SlotRemap::new(num_experts, device)?,
            }),
            None => Self::bf16_store(slots, inter, hidden, device)?,
        };
        #[cfg(not(feature = "rocm"))]
        let store = Self::bf16_store(slots, inter, hidden, device)?;
        let kind = match &store {
            SlotStore::Bf16 { .. } => "BF16".to_string(),
            #[cfg(feature = "rocm")]
            SlotStore::Quantized(q) => format!("{:?}", q.sources[0].dtype()),
        };
        mistralrs_quant::log::once_log_info(if elastic {
            format!(
                "MoE expert hot cache: elastic, up to {slots} {kind} slots per layer of {slot_bytes} bytes, {cap} in VRAM at start"
            )
        } else {
            format!("MoE expert hot cache: {slots} {kind} slots per layer of {slot_bytes} bytes")
        });
        let shared = Arc::new(HotShared {
            state: Mutex::new(HotState {
                slot_kind: vec![HotSlot::Empty; slots],
                slot_expert: vec![u32::MAX; slots],
                slot_of_expert: vec![None; num_experts],
                last_used: vec![0; slots],
                use_count: vec![0; num_experts],
                tick: 0,
                routed_steps: 0,
                cap,
            }),
            store,
            sources,
            device: device.clone(),
            inter,
            hidden,
            slots,
            #[cfg(feature = "rocm")]
            slot_bytes,
            num_experts,
        });
        #[cfg(feature = "rocm")]
        if elastic {
            ELASTIC_CACHES.lock().unwrap().push(Arc::downgrade(&shared));
            crate::moe::elastic::start();
        }
        Ok(Some(Self { shared }))
    }

    fn bf16_store(slots: usize, inter: usize, hidden: usize, device: &Device) -> Result<SlotStore> {
        Ok(SlotStore::Bf16 {
            gate_up: Tensor::zeros((slots, 2 * inter, hidden), DType::BF16, device)?,
            down: Tensor::zeros((slots, hidden, inter), DType::BF16, device)?,
        })
    }

    /// Enqueues on the GPU the routed pairs whose expert sits in a filled slot. Returns their token
    /// indices and weighted output rows (None when no pair is hot), and the pairs left to the CPU.
    pub(super) fn launch_hot(&self, step: HotStep) -> Result<(Option<(Tensor, Tensor)>, Vec<u32>)> {
        let shared = &self.shared;
        // Held until the hot matmuls are enqueued: the fill worker evicts and rewrites slots in
        // place on the same device stream, under this lock. Released earlier, an eviction could
        // enqueue its write before this step's matmul, which would then read another expert's
        // weights for a pair mapped to that slot.
        let state = shared.state.lock().unwrap();
        let mut hot = Vec::new();
        let mut cold = Vec::new();
        for (pair, &e) in step.ids.iter().enumerate() {
            match state.slot_of_expert[e as usize] {
                Some(slot) => hot.push(HotPair { pair, slot }),
                None => cold.push(pair as u32),
            }
        }
        crate::moe::cpu_moe::record_hot_cache_pairs(hot.len(), step.ids.len());
        let rows = if hot.is_empty() {
            None
        } else {
            Some(match &shared.store {
                SlotStore::Bf16 { gate_up, down } => {
                    shared.bf16_rows(gate_up, down, &step, &hot)?
                }
                #[cfg(feature = "rocm")]
                SlotStore::Quantized(quantized) => shared.quantized_rows(quantized, &step, &hot)?,
            })
        };
        drop(state);
        // Shipped once this step has taken its slots: sent earlier, its own cold experts could
        // win the admission and evict the slots it is about to read.
        self.route(step.ids.to_vec());
        #[cfg(test)]
        if rows.is_some() {
            HOT_FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        Ok((rows, cold))
    }

    /// The weighted sum over the hot experts of every row of `xs_flat` (`[tokens, hidden]`),
    /// computed on the device from the slots the remap table names, so a decode graph captures
    /// it; with the `[tokens, topk]` F32 mask of the pairs it served. None for BF16 slots.
    pub(super) fn device_hot(
        &self,
        xs_flat: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        act: Activation,
    ) -> Result<Option<(Tensor, Tensor)>> {
        let Some(mask) = self.hot_mask(ids)? else {
            return Ok(None);
        };
        let ys = self.hot_rows(xs_flat, ids, weights, &mask, act)?;
        Ok(Some((ys, mask)))
    }

    /// The `[tokens, topk]` F32 mask of the routed pairs whose expert sits in a filled slot, read
    /// on the device from the remap table. None for BF16 slots.
    pub(super) fn hot_mask(&self, ids: &Tensor) -> Result<Option<Tensor>> {
        #[cfg(feature = "rocm")]
        if let SlotStore::Quantized(quantized) = &self.shared.store {
            let flat = ids.flatten_all()?.to_dtype(DType::U32)?;
            return Ok(Some(
                quantized
                    .remap
                    .hot
                    .index_select(&flat, 0)?
                    .reshape(ids.shape())?,
            ));
        }
        let _ = ids;
        Ok(None)
    }

    /// The weighted sum over the hot experts of every row of `xs_flat` for the pairs `mask` marks.
    /// Its remap reads and slot reads must land in the graph that read `mask`: fills and evictions
    /// only reach the device stream between two graphs.
    pub(super) fn hot_rows(
        &self,
        xs_flat: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        mask: &Tensor,
        act: Activation,
    ) -> Result<Tensor> {
        #[cfg(feature = "rocm")]
        if let SlotStore::Quantized(quantized) = &self.shared.store {
            let (tokens, topk) = ids.dims2()?;
            let flat = ids.flatten_all()?.to_dtype(DType::U32)?;
            let slot_ids = quantized.remap.slot.index_select(&flat, 0)?;
            let weights = (weights.flatten_all()?.to_dtype(DType::F32)? * mask.flatten_all()?)?;
            let ys = quantized.set.routed(
                xs_flat,
                &slot_ids.reshape((tokens, topk))?,
                &weights.reshape((tokens, topk))?,
                act,
            )?;
            #[cfg(test)]
            HOT_FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(ys);
        }
        let _ = (xs_flat, ids, weights, mask, act);
        candle_core::bail!("device hot rows need quantized slots")
    }

    /// Hands a step's routing to the cache worker, which counts the uses, refreshes the recency
    /// of the slots and admits experts.
    pub(super) fn route(&self, ids: Vec<u32>) {
        let _ = cache_sender().send(CacheMsg::Route {
            shared: self.shared.clone(),
            ids,
        });
    }

    fn admit(&self, state: &mut HotState, ids: &[u32]) {
        // One admission attempt per distinct expert per step: routing ids
        // contain duplicates (several pairs often select the same expert)
        // and the slot is only bound on fill completion, so a repeat id
        // would double-admit and evict an extra victim.
        let mut unique = ids.to_vec();
        unique.sort_unstable();
        unique.dedup();
        let mut fills = 0;
        for &e in &unique {
            if fills == HOT_FILLS_PER_STEP {
                break;
            }
            let e = e as usize;
            if state.slot_of_expert[e].is_some() {
                continue;
            }
            // Prefetch: the router already selected this expert, so start
            // the fill now and overlap it with this step's compute. Empty
            // slots are free; evicting a warm slot for a possibly one-off
            // expert needs the stronger use-count gate.
            if let Some(slot) =
                (0..state.cap).find(|&s| matches!(state.slot_kind[s], HotSlot::Empty))
            {
                self.queue_fill(state, slot, e, None);
                fills += 1;
                continue;
            }
            if state.use_count[e] < HOT_ADMISSION_USES {
                continue;
            }
            // All slots busy: evict the filled slot routed least lately (the LRU one among
            // ties), and only for an expert routed more. An LRU swap on every miss uploaded
            // most of the misses of each step and kept the stream busy with the copies.
            let victim = (0..state.cap)
                .filter(|&s| matches!(state.slot_kind[s], HotSlot::Filled))
                .min_by_key(|&s| {
                    let count = state.use_count[state.slot_expert[s] as usize];
                    (count, state.last_used[s])
                });
            if let Some(slot) = victim
                .filter(|&s| state.use_count[e] > state.use_count[state.slot_expert[s] as usize])
            {
                let old_expert = state.slot_expert[slot];
                if old_expert != u32::MAX {
                    state.slot_of_expert[old_expert as usize] = None;
                }
                let evicted = (old_expert != u32::MAX).then_some(old_expert as usize);
                self.queue_fill(state, slot, e, evicted);
                fills += 1;
            }
        }
    }

    fn queue_fill(&self, state: &mut HotState, slot: usize, expert: usize, evicted: Option<usize>) {
        state.slot_kind[slot] = HotSlot::Filling;
        state.slot_expert[slot] = u32::try_from(expert).expect("expert ids fit u32");
        let _ = cache_sender().send(CacheMsg::Fill(FillJob {
            shared: self.shared.clone(),
            slot,
            expert,
            evicted,
        }));
    }

    /// Queues fills of the most routed experts that have no slot into the empty slots.
    #[cfg(feature = "rocm")]
    fn refill(&self, state: &mut HotState) {
        let mut slotted = vec![false; self.shared.num_experts];
        for (slot, &expert) in state.slot_expert.iter().enumerate().take(state.cap) {
            if expert != u32::MAX && !matches!(state.slot_kind[slot], HotSlot::Empty) {
                slotted[expert as usize] = true;
            }
        }
        let mut wanted = (0..self.shared.num_experts)
            .filter(|&e| !slotted[e] && state.use_count[e] > 0)
            .collect::<Vec<_>>();
        wanted.sort_unstable_by_key(|&e| std::cmp::Reverse(state.use_count[e]));
        let empty = (0..state.cap)
            .filter(|&s| matches!(state.slot_kind[s], HotSlot::Empty))
            .collect::<Vec<_>>();
        for (slot, expert) in empty.into_iter().zip(wanted) {
            self.queue_fill(state, slot, expert, None);
        }
    }
}

#[cfg(feature = "rocm")]
static ELASTIC_CACHES: Mutex<Vec<std::sync::Weak<HotShared>>> = Mutex::new(Vec::new());

/// The live elastic caches, one per layer whose experts are in RAM.
#[cfg(feature = "rocm")]
pub(crate) fn elastic_layers() -> Vec<ElasticLayer> {
    let mut caches = ELASTIC_CACHES.lock().unwrap();
    caches.retain(|cache| cache.strong_count() > 0);
    caches
        .iter()
        .filter_map(std::sync::Weak::upgrade)
        .map(ElasticLayer)
        .collect()
}

/// One layer's elastic hot cache, as the VRAM controller drives it.
#[cfg(feature = "rocm")]
pub(crate) struct ElasticLayer(Arc<HotShared>);

#[cfg(feature = "rocm")]
impl ElasticLayer {
    pub(crate) fn slot_bytes(&self) -> usize {
        self.0.slot_bytes
    }

    pub(crate) fn max_slots(&self) -> usize {
        self.0.slots
    }

    pub(crate) fn cap(&self) -> usize {
        self.0.state.lock().unwrap().cap
    }

    pub(crate) fn device(&self) -> &Device {
        &self.0.device
    }

    /// Lets slots `0..cap` take experts. Growing maps their VRAM and queues fills of the most
    /// routed experts; shrinking empties the slots past `cap`, sends their experts to the CPU in
    /// the remap tables the decode graphs read and releases their VRAM. Returns the VRAM bytes
    /// the slots now hold.
    ///
    /// The caller holds the exclusive device window: no capture and no step may be in flight.
    pub(crate) fn resize(&self, cap: usize) -> Result<usize> {
        let shared = &self.0;
        let SlotStore::Quantized(quantized) = &shared.store else {
            candle_core::bail!("only quantized hot slots are elastic");
        };
        let cap = cap.min(shared.slots);
        let mut state = shared.state.lock().unwrap();
        if cap < state.cap {
            state.shrink_to(cap);
            let stream = shared.device.as_hip_device()?.cuda_stream();
            quantized.remap.upload(&state, &stream)?;
            return quantized.set.map_slots(cap);
        }
        let bytes = quantized.set.map_slots(cap)?;
        if cap > state.cap {
            state.cap = cap;
            HotExpertCache {
                shared: shared.clone(),
            }
            .refill(&mut state);
        }
        Ok(bytes)
    }
}

impl HotShared {
    /// Weighted output rows of the hot pairs and their token indices, from BF16 slots: one bmm
    /// over ALL slots against the stacks. Inactive slots and row pads carry zero weight, so their
    /// output rows never contribute to the scatter.
    fn bf16_rows(
        &self,
        gate_up: &Tensor,
        down: &Tensor,
        step: &HotStep,
        hot: &[HotPair],
    ) -> Result<(Tensor, Tensor)> {
        let (topk, hidden, inter) = (step.topk, step.xs_flat.dim(1)?, self.inter);
        let (dev, dtype, weights_host) =
            (step.xs_flat.device(), step.xs_flat.dtype(), step.weights);
        let mut slot_pairs: Vec<Vec<usize>> = vec![Vec::new(); self.slots];
        for h in hot {
            slot_pairs[h.slot as usize].push(h.pair);
        }
        let max_m = slot_pairs.iter().map(Vec::len).max().unwrap_or(0);
        let rows = self.slots * max_m;
        let mut batch_idx: Vec<u32> = Vec::with_capacity(rows);
        let mut pair_w: Vec<f32> = Vec::with_capacity(rows);
        for pairs in &slot_pairs {
            for &pair in pairs {
                batch_idx.push((pair / topk) as u32);
                pair_w.push(weights_host[pair]);
            }
            for _ in pairs.len()..max_m {
                batch_idx.push(0);
                pair_w.push(0.0);
            }
        }
        let idx_t = Tensor::from_vec(batch_idx, rows, dev)?;
        let xs_rows = step
            .xs_flat
            .to_dtype(DType::BF16)?
            .index_select(&idx_t, 0)?
            .reshape((self.slots, max_m, hidden))?;
        let gu_out = xs_rows.matmul(&gate_up.transpose(1, 2)?)?; // [slots, max_m, 2i]
        let gate = gu_out.narrow(2, 0, inter)?;
        let up = gu_out.narrow(2, inter, inter)?;
        let down_in = (up * gate.apply(&step.act)?)?; // [slots, max_m, inter]
        let hot_out = down_in.matmul(&down.transpose(1, 2)?)?; // [slots, max_m, hidden]
        let w_t = Tensor::from_vec(pair_w, (rows, 1), dev)?.to_dtype(dtype)?;
        // The slots are BF16 whatever the model dtype.
        let hot_rows = hot_out
            .reshape((rows, hidden))?
            .to_dtype(dtype)?
            .broadcast_mul(&w_t)?;
        Ok((idx_t, hot_rows))
    }

    /// Weighted output rows of the hot pairs and their token indices, from quantized slots: one
    /// row per hot pair (top-1 routing to its slot) through the GPU MoE path the resident experts
    /// take, fused MMVQ decode for short batches and grouped MMQ for long prefills.
    #[cfg(feature = "rocm")]
    fn quantized_rows(
        &self,
        quantized: &QuantizedSlots,
        step: &HotStep,
        hot: &[HotPair],
    ) -> Result<(Tensor, Tensor)> {
        let mut pairs = SlotPairs::default();
        for h in hot {
            pairs.push((h.pair / step.topk) as u32, h.slot, step.weights[h.pair]);
        }
        quantized
            .set
            .rows(step.xs_flat, step.prefill, step.act, pairs, step.staging)
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    use super::super::backends::FastExpertsWeights;
    use super::super::test_support::{
        cold, on_cpu, on_gpu, relative, routed, sources, Dims, Routed, QWEN3_30B_A3B, SMALL,
    };
    use super::*;

    fn copy(sources: &HotSources) -> HotSources {
        HotSources {
            gate: sources.gate.clone(),
            up: sources.up.clone(),
            down: sources.down.clone(),
        }
    }

    /// A cache of `slots` slots holding experts 0..slots, filled before it serves.
    fn filled(
        d: Dims,
        sources: &HotSources,
        slots: usize,
        quantized: bool,
        hip: &Device,
    ) -> Result<Arc<HotExpertCache>> {
        filled_cache(d, sources, slots, quantized, false, hip)
    }

    fn filled_cache(
        d: Dims,
        sources: &HotSources,
        slots: usize,
        quantized: bool,
        elastic: bool,
        hip: &Device,
    ) -> Result<Arc<HotExpertCache>> {
        let stacks = quantized.then(|| quantized_sources(hip, sources)).flatten();
        assert_eq!(
            stacks.is_some(),
            quantized,
            "Q4_K experts take quantized slots"
        );
        let slot = slot_bytes(stacks.as_ref(), d.inter, d.hidden)?;
        let shape = HotCacheShape {
            layer_bytes: slots * slot,
            max_layer_bytes: slots * slot,
            num_experts: d.experts,
            inter: d.inter,
            hidden: d.hidden,
        };
        let cache = HotExpertCache::build(shape, hip, copy(sources), stacks, elastic)?
            .expect("the budget holds the slots");
        assert_eq!(cache.shared.slots, slots);
        for expert in 0..slots {
            {
                let mut state = cache.shared.state.lock().unwrap();
                state.slot_kind[expert] = HotSlot::Filling;
                state.slot_expert[expert] = u32::try_from(expert).expect("expert ids fit u32");
            }
            run_fill(&FillJob {
                shared: cache.shared.clone(),
                slot: expert,
                expert,
                evicted: None,
            })?;
        }
        hip.synchronize()?;
        Ok(Arc::new(cache))
    }

    /// The block as a decode graph runs it: the hot experts on the device from the remap table,
    /// the hop for the pairs their mask leaves to the CPU.
    fn served_on_device(
        d: Dims,
        cache: &Arc<HotExpertCache>,
        cold: &FastExpertsWeights,
        r: &Routed,
    ) -> Result<Tensor> {
        let lane = super::super::SplitLane {
            cold: cold.clone(),
            hot: Some(cache.clone()),
            staging: Arc::default(),
            config: d.config(),
        };
        let (hot, served) = lane
            .device_hot(&r.xs, &r.weights, &r.ids)?
            .expect("quantized slots run on the device");
        let rest = lane.forward(&r.xs, &r.weights, &r.ids, Some(&served))?;
        (hot.reshape(r.xs.shape())? + rest)?
            .flatten_to(1)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)
    }

    /// The hop of a split lane whose hot slots are `cache`.
    fn served(
        d: Dims,
        cache: &Arc<HotExpertCache>,
        cold: &FastExpertsWeights,
        r: &Routed,
    ) -> Result<Tensor> {
        let lane = super::super::SplitLane {
            cold: cold.clone(),
            hot: Some(cache.clone()),
            staging: Arc::default(),
            config: d.config(),
        };
        let before = HOT_FORWARDS.load(std::sync::atomic::Ordering::Relaxed);
        let ys = lane.forward(&r.xs, &r.weights, &r.ids, None)?;
        assert!(
            HOT_FORWARDS.load(std::sync::atomic::Ordering::Relaxed) > before,
            "filled slots serve the step"
        );
        ys.flatten_to(1)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)
    }

    #[test]
    fn quantized_slots_hold_the_gguf_blocks() -> Result<()> {
        let d = SMALL;
        let sources = sources(d)?;
        let stacks = quantized_sources(&Device::new_hip(0)?, &sources).expect("Q4_K is served");
        let q4k = slot_bytes(Some(&stacks), d.inter, d.hidden)?;
        let bf16 = slot_bytes(None, d.inter, d.hidden)?;
        assert_eq!(q4k, 3 * d.inter * d.hidden / 256 * 144);
        assert_eq!(bf16, 6 * d.inter * d.hidden);
        // The VRAM of three BF16 slots holds ten Q4_K ones (3.56x).
        let hot_slots = crate::moe::cpu_moe::hot_slots;
        assert_eq!(hot_slots(3 * bf16, bf16, d.experts), Some(3));
        assert_eq!(hot_slots(3 * bf16, q4k, 16), Some(10));
        Ok(())
    }

    #[test]
    fn q4k_slots_match_bf16_slots_and_the_cpu_experts() -> Result<()> {
        let d = SMALL;
        let hip = Device::new_hip(0)?;
        let sources = sources(d)?;
        let cold = cold(&sources);
        // M = 1 takes the fused MMVQ decode, M = 64 the grouped MMQ; half the slots mix in CPU
        // experts for the pairs routed elsewhere.
        let half = d.experts / 2;
        for (tokens, slots) in [(1, d.experts), (64, d.experts), (1, half), (64, half)] {
            let r = routed(d, tokens, &hip)?;
            let cpu = on_cpu(d, &cold, &r)?;
            let gpu = on_gpu(d, &sources, &r)?;
            let q4k_slots = filled(d, &sources, slots, true, &hip)?;
            let q4k = served(d, &q4k_slots, &cold, &r)?;
            // Decode steps only: prefills keep the host path.
            let on_device = if tokens == 1 {
                served_on_device(d, &q4k_slots, &cold, &r)?
            } else {
                q4k.clone()
            };
            let bf16 = served(d, &filled(d, &sources, slots, false, &hip)?, &cold, &r)?;
            let (q_gpu, q_cpu, b_cpu, q_b, gpu_cpu) = (
                relative(&q4k, &gpu)?,
                relative(&q4k, &cpu)?,
                relative(&bf16, &cpu)?,
                relative(&q4k, &bf16)?,
                relative(&gpu, &cpu)?,
            );
            println!(
                "M = {tokens}, {slots} slots: Q4_K slots vs GPU experts {q_gpu:e}, vs CPU {q_cpu:e}; \
                 BF16 slots vs CPU {b_cpu:e}; Q4_K vs BF16 slots {q_b:e}; GPU vs CPU experts {gpu_cpu:e}"
            );
            // With every expert in a slot the Q4_K slots run the resident experts' kernels on the
            // same blocks (only the pair sum order differs); the CPU (Q8_K activations) and BF16
            // paths quantize differently.
            if slots == d.experts {
                assert!(q_gpu < 1e-4, "Q4_K slots vs GPU experts: {q_gpu}");
                let dev_gpu = relative(&on_device, &gpu)?;
                assert!(
                    dev_gpu < 1e-4,
                    "device-side slots vs GPU experts: {dev_gpu}"
                );
            }
            let bound = 0.05;
            let dev_cpu = relative(&on_device, &cpu)?;
            assert!(
                dev_cpu < bound,
                "device-side slots vs CPU experts: {dev_cpu}"
            );
            assert!(q_cpu < bound, "Q4_K slots vs CPU experts: {q_cpu}");
            assert!(b_cpu < bound, "BF16 slots vs CPU experts: {b_cpu}");
            assert!(q_b < bound, "Q4_K vs BF16 slots: {q_b}");
        }
        Ok(())
    }

    #[test]
    fn elastic_slots_shrink_and_grow_under_the_captured_tables() -> Result<()> {
        // Several 1 MiB chunks per stack, so a resize moves real VRAM.
        const D: Dims = Dims {
            experts: 8,
            topk: 2,
            inter: 512,
            hidden: 2048,
        };
        const FILL_WAIT: std::time::Duration = std::time::Duration::from_secs(20);
        let hip = Device::new_hip(0)?;
        let sources = sources(D)?;
        let cold = cold(&sources);
        let r = routed(D, 1, &hip)?;
        let (cpu, gpu) = (on_cpu(D, &cold, &r)?, on_gpu(D, &sources, &r)?);
        let cache = filled_cache(D, &sources, D.experts, true, true, &hip)?;
        let layer = ElasticLayer(cache.shared.clone());
        cache.shared.state.lock().unwrap().use_count.fill(1);
        let full = layer.resize(D.experts)?;
        let mut mapped = full;
        for cap in [D.experts / 2, 0] {
            let shrunk = layer.resize(cap)?;
            assert!(
                shrunk < mapped,
                "{cap} slots keep {shrunk} of {mapped} bytes"
            );
            mapped = shrunk;
            let ys = served_on_device(D, &cache, &cold, &r)?;
            let rel = relative(&ys, &cpu)?;
            assert!(rel < 0.05, "{cap} slots vs CPU experts: {rel}");
        }

        assert_eq!(layer.resize(D.experts)?, full);
        let start = std::time::Instant::now();
        while cache
            .shared
            .state
            .lock()
            .unwrap()
            .slot_of_expert
            .iter()
            .any(Option::is_none)
        {
            assert!(
                start.elapsed() < FILL_WAIT,
                "the regrown slots were not refilled"
            );
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        hip.synchronize()?;
        let ys = served_on_device(D, &cache, &cold, &r)?;
        let rel = relative(&ys, &gpu)?;
        assert!(rel < 1e-4, "refilled slots vs GPU experts: {rel}");
        Ok(())
    }

    /// One MoE block of Qwen3-30B-A3B shapes at M = 1: every routed expert on the CPU, in BF16
    /// slots, in Q4_K slots, and the slots of each storage in `--moe-hot-cache-mb 4096` shared by
    /// all 48 layers.
    #[test]
    #[ignore = "bench: about 1 GiB of RAM and 1.5 GiB of VRAM"]
    fn bench_hot_slots_at_qwen3_30b_shapes() -> Result<()> {
        const RUNS: usize = 50;
        let d = QWEN3_30B_A3B;
        let hip = Device::new_hip(0)?;
        let sources = sources(d)?;
        let cold = cold(&sources);
        let stacks = quantized_sources(&hip, &sources).expect("Q4_K is served");
        let budget = (4096 << 20) / 48;
        let (q4k_slot, bf16_slot) = (
            slot_bytes(Some(&stacks), d.inter, d.hidden)?,
            slot_bytes(None, d.inter, d.hidden)?,
        );
        println!(
            "{budget} bytes per layer: {:?} BF16 slots of {bf16_slot} bytes, {:?} Q4_K slots of \
             {q4k_slot} bytes",
            crate::moe::cpu_moe::hot_slots(budget, bf16_slot, d.experts),
            crate::moe::cpu_moe::hot_slots(budget, q4k_slot, d.experts),
        );
        let median_ms =
            |run: &dyn Fn() -> Result<Tensor>| super::super::test_support::median_ms(RUNS, run);
        // The token picks experts 0..8, which both caches hold: the BF16 bmm still runs over all
        // of its slots, the Q4_K kernels over the routed pairs only.
        let r = Routed::new(d, (0..d.topk as u32).collect(), &hip)?;
        let cpu_ms = median_ms(&|| on_cpu(d, &cold, &r)?.to_device(&hip))?;
        for (bf16_slots, q4k_slots) in [(9, 33), (d.experts, d.experts)] {
            let bf16 = filled(d, &sources, bf16_slots, false, &hip)?;
            let bf16_ms = median_ms(&|| served(d, &bf16, &cold, &r))?;
            drop(bf16);
            let q4k = filled(d, &sources, q4k_slots, true, &hip)?;
            let q4k_ms = median_ms(&|| served(d, &q4k, &cold, &r))?;
            println!(
                "M = 1, top-{}: CPU experts {cpu_ms:.3} ms, {bf16_slots} BF16 slots {bf16_ms:.3} ms, \
                 {q4k_slots} Q4_K slots {q4k_ms:.3} ms",
                d.topk
            );
        }
        Ok(())
    }
}
