use std::sync::{mpsc, Arc, Mutex, OnceLock};

#[cfg(feature = "rocm")]
use candle_core::quantized::QTensor;
use candle_core::{DType, Device, Result, Tensor};

use mistralrs_quant::QuantMethod;

use super::backends::FastExpertsWeights;
use super::forward::{MoEForward, MoEForwardConfig, MoEForwardShape};

const HOT_ADMISSION_USES: u32 = 2;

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
}

impl HotState {
    fn publish(&mut self, slot: usize, expert: usize) {
        self.slot_kind[slot] = HotSlot::Filled;
        self.slot_expert[slot] = expert as u32;
        self.slot_of_expert[expert] = Some(slot as u32);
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

#[cfg(feature = "rocm")]
struct QuantizedSlots {
    weights: FastExpertsWeights,
    stacks: [QuantizedStack; 3],
}

/// One projection: `[slots, n, k]` blocks in VRAM, filled from the `[experts, n, k]` source in RAM.
#[cfg(feature = "rocm")]
struct QuantizedStack {
    slots: Arc<QTensor>,
    source: Arc<QTensor>,
    expert_bytes: usize,
}

#[cfg(feature = "rocm")]
impl QuantizedStack {
    fn new(source: Arc<QTensor>, slots: usize, device: &Device) -> Result<Self> {
        let (_, n, k) = source.shape().dims3()?;
        let expert_bytes = expert_bytes(&source)?;
        let storage = candle_core::quantized::QStorage::from_data(
            std::borrow::Cow::Owned(vec![0u8; slots * expert_bytes]),
            device,
            source.dtype(),
        )?;
        Ok(Self {
            slots: Arc::new(QTensor::new(storage, (slots, n, k))?),
            source,
            expert_bytes,
        })
    }

    fn method(&self) -> Result<Arc<dyn QuantMethod>> {
        Ok(Arc::new(mistralrs_quant::GgufMatMul::new(
            mistralrs_quant::QuantMethodConfig::Gguf {
                q_weight: self.slots.clone(),
                b: None,
            },
        )?))
    }

    /// The expert's blocks in a fresh VRAM buffer: the upload runs before the state lock is
    /// taken, so a pageable host copy never stalls serving.
    fn stage(&self, expert: usize, device: &Device) -> Result<Tensor> {
        let data = self.source.data()?;
        let start = expert * self.expert_bytes;
        Tensor::from_slice(
            &data[start..start + self.expert_bytes],
            self.expert_bytes,
            device,
        )
    }

    /// Enqueues the device copy of a staged expert into `slot` on the serving stream.
    fn write(&self, slot: usize, staged: &Tensor) -> Result<()> {
        use candle_core::hip_backend::cudarc::driver::{sys, DevicePtr};

        let stream = staged.device().as_hip_device()?.cuda_stream();
        let (storage, layout) = staged.storage_and_layout();
        let candle_core::Storage::Hip(src) = &*storage else {
            candle_core::bail!("hot cache staging must live on the GPU");
        };
        let src = src
            .as_cuda_slice::<u8>()?
            .slice(layout.start_offset()..layout.start_offset() + self.expert_bytes);
        let (src_ptr, _src_guard) = src.device_ptr(&stream);
        let (dst_ptr, _dst_guard) = self.slots.device_ptr_with_guard(&stream)?;
        // SAFETY: both ranges lie inside live allocations of at least `expert_bytes` on `stream`.
        let code = unsafe {
            sys::hipMemcpyAsync(
                dst_ptr.add(slot * self.expert_bytes) as *mut std::ffi::c_void,
                src_ptr as *const std::ffi::c_void,
                self.expert_bytes,
                sys::CU_MEMCPY_DEVICE_TO_DEVICE,
                stream.cu_stream(),
            )
        };
        if code != 0 {
            candle_core::bail!("hot cache slot copy failed with HIP code {code}");
        }
        Ok(())
    }
}

/// Bytes of one expert of a `[experts, n, k]` GGUF stack.
#[cfg(feature = "rocm")]
fn expert_bytes(stack: &QTensor) -> Result<usize> {
    let (_, n, k) = stack.shape().dims3()?;
    let dtype = stack.dtype();
    Ok(n * k / dtype.block_size() * dtype.type_size())
}

/// The RAM experts the quantized slots can serve: GGUF stacks of types the HIP MoE decode and
/// grouped MMQ kernels both run, gate and up of one type. None keeps BF16 slots.
#[cfg(feature = "rocm")]
fn quantized_sources(device: &Device, sources: &HotSources) -> Option<[Arc<QTensor>; 3]> {
    if !device.is_hip() {
        return None;
    }
    let stacks = [
        sources.gate.get_qtensor()?,
        sources.up.get_qtensor()?,
        sources.down.get_qtensor()?,
    ];
    let served = stacks
        .iter()
        .all(|q| q.device().is_cpu() && mistralrs_quant::supports_mmq(q.dtype()));
    (served && stacks[0].dtype() == stacks[1].dtype()).then_some(stacks)
}

/// VRAM of one slot: the three projections of one expert in the slot storage.
fn slot_bytes(
    #[cfg(feature = "rocm")] quantized: Option<&[Arc<QTensor>; 3]>,
    inter: usize,
    hidden: usize,
) -> Result<usize> {
    #[cfg(feature = "rocm")]
    if let Some(stacks) = quantized {
        return stacks.iter().map(|q| expert_bytes(q)).sum();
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
    num_experts: usize,
}

struct FillJob {
    shared: Arc<HotShared>,
    slot: usize,
    expert: usize,
}

// The cache worker owns everything that must never touch the serving
// thread: admission policy (use counts) from deferred per-step routing
// snapshots, and slot fills (dequant or staging + upload). Serving sends each
// step's CPU-resident ids here; the worker reads them at its own pace.
enum CacheMsg {
    Route { shared: Arc<HotShared>, ids: Tensor },
    Fill(FillJob),
}

fn cache_sender() -> &'static mpsc::Sender<CacheMsg> {
    static SENDER: OnceLock<mpsc::Sender<CacheMsg>> = OnceLock::new();
    SENDER.get_or_init(|| {
        let (tx, rx) = mpsc::channel::<CacheMsg>();
        std::thread::spawn(move || {
            for msg in rx {
                match msg {
                    CacheMsg::Route { shared, ids } => {
                        let Ok(ids_host) = ids.to_vec1::<u32>() else {
                            continue;
                        };
                        let mut state = shared.state.lock().unwrap();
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
                        if let Err(err) = run_fill(&job) {
                            tracing::error!("expert hot cache fill failed: {err}");
                            let mut state = job.shared.state.lock().unwrap();
                            let slot = job.slot;
                            let expert = state.slot_expert[slot];
                            if expert != u32::MAX {
                                state.slot_of_expert[expert as usize] = None;
                            }
                            state.slot_kind[slot] = HotSlot::Empty;
                            state.slot_expert[slot] = u32::MAX;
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
            gate_up.slice_set(&expert_gate_up, 0, slot)?;
            down.slice_set(&expert_down, 0, slot)?;
            state.publish(slot, expert);
        }
        #[cfg(feature = "rocm")]
        SlotStore::Quantized(quantized) => {
            let staged = quantized
                .stacks
                .iter()
                .map(|stack| stack.stage(expert, device))
                .collect::<Result<Vec<_>>>()?;
            let mut state = shared.state.lock().unwrap();
            for (stack, staged) in quantized.stacks.iter().zip(&staged) {
                stack.write(slot, staged)?;
            }
            state.publish(slot, expert);
        }
    }
    Ok(())
}

pub(super) struct HotExpertCache {
    shared: Arc<HotShared>,
}

pub(super) struct HotForward<'a> {
    pub xs: &'a Tensor,
    pub xs_flat: &'a Tensor,
    pub topk_weights: &'a Tensor,
    pub topk_ids: &'a Tensor,
    pub cold: &'a FastExpertsWeights,
    pub config: MoEForwardConfig,
    pub shape: MoEForwardShape,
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
        )
    }

    fn build(
        shape: HotCacheShape,
        device: &Device,
        sources: HotSources,
        #[cfg(feature = "rocm")] quantized: Option<[Arc<QTensor>; 3]>,
    ) -> Result<Option<Self>> {
        let HotCacheShape {
            layer_bytes,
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
        let Some(slots) = crate::moe::cpu_moe::hot_slots(layer_bytes, slot_bytes, num_experts)
        else {
            return Ok(None);
        };
        #[cfg(feature = "rocm")]
        let store = match quantized {
            Some([gate, up, down]) => {
                let stacks = [
                    QuantizedStack::new(gate, slots, device)?,
                    QuantizedStack::new(up, slots, device)?,
                    QuantizedStack::new(down, slots, device)?,
                ];
                SlotStore::Quantized(QuantizedSlots {
                    weights: FastExpertsWeights {
                        fused_gate_proj: stacks[0].method()?,
                        fused_up_proj: stacks[1].method()?,
                        fused_down_proj: stacks[2].method()?,
                        sharded: false,
                    },
                    stacks,
                })
            }
            None => Self::bf16_store(slots, inter, hidden, device)?,
        };
        #[cfg(not(feature = "rocm"))]
        let store = Self::bf16_store(slots, inter, hidden, device)?;
        let kind = match &store {
            SlotStore::Bf16 { .. } => "BF16".to_string(),
            #[cfg(feature = "rocm")]
            SlotStore::Quantized(q) => format!("{:?}", q.stacks[0].source.dtype()),
        };
        mistralrs_quant::log::once_log_info(format!(
            "MoE expert hot cache: {slots} {kind} slots per layer of {slot_bytes} bytes"
        ));
        let shared = Arc::new(HotShared {
            state: Mutex::new(HotState {
                slot_kind: vec![HotSlot::Empty; slots],
                slot_expert: vec![u32::MAX; slots],
                slot_of_expert: vec![None; num_experts],
                last_used: vec![0; slots],
                use_count: vec![0; num_experts],
                tick: 0,
            }),
            store,
            sources,
            device: device.clone(),
            inter,
            hidden,
            slots,
            num_experts,
        });
        Ok(Some(Self { shared }))
    }

    fn bf16_store(slots: usize, inter: usize, hidden: usize, device: &Device) -> Result<SlotStore> {
        Ok(SlotStore::Bf16 {
            gate_up: Tensor::zeros((slots, 2 * inter, hidden), DType::BF16, device)?,
            down: Tensor::zeros((slots, hidden, inter), DType::BF16, device)?,
        })
    }

    pub(super) fn try_forward_split(&self, f: HotForward) -> Result<Option<Tensor>> {
        let shared = &self.shared;
        let (tokens, topk, hidden) = (f.shape.num_tokens, f.topk_ids.dims()[1], f.shape.hidden_dim);
        let dev = f.xs.device().clone();
        // Routing reads go through the cheap device-to-host copy path (the
        // same mechanism the no-cache lane uses): enqueue both copies so
        // the second overlaps the first host read. The admission policy no
        // longer runs on the serving thread - this step's ids ship to the
        // cache worker, which owns use counts, admission, and fills.
        let ids_cpu = f
            .topk_ids
            .flatten_all()?
            .to_dtype(DType::U32)?
            .to_device(&Device::Cpu)?;
        let weights_cpu = f.topk_weights.flatten_all()?.to_device(&Device::Cpu)?;
        let topk_ids_host: Vec<u32> = ids_cpu.to_vec1()?;
        let weights_host: Vec<f32> = weights_cpu.to_vec1()?;
        let _ = cache_sender().send(CacheMsg::Route {
            shared: shared.clone(),
            ids: ids_cpu,
        });

        // Held until the hot matmuls are enqueued: the fill worker evicts and rewrites slots in
        // place on the same device stream, under this lock. Released earlier, an eviction could
        // enqueue its write before this step's matmul, which would then read another expert's
        // weights for a pair mapped to that slot.
        let mut state = shared.state.lock().unwrap();
        state.tick += 1;
        let tick = state.tick;
        let mut hot = Vec::new();
        let mut cold_pairs: Vec<u32> = Vec::new();
        for (pair, &e) in topk_ids_host.iter().enumerate() {
            match state.slot_of_expert[e as usize] {
                Some(slot) => {
                    state.last_used[slot as usize] = tick;
                    hot.push(HotPair { pair, slot });
                }
                None => cold_pairs.push(pair as u32),
            }
        }
        // No filled slot means nothing to serve from VRAM this step.
        if hot.is_empty() {
            return Ok(None);
        }
        let (idx_t, hot_rows) = match &shared.store {
            SlotStore::Bf16 { gate_up, down } => {
                shared.bf16_rows(gate_up, down, &f, &hot, &weights_host)?
            }
            #[cfg(feature = "rocm")]
            SlotStore::Quantized(quantized) => {
                shared.quantized_rows(quantized, &f, &hot, &weights_host)?
            }
        };
        drop(state);

        // Cold path: CPU gather for the pairs whose experts are not cached.
        let (all_idx, all_rows) = if cold_pairs.is_empty() {
            (idx_t, hot_rows)
        } else {
            let n_cold = cold_pairs.len();
            let cold_tokens: Vec<u32> = cold_pairs.iter().map(|&p| p / topk as u32).collect();
            let cold_ids: Vec<u32> = cold_pairs
                .iter()
                .map(|&p| topk_ids_host[p as usize])
                .collect();
            let cold_weights: Vec<f32> = cold_pairs
                .iter()
                .map(|&p| weights_host[p as usize])
                .collect();
            let cold_ids = Tensor::from_vec(cold_ids, (n_cold, 1), &Device::Cpu)?;
            let cold_weights = Tensor::from_vec(cold_weights, (n_cold, 1), &Device::Cpu)?;
            let token_idx_cpu = Tensor::from_vec(cold_tokens, n_cold, &Device::Cpu)?;
            let xs_cpu = f.xs.to_device(&Device::Cpu)?;
            let cold_xs = xs_cpu
                .reshape((tokens, hidden))?
                .index_select(&token_idx_cpu, 0)?
                .reshape((n_cold, 1, hidden))?;
            let cold_flat = cold_xs.reshape((n_cold, hidden))?;
            let cold_forward = MoEForward {
                xs: &cold_xs,
                xs_flat: &cold_flat,
                topk_weights: &cold_weights,
                topk_ids: &cold_ids,
                original_dtype: f.xs.dtype(),
                shape: MoEForwardShape::new(n_cold, 1, hidden),
                lora: None,
            };
            let cold_forward_config = MoEForwardConfig {
                num_experts: f.config.num_experts,
                num_experts_per_tok: 1,
                act: f.config.act,
            };
            let cold_out = match f.cold.forward_indexed(&cold_forward, cold_forward_config)? {
                Some(down) => {
                    let input_dtype = f.xs.dtype();
                    let down = down.squeeze(1)?.to_dtype(DType::F32)?; // [n, hidden]
                    let w = cold_weights.to_dtype(DType::F32)?; // [n, 1]
                    down.broadcast_mul(&w)?.to_dtype(input_dtype)?
                }
                None => f.cold.forward_gather(&cold_forward, cold_forward_config)?,
            };
            let cold_idx_dev = token_idx_cpu.to_device(&dev)?;
            let cold_rows_dev = cold_out.to_device(&dev)?;
            let all_idx = Tensor::cat(&[&idx_t, &cold_idx_dev], 0)?;
            let all_rows = Tensor::cat(&[&hot_rows, &cold_rows_dev], 0)?;
            (all_idx, all_rows)
        };
        let ys = Tensor::zeros((tokens, hidden), f.xs.dtype(), &dev)?
            .index_add(&all_idx, &all_rows, 0)?;
        #[cfg(test)]
        HOT_FORWARDS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Ok(Some(ys))
    }

    fn admit(&self, state: &mut HotState, ids: &[u32]) {
        // One admission attempt per distinct expert per step: routing ids
        // contain duplicates (several pairs often select the same expert)
        // and the slot is only bound on fill completion, so a repeat id
        // would double-admit and evict an extra victim.
        let mut unique = ids.to_vec();
        unique.sort_unstable();
        unique.dedup();
        for &e in &unique {
            let e = e as usize;
            if state.slot_of_expert[e].is_some() {
                continue;
            }
            // Prefetch: the router already selected this expert, so start
            // the fill now and overlap it with this step's compute. Empty
            // slots are free; evicting a warm slot for a possibly one-off
            // expert needs the stronger use-count gate.
            if let Some(slot) =
                (0..self.shared.slots).find(|&s| matches!(state.slot_kind[s], HotSlot::Empty))
            {
                state.slot_kind[slot] = HotSlot::Filling;
                state.slot_expert[slot] = e as u32;
                let _ = cache_sender().send(CacheMsg::Fill(FillJob {
                    shared: self.shared.clone(),
                    slot,
                    expert: e,
                }));
                continue;
            }
            if state.use_count[e] < HOT_ADMISSION_USES {
                continue;
            }
            // All slots busy: evict the LRU filled slot.
            if let Some(slot) = (0..self.shared.slots)
                .min_by_key(|&s| {
                    if matches!(state.slot_kind[s], HotSlot::Filled) {
                        state.last_used[s]
                    } else {
                        u64::MAX
                    }
                })
                .filter(|&s| matches!(state.slot_kind[s], HotSlot::Filled))
            {
                let old_expert = state.slot_expert[slot];
                if old_expert != u32::MAX {
                    state.slot_of_expert[old_expert as usize] = None;
                }
                state.slot_kind[slot] = HotSlot::Filling;
                state.slot_expert[slot] = e as u32;
                let _ = cache_sender().send(CacheMsg::Fill(FillJob {
                    shared: self.shared.clone(),
                    slot,
                    expert: e,
                }));
            }
        }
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
        f: &HotForward,
        hot: &[HotPair],
        weights_host: &[f32],
    ) -> Result<(Tensor, Tensor)> {
        let (topk, hidden, inter) = (f.topk_ids.dims()[1], f.shape.hidden_dim, self.inter);
        let dev = f.xs.device();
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
        let xs_rows = f
            .xs_flat
            .to_dtype(DType::BF16)?
            .index_select(&idx_t, 0)?
            .reshape((self.slots, max_m, hidden))?;
        let gu_out = xs_rows.matmul(&gate_up.transpose(1, 2)?)?; // [slots, max_m, 2i]
        let gate = gu_out.narrow(2, 0, inter)?;
        let up = gu_out.narrow(2, inter, inter)?;
        let down_in = (up * gate.apply(&f.config.act)?)?; // [slots, max_m, inter]
        let hot_out = down_in.matmul(&down.transpose(1, 2)?)?; // [slots, max_m, hidden]
        let w_t = Tensor::from_vec(pair_w, (rows, 1), dev)?.to_dtype(f.xs.dtype())?;
        // The slots are BF16 whatever the model dtype.
        let hot_rows = hot_out
            .reshape((rows, hidden))?
            .to_dtype(f.xs.dtype())?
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
        f: &HotForward,
        hot: &[HotPair],
        weights_host: &[f32],
    ) -> Result<(Tensor, Tensor)> {
        let (topk, hidden, n_hot) = (f.topk_ids.dims()[1], f.shape.hidden_dim, hot.len());
        let dev = f.xs.device();
        let tokens: Vec<u32> = hot.iter().map(|h| (h.pair / topk) as u32).collect();
        let slot_ids: Vec<u32> = hot.iter().map(|h| h.slot).collect();
        let weights: Vec<f32> = hot.iter().map(|h| weights_host[h.pair]).collect();
        let idx_t = Tensor::from_vec(tokens, n_hot, dev)?;
        let slot_ids = Tensor::from_vec(slot_ids, (n_hot, 1), dev)?;
        let weights = Tensor::from_vec(weights, (n_hot, 1), dev)?;
        let xs_flat = f.xs_flat.index_select(&idx_t, 0)?;
        let shape = if f.shape.phase.is_prefill() {
            MoEForwardShape::new(1, n_hot, hidden)
        } else {
            MoEForwardShape::new(n_hot, 1, hidden)
        };
        let xs = xs_flat.reshape(shape.output())?;
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &weights,
            topk_ids: &slot_ids,
            original_dtype: f.xs.dtype(),
            shape,
            lora: None,
        };
        let config = MoEForwardConfig {
            num_experts: self.slots,
            num_experts_per_tok: 1,
            act: f.config.act,
        };
        let rows = quantized
            .weights
            .forward_impl(&forward, config)?
            .reshape((n_hot, hidden))?
            .to_dtype(f.xs.dtype())?;
        Ok((idx_t, rows))
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    use candle_core::quantized::GgmlDType;
    use mistralrs_quant::{GgufMatMul, QuantMethodConfig};

    use super::*;
    use crate::layers::Activation;

    #[derive(Clone, Copy)]
    struct Dims {
        experts: usize,
        topk: usize,
        inter: usize,
        hidden: usize,
    }

    // One Q4_K super-block per row.
    const SMALL: Dims = Dims {
        experts: 8,
        topk: 2,
        inter: 256,
        hidden: 256,
    };

    const QWEN3_30B_A3B: Dims = Dims {
        experts: 128,
        topk: 8,
        inter: 768,
        hidden: 2048,
    };

    impl Dims {
        fn config(self) -> MoEForwardConfig {
            MoEForwardConfig {
                num_experts: self.experts,
                num_experts_per_tok: self.topk,
                act: Activation::Silu,
            }
        }
    }

    fn sources(d: Dims) -> Result<HotSources> {
        let stack = |n: usize, k: usize| -> Result<Arc<dyn QuantMethod>> {
            let w = Tensor::randn(0f32, 0.05, (d.experts, n, k), &Device::Cpu)?;
            let q = QTensor::quantize_onto(&w, GgmlDType::Q4K, &Device::Cpu)?;
            Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                q_weight: Arc::new(q),
                b: None,
            })?))
        };
        Ok(HotSources {
            gate: stack(d.inter, d.hidden)?,
            up: stack(d.inter, d.hidden)?,
            down: stack(d.hidden, d.inter)?,
        })
    }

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
    ) -> Result<HotExpertCache> {
        let stacks = quantized.then(|| quantized_sources(hip, sources)).flatten();
        assert_eq!(
            stacks.is_some(),
            quantized,
            "Q4_K experts take quantized slots"
        );
        let slot = slot_bytes(stacks.as_ref(), d.inter, d.hidden)?;
        let shape = HotCacheShape {
            layer_bytes: slots * slot,
            num_experts: d.experts,
            inter: d.inter,
            hidden: d.hidden,
        };
        let cache = HotExpertCache::build(shape, hip, copy(sources), stacks)?
            .expect("the budget holds the slots");
        assert_eq!(cache.shared.slots, slots);
        for expert in 0..slots {
            cache.shared.state.lock().unwrap().slot_kind[expert] = HotSlot::Filling;
            run_fill(&FillJob {
                shared: cache.shared.clone(),
                slot: expert,
                expert,
            })?;
        }
        hip.synchronize()?;
        Ok(cache)
    }

    struct Routed {
        xs: Tensor,
        ids: Tensor,
        weights: Tensor,
    }

    /// `tokens` F32 rows on `hip:0`, each routed to `topk` distinct experts.
    fn routed(d: Dims, tokens: usize, hip: &Device) -> Result<Routed> {
        let stride = d.experts / d.topk;
        let ids: Vec<u32> = (0..tokens)
            .flat_map(|t| (0..d.topk).map(move |j| ((13 * t + j * stride) % d.experts) as u32))
            .collect();
        let weights: Vec<f32> = (0..tokens * d.topk)
            .map(|i| 1.0 / (2 + i % d.topk) as f32)
            .collect();
        Ok(Routed {
            xs: Tensor::randn(0f32, 1.0, (1, tokens, d.hidden), hip)?,
            ids: Tensor::from_vec(ids, (tokens, d.topk), hip)?,
            weights: Tensor::from_vec(weights, (tokens, d.topk), hip)?,
        })
    }

    fn cold(sources: &HotSources) -> FastExpertsWeights {
        FastExpertsWeights {
            fused_gate_proj: sources.gate.clone(),
            fused_up_proj: sources.up.clone(),
            fused_down_proj: sources.down.clone(),
            sharded: false,
        }
    }

    fn served(
        d: Dims,
        cache: &HotExpertCache,
        cold: &FastExpertsWeights,
        r: &Routed,
    ) -> Result<Tensor> {
        let (b, s, h) = r.xs.dims3()?;
        let shape = MoEForwardShape::new(b, s, h);
        let xs_flat = r.xs.reshape(shape.flat())?;
        let ys = cache
            .try_forward_split(HotForward {
                xs: &r.xs,
                xs_flat: &xs_flat,
                topk_weights: &r.weights,
                topk_ids: &r.ids,
                cold,
                config: d.config(),
                shape,
            })?
            .expect("filled slots serve the step");
        ys.to_dtype(DType::F32)?.to_device(&Device::Cpu)
    }

    /// The same routed experts on the CPU (AVX-VNNI indexed GEMV), as `--n-cpu-moe` runs them.
    fn on_cpu(d: Dims, cold: &FastExpertsWeights, r: &Routed) -> Result<Tensor> {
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

    /// The same experts kept whole on the GPU, through the HIP MoE kernels the quantized slots use.
    fn on_gpu(d: Dims, sources: &HotSources, r: &Routed) -> Result<Tensor> {
        let upload = |method: &Arc<dyn QuantMethod>| -> Result<Arc<dyn QuantMethod>> {
            let q = method.get_qtensor().expect("GGUF experts");
            let storage =
                candle_core::quantized::QStorage::from_data(q.data()?, r.xs.device(), q.dtype())?;
            Ok(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
                q_weight: Arc::new(QTensor::new(storage, q.shape())?),
                b: None,
            })?))
        };
        let resident = FastExpertsWeights {
            fused_gate_proj: upload(&sources.gate)?,
            fused_up_proj: upload(&sources.up)?,
            fused_down_proj: upload(&sources.down)?,
            sharded: false,
        };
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
    fn relative(a: &Tensor, reference: &Tensor) -> Result<f32> {
        let rms = |t: &Tensor| -> Result<f32> { t.sqr()?.mean_all()?.sqrt()?.to_scalar::<f32>() };
        Ok(rms(&(a - reference)?)? / rms(reference)?)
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
            let q4k = served(d, &filled(d, &sources, slots, true, &hip)?, &cold, &r)?;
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
            }
            let bound = 0.05;
            assert!(q_cpu < bound, "Q4_K slots vs CPU experts: {q_cpu}");
            assert!(b_cpu < bound, "BF16 slots vs CPU experts: {b_cpu}");
            assert!(q_b < bound, "Q4_K vs BF16 slots: {q_b}");
        }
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
        let median_ms = |run: &dyn Fn() -> Result<Tensor>| -> Result<f64> {
            run()?;
            let mut ms = Vec::with_capacity(RUNS);
            for _ in 0..RUNS {
                let started = std::time::Instant::now();
                run()?;
                ms.push(started.elapsed().as_secs_f64() * 1e3);
            }
            ms.sort_by(f64::total_cmp);
            Ok(ms[RUNS / 2])
        };
        // The token picks experts 0..8, which both caches hold: the BF16 bmm still runs over all
        // of its slots, the Q4_K kernels over the routed pairs only.
        let r = Routed {
            xs: Tensor::randn(0f32, 1.0, (1, 1, d.hidden), &hip)?,
            ids: Tensor::from_vec((0..d.topk as u32).collect(), (1, d.topk), &hip)?,
            weights: Tensor::full(1.0 / d.topk as f32, (1, d.topk), &hip)?,
        };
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
