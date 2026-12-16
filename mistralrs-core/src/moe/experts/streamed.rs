//! Long prefills of MoE blocks whose routed experts sit in RAM: instead of the CPU GEMMs, the
//! experts the batch routes to are copied to VRAM in their GGUF blocks (a host copy into pinned
//! memory, then a DMA on its own stream) and run there by the grouped MMQ kernels. When the VRAM
//! holds every expert of the layer they run in one pass, as resident experts do; otherwise they go
//! a chunk at a time through two buffers, the copy of chunk i + 1 overlapping the kernels of
//! chunk i.

use std::borrow::Cow;
use std::sync::{Arc, Mutex};

use candle_core::hip_backend::cudarc::driver::{sys, CudaEvent, CudaStream, PinnedHostSlice};
use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, DeviceLocation, Result, Tensor};
use rayon::prelude::*;

use super::backends::FastExpertsWeights;
use super::forward::MoEForwardConfig;
use super::slots::{expert_bytes, served_sources, SlotPairs, SlotSet};
use crate::layers::Activation;
use crate::utils::pinned_staging::PinnedStaging;

/// Most VRAM the buffers of one expert shape take (a Qwen3-30B-A3B layer is 340 MB).
const STAGING_BYTES: usize = 768 << 20;
/// VRAM left to the rest of the step when the buffers are sized.
const VRAM_RESERVE: usize = 1 << 30;

/// Type and `(n, k)` of one projection's experts: layers that match share the chunk buffers.
type StackKind = (GgmlDType, usize, usize);

fn stack_kind(stack: &QTensor) -> Result<StackKind> {
    let (_, n, k) = stack.shape().dims3()?;
    Ok((stack.dtype(), n, k))
}

/// The VRAM experts of one pass or one chunk.
struct ChunkBuffer {
    set: SlotSet,
    // None when WDDM refuses page-locked memory: the DMA then reads the pageable experts.
    pinned: Option<PinnedHostSlice<u8>>,
    // On the copy stream once the chunk is in VRAM.
    copied: CudaEvent,
    // On the compute stream once the chunk's kernels are queued; the buffer is free after it.
    computed: CudaEvent,
}

pub(super) struct ExpertStreamer {
    // One buffer holding every expert of the layer, or two that alternate chunks.
    buffers: Vec<ChunkBuffer>,
    copy_stream: Arc<CudaStream>,
    // The chunks' routed pairs go up through it.
    pairs_staging: PinnedStaging,
}

impl ExpertStreamer {
    /// Buffers of at most `staging_bytes` of VRAM in all for experts shaped like `sources`: one for
    /// the whole layer when it fits, else two chunk buffers (never more slots than the layer has
    /// experts: the MoE kernels size their dispatch by it). None when a chunk holds no expert.
    pub(super) fn new(
        sources: &[Arc<QTensor>; 3],
        staging_bytes: usize,
        device: &Device,
    ) -> Result<Option<Self>> {
        let slot_bytes = sources
            .iter()
            .map(|stack| expert_bytes(stack))
            .sum::<Result<usize>>()?;
        let experts = sources[0].shape().dims()[0];
        let (count, capacity) = if experts * slot_bytes <= staging_bytes {
            (1, experts)
        } else {
            (2, staging_bytes / 2 / slot_bytes)
        };
        if capacity == 0 {
            return Ok(None);
        }
        let compute = device.as_hip_device()?.cuda_stream();
        let context = compute.context();
        let buffer = || -> Result<ChunkBuffer> {
            // SAFETY: a chunk's bytes are written before any DMA reads them.
            let pinned = unsafe { context.alloc_pinned::<u8>(capacity * slot_bytes) }.ok();
            Ok(ChunkBuffer {
                set: SlotSet::like(sources, capacity, device)?,
                pinned,
                copied: context.new_event(None).map_err(candle_core::Error::wrap)?,
                computed: context.new_event(None).map_err(candle_core::Error::wrap)?,
            })
        };
        let buffers = (0..count).map(|_| buffer()).collect::<Result<Vec<_>>>()?;
        let pinned = buffers.iter().all(|buffer| buffer.pinned.is_some());
        mistralrs_quant::log::once_log_info(format!(
            "Streamed MoE prefill: {count} x {capacity} of {experts} experts, {count} x {} MiB of \
             VRAM, {}",
            (capacity * slot_bytes) >> 20,
            if pinned {
                "pinned staging"
            } else {
                "pageable copies (pinned memory refused)"
            }
        ));
        Ok(Some(Self {
            buffers,
            copy_stream: compute.fork().map_err(candle_core::Error::wrap)?,
            pairs_staging: PinnedStaging::default(),
        }))
    }

    pub(super) fn capacity(&self) -> usize {
        self.buffers[0].set.slots
    }

    /// The weighted sum over its routed experts of every row of `xs_flat` (`[tokens, hidden]`, in
    /// its dtype). `ids` and `weights` hold `topk` experts per token.
    pub(super) fn forward(
        &mut self,
        sources: &[Arc<QTensor>; 3],
        xs_flat: &Tensor,
        ids: &[u32],
        weights: &[f32],
        act: Activation,
    ) -> Result<Tensor> {
        let tokens = xs_flat.dim(0)?;
        let topk = ids.len() / tokens;
        let mut active = ids.to_vec();
        active.sort_unstable();
        active.dedup();
        let data = sources
            .iter()
            .map(|stack| stack.data())
            .collect::<Result<Vec<_>>>()?;
        let compute = xs_flat.device().as_hip_device()?.cuda_stream();

        if active.len() <= self.capacity() {
            // One pass in the token layout, the routed experts' ids mapped to their slots.
            let mut slot_of = vec![0u32; sources[0].shape().dims()[0]];
            for (slot, &expert) in active.iter().enumerate() {
                slot_of[expert as usize] = slot as u32;
            }
            self.upload(0, &active, &data)?;
            let buffer = &self.buffers[0];
            compute
                .wait(&buffer.copied)
                .map_err(candle_core::Error::wrap)?;
            let device = xs_flat.device();
            let slot_ids = ids.iter().map(|&expert| slot_of[expert as usize]).collect();
            let ys = buffer.set.routed(
                xs_flat,
                &Tensor::from_vec(slot_ids, (tokens, topk), device)?,
                &Tensor::from_vec(weights.to_vec(), (tokens, topk), device)?,
                act,
            )?;
            buffer
                .computed
                .record(&compute)
                .map_err(candle_core::Error::wrap)?;
            return Ok(ys);
        }

        let chunks: Vec<&[u32]> = active.chunks(self.capacity()).collect();
        // (chunk, slot) of every routed expert.
        let mut place = vec![(0, 0); sources[0].shape().dims()[0]];
        for (chunk, experts) in chunks.iter().enumerate() {
            for (slot, &expert) in experts.iter().enumerate() {
                place[expert as usize] = (chunk, slot as u32);
            }
        }
        let mut pairs: Vec<SlotPairs> = chunks.iter().map(|_| SlotPairs::default()).collect();
        for (pair, &expert) in ids.iter().enumerate() {
            let (chunk, slot) = place[expert as usize];
            pairs[chunk].push((pair / topk) as u32, slot, weights[pair]);
        }

        let (mut idx, mut rows) = (Vec::new(), Vec::new());
        self.upload(0, chunks[0], &data)?;
        for (chunk, pairs) in pairs.into_iter().enumerate() {
            if let Some(next) = chunks.get(chunk + 1) {
                self.upload(chunk + 1, next, &data)?;
            }
            let buffer = &self.buffers[chunk % self.buffers.len()];
            compute
                .wait(&buffer.copied)
                .map_err(candle_core::Error::wrap)?;
            let (chunk_idx, chunk_rows) =
                buffer
                    .set
                    .rows(xs_flat, true, act, pairs, &self.pairs_staging)?;
            buffer
                .computed
                .record(&compute)
                .map_err(candle_core::Error::wrap)?;
            idx.push(chunk_idx);
            rows.push(chunk_rows);
        }
        Tensor::zeros(xs_flat.shape(), xs_flat.dtype(), xs_flat.device())?.index_add(
            &Tensor::cat(&idx, 0)?,
            &Tensor::cat(&rows, 0)?,
            0,
        )
    }

    /// Queues the copy of `experts` into the buffer of `chunk` on the copy stream, after the
    /// kernels that last read that buffer.
    fn upload(&mut self, chunk: usize, experts: &[u32], data: &[Cow<'_, [u8]>]) -> Result<()> {
        let Self {
            buffers,
            copy_stream,
            ..
        } = self;
        let buffer_count = buffers.len();
        let buffer = &mut buffers[chunk % buffer_count];
        copy_stream
            .wait(&buffer.computed)
            .map_err(candle_core::Error::wrap)?;
        let stacks = &buffer.set.stacks;
        match &mut buffer.pinned {
            Some(pinned) => {
                // The last DMA out of this pinned buffer must be done before it is rewritten.
                buffer
                    .copied
                    .synchronize()
                    .map_err(candle_core::Error::wrap)?;
                let host = pinned.as_mut_slice().map_err(candle_core::Error::wrap)?;
                let mut offset = 0;
                for (stack, source) in stacks.iter().zip(data) {
                    let bytes = stack.expert_bytes;
                    let region = &mut host[offset..offset + experts.len() * bytes];
                    region
                        .par_chunks_mut(bytes)
                        .zip(experts.par_iter())
                        .for_each(|(dst, &expert)| {
                            let start = expert as usize * bytes;
                            dst.copy_from_slice(&source[start..start + bytes]);
                        });
                    // SAFETY: the pinned region holds the chunk until `copied` completes, which
                    // the next rewrite of this buffer waits for.
                    unsafe {
                        stack.copy_in(
                            0,
                            experts.len(),
                            region.as_ptr().cast(),
                            sys::CU_MEMCPY_HOST_TO_DEVICE,
                            copy_stream,
                        )?;
                    }
                    offset += experts.len() * bytes;
                }
            }
            None => {
                for (stack, source) in stacks.iter().zip(data) {
                    let bytes = stack.expert_bytes;
                    for (slot, &expert) in experts.iter().enumerate() {
                        // SAFETY: the experts stay in RAM for as long as their layer exists.
                        unsafe {
                            stack.copy_in(
                                slot,
                                1,
                                source[expert as usize * bytes..].as_ptr().cast(),
                                sys::CU_MEMCPY_HOST_TO_DEVICE,
                                copy_stream,
                            )?;
                        }
                    }
                }
            }
        }
        buffer
            .copied
            .record(copy_stream)
            .map_err(candle_core::Error::wrap)
    }
}

type StreamerKey = (DeviceLocation, [StackKind; 3]);

/// The streamer of experts shaped like `sources` on `device`, made on first use from the VRAM
/// free then; None when not even one expert fits beside the reserve.
fn streamer_for(
    sources: &[Arc<QTensor>; 3],
    device: &Device,
) -> Result<Option<Arc<Mutex<ExpertStreamer>>>> {
    static STREAMERS: Mutex<Vec<(StreamerKey, Option<Arc<Mutex<ExpertStreamer>>>)>> =
        Mutex::new(Vec::new());
    let key = (
        device.location(),
        [
            stack_kind(&sources[0])?,
            stack_kind(&sources[1])?,
            stack_kind(&sources[2])?,
        ],
    );
    let mut streamers = STREAMERS.lock().unwrap();
    if let Some((_, streamer)) = streamers.iter().find(|(k, _)| *k == key) {
        return Ok(streamer.clone());
    }
    let (free, _) = device
        .as_hip_device()?
        .cuda_stream()
        .context()
        .mem_get_info()
        .map_err(candle_core::Error::wrap)?;
    let staging_bytes = STAGING_BYTES.min(free.saturating_sub(VRAM_RESERVE));
    let streamer =
        ExpertStreamer::new(sources, staging_bytes, device)?.map(|s| Arc::new(Mutex::new(s)));
    if streamer.is_none() {
        mistralrs_quant::log::once_log_warn(
            "Streamed MoE prefill off: no VRAM for a chunk of experts, they run on the CPU",
        );
    }
    streamers.push((key, streamer.clone()));
    Ok(streamer)
}

/// A long prefill of the RAM experts `cold` on the GPU of `xs` (`[batch, seq, hidden]`); None
/// when they cannot run there (types the kernels do not take, no VRAM for a chunk).
pub(super) fn forward(
    cold: &FastExpertsWeights,
    xs: &Tensor,
    topk_weights: &Tensor,
    topk_ids: &Tensor,
    config: MoEForwardConfig,
) -> Result<Option<Tensor>> {
    if !xs.device().is_hip() {
        return Ok(None);
    }
    let Some(sources) = served_sources(
        &cold.fused_gate_proj,
        &cold.fused_up_proj,
        &cold.fused_down_proj,
    ) else {
        return Ok(None);
    };
    let Some(streamer) = streamer_for(&sources, xs.device())? else {
        return Ok(None);
    };
    let ids: Vec<u32> = topk_ids.flatten_all()?.to_dtype(DType::U32)?.to_vec1()?;
    let weights: Vec<f32> = topk_weights
        .flatten_all()?
        .to_dtype(DType::F32)?
        .to_vec1()?;
    let (batch, seq, hidden) = xs.dims3()?;
    let ys = streamer.lock().unwrap().forward(
        &sources,
        &xs.reshape((batch * seq, hidden))?,
        &ids,
        &weights,
        config.act,
    )?;
    Ok(Some(ys.reshape((batch, seq, hidden))?))
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{
        cold, median_ms, on_cpu, on_gpu, on_resident, relative, resident, routed, sources,
        sources_of, Dims, Routed, QWEN3_30B_A3B,
    };
    use super::*;

    const LAYER: Dims = Dims {
        experts: 32,
        topk: 4,
        inter: 256,
        hidden: 256,
    };

    /// Routings of `tokens` tokens to `topk` distinct experts each: spread over every expert,
    /// three tokens in four on the same four experts, and a pseudo-random draw.
    fn routings(d: Dims, tokens: usize) -> Vec<(&'static str, Vec<u32>)> {
        let stride = d.experts / d.topk;
        let row =
            move |start: usize| (0..d.topk).map(move |j| ((start + j * stride) % d.experts) as u32);
        let spread = (0..tokens).flat_map(|t| row(13 * t)).collect();
        let skewed = (0..tokens)
            .flat_map(|t| row(if t % 4 == 0 { 7 * t } else { 0 }))
            .collect();
        let mut state = 0x2545_f491u32;
        let random = (0..tokens)
            .flat_map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                row((state >> 8) as usize)
            })
            .collect();
        vec![("spread", spread), ("skewed", skewed), ("random", random)]
    }

    fn streamed(
        streamer: &mut ExpertStreamer,
        stacks: &[Arc<QTensor>; 3],
        d: Dims,
        r: &Routed,
    ) -> Result<Tensor> {
        let ids: Vec<u32> = r.ids.flatten_all()?.to_vec1()?;
        let weights: Vec<f32> = r.weights.flatten_all()?.to_vec1()?;
        let tokens = ids.len() / d.topk;
        streamer
            .forward(
                stacks,
                &r.xs.reshape((tokens, d.hidden))?,
                &ids,
                &weights,
                Activation::Silu,
            )?
            .to_device(&Device::Cpu)
    }

    fn stacks_of(layer: &super::super::hot_cache::HotSources) -> [Arc<QTensor>; 3] {
        served_sources(&layer.gate, &layer.up, &layer.down).expect("the kernels run these types")
    }

    fn slot_bytes(stacks: &[Arc<QTensor>; 3]) -> Result<usize> {
        stacks.iter().map(|stack| expert_bytes(stack)).sum()
    }

    #[test]
    fn streamed_prefill_matches_the_resident_and_the_cpu_experts() -> Result<()> {
        let hip = Device::new_hip(0)?;
        let d = LAYER;
        // Two layers of different quantization mixes. Each runs in one pass with the whole layer
        // in VRAM, and five experts at a time, every batch then alternating both buffers.
        for dtypes in [
            [GgmlDType::Q4K; 3],
            [GgmlDType::Q4K, GgmlDType::Q4K, GgmlDType::Q6K],
        ] {
            let layer = sources_of(d, dtypes)?;
            let stacks = stacks_of(&layer);
            let slot = slot_bytes(&stacks)?;
            for (staging, capacity, buffers) in
                [(d.experts * slot, d.experts, 1), (10 * slot, 5, 2)]
            {
                let mut streamer =
                    ExpertStreamer::new(&stacks, staging, &hip)?.expect("experts fit");
                assert_eq!(streamer.capacity(), capacity);
                assert_eq!(streamer.buffers.len(), buffers);
                for tokens in [384, 512, 1024] {
                    for (routing, ids) in routings(d, tokens) {
                        let r = Routed::new(d, ids, &hip)?;
                        let ys = streamed(&mut streamer, &stacks, d, &r)?;
                        let gpu = relative(&ys, &on_gpu(d, &layer, &r)?)?;
                        let cpu = relative(&ys, &on_cpu(d, &cold(&layer), &r)?)?;
                        println!(
                            "{dtypes:?} {capacity} slots, M = {tokens}, {routing}: streamed vs \
                             GPU experts {gpu:e}, vs CPU {cpu:e}"
                        );
                        // The streamed experts run the resident experts' kernels on the same
                        // blocks; the CPU quantizes the activations to Q8_K instead of Q8_1.
                        assert!(gpu < 1e-4, "streamed vs GPU experts: {gpu}");
                        assert!(cpu < 0.05, "streamed vs CPU experts: {cpu}");
                    }
                }
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "reads the device-wide free VRAM: run it alone"]
    fn repeated_prefills_keep_their_vram() -> Result<()> {
        const SLACK: usize = 32 << 20;
        let hip = Device::new_hip(0)?;
        let d = LAYER;
        let layer = sources(d)?;
        let stacks = stacks_of(&layer);
        let slot = slot_bytes(&stacks)?;
        for staging in [8 << 20, 10 * slot] {
            let mut streamer = ExpertStreamer::new(&stacks, staging, &hip)?.expect("experts fit");
            let r = routed(d, 512, &hip)?;
            let free = |streamer: &mut ExpertStreamer| -> Result<usize> {
                for _ in 0..3 {
                    streamed(streamer, &stacks, d, &r)?;
                }
                hip.synchronize()?;
                let (free, _) = hip
                    .as_hip_device()?
                    .cuda_stream()
                    .context()
                    .mem_get_info()
                    .map_err(candle_core::Error::wrap)?;
                Ok(free)
            };
            let settled = free(&mut streamer)?;
            let after = free(&mut streamer)?;
            println!(
                "{} slots: free VRAM {settled} then {after} bytes",
                streamer.capacity()
            );
            assert!(
                settled.abs_diff(after) < SLACK,
                "VRAM moved by {} bytes over three prefills",
                settled.abs_diff(after)
            );
        }
        Ok(())
    }

    /// One MoE block of Qwen3-30B-A3B shapes: CPU experts, experts streamed in one pass (the
    /// default staging holds the layer) and through two 128 MiB chunk buffers, the same experts
    /// resident in VRAM (the floor), and the copies alone (host copy into pinned memory and DMA
    /// of every routed expert).
    #[test]
    #[ignore = "bench: about 1 GiB of RAM and 1.5 GiB of VRAM"]
    fn bench_streamed_prefill_at_qwen3_30b_shapes() -> Result<()> {
        const RUNS: usize = 5;
        let d = QWEN3_30B_A3B;
        let hip = Device::new_hip(0)?;
        let layer = sources(d)?;
        let stacks = stacks_of(&layer);
        let resident = resident(&layer, &hip)?;
        let whole = std::cell::RefCell::new(
            ExpertStreamer::new(&stacks, STAGING_BYTES, &hip)?.expect("the layer fits"),
        );
        assert_eq!(whole.borrow().buffers.len(), 1);
        let chunked = std::cell::RefCell::new(
            ExpertStreamer::new(&stacks, 256 << 20, &hip)?.expect("experts fit"),
        );
        let data = stacks
            .iter()
            .map(|stack| stack.data())
            .collect::<Result<Vec<_>>>()?;
        let tok_s = |tokens: usize, ms: f64| tokens as f64 / ms * 1e3;
        for tokens in [384, 512, 1024, 2048] {
            let r = routed(d, tokens, &hip)?;
            let cpu_ms = median_ms(RUNS, &|| on_cpu(d, &cold(&layer), &r)?.to_device(&hip))?;
            let whole_ms = median_ms(RUNS, &|| streamed(&mut whole.borrow_mut(), &stacks, d, &r))?;
            let chunked_ms = median_ms(RUNS, &|| {
                streamed(&mut chunked.borrow_mut(), &stacks, d, &r)
            })?;
            let resident_ms = median_ms(RUNS, &|| on_resident(d, &resident, &r))?;
            let mut active: Vec<u32> = r.ids.flatten_all()?.to_vec1()?;
            active.sort_unstable();
            active.dedup();
            let copy_ms = median_ms(RUNS, &|| {
                let mut whole = whole.borrow_mut();
                whole.upload(0, &active, &data)?;
                whole
                    .copy_stream
                    .synchronize()
                    .map_err(candle_core::Error::wrap)?;
                Tensor::zeros(1, DType::F32, &Device::Cpu)
            })?;
            println!(
                "M = {tokens}, top-{}, {} routed experts: CPU {cpu_ms:.1} ms ({:.0} tok/s), \
                 streamed in one pass {whole_ms:.1} ms ({:.0} tok/s), in chunks of {} \
                 {chunked_ms:.1} ms ({:.0} tok/s), resident {resident_ms:.1} ms ({:.0} tok/s), \
                 copies alone {copy_ms:.1} ms",
                d.topk,
                active.len(),
                tok_s(tokens, cpu_ms),
                tok_s(tokens, whole_ms),
                chunked.borrow().capacity(),
                tok_s(tokens, chunked_ms),
                tok_s(tokens, resident_ms),
            );
        }
        Ok(())
    }
}
