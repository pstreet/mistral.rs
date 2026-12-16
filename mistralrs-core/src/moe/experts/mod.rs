//! Unified MoE experts layer supporting multiple backends and weight formats.
//!
//! `MoEExperts` does NOT carry the gate (router); the caller computes routing. Three orthogonal
//! axes, each in one place: [`config`] (which backend to run), [`checkpoint`] (what's on disk ->
//! canonical ENK), and [`backends`] (materialize + forward). [`forward`] holds the per-call shapes.

mod backends;
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use backends::GROUPED_PREFILL_MIN_TOKENS;
mod checkpoint;
pub(crate) use checkpoint::{expert_stack_available, rebuild_expert_projection};
mod config;
mod forward;
#[cfg(any(feature = "cuda", feature = "rocm"))]
mod hot_cache;
#[cfg(feature = "rocm")]
mod slots;
#[cfg(feature = "rocm")]
mod streamed;
#[cfg(all(test, feature = "rocm"))]
mod test_support;

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{
    IsqType, LoraExpertExecution, LoraExpertProjectionNames, LoraExpertSiteHandle,
    LoraExpertSiteSpec, LoraSiteKey, QuantizedConfig, Shard, ShardedVarBuilder, SumAllReduce,
};
use std::sync::Arc;

use crate::layers::Activation;
use crate::phase_profile::{Phase, Timer};
use crate::utils::pinned_staging::PinnedStaging;

/// VRAM a hot cache leaves free when it is built: past the dedicated memory, WDDM (WSL2) spills
/// allocations to shared host memory instead of failing them. With 2 GiB, the buffers and the decode
/// graph allocated after the cache still took the RX 7600 XT to 15.1-15.2 of 16 GiB (Qwen4-35B-A3B).
#[cfg(any(feature = "cuda", feature = "rocm"))]
const HOT_CACHE_FREE_RESERVE_BYTES: usize = 5 << 29;

pub use config::{prelog_moe_backend, ExpertProj, ExpertProjNames, MoEExpertsConfig};
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use hot_cache::HOT_FORWARDS;
#[cfg(feature = "rocm")]
pub(crate) use hot_cache::{elastic_layers, ElasticLayer};

#[cfg(feature = "cutile")]
use backends::CutileExpertsWeights;
#[cfg(feature = "cuda")]
use backends::CutlassExpertsWeights;
use backends::{
    experts_are_prequantized, FastExpertsWeights, FusedExpertsWeights, StackedExpertWeights,
};
use checkpoint::ExpertCheckpoint;
use config::{BackendChoice, MoEExpertsBackend};
use forward::{MoEForward, MoEForwardConfig, MoEForwardShape};

/// MoE experts layer without the gate; the caller computes routing weights + topk indices.
pub struct MoEExperts {
    backend: MoEExpertsBackendImpl,
    lora_site: Option<Arc<LoraExpertSiteHandle>>,
    act: Activation,
    #[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
    num_experts: usize,
    num_experts_per_tok: usize,
    all_reduce: SumAllReduce,
    world_size: usize,
    // Expert-split placement; None when experts share the layer device
    expert_device: Option<Device>,
    expert_hot_bytes: Option<usize>,
    expert_inter: usize,
    expert_hidden: usize,
    // Hot-expert VRAM cache for split lanes, built lazily on the first forward
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    hot_cache: std::sync::OnceLock<Option<Arc<hot_cache::HotExpertCache>>>,
    // Host memory of the split lane's copies, reused by every step
    hop_staging: Arc<PinnedStaging>,
}

enum MoEExpertsBackendImpl {
    Fused(FusedExpertsWeights),
    #[cfg(feature = "cutile")]
    Cutile(CutileExpertsWeights),
    #[cfg(feature = "cuda")]
    Cutlass(CutlassExpertsWeights),
    Fast(FastExpertsWeights),
}

impl MoEExpertsBackendImpl {
    fn forward(&self, forward: &MoEForward, config: MoEForwardConfig) -> Result<Tensor> {
        match self {
            Self::Fused(w) => w.forward_impl(forward, config),
            #[cfg(feature = "cutile")]
            Self::Cutile(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutile")),
            #[cfg(feature = "cuda")]
            Self::Cutlass(w) => w
                .forward_impl(forward, config)
                .map_err(|err| err.context("moe experts cutlass")),
            Self::Fast(w) => w.forward_impl(forward, config),
        }
    }
}

// The gather-based forward requires `gather_forward` support from the quantized layer.
fn check_isq_gather_support() -> Result<()> {
    let Some(params) = mistralrs_quant::get_immediate_isq() else {
        return Ok(());
    };
    if let Some(ty) = params.ty {
        if matches!(
            ty,
            IsqType::HQQ4 | IsqType::HQQ8 | IsqType::F8E4M3 | IsqType::F8Q8
        ) {
            candle_core::bail!("ISQ type {ty} is not supported for MoE experts.");
        }
    }
    Ok(())
}

impl MoEExperts {
    /// Create MoEExperts for a standard model: experts live under `vb.pp("experts")`.
    pub fn new(
        cfg: &MoEExpertsConfig,
        vb: ShardedVarBuilder,
        layer_device: Device,
        comm: &Arc<mistralrs_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        let expert_device = cfg
            .expert_device
            .clone()
            .unwrap_or_else(|| layer_device.clone());
        let experts_vb = vb.pp("experts").set_device(expert_device.clone());
        if let Some(fast) = FastExpertsWeights::from_weight_source(cfg, &experts_vb, comm)? {
            let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, fast.sharded)?;
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Fast(fast),
                lora_site,
                cfg,
                comm,
                act,
            ));
        }
        check_isq_gather_support()?;
        let choice = BackendChoice::new(
            expert_device.clone(),
            experts_vb.dtype(),
            loading_isq,
            quantization_config,
            act,
        );
        // only the stacked backends need a readable checkpoint; Fast detects with a dummy fallback
        let backend_impl = match MoEExpertsBackend::resolve(&choice)? {
            MoEExpertsBackend::Fused => MoEExpertsBackendImpl::Fused(FusedExpertsWeights {
                w: StackedExpertWeights::from_checkpoint(&ExpertCheckpoint::new(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)?,
            }),
            #[cfg(feature = "cutile")]
            MoEExpertsBackend::Cutile => {
                MoEExpertsBackendImpl::Cutile(CutileExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            #[cfg(feature = "cuda")]
            MoEExpertsBackend::Cutlass => {
                MoEExpertsBackendImpl::Cutlass(CutlassExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            MoEExpertsBackend::Fast => {
                if experts_are_prequantized(quantization_config, &experts_vb) {
                    MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_prequantized(
                        cfg,
                        vb.set_device(expert_device.clone()),
                        quantization_config,
                    )?)
                } else {
                    MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_unquantized(
                        cfg,
                        experts_vb.clone(),
                        comm,
                    )?)
                }
            }
        };
        let lora_sharded = match &backend_impl {
            MoEExpertsBackendImpl::Fast(weights) => weights.sharded,
            _ => comm.world_size() > 1,
        };
        let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, lora_sharded)?;

        Ok(Self::from_backend(backend_impl, lora_site, cfg, comm, act))
    }

    /// Create MoEExperts from a VB already at the experts level (gemma4's flat `moe.*`, no
    /// `experts.*` sublevel).
    pub fn new_direct(
        cfg: &MoEExpertsConfig,
        experts_vb: ShardedVarBuilder,
        comm: &Arc<mistralrs_quant::Comm>,
        loading_isq: bool,
        quantization_config: &Option<QuantizedConfig>,
        act: Activation,
    ) -> Result<Self> {
        if let Some(fast) = FastExpertsWeights::from_weight_source(cfg, &experts_vb, comm)? {
            let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, fast.sharded)?;
            return Ok(Self::from_backend(
                MoEExpertsBackendImpl::Fast(fast),
                lora_site,
                cfg,
                comm,
                act,
            ));
        }
        check_isq_gather_support()?;
        let choice = BackendChoice::new(
            experts_vb.device().clone(),
            experts_vb.dtype(),
            loading_isq,
            quantization_config,
            act,
        );
        // only the stacked backends need a readable checkpoint; Fast detects with a dummy fallback
        let backend_impl = match MoEExpertsBackend::resolve(&choice)? {
            MoEExpertsBackend::Fused => MoEExpertsBackendImpl::Fused(FusedExpertsWeights {
                w: StackedExpertWeights::from_checkpoint(&ExpertCheckpoint::new(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)?,
            }),
            #[cfg(feature = "cutile")]
            MoEExpertsBackend::Cutile => {
                MoEExpertsBackendImpl::Cutile(CutileExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            #[cfg(feature = "cuda")]
            MoEExpertsBackend::Cutlass => {
                MoEExpertsBackendImpl::Cutlass(CutlassExpertsWeights::from_checkpoint(
                    &ExpertCheckpoint::new(cfg, experts_vb.clone(), comm)?,
                )?)
            }
            MoEExpertsBackend::Fast => {
                if experts_are_prequantized(quantization_config, &experts_vb) {
                    candle_core::bail!(
                        "Pre-quantized experts are not supported for flat expert trees."
                    );
                }
                MoEExpertsBackendImpl::Fast(FastExpertsWeights::load_unquantized(
                    cfg,
                    experts_vb.clone(),
                    comm,
                )?)
            }
        };
        let lora_sharded = match &backend_impl {
            MoEExpertsBackendImpl::Fast(weights) => weights.sharded,
            _ => comm.world_size() > 1,
        };
        let lora_site = Self::register_lora_site(cfg, &experts_vb, comm, lora_sharded)?;

        Ok(Self::from_backend(backend_impl, lora_site, cfg, comm, act))
    }

    fn from_backend(
        backend: MoEExpertsBackendImpl,
        lora_site: Option<Arc<LoraExpertSiteHandle>>,
        cfg: &MoEExpertsConfig,
        comm: &Arc<mistralrs_quant::Comm>,
        act: Activation,
    ) -> Self {
        if cfg.expert_device.is_some() {
            mistralrs_quant::log::once_log_info(
                "MoE expert-split: experts resident on CPU; router and shared experts stay on the GPU",
            );
        }
        Self {
            backend,
            lora_site,
            act,
            num_experts: cfg.num_experts,
            num_experts_per_tok: cfg.num_experts_per_tok,
            all_reduce: SumAllReduce::new(comm),
            world_size: comm.world_size(),
            expert_device: cfg.expert_device.clone(),
            expert_hot_bytes: cfg.expert_hot_bytes,
            expert_inter: cfg.moe_intermediate_size,
            expert_hidden: cfg.hidden_size,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            hot_cache: std::sync::OnceLock::new(),
            hop_staging: Arc::default(),
        }
    }

    fn register_lora_site(
        cfg: &MoEExpertsConfig,
        experts_vb: &ShardedVarBuilder,
        comm: &Arc<mistralrs_quant::Comm>,
        sharded: bool,
    ) -> Result<Option<Arc<LoraExpertSiteHandle>>> {
        let Some(registry) = experts_vb.lora_registry() else {
            return Ok(None);
        };
        let names = cfg.expert_proj_names;
        let (gate_up_output_shard, down_input_shard) = if sharded {
            (
                Shard::Simple {
                    dim: 0,
                    rank: comm.rank(),
                    world_size: comm.world_size(),
                },
                Shard::Simple {
                    dim: 1,
                    rank: comm.rank(),
                    world_size: comm.world_size(),
                },
            )
        } else {
            (Shard::default(), Shard::default())
        };
        let spec = LoraExpertSiteSpec::new(
            cfg.num_experts,
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            LoraExpertProjectionNames::new(names.gate, names.up, names.down),
            gate_up_output_shard,
            down_input_shard,
        )?;
        registry
            .register_expert(
                LoraSiteKey::new(experts_vb.prefix()),
                spec,
                experts_vb.dtype(),
                experts_vb.device().clone(),
            )
            .map(Some)
    }
    /// Forward pass through experts
    ///
    /// # Arguments
    /// * `xs` - Input tensor of shape [batch, seq_len, hidden_dim]
    /// * `topk_weights` - Top-k routing weights of shape [num_tokens, num_experts_per_tok]
    /// * `topk_ids` - Top-k expert indices of shape [num_tokens, num_experts_per_tok]
    ///
    /// # Returns
    /// Output tensor of shape [batch, seq_len, hidden_dim]
    pub fn forward(&self, xs: &Tensor, topk_weights: Tensor, topk_ids: &Tensor) -> Result<Tensor> {
        self.forward_overlapped(xs, topk_weights, topk_ids, || Ok(()))
            .map(|(ys, ())| ys)
    }

    /// `forward`, and `overlap`: device work that does not read the experts' output. A decode
    /// graph runs it with the hot experts while the host computes the CPU experts.
    pub fn forward_overlapped<T>(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
        overlap: impl FnOnce() -> Result<T>,
    ) -> Result<(Tensor, T)> {
        #[cfg(feature = "rocm")]
        if let Some(lane) = self.split_lane(xs) {
            let lane = Arc::new(lane);
            if !crate::pipeline::graph_segments::capture_open() {
                lane.staging.reserve_capture(xs.device())?;
            } else if let Some(prefetched) =
                SplitLane::prefetch(&lane, xs, &topk_weights, topk_ids)?
            {
                let hot = lane.hot_rows(xs, &topk_weights, topk_ids, &prefetched.served)?;
                let extra = overlap()?;
                let inputs: Vec<&Tensor> = prefetched.inputs.iter().collect();
                let cold = crate::pipeline::graph_segments::split_capture(
                    Arc::new(prefetched.hop),
                    &inputs,
                    xs.shape(),
                    xs.dtype(),
                )?
                .ok_or_else(|| candle_core::Error::msg("prefetched MoE hop lost its capture"))?;
                return Ok(((hot.reshape(xs.shape())? + cold)?, extra));
            }
        }
        let ys = self.forward_experts(xs, topk_weights, topk_ids)?;
        Ok((ys, overlap()?))
    }

    fn forward_experts(
        &self,
        xs: &Tensor,
        topk_weights: Tensor,
        topk_ids: &Tensor,
    ) -> Result<Tensor> {
        if let Some(lane) = self.split_lane(xs) {
            let lane = Arc::new(lane);
            // The hot experts run on the device ahead of the hop, so a decode graph captures them
            // and the hop only computes the pairs their mask leaves to the CPU.
            let hot = lane.device_hot(xs, &topk_weights, topk_ids)?;
            let mut inputs = vec![xs, &topk_weights, topk_ids];
            if let Some((_, served)) = &hot {
                inputs.push(served);
            }
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            let captured = crate::pipeline::graph_segments::split_capture(
                lane.clone(),
                &inputs,
                xs.shape(),
                xs.dtype(),
            )?;
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            let captured = None;
            let cold = match captured {
                Some(ys) => ys,
                None => {
                    let hop = Timer::host(Phase::Hop);
                    let served = hot.as_ref().map(|(_, served)| served);
                    let ys = lane.forward(xs, &topk_weights, topk_ids, served)?;
                    hop.stop()?;
                    ys
                }
            };
            return match hot {
                Some((ys, _)) => ys.reshape(xs.shape())? + cold,
                None => Ok(cold),
            };
        }
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        let original_device = xs.device().clone();
        // Expert-split lanes bridge each MoE block over to the experts' device; routing
        // (already computed by the caller) rides along as [num_tokens, top_k] tensors.
        let (xs, xs_flat, topk_weights, topk_ids) = match &self.expert_device {
            Some(dev) if !dev.same_device(&original_device) => {
                let xs = xs.to_device(dev)?;
                let xs_flat = xs.reshape(shape.flat())?;
                (
                    xs,
                    xs_flat,
                    topk_weights.to_device(dev)?,
                    topk_ids.to_device(dev)?,
                )
            }
            _ => {
                let xs_flat = xs.reshape(shape.flat())?;
                (xs.clone(), xs_flat, topk_weights, topk_ids.clone())
            }
        };
        let lora = self
            .lora_site
            .as_ref()
            .map(LoraExpertExecution::current)
            .transpose()?
            .flatten();
        let forward = MoEForward {
            xs: &xs,
            xs_flat: &xs_flat,
            topk_weights: &topk_weights,
            topk_ids: &topk_ids,
            original_dtype: xs.dtype(),
            shape,
            lora,
        };

        let config = self.forward_config();
        let mut ys = self
            .backend
            .forward(&forward, config)
            .map_err(|err| err.context("moe experts forward"))?;

        // Sharded experts produce partial sums; replicated ones are already complete.
        let sharded = match &self.backend {
            MoEExpertsBackendImpl::Fast(w) => w.sharded,
            _ => true,
        };
        if self.world_size > 1 && sharded {
            ys = self.all_reduce.sum_all_reduce(&ys)?;
        }

        if !ys.device().same_device(&original_device) {
            ys = ys.to_device(&original_device)?;
        }
        ys.reshape(forward.shape.output())
    }

    /// Whether a forward on `xs` sends the routed experts' work to another device (the CPU hop).
    pub fn hops_to_host(&self, xs: &Tensor) -> bool {
        self.expert_device
            .as_ref()
            .is_some_and(|dev| !dev.same_device(xs.device()))
    }

    fn forward_config(&self) -> MoEForwardConfig {
        MoEForwardConfig {
            num_experts: self.num_experts,
            num_experts_per_tok: self.num_experts_per_tok,
            act: self.act,
        }
    }

    /// The CPU hop of this block when its routed experts sit in RAM away from `xs`, with the
    /// Fast backend on one rank and no LoRA; None runs the generic bridge.
    fn split_lane(&self, xs: &Tensor) -> Option<SplitLane> {
        let expert_device = self.expert_device.as_ref()?;
        let MoEExpertsBackendImpl::Fast(cold) = &self.backend else {
            return None;
        };
        if !expert_device.is_cpu()
            || xs.device().is_cpu()
            || self.world_size > 1
            || self.lora_site.is_some()
        {
            return None;
        }
        Some(SplitLane {
            cold: cold.clone(),
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            hot: self
                .expert_hot_bytes
                .is_some()
                .then(|| self.hot_cache(xs))
                .flatten(),
            staging: self.hop_staging.clone(),
            config: self.forward_config(),
        })
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn hot_cache(&self, xs: &Tensor) -> Option<Arc<hot_cache::HotExpertCache>> {
        self.hot_cache
            .get_or_init(|| self.build_hot_cache(xs))
            .clone()
    }

    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn build_hot_cache(&self, xs: &Tensor) -> Option<Arc<hot_cache::HotExpertCache>> {
        let budget = self.expert_hot_bytes?;
        let gpu_role = {
            #[cfg(feature = "rocm")]
            {
                xs.device().is_cuda() || xs.device().is_hip()
            }
            #[cfg(not(feature = "rocm"))]
            {
                xs.device().is_cuda()
            }
        };
        if self.world_size > 1 || self.lora_site.is_some() || !gpu_role {
            return None;
        }
        let MoEExpertsBackendImpl::Fast(fast) = &self.backend else {
            return None;
        };
        // Every layer cuts its share from the VRAM free when the first cache was built: cut from
        // the VRAM left at their own build, the first layers took their whole share, the last none.
        // shortcut: process-wide, a second model in the same server cuts from the same snapshot.
        static FREE_AT_FIRST_BUILD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        let free = *FREE_AT_FIRST_BUILD.get_or_init(|| {
            crate::MemoryUsage
                .query(xs.device())
                .map_or(0, |usage| usage.available())
        });
        let layer_bytes =
            crate::moe::fair_hot_layer_bytes(budget, free, HOT_CACHE_FREE_RESERVE_BYTES);
        if layer_bytes < budget {
            mistralrs_quant::log::once_log_info(format!(
                "MoE expert hot cache capped by free VRAM: {} of {} MiB for each layer, {} MiB kept free",
                layer_bytes >> 20,
                budget >> 20,
                HOT_CACHE_FREE_RESERVE_BYTES >> 20
            ));
        }
        match hot_cache::HotExpertCache::new(
            hot_cache::HotCacheShape {
                layer_bytes,
                max_layer_bytes: budget,
                num_experts: self.num_experts,
                inter: self.expert_inter,
                hidden: self.expert_hidden,
            },
            xs.device(),
            hot_cache::HotSources {
                gate: fast.fused_gate_proj.clone(),
                up: fast.fused_up_proj.clone(),
                down: fast.fused_down_proj.clone(),
            },
        ) {
            Ok(Some(cache)) => Some(Arc::new(cache)),
            Ok(None) => {
                mistralrs_quant::log::once_log_info(
                    "MoE expert hot cache off: its budget holds no slot of these experts",
                );
                None
            }
            Err(err) => {
                tracing::error!("expert hot cache unavailable: {err}");
                None
            }
        }
    }
}

/// The CPU hop of a MoE block whose routed experts sit in RAM: the experts in the hot slots run
/// from VRAM, the others on the CPU. A decode graph capture keeps it as a host boundary.
struct SplitLane {
    cold: FastExpertsWeights,
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    hot: Option<Arc<hot_cache::HotExpertCache>>,
    staging: Arc<PinnedStaging>,
    config: MoEForwardConfig,
}

/// A hop whose inputs the decode graph copies down itself, ahead of the hot experts.
#[cfg(feature = "rocm")]
struct PrefetchedHop {
    lane: Arc<SplitLane>,
    down: crate::utils::pinned_staging::CapturedDownload,
    topk: usize,
    shape: MoEForwardShape,
}

/// What a prefetching capture keeps: the hot mask the rest of the graph reads, the tensors the
/// copies down read, and the hop to split the capture at.
#[cfg(feature = "rocm")]
struct Prefetched {
    served: Tensor,
    inputs: Vec<Tensor>,
    hop: PrefetchedHop,
}

#[cfg(feature = "rocm")]
impl crate::pipeline::graph_segments::HostBoundary for PrefetchedHop {
    fn run(&self, inputs: &[Tensor]) -> Result<Tensor> {
        let xs = &inputs[0];
        let output = Tensor::zeros(xs.shape(), xs.dtype(), xs.device())?;
        self.run_into(inputs, &output)?;
        Ok(output)
    }

    fn run_into(&self, _inputs: &[Tensor], output: &Tensor) -> Result<()> {
        let cache = self
            .lane
            .hot
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("prefetched hop without a hot cache"))?;
        let d2h = Timer::host(Phase::HopD2h);
        let down = self.lane.staging.captured(&self.down)?;
        let host = HostHop {
            ids: down[0].to_vec1()?,
            weights: down[1].to_vec1()?,
            xs: down[2].clone(),
            topk: self.topk,
        };
        let served: Vec<f32> = down[3].to_vec1()?;
        d2h.stop()?;
        self.lane
            .cold_from(cache, &host, &served, self.shape, output)
    }

    fn phase(&self) -> crate::phase_profile::Phase {
        crate::phase_profile::Phase::Hop
    }
}

/// The routing and the hidden states of a hop, read on the host.
struct HostHop {
    xs: Tensor,
    ids: Vec<u32>,
    weights: Vec<f32>,
    topk: usize,
}

impl HostHop {
    fn pick(&self, pairs: &[u32]) -> (Vec<u32>, Vec<f32>) {
        pairs
            .iter()
            .map(|&p| (self.ids[p as usize], self.weights[p as usize]))
            .unzip()
    }
}

impl SplitLane {
    /// Whether the whole block streams its RAM experts to the GPU (long prefills).
    fn streams(&self, shape: MoEForwardShape) -> bool {
        #[cfg(feature = "rocm")]
        return crate::moe::cpu_moe::gpu_prefill_min_tokens()
            .is_some_and(|min| shape.num_tokens >= min);
        #[cfg(not(feature = "rocm"))]
        {
            let _ = shape;
            false
        }
    }

    /// The hot experts' weighted sum and the mask of the pairs they served, run on the device for
    /// decode steps; None for prefills (the grouped MMQ path mishandles the masked pairs) and when
    /// the slots are not readable from the device.
    fn device_hot(
        &self,
        xs: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
    ) -> Result<Option<(Tensor, Tensor)>> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if let Some(cache) = &self.hot {
            let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
            let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
            if !shape.phase.is_prefill() {
                let xs_flat = xs.reshape(shape.flat())?;
                return cache.device_hot(&xs_flat, topk_ids, topk_weights, self.config.act);
            }
        }
        let _ = (xs, topk_weights, topk_ids);
        Ok(None)
    }

    /// The hot experts' rows for the pairs `mask` marks, on the device.
    #[cfg(feature = "rocm")]
    fn hot_rows(
        &self,
        xs: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
        mask: &Tensor,
    ) -> Result<Tensor> {
        let cache = self
            .hot
            .as_ref()
            .ok_or_else(|| candle_core::Error::msg("hot rows without a hot cache"))?;
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let xs_flat = xs.reshape((batch_size * seq_len, hidden_dim))?;
        cache.hot_rows(&xs_flat, topk_ids, topk_weights, mask, self.config.act)
    }

    /// In a segmented decode capture with quantized hot slots: records the copies of the hop's
    /// inputs down to the host ahead of the hot experts, so the host of a replay waits for those
    /// alone and the graph runs the hot experts meanwhile. None leaves the hop as it was.
    #[cfg(feature = "rocm")]
    fn prefetch(
        lane: &Arc<Self>,
        xs: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
    ) -> Result<Option<Prefetched>> {
        let Some(cache) = &lane.hot else {
            return Ok(None);
        };
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        if shape.phase.is_prefill() {
            return Ok(None);
        }
        let Some(served) = cache.hot_mask(topk_ids)? else {
            return Ok(None);
        };
        let xs_flat = xs.reshape(shape.flat())?.contiguous()?;
        let ids = topk_ids.flatten_all()?.to_dtype(DType::U32)?;
        let weights = topk_weights.flatten_all()?.to_dtype(DType::F32)?;
        let served_flat = served.flatten_all()?;
        let Some(down) =
            lane.staging
                .capture_download(&[&ids, &weights, &xs_flat, &served_flat])?
        else {
            return Ok(None);
        };
        Ok(Some(Prefetched {
            served,
            inputs: vec![xs.clone(), ids, weights, xs_flat, served_flat],
            hop: PrefetchedHop {
                lane: lane.clone(),
                down,
                topk: topk_ids.dim(1)?,
                shape,
            },
        }))
    }

    /// The block's output for the pairs `served` (the device-side hot mask) leaves to the CPU, or
    /// for every pair when None.
    fn forward(
        &self,
        xs: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
        served: Option<&Tensor>,
    ) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        #[cfg(feature = "rocm")]
        if served.is_none() && self.streams(shape) {
            if let Some(ys) =
                streamed::forward(&self.cold, xs, topk_weights, topk_ids, self.config)?
            {
                return Ok(ys);
            }
        }
        let xs_flat = xs.reshape(shape.flat())?.contiguous()?;
        let (host, served) = self.download(&xs_flat, topk_weights, topk_ids, served)?;
        let hot_launch = Timer::host(Phase::HopHot);
        // None leaves every pair to the CPU.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let (hot, cold) = match (&self.hot, served) {
            (Some(cache), Some(served)) => (None, Some(Self::served_cold(cache, &host, &served))),
            (Some(cache), None) => {
                let (rows, cold) = cache.launch_hot(hot_cache::HotStep {
                    xs_flat: &xs_flat,
                    staging: &self.staging,
                    ids: &host.ids,
                    weights: &host.weights,
                    topk: host.topk,
                    prefill: shape.phase.is_prefill(),
                    act: self.config.act,
                })?;
                (rows, Some(cold))
            }
            (None, _) => (None, None),
        };
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let (hot, cold): (Option<(Tensor, Tensor)>, Option<Vec<u32>>) = {
            let _ = served;
            (None, None)
        };
        hot_launch.stop()?;
        let cpu = Timer::host(Phase::HopCpu);
        let cold = match cold {
            Some(pairs) if pairs.is_empty() => None,
            pairs => Some(self.cold_rows(&host, pairs.as_deref(), shape)?),
        };
        cpu.stop()?;
        crate::phase_profile::drain(Phase::HopHotWait, xs.device())?;
        let h2d = Timer::host(Phase::HopH2d);
        let cold = cold
            .map(|rows| self.staging.upload(&rows, xs.device()))
            .transpose()?;
        let ys = match (hot, cold) {
            (Some((idx, rows)), Some(cold)) => cold.index_add(&idx, &rows, 0)?,
            (Some((idx, rows)), None) => {
                Tensor::zeros((shape.num_tokens, hidden_dim), xs.dtype(), xs.device())?
                    .index_add(&idx, &rows, 0)?
            }
            (None, Some(cold)) => cold,
            // The device served every pair.
            (None, None) => Tensor::zeros((shape.num_tokens, hidden_dim), xs.dtype(), xs.device())?,
        };
        h2d.stop()?;
        crate::phase_profile::drain(Phase::HopH2d, xs.device())?;
        ys.reshape(shape.output())
    }

    /// The routing and the hidden states, and the device-side hot mask when given, read on the
    /// host in one synchronized batch.
    fn download(
        &self,
        xs_flat: &Tensor,
        topk_weights: &Tensor,
        topk_ids: &Tensor,
        served: Option<&Tensor>,
    ) -> Result<(HostHop, Option<Vec<f32>>)> {
        let d2h = Timer::host(Phase::HopD2h);
        let ids = topk_ids.flatten_all()?.to_dtype(DType::U32)?;
        let weights = topk_weights.flatten_all()?.to_dtype(DType::F32)?;
        let served = served.map(Tensor::flatten_all).transpose()?;
        let mut parts = vec![&ids, &weights, xs_flat];
        parts.extend(served.as_ref());
        let down = self.staging.download(&parts)?;
        let host = HostHop {
            ids: down[0].to_vec1()?,
            weights: down[1].to_vec1()?,
            xs: down[2].clone(),
            topk: topk_ids.dim(1)?,
        };
        let served = down.get(3).map(Tensor::to_vec1).transpose()?;
        d2h.stop()?;
        Ok((host, served))
    }

    /// The pairs the device-side hot mask `served` leaves to the CPU; hands the step's routing to
    /// the cache.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn served_cold(cache: &hot_cache::HotExpertCache, host: &HostHop, served: &[f32]) -> Vec<u32> {
        let cold: Vec<u32> = (0..served.len() as u32)
            .filter(|&pair| served[pair as usize] == 0.0)
            .collect();
        crate::moe::cpu_moe::record_hot_cache_pairs(served.len() - cold.len(), served.len());
        cache.route(host.ids.clone());
        cold
    }

    /// The hop of a decode graph whose hot experts ran in the graph: the CPU experts' rows of the
    /// pairs `served` leaves over go straight up into `output`, the next graph's input.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn cold_into(
        &self,
        cache: &hot_cache::HotExpertCache,
        inputs: [&Tensor; 4],
        output: &Tensor,
    ) -> Result<()> {
        let [xs, topk_weights, topk_ids, served] = inputs;
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        let xs_flat = xs.reshape(shape.flat())?.contiguous()?;
        let (host, served) = self.download(&xs_flat, topk_weights, topk_ids, Some(served))?;
        self.cold_from(cache, &host, &served.unwrap_or_default(), shape, output)
    }

    /// The CPU experts' rows of the pairs the hot mask `served` leaves over, copied up into
    /// `output`.
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    fn cold_from(
        &self,
        cache: &hot_cache::HotExpertCache,
        host: &HostHop,
        served: &[f32],
        shape: MoEForwardShape,
        output: &Tensor,
    ) -> Result<()> {
        let hot_launch = Timer::host(Phase::HopHot);
        let pairs = Self::served_cold(cache, host, served);
        hot_launch.stop()?;
        let cpu = Timer::host(Phase::HopCpu);
        let rows = if pairs.is_empty() {
            Tensor::zeros(output.shape(), output.dtype(), &Device::Cpu)?
        } else {
            self.cold_rows(host, Some(&pairs), shape)?
                .to_dtype(output.dtype())?
        };
        cpu.stop()?;
        let h2d = Timer::host(Phase::HopH2d);
        self.staging.upload_into(&rows, output)?;
        h2d.stop()
    }

    /// The CPU experts' output of `pairs` (every pair when None) summed per token, as
    /// `[tokens, hidden]` in the dtype of xs.
    fn cold_rows(
        &self,
        host: &HostHop,
        pairs: Option<&[u32]>,
        shape: MoEForwardShape,
    ) -> Result<Tensor> {
        let tokens = shape.num_tokens;
        // Token-major whenever each token keeps the same number of CPU experts: one activation
        // row per token, its experts summed by the backend.
        let (ids, weights, k) = match pairs {
            None => (host.ids.clone(), host.weights.clone(), host.topk),
            Some(pairs) if tokens == 1 => {
                let (ids, weights) = host.pick(pairs);
                (ids, weights, pairs.len())
            }
            Some(pairs) => return self.cold_pair_rows(host, pairs, shape),
        };
        let ids = Tensor::from_vec(ids, (tokens, k), &Device::Cpu)?;
        let weights = Tensor::from_vec(weights, (tokens, k), &Device::Cpu)?;
        self.run_cold(&host.xs, &ids, &weights)
    }

    /// The CPU experts' output when the hot pairs leave the tokens of a prefill different counts
    /// of CPU experts: one row per pair, summed back per token in F32.
    fn cold_pair_rows(
        &self,
        host: &HostHop,
        pairs: &[u32],
        shape: MoEForwardShape,
    ) -> Result<Tensor> {
        let n = pairs.len();
        let tokens: Vec<u32> = pairs.iter().map(|&p| p / host.topk as u32).collect();
        let tokens = Tensor::from_vec(tokens, n, &Device::Cpu)?;
        let (ids, weights) = host.pick(pairs);
        let rows = self.run_cold(
            &host.xs.index_select(&tokens, 0)?,
            &Tensor::from_vec(ids, (n, 1), &Device::Cpu)?,
            &Tensor::from_vec(weights, (n, 1), &Device::Cpu)?,
        )?;
        Tensor::zeros(
            (shape.num_tokens, shape.hidden_dim),
            DType::F32,
            &Device::Cpu,
        )?
        .index_add(&tokens, &rows.to_dtype(DType::F32)?, 0)?
        .to_dtype(host.xs.dtype())
    }

    /// `xs` `[rows, hidden]` through the CPU experts `ids` `[rows, k]`, weighted and summed per row.
    fn run_cold(&self, xs: &Tensor, ids: &Tensor, weights: &Tensor) -> Result<Tensor> {
        let (rows, k) = ids.dims2()?;
        let hidden = xs.dim(1)?;
        let shape = MoEForwardShape::new(rows, 1, hidden);
        let xs3 = xs.reshape(shape.output())?;
        let forward = MoEForward {
            xs: &xs3,
            xs_flat: xs,
            topk_weights: weights,
            topk_ids: ids,
            original_dtype: xs.dtype(),
            shape,
            lora: None,
        };
        let config = MoEForwardConfig {
            num_experts_per_tok: k,
            ..self.config
        };
        self.cold
            .forward_impl(&forward, config)
            .map_err(|err| err.context("moe experts forward"))?
            .reshape((rows, hidden))
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl crate::pipeline::graph_segments::HostBoundary for SplitLane {
    fn run(&self, inputs: &[Tensor]) -> Result<Tensor> {
        match inputs {
            [xs, topk_weights, topk_ids] => self.forward(xs, topk_weights, topk_ids, None),
            [xs, topk_weights, topk_ids, served] => {
                self.forward(xs, topk_weights, topk_ids, Some(served))
            }
            _ => candle_core::bail!(
                "a MoE host boundary takes xs, topk weights and ids, and the served mask"
            ),
        }
    }

    fn run_into(&self, inputs: &[Tensor], output: &Tensor) -> Result<()> {
        match (&self.hot, inputs) {
            (Some(cache), [xs, topk_weights, topk_ids, served]) => {
                self.cold_into(cache, [xs, topk_weights, topk_ids, served], output)
            }
            _ => crate::pipeline::graph_segments::write_output(&self.run(inputs)?, output),
        }
    }

    fn phase(&self) -> crate::phase_profile::Phase {
        crate::phase_profile::Phase::Hop
    }
}
