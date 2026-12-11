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

use candle_core::{Device, Result, Tensor};
use mistralrs_quant::{
    IsqType, LoraExpertExecution, LoraExpertProjectionNames, LoraExpertSiteHandle,
    LoraExpertSiteSpec, LoraSiteKey, QuantizedConfig, Shard, ShardedVarBuilder, SumAllReduce,
};
use std::sync::Arc;

use crate::layers::Activation;

/// VRAM a hot cache leaves free when it is built: past the dedicated memory, WDDM (WSL2) spills
/// allocations to shared host memory instead of failing them. With 2 GiB, the buffers and the decode
/// graph allocated after the cache still took the RX 7600 XT to 15.1-15.2 of 16 GiB (Qwen4-35B-A3B).
#[cfg(any(feature = "cuda", feature = "rocm"))]
const HOT_CACHE_FREE_RESERVE_BYTES: usize = 5 << 29;

pub use config::{prelog_moe_backend, ExpertProj, ExpertProjNames, MoEExpertsConfig};
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use hot_cache::HOT_FORWARDS;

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
        if let Some(lane) = self.split_lane(xs) {
            let lane = Arc::new(lane);
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            if let Some(ys) = crate::pipeline::graph_segments::split_capture(
                lane.clone(),
                &[xs, &topk_weights, topk_ids],
                xs.shape(),
                xs.dtype(),
            )? {
                return Ok(ys);
            }
            return lane.forward(xs, &topk_weights, topk_ids);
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
        if expert_device.same_device(xs.device()) || self.world_size > 1 || self.lora_site.is_some()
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
            expert_device: expert_device.clone(),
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
        let free = crate::MemoryUsage
            .query(xs.device())
            .map_or(0, |usage| usage.available());
        let layer_bytes = budget.min(free.saturating_sub(HOT_CACHE_FREE_RESERVE_BYTES));
        if layer_bytes < budget {
            mistralrs_quant::log::once_log_info(format!(
                "MoE expert hot cache capped by free VRAM: {} of {} MiB for a layer, {} MiB kept free",
                layer_bytes >> 20,
                budget >> 20,
                HOT_CACHE_FREE_RESERVE_BYTES >> 20
            ));
        }
        match hot_cache::HotExpertCache::new(
            hot_cache::HotCacheShape {
                layer_bytes,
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
    expert_device: Device,
    config: MoEForwardConfig,
}

impl SplitLane {
    fn forward(&self, xs: &Tensor, topk_weights: &Tensor, topk_ids: &Tensor) -> Result<Tensor> {
        let (batch_size, seq_len, hidden_dim) = xs.dims3()?;
        let shape = MoEForwardShape::new(batch_size, seq_len, hidden_dim);
        #[cfg(feature = "rocm")]
        if crate::moe::cpu_moe::gpu_prefill_min_tokens().is_some_and(|min| shape.num_tokens >= min)
        {
            if let Some(ys) =
                streamed::forward(&self.cold, xs, topk_weights, topk_ids, self.config)?
            {
                return Ok(ys);
            }
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if let Some(hot) = &self.hot {
            let xs_flat = xs.reshape(shape.flat())?;
            if let Some(ys) = hot.try_forward_split(hot_cache::HotForward {
                xs,
                xs_flat: &xs_flat,
                topk_weights,
                topk_ids,
                cold: &self.cold,
                config: self.config,
                shape,
            })? {
                return ys.reshape(shape.output());
            }
        }
        let host_xs = xs.to_device(&self.expert_device)?;
        let host_flat = host_xs.reshape(shape.flat())?;
        let forward = MoEForward {
            xs: &host_xs,
            xs_flat: &host_flat,
            topk_weights: &topk_weights.to_device(&self.expert_device)?,
            topk_ids: &topk_ids.to_device(&self.expert_device)?,
            original_dtype: xs.dtype(),
            shape,
            lora: None,
        };
        self.cold
            .forward_impl(&forward, self.config)
            .map_err(|err| err.context("moe experts forward"))?
            .to_device(xs.device())?
            .reshape(shape.output())
    }
}

#[cfg(any(feature = "cuda", feature = "rocm"))]
impl crate::pipeline::graph_segments::HostBoundary for SplitLane {
    fn run(&self, inputs: &[Tensor]) -> Result<Tensor> {
        let [xs, topk_weights, topk_ids] = inputs else {
            candle_core::bail!("a MoE host boundary takes xs, topk weights and topk ids");
        };
        self.forward(xs, topk_weights, topk_ids)
    }
}
