mod cpu_moe;
pub(crate) mod elastic;
mod experts;

use mistralrs_quant::Shard;

#[cfg(all(test, feature = "rocm"))]
pub(crate) use cpu_moe::set_gpu_prefill_min_tokens;
pub(crate) use cpu_moe::{
    auto_allowed as cpu_moe_auto_allowed, expert_device_for, expert_hot_bytes,
    fair_hot_layer_bytes, min_layers_to_fit as min_cpu_moe_layers_to_fit,
    offloaded_bytes as cpu_moe_offloaded_bytes, placed as cpu_moe_placed, take_hot_cache_hitrate,
};
pub use cpu_moe::{
    cpu_moe_layers, set_cpu_moe_layers, set_expert_hot_cache_bytes,
    ALL_LAYERS as CPU_MOE_ALL_LAYERS,
};
pub use elastic::set_elastic_hot_cache;

#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) use experts::GROUPED_PREFILL_MIN_TOKENS;
#[cfg(all(test, any(feature = "cuda", feature = "rocm")))]
pub(crate) use experts::HOT_FORWARDS as HOT_EXPERT_FORWARDS;
pub(crate) use experts::{expert_stack_available, rebuild_expert_projection};
pub use experts::{prelog_moe_backend, ExpertProj, ExpertProjNames, MoEExperts, MoEExpertsConfig};

pub fn shard(dim: usize, rank: usize, world_size: usize) -> Shard {
    Shard::Simple {
        dim,
        rank,
        world_size,
    }
}
