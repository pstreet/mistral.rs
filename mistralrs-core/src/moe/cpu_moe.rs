//! `--cpu-moe` / `--n-cpu-moe N` (`MISTRALRS_CPU_MOE=1`, `MISTRALRS_N_CPU_MOE=N`): the routed
//! experts of the last N layers stay in RAM. Attention, norms, the router and shared experts keep
//! the layer's device; `MoEExperts::forward` sends the hidden states and the top-k routing to the
//! CPU, runs only the selected experts there, and brings the `[batch, seq, hidden]` output back.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use candle_core::Device;

/// `set_cpu_moe_layers` value that offloads every layer.
pub const ALL_LAYERS: usize = usize::MAX;

// Stores layers + 1 so that 0 means "not set, read the environment".
static LAYERS: AtomicUsize = AtomicUsize::new(0);
// Stores bytes + 1, as LAYERS.
static HOT_CACHE_BYTES: AtomicUsize = AtomicUsize::new(0);
// Layers that share the hot-cache budget, set with their share.
static HOT_CACHE_LAYERS: AtomicUsize = AtomicUsize::new(1);
static PLACED: AtomicBool = AtomicBool::new(false);
// Routed pairs of the hot-cached layers in the low 32 bits, those served from slots in the high 32 bits.
static HOT_CACHE_PAIRS: AtomicU64 = AtomicU64::new(0);
// Stores tokens + 1, as LAYERS.
#[cfg(feature = "rocm")]
static GPU_PREFILL_TOKENS: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "rocm")]
const GPU_PREFILL_MIN_TOKENS_ENV: &str = "MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS";
/// Below this many tokens a batch reads fewer experts' bytes on the CPU than the GPU copy costs.
#[cfg(feature = "rocm")]
const GPU_PREFILL_MIN_TOKENS: usize = 384;

/// Batches of at least this many tokens run the experts kept in RAM on the GPU, streamed in
/// (`MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS`, 384 by default, 0 keeps every batch on the CPU).
#[cfg(feature = "rocm")]
pub(crate) fn gpu_prefill_min_tokens() -> Option<usize> {
    let tokens = match GPU_PREFILL_TOKENS.load(Ordering::Relaxed) {
        0 => std::env::var(GPU_PREFILL_MIN_TOKENS_ENV)
            .ok()
            .and_then(|tokens| tokens.trim().parse().ok())
            .unwrap_or(GPU_PREFILL_MIN_TOKENS),
        stored => stored - 1,
    };
    (tokens > 0).then_some(tokens)
}

/// Overrides `MISTRALRS_MOE_GPU_PREFILL_MIN_TOKENS`.
#[cfg(all(test, feature = "rocm"))]
pub(crate) fn set_gpu_prefill_min_tokens(tokens: usize) {
    GPU_PREFILL_TOKENS.store(tokens.saturating_add(1), Ordering::Relaxed);
}

/// Routed experts of the last `layers` layers go to RAM (0 keeps them all on the GPU,
/// [`ALL_LAYERS`] offloads every layer). Overrides the environment.
pub fn set_cpu_moe_layers(layers: usize) {
    LAYERS.store(layers.saturating_add(1), Ordering::Relaxed);
}

/// How many trailing layers keep their routed experts in RAM.
pub fn cpu_moe_layers() -> usize {
    configured().unwrap_or(0)
}

/// The automatic device mapper may pick N itself unless the flag or the environment did.
pub(crate) fn auto_allowed() -> bool {
    configured().is_none()
}

fn configured() -> Option<usize> {
    match LAYERS.load(Ordering::Relaxed) {
        0 => from_env(
            std::env::var("MISTRALRS_CPU_MOE").ok().as_deref(),
            std::env::var("MISTRALRS_N_CPU_MOE").ok().as_deref(),
        ),
        stored => Some(stored - 1),
    }
}

fn from_env(cpu_moe: Option<&str>, n_cpu_moe: Option<&str>) -> Option<usize> {
    if cpu_moe == Some("1") {
        return Some(ALL_LAYERS);
    }
    match n_cpu_moe.and_then(|n| n.trim().parse().ok()) {
        Some(n) => Some(n),
        None => (cpu_moe == Some("0")).then_some(0),
    }
}

/// Device of the routed experts of `layer_idx`: the CPU for the last N layers of an accelerator
/// model, None (the layer's device) otherwise.
pub(crate) fn expert_device_for(
    layer_idx: usize,
    num_layers: usize,
    layer_device: &Device,
) -> Option<Device> {
    if layer_device.is_cpu() || layer_idx < num_layers.saturating_sub(cpu_moe_layers()) {
        return None;
    }
    PLACED.store(true, Ordering::Relaxed);
    Some(Device::Cpu)
}

/// Whether a model of this process put routed experts in RAM. A decode graph cannot capture the
/// CPU hop, so graphs stay off for the process.
// shortcut: process-wide, so a second model in the same server also decodes eagerly; track it per
// pipeline if multi-model serving with --n-cpu-moe ever matters.
pub(crate) fn placed() -> bool {
    PLACED.load(Ordering::Relaxed)
}

/// VRAM for the hot-expert cache of the layers whose routed experts are in RAM
/// (`--moe-hot-cache-mb`, `MISTRALRS_MOE_HOT_CACHE_MB`): the experts routed most often get a
/// copy there (their GGUF blocks as they are, or BF16 for the types without a quantized GPU MoE
/// kernel) and run on the GPU, the others on the CPU. 0 turns it off. Overrides the environment.
pub fn set_expert_hot_cache_bytes(bytes: usize) {
    HOT_CACHE_BYTES.store(bytes.saturating_add(1), Ordering::Relaxed);
}

/// Counts `routed` expert pairs of a hot-cached layer, `hits` of them served from its VRAM slots.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn record_hot_cache_pairs(hits: usize, routed: usize) {
    HOT_CACHE_PAIRS.fetch_add(((hits as u64) << 32) | routed as u64, Ordering::Relaxed);
}

/// Share of the routed pairs of the hot-cached layers served from VRAM since the last call; None
/// when no such layer ran.
pub(crate) fn take_hot_cache_hitrate() -> Option<f64> {
    let pairs = HOT_CACHE_PAIRS.swap(0, Ordering::Relaxed);
    let (hits, routed) = (pairs >> 32, pairs & u64::from(u32::MAX));
    (routed > 0).then(|| hits as f64 / routed as f64)
}

fn hot_cache_bytes() -> usize {
    match HOT_CACHE_BYTES.load(Ordering::Relaxed) {
        0 => std::env::var("MISTRALRS_MOE_HOT_CACHE_MB")
            .ok()
            .and_then(|mb| mb.trim().parse::<usize>().ok())
            .map_or(0, |mb| mb << 20),
        stored => stored - 1,
    }
}

/// Hot-cache VRAM of a MoE layer whose routed experts sit on `expert_device`: the cache budget
/// split over the layers with experts in RAM. None when the experts share the layer's device or
/// the budget is off.
pub(crate) fn expert_hot_bytes(expert_device: Option<&Device>, num_layers: usize) -> Option<usize> {
    expert_device.filter(|d| d.is_cpu())?;
    let layers = cpu_moe_layers().min(num_layers).max(1);
    HOT_CACHE_LAYERS.store(layers, Ordering::Relaxed);
    let bytes = hot_cache_bytes() / layers;
    (bytes > 0).then_some(bytes)
}

/// Hot-cache VRAM of each layer sharing the budget: its configured share, cut so that every one
/// of them fits in `free` bytes minus `reserve`.
pub(crate) fn fair_hot_layer_bytes(layer_bytes: usize, free: usize, reserve: usize) -> usize {
    let layers = HOT_CACHE_LAYERS.load(Ordering::Relaxed).max(1);
    fair_share(layer_bytes, layers, free, reserve)
}

fn fair_share(layer_bytes: usize, layers: usize, free: usize, reserve: usize) -> usize {
    layer_bytes.min(free.saturating_sub(reserve) / layers)
}

/// Slots that `layer_bytes` of VRAM hold when one expert's gate, up and down take `slot_bytes`.
pub(crate) fn hot_slots(
    layer_bytes: usize,
    slot_bytes: usize,
    num_experts: usize,
) -> Option<usize> {
    let slots = (layer_bytes / slot_bytes.max(1)).min(num_experts);
    (slots > 0).then_some(slots)
}

/// Bytes of routed experts that `layers` trailing layers move to RAM.
pub(crate) fn offloaded_bytes(expert_bytes_per_layer: &[usize], layers: usize) -> usize {
    let skip = expert_bytes_per_layer.len().saturating_sub(layers);
    expert_bytes_per_layer[skip..].iter().sum()
}

/// Fewest trailing layers whose routed experts must leave the GPU so that `required` bytes drop
/// to `cap`; None when even every layer is not enough.
pub(crate) fn min_layers_to_fit(
    expert_bytes_per_layer: &[usize],
    required: usize,
    cap: usize,
) -> Option<usize> {
    (1..=expert_bytes_per_layer.len()).find(|&layers| {
        required.saturating_sub(offloaded_bytes(expert_bytes_per_layer, layers)) <= cap
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_environment_picks_all_layers_or_a_count() {
        assert_eq!(from_env(None, None), None);
        assert_eq!(from_env(Some("1"), Some("3")), Some(ALL_LAYERS));
        assert_eq!(from_env(Some("0"), Some("3")), Some(3));
        assert_eq!(from_env(Some("0"), None), Some(0));
        assert_eq!(from_env(None, Some("x")), None);
    }

    #[test]
    fn the_hot_cache_budget_holds_whole_slots() {
        // Qwen3-30B-A3B: a BF16 slot is 6 * 768 * 2048 bytes (9 MiB), a Q4_K one 3 * 884736.
        let bf16 = 6 * 768 * 2048;
        let q4k = 3 * 768 * 2048 / 256 * 144;
        assert_eq!(hot_slots(0, bf16, 128), None);
        assert_eq!(hot_slots(bf16 - 1, bf16, 128), None);
        assert_eq!(hot_slots(4 * bf16, bf16, 128), Some(4));
        assert_eq!(hot_slots(4 * bf16, q4k, 128), Some(14));
        assert_eq!(hot_slots(usize::MAX / 2, q4k, 128), Some(128));
    }

    #[test]
    fn the_free_vram_is_split_evenly_over_the_cached_layers() {
        let mib = 1 << 20;
        // 26 layers asking 116 MiB each with 2 GiB free past the reserve get 78 MiB each.
        assert_eq!(
            fair_share(116 * mib, 26, 4608 * mib, 2560 * mib),
            2048 * mib / 26
        );
        assert_eq!(fair_share(116 * mib, 26, 8 << 30, 2560 * mib), 116 * mib);
        assert_eq!(fair_share(116 * mib, 26, 2048 * mib, 2560 * mib), 0);
    }

    #[test]
    fn the_fewest_trailing_layers_are_offloaded() {
        let experts = [10, 10, 20, 30];
        assert_eq!(offloaded_bytes(&experts, 1), 30);
        assert_eq!(offloaded_bytes(&experts, ALL_LAYERS), 70);
        assert_eq!(min_layers_to_fit(&experts, 100, 100), Some(1));
        assert_eq!(min_layers_to_fit(&experts, 100, 70), Some(1));
        assert_eq!(min_layers_to_fit(&experts, 100, 60), Some(2));
        assert_eq!(min_layers_to_fit(&experts, 100, 30), Some(4));
        assert_eq!(min_layers_to_fit(&experts, 100, 29), None);
    }
}
