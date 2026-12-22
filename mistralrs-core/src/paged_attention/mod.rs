/// This is the lower-level manager of the cache. It manages swapping and copying the blocks and
/// actually allocates the KV cache for the CPU and GPU. It is used by the LLMEngine to execute
/// operations issued by the scheduler.
pub(crate) mod attention_backend;
/// Content-addressable block hashing for prefix caching (vLLM v1 approach).
pub mod block_hash;
/// Flat block pool with LRU free list for KV cache block management (vLLM v1 approach).
pub mod block_pool;
mod block_scales;
pub(crate) mod block_table_rows;
mod cache_engine;
mod config;
/// Encoder output cache for multimodal models (vision/audio encoder outputs).
pub mod encoder_cache;
/// KV Cache Manager: high-level block allocation, prefix cache lookups, per-request tracking.
pub mod kv_cache_manager;
mod layers;
pub(crate) mod mm_prefix;
pub(crate) mod plan;
mod scales;
mod scheduler;
#[cfg(any(
    test,
    all(feature = "cuda", feature = "flash-attn", target_family = "unix")
))]
pub(crate) mod windowed_pool;
pub const _PAD_SLOT_ID: i64 = -1;

pub use attention_backend::AttentionBackendKind;
pub use cache_engine::{CacheConfig, CacheEngine, PagedCacheType};
use candle_core::{DType, Device};
pub use config::{
    DeviceGatedConfig, HybridPagedKvCacheConfig, KvCacheLayout, KvCacheTopology,
    KvQuantGatedConfig, ModelConfigLike, ModelConfigMetadata, PrefixPrefillAttentionFeatures,
};
pub use kv_cache_manager::KVCacheManager;
pub use layers::PagedAttention;
pub use scales::{load_fp8_attention_scales, Fp8AttentionScales};
pub use scheduler::{
    PagedAttentionScheduler, PagedAttentionSchedulerConfig, PagedAttentionSchedulerOutput,
};

use crate::MemoryUsage;
use tracing::info;

pub const DEFAULT_PAGED_ATTENTION_BLOCK_SIZE: usize = 32;
const GPU_RESERVE_FRACTION: f64 = 0.02;
const GPU_MIN_RESERVE_BYTES: usize = 512 * 1024 * 1024;
/// Under WSL2 the GPU also drives the Windows desktop (through /dev/dxg), whose
/// VRAM use keeps moving after the model loads.
const WSL_GPU_MIN_RESERVE_BYTES: usize = 1536 * 1024 * 1024;

fn gpu_min_reserve_bytes() -> usize {
    static SHARED_WITH_WSL_DESKTOP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *SHARED_WITH_WSL_DESKTOP.get_or_init(|| std::path::Path::new("/dev/dxg").exists()) {
        WSL_GPU_MIN_RESERVE_BYTES
    } else {
        GPU_MIN_RESERVE_BYTES
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn device_memory_cap(available_bytes: usize, device: &Device) -> usize {
    // Unified memory already left its system margin in `MemoryUsage`
    if device.is_cpu() || crate::utils::normal::is_integrated_gpu(device) {
        available_bytes
    } else {
        let fractional_reserve = (available_bytes as f64 * GPU_RESERVE_FRACTION) as usize;
        let reserve = fractional_reserve
            .max(gpu_min_reserve_bytes())
            .min(available_bytes);
        available_bytes.saturating_sub(reserve)
    }
}

pub(crate) fn block_aligned_sliding_window_start(
    full_len: usize,
    query_len: usize,
    window: usize,
    block_size: usize,
) -> usize {
    let retained_len = window
        .saturating_sub(1)
        .saturating_add(query_len)
        .min(full_len);
    ((full_len - retained_len) / block_size) * block_size
}

#[cfg(test)]
mod tests {
    use super::{
        block_aligned_sliding_window_start, fit_post_load_cache_budget, split_model_pool,
        utilization_kv_budget_mb, MemoryGpuConfig, PagedAttentionConfig, PagedCacheType,
        UTILIZATION_RUNTIME_RESERVE_PERCENT,
    };

    #[test]
    fn split_models_size_a_default_pool_by_context() {
        let tokens = |cfg| match cfg {
            MemoryGpuConfig::ContextSize(n) => Some(n),
            _ => None,
        };
        let default = MemoryGpuConfig::Utilization(0.9);
        assert_eq!(
            tokens(split_model_pool(default, true, Some(8192), 32768)),
            Some(8192)
        );
        assert_eq!(
            tokens(split_model_pool(default, true, Some(131072), 32768)),
            Some(32768)
        );
        assert_eq!(
            tokens(split_model_pool(default, true, None, 32768)),
            Some(32768)
        );
        assert!(matches!(
            split_model_pool(default, false, Some(8192), 32768),
            MemoryGpuConfig::Utilization(_)
        ));
        assert!(matches!(
            split_model_pool(MemoryGpuConfig::MbAmount(512), true, Some(8192), 32768),
            MemoryGpuConfig::MbAmount(512)
        ));
    }

    #[test]
    fn sliding_window_retains_prior_window_and_whole_query() {
        assert_eq!(block_aligned_sliding_window_start(100, 1, 4, 32), 96);
        assert_eq!(block_aligned_sliding_window_start(100, 10, 4, 32), 64);
        assert_eq!(block_aligned_sliding_window_start(8, 8, 4, 32), 0);

        for full_len in 1..130 {
            for query_len in 1..=full_len {
                for window in [1, 2, 4, 31, 32, 33, 128] {
                    let start = block_aligned_sliding_window_start(full_len, query_len, window, 32);
                    let required_start =
                        full_len.saturating_sub(window.saturating_sub(1).saturating_add(query_len));
                    assert!(start <= required_start);
                    assert!(required_start - start < 32);
                }
            }
        }
    }

    #[test]
    fn base_device_reservation_rejects_additive_overflow() -> anyhow::Result<()> {
        let config = PagedAttentionConfig::new(
            Some(32),
            MemoryGpuConfig::MbAmount(1),
            PagedCacheType::Auto,
        )?
        .with_base_device_memory_reservation(usize::MAX)?;

        let error = config
            .with_base_device_memory_reservation(1)
            .expect_err("reservation addition should overflow");
        assert!(error
            .to_string()
            .contains("paged attention device memory reservation overflow"));
        Ok(())
    }

    #[test]
    fn recurrent_prefix_capacity_defaults_to_zero_and_can_be_configured() -> anyhow::Result<()> {
        let config = PagedAttentionConfig::new(
            Some(32),
            MemoryGpuConfig::MbAmount(1),
            PagedCacheType::Auto,
        )?;
        assert_eq!(config.recurrent_checkpoint_lanes, 1);
        assert!(!config.recurrent_checkpoint_lanes_auto);
        assert_eq!(config.recurrent_prefix_capacity, 0);
        assert_eq!(
            config
                .with_recurrent_prefix_capacity(7)
                .recurrent_prefix_capacity,
            7
        );
        Ok(())
    }

    #[test]
    fn activation_reservation_is_idempotent_and_device_specific() -> anyhow::Result<()> {
        let mut config = PagedAttentionConfig::new(
            Some(32),
            MemoryGpuConfig::Utilization(0.85),
            PagedCacheType::Auto,
        )?
        .with_base_device_memory_reservation(4 * 1024 * 1024 * 1024)?;
        config.reserve_activation_memory(512 * 1024 * 1024, 256 * 1024 * 1024);
        config.reserve_activation_memory(256 * 1024 * 1024, 128 * 1024 * 1024);

        let reservations = config.memory_reservations()?;
        assert_eq!(
            reservations.primary_device_bytes,
            4 * 1024 * 1024 * 1024 + 512 * 1024 * 1024
        );
        assert_eq!(reservations.secondary_device_bytes, 256 * 1024 * 1024);
        Ok(())
    }

    #[test]
    fn post_load_cache_budget_preserves_memory_mode_semantics() -> anyhow::Result<()> {
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::Utilization(0.85),
                40_000,
                35_000,
                false,
                4096
            )?,
            35_000
        );
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::BestEffortMbAmount {
                    target_mb: 40_000,
                    min_mb: Some(30_000),
                },
                40_000,
                35_000,
                false,
                4096,
            )?,
            35_000
        );
        assert!(fit_post_load_cache_budget(
            MemoryGpuConfig::BestEffortMbAmount {
                target_mb: 40_000,
                min_mb: Some(36_000),
            },
            40_000,
            35_000,
            false,
            4096,
        )
        .is_err());
        assert!(fit_post_load_cache_budget(
            MemoryGpuConfig::MbAmount(40_000),
            40_000,
            35_000,
            false,
            4096
        )
        .is_err());
        assert!(fit_post_load_cache_budget(
            MemoryGpuConfig::ContextSize(131_072),
            40_000,
            35_000,
            false,
            4096
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn fit_ctx_shrinks_hard_budgets_to_available() -> anyhow::Result<()> {
        // ContextSize: 131072 tokens requested, only 35GB available at
        // 256KB/token -> fits ~140k tokens worth, returns the MB that fit.
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::ContextSize(131_072),
                40_000,
                35_000,
                true,
                262_144,
            )?,
            35_000
        );
        // MbAmount shrinks to available.
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::MbAmount(40_000),
                40_000,
                35_000,
                true,
                4096
            )?,
            35_000
        );
        // Below the 2048-token floor: still refuses, fit or not.
        assert!(fit_post_load_cache_budget(
            MemoryGpuConfig::ContextSize(131_072),
            40_000,
            10,
            true,
            262_144,
        )
        .is_err());
        assert!(fit_post_load_cache_budget(
            MemoryGpuConfig::MbAmount(40_000),
            40_000,
            10,
            true,
            262_144,
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn fit_ctx_utilization_unarmed_stays_best_effort() -> anyhow::Result<()> {
        // Without fit-ctx, a Utilization pool that exceeds available memory
        // silently takes what fits (the historical contract).
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::Utilization(0.9),
                40_000,
                35_000,
                false,
                4096
            )?,
            35_000
        );
        // Even below the floor: unarmed Utilization never bails.
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::Utilization(0.9),
                40_000,
                10,
                false,
                262_144
            )?,
            10
        );
        Ok(())
    }

    #[test]
    fn fit_ctx_utilization_armed_shrinks_with_floor() -> anyhow::Result<()> {
        // Armed: same shrink as hard budgets.
        assert_eq!(
            fit_post_load_cache_budget(
                MemoryGpuConfig::Utilization(0.9),
                40_000,
                35_000,
                true,
                4096
            )?,
            35_000
        );
        // Armed and below the 2048-token floor (8 MB at 4KB/token): refuses
        // instead of loading a uselessly small pool.
        assert!(fit_post_load_cache_budget(
            MemoryGpuConfig::Utilization(0.9),
            40_000,
            4,
            true,
            4096
        )
        .is_err());
        Ok(())
    }

    #[test]
    fn utilization_budget_reserves_runtime_floor() {
        // 24GB card, half utilization, 6GB already used: the pool must leave
        // the runtime floor for activations + graph arena.
        let floor = 24_000 / 100 * UTILIZATION_RUNTIME_RESERVE_PERCENT;
        assert_eq!(
            utilization_kv_budget_mb(24_000.0, 0.5, 6_000.0, 0),
            6_000 - floor
        );
        // An explicit reservation larger than the floor wins.
        assert_eq!(
            utilization_kv_budget_mb(24_000.0, 0.5, 6_000.0, 5_000),
            6_000 - 5_000
        );
        // Saturates to zero instead of underflowing.
        assert_eq!(utilization_kv_budget_mb(1_000.0, 0.1, 0.0, 0), 0);
        // Weight-dominated: the fraction cap saturates but physical memory
        // holds the reserve plus a pool, so physical fit applies (27B on
        // 24GB: 24372 total, 18077 used, 5476 reserve -> 819MB pool).
        assert_eq!(
            utilization_kv_budget_mb(24_372.0, 0.9, 18_077.0, 5_476),
            24_372 - 18_077 - 5_476
        );
        // Genuinely full cards still yield zero.
        assert_eq!(utilization_kv_budget_mb(24_372.0, 0.9, 20_000.0, 5_476), 0);
    }
}

/// All memory counts in MB. Default for block size is 32.
#[derive(Clone, Copy, Debug)]
pub struct PagedAttentionConfig {
    pub(crate) block_size: Option<usize>,
    pub(crate) mem_gpu: MemoryGpuConfig,
    pub(crate) cache_type: PagedCacheType,
    pub(crate) k_cache_type: Option<PagedCacheType>,
    pub(crate) v_cache_type: Option<PagedCacheType>,
    pub(crate) serving_capacity: Option<usize>,
    pub(crate) base_device_memory_reservation_bytes: usize,
    pub(crate) primary_activation_memory_reservation_bytes: usize,
    pub(crate) mapped_activation_memory_reservation_bytes: usize,
    pub(crate) recurrent_checkpoint_lanes: usize,
    pub(crate) recurrent_checkpoint_lanes_auto: bool,
    pub(crate) recurrent_prefix_capacity: usize,
    pub(crate) resolve_memory_utilization_after_load: bool,
    pub(crate) fit_ctx: bool,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct CacheMemoryReservations {
    pub primary_device_bytes: usize,
    pub secondary_device_bytes: usize,
}

impl PagedAttentionConfig {
    pub fn new(
        block_size: Option<usize>,
        mem_gpu: MemoryGpuConfig,
        cache_type: PagedCacheType,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            block_size,
            mem_gpu,
            cache_type,
            k_cache_type: None,
            v_cache_type: None,
            serving_capacity: None,
            base_device_memory_reservation_bytes: 0,
            primary_activation_memory_reservation_bytes: 0,
            mapped_activation_memory_reservation_bytes: 0,
            recurrent_checkpoint_lanes: 1,
            recurrent_checkpoint_lanes_auto: false,
            recurrent_prefix_capacity: 0,
            resolve_memory_utilization_after_load: true,
            fit_ctx: false,
        })
    }

    /// Shrink-to-fit: when the configured pool does not fit post-load
    /// memory, cut it (loudly) instead of refusing to load. Off by default.
    pub fn with_fit_ctx(mut self, fit_ctx: bool) -> Self {
        self.fit_ctx = fit_ctx;
        self
    }

    pub fn with_serving_capacity(mut self, serving_capacity: usize) -> anyhow::Result<Self> {
        if serving_capacity == 0 {
            anyhow::bail!("paged attention serving capacity must be nonzero")
        }
        self.serving_capacity = Some(serving_capacity);
        Ok(self)
    }

    /// Per-side KV cache type override (`None` inherits `cache_type`).
    pub fn with_k_cache_type(mut self, k_cache_type: Option<PagedCacheType>) -> Self {
        self.k_cache_type = k_cache_type;
        self
    }

    /// Per-side KV cache type override (`None` inherits `cache_type`).
    pub fn with_v_cache_type(mut self, v_cache_type: Option<PagedCacheType>) -> Self {
        self.v_cache_type = v_cache_type;
        self
    }

    /// Effective K cache type: override when set, else the base `cache_type`.
    pub fn k_type(&self) -> PagedCacheType {
        self.k_cache_type.unwrap_or(self.cache_type)
    }

    /// Effective V cache type: override when set, else the base `cache_type`.
    pub fn v_type(&self) -> PagedCacheType {
        self.v_cache_type.unwrap_or(self.cache_type)
    }

    /// Reserves primary-device memory for components loaded after the paged cache is sized.
    pub fn with_base_device_memory_reservation(mut self, bytes: usize) -> anyhow::Result<Self> {
        self.base_device_memory_reservation_bytes = self
            .base_device_memory_reservation_bytes
            .checked_add(bytes)
            .ok_or_else(|| anyhow::anyhow!("paged attention device memory reservation overflow"))?;
        Ok(self)
    }

    pub fn with_recurrent_checkpoint_lanes(mut self, lanes: usize) -> anyhow::Result<Self> {
        if lanes == 0 {
            anyhow::bail!("recurrent checkpoint lane count must be nonzero")
        }
        self.recurrent_checkpoint_lanes = lanes;
        self.recurrent_checkpoint_lanes_auto = false;
        Ok(self)
    }

    pub fn with_recurrent_prefix_capacity(mut self, capacity: usize) -> Self {
        self.recurrent_prefix_capacity = capacity;
        self
    }

    pub(crate) fn reserve_activation_memory(
        &mut self,
        primary_device_bytes: usize,
        mapped_device_bytes: usize,
    ) {
        self.primary_activation_memory_reservation_bytes = self
            .primary_activation_memory_reservation_bytes
            .max(primary_device_bytes);
        self.mapped_activation_memory_reservation_bytes = self
            .mapped_activation_memory_reservation_bytes
            .max(mapped_device_bytes);
    }

    pub(crate) fn memory_reservations(&self) -> anyhow::Result<CacheMemoryReservations> {
        let primary_device_bytes = self
            .base_device_memory_reservation_bytes
            .checked_add(self.primary_activation_memory_reservation_bytes)
            .ok_or_else(|| anyhow::anyhow!("paged attention device memory reservation overflow"))?;
        Ok(CacheMemoryReservations {
            primary_device_bytes,
            secondary_device_bytes: self.mapped_activation_memory_reservation_bytes,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum AttentionImplementation {
    Eager,
    PagedAttention,
}

#[derive(Clone, Copy, Debug)]
#[cfg_attr(feature = "pyo3_macros", pyo3::pyclass)]
pub enum MemoryGpuConfig {
    MbAmount(usize),
    BestEffortMbAmount {
        target_mb: usize,
        min_mb: Option<usize>,
    },
    Utilization(f32),
    ContextSize(usize),
}

/// A model split across GPU and CPU keeps on the GPU only the KV of its GPU
/// layers. A utilization pool, sized from the VRAM left after loading, holds a
/// runtime floor (15% of the card) out of it and comes out empty when other work
/// uses the GPU, so it takes the requested context instead (native at most).
fn split_model_pool(
    mem_gpu: MemoryGpuConfig,
    mixed_devices: bool,
    max_num_tokens: Option<usize>,
    native_tokens: usize,
) -> MemoryGpuConfig {
    match mem_gpu {
        MemoryGpuConfig::Utilization(_) if mixed_devices => MemoryGpuConfig::ContextSize(
            max_num_tokens
                .filter(|&n| n > 0)
                .map_or(native_tokens, |n| n.min(native_tokens)),
        ),
        other => other,
    }
}

// See `pagedattention.cu` CALL_V1_LAUNCHER_BLOCK_SIZE
const SUPPORTED_BLOCK_SIZE: &[usize] = &[8, 16, 32];

// Weight-loading transients freed into the stream-ordered pool are fragmented and cannot back the
// large contiguous KV tensors; return them to the driver before sizing and allocating the cache.
#[cfg(feature = "cuda")]
fn trim_cuda_mempool(device: &Device) -> candle_core::Result<()> {
    MemoryUsage.trim_cuda_memory_pool(device, 0)?;
    Ok(())
}

// The post-load query below can catch pool pressure from load transients
// (ISQ/upload staging freed but pool-held, or still draining): sync,
// trim, and re-query until the reading stops rising, so the fit check
// measures settled memory instead of mid-drain pressure. Bounded and
// loud; never returns less than the first reading.
fn settled_post_load_memory(
    device: &Device,
) -> candle_core::Result<crate::utils::memory_usage::DeviceMemory> {
    use crate::utils::memory_usage::DeviceMemory;
    let mut best = MemoryUsage.query(device)?;
    for _ in 0..4 {
        #[cfg(feature = "cuda")]
        {
            let _ = MemoryUsage.synchronize_cuda_context(device);
            let _ = trim_cuda_mempool(device);
        }
        #[cfg(all(feature = "rocm", not(feature = "cuda")))]
        {
            let _ = device.synchronize();
        }
        std::thread::sleep(std::time::Duration::from_secs(2));
        let next: DeviceMemory = MemoryUsage.query(device)?;
        if next.available() <= best.available() {
            break;
        }
        tracing::warn!(
            "post-load memory reading rose {} -> {} MB available; load transients still draining, re-checking.",
            best.available() / SIZE_IN_MB,
            next.available() / SIZE_IN_MB
        );
        best = next;
    }
    Ok(best)
}

const SIZE_IN_MB: usize = 1024 * 1024;

macro_rules! mb_to_blocks {
    ($mb_size:expr, $bytes_per_token:expr, $block_size:expr) => {
        $mb_size / $bytes_per_token / $block_size
    };
}

macro_rules! ctxt_to_blocks {
    ($context_len:expr, $bytes_per_token:expr) => {
        $context_len * $bytes_per_token
    };
}

/// Floor for shrink-to-fit: refuse to serve rather than fit below this.
pub const FIT_CTX_MIN_TOKENS: usize = 2048;

/// Minimum share of device total (percent) reserved for activations and
/// the decode-graph arena when a Utilization budget sizes the KV pool.
/// Per-loader activation predictions miss the graph arena entirely and
/// degenerate to zero without explicit device-map params, so this is the
/// floor the pool may not eat into.
pub(crate) const UTILIZATION_RUNTIME_RESERVE_PERCENT: usize = 15;

/// Utilization KV budget: `f` of device total, minus what is already used,
/// minus a reserve that is at least the runtime floor above.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
pub(crate) fn utilization_kv_budget_mb(
    total_mb: f64,
    f: f32,
    used_mb: f64,
    reserved_mb: usize,
) -> usize {
    let runtime_floor_mb =
        total_mb.max(0.0).round() as usize / 100 * UTILIZATION_RUNTIME_RESERVE_PERCENT;
    let protection_mb = reserved_mb.max(runtime_floor_mb);
    let budget_mb = (total_mb * f as f64 - used_mb).max(0.0).round() as usize;
    let capped = budget_mb.saturating_sub(protection_mb);
    if capped > 0 || used_mb <= 0.0 {
        return capped;
    }
    // Weight-dominated cards saturate the fraction cap to zero even though
    // physical memory holds the reserve plus a small pool (27B on 24GB:
    // 18GB resident, 5.5GB attach reserve, 6.3GB free). With resident
    // weights the fraction contract is already blown, so fall back to
    // physical fit instead of refusing: the loader fit check, fit_ctx,
    // and the attach settle-retry stay the backstops. Empty cards keep
    // the saturating arithmetic above, and genuinely full cards still
    // yield zero here.
    let free_mb = (total_mb - used_mb).max(0.0).round() as usize;
    free_mb.saturating_sub(protection_mb)
}

fn fit_post_load_cache_budget(
    config: MemoryGpuConfig,
    requested_mb: usize,
    available_mb: usize,
    fit_ctx: bool,
    bytes_per_token: usize,
) -> anyhow::Result<usize> {
    match config {
        MemoryGpuConfig::Utilization(_) => {
            if requested_mb <= available_mb {
                return Ok(requested_mb);
            }
            // Unarmed Utilization stays best-effort: take what fits, silently.
            if !fit_ctx {
                return Ok(available_mb);
            }
            let floor_mb = FIT_CTX_MIN_TOKENS
                .saturating_mul(bytes_per_token.max(1))
                .div_ceil(SIZE_IN_MB)
                .max(1);
            if available_mb < floor_mb {
                anyhow::bail!(
                    "PagedAttention KV cache requires {requested_mb} MB but only {available_mb} MB is safely available after model loading (fit-ctx floor is {floor_mb} MB)."
                );
            }
            tracing::warn!(
                "fit-ctx: KV cache budget cut {requested_mb} -> {available_mb} MB to fit available memory."
            );
            Ok(available_mb)
        }
        MemoryGpuConfig::BestEffortMbAmount { min_mb, .. } => {
            let fitted_mb = requested_mb.min(available_mb);
            if let Some(minimum) = min_mb {
                if fitted_mb < minimum {
                    anyhow::bail!(
                        "PagedAttention KV cache has {available_mb} MB available, below the required best-effort minimum of {minimum} MB."
                    );
                }
            }
            Ok(fitted_mb)
        }
        MemoryGpuConfig::MbAmount(_) | MemoryGpuConfig::ContextSize(_) => {
            if requested_mb <= available_mb {
                return Ok(requested_mb);
            }
            if !fit_ctx {
                anyhow::bail!(
                    "PagedAttention KV cache requires {requested_mb} MB but only {available_mb} MB is safely available after model loading."
                );
            }
            let floor_mb = FIT_CTX_MIN_TOKENS
                .saturating_mul(bytes_per_token.max(1))
                .div_ceil(SIZE_IN_MB)
                .max(1);
            if available_mb < floor_mb {
                anyhow::bail!(
                    "PagedAttention KV cache requires {requested_mb} MB but only {available_mb} MB is safely available after model loading (fit-ctx floor is {floor_mb} MB)."
                );
            }
            let fitted_mb = available_mb;
            match config {
                MemoryGpuConfig::ContextSize(toks) => {
                    let fitted_toks =
                        (fitted_mb * SIZE_IN_MB / bytes_per_token.max(1)).max(FIT_CTX_MIN_TOKENS);
                    tracing::warn!(
                        "fit-ctx: KV cache context cut {toks} -> {fitted_toks} tokens ({requested_mb} -> {fitted_mb} MB) to fit available memory."
                    );
                }
                _ => {
                    tracing::warn!(
                        "fit-ctx: KV cache budget cut {requested_mb} -> {fitted_mb} MB to fit available memory."
                    );
                }
            }
            Ok(fitted_mb)
        }
    }
}

/// Memory values are in MBs or a percentage in [0,1]. Specify block size or the default is 32.
///
/// `model_weight_size_in_bytes`: total model weight footprint. When provided, the per-device
/// share (divided by number of devices for tensor parallelism) is subtracted from the KV cache
/// memory budget. Pass `Some(total_model_size_in_bytes)` when calling **before** model loading
/// (e.g. during device mapping) so the KV cache estimate reflects memory that will actually
/// remain after the weights are loaded. Post-loading callers should pass `None` since
/// `get_memory_available()` already reflects the loaded model.
///
/// `max_num_tokens`: caps the KV cache to this many tokens (clamped to the
/// model's native context) for heuristic Utilization budgets. A value of 0
/// or `None` uses the native context. Exact specs (ContextSize, MbAmount,
/// BestEffort) are honored as written, so YaRN models can opt past native.
#[allow(clippy::too_many_arguments)]
pub fn calculate_cache_config(
    mem_gpu: MemoryGpuConfig,
    memory_reservations: CacheMemoryReservations,
    block_size: Option<usize>,
    dtype: DType,
    cache_type: PagedCacheType,
    k_cache_type: Option<PagedCacheType>,
    v_cache_type: Option<PagedCacheType>,
    config: &dyn ModelConfigLike,
    device: &Device,
    layer_devices: &[Option<Device>],
    silent: bool,
    model_weight_size_in_bytes: Option<usize>,
    max_num_tokens: Option<usize>,
    fit_ctx: bool,
) -> anyhow::Result<CacheConfig> {
    let fills_memory = matches!(mem_gpu, MemoryGpuConfig::Utilization(_));
    let block_size = block_size.unwrap_or(DEFAULT_PAGED_ATTENTION_BLOCK_SIZE);
    if !SUPPORTED_BLOCK_SIZE.contains(&block_size) {
        anyhow::bail!("Block size must be in {SUPPORTED_BLOCK_SIZE:?}, got {block_size}");
    }
    cache_type
        .validate(dtype, config, device, layer_devices)
        .map_err(anyhow::Error::msg)?;
    let k_type = k_cache_type.unwrap_or(cache_type);
    let v_type = v_cache_type.unwrap_or(cache_type);
    if k_type != cache_type {
        k_type
            .validate(dtype, config, device, layer_devices)
            .map_err(anyhow::Error::msg)?;
    }
    if v_type != cache_type {
        v_type
            .validate(dtype, config, device, layer_devices)
            .map_err(anyhow::Error::msg)?;
    }
    let model_dtype = dtype;
    // Block budget in bytes/token honors split K/V widths (bit-exact for
    // homogeneous configs: head dims are multiples of 32, so no rounding).
    let bytes_per_token =
        config.kv_cache_bytes_per_token(k_type.bits_per_elem(dtype), v_type.bits_per_elem(dtype));

    let mut cache_devices = Vec::new();
    for layer_device in layer_devices {
        let candidate = layer_device.as_ref().unwrap_or(device);
        if cache_devices
            .iter()
            .all(|existing: &&Device| existing.location() != candidate.location())
        {
            cache_devices.push(candidate);
        }
    }
    if cache_devices.is_empty() {
        cache_devices.push(device);
    }
    let mixed_devices =
        cache_devices.iter().any(|d| d.is_cpu()) && cache_devices.iter().any(|d| !d.is_cpu());
    let mem_gpu = split_model_pool(mem_gpu, mixed_devices, max_num_tokens, config.max_seq_len());

    // Tensor-parallel devices hold an approximately equal share of the model weights.
    let num_devices = cache_devices.len();
    let model_weight_per_device_mb =
        model_weight_size_in_bytes.unwrap_or(0) / num_devices / SIZE_IN_MB;

    let mut min_mem_gpu = usize::MAX;
    let mut affine_reserved_mb = 0usize;
    let primary_device_memory_reservation_mb = memory_reservations
        .primary_device_bytes
        .div_ceil(SIZE_IN_MB);
    let secondary_device_memory_reservation_mb = memory_reservations
        .secondary_device_bytes
        .div_ceil(SIZE_IN_MB);
    let primary_device = device.location();
    for device in cache_devices {
        let reserved_bytes = if device.location() == primary_device {
            memory_reservations.primary_device_bytes
        } else {
            memory_reservations.secondary_device_bytes
        };
        // Weight loading enqueues stream-ordered frees without draining; sync so the memory
        // reading and the cache allocation right after this see the real free VRAM.
        if device.is_cuda() || crate::paged_attention::cache_engine::is_hip_role(device) {
            #[cfg(feature = "cuda")]
            {
                MemoryUsage.synchronize_cuda_context(device)?;
                trim_cuda_mempool(device)?;
            }
            #[cfg(not(feature = "cuda"))]
            device.synchronize()?;
        }
        let post_load_memory = if model_weight_size_in_bytes.is_none()
            && (device.is_cuda() || crate::paged_attention::cache_engine::is_hip_role(device))
        {
            Some(settled_post_load_memory(device)?)
        } else {
            None
        };
        let affine_bytes = if post_load_memory.is_some() {
            mistralrs_quant::gguf_affine_budget_bytes(device, model_dtype)
        } else {
            0
        };
        affine_reserved_mb = affine_reserved_mb.max(affine_bytes.div_ceil(SIZE_IN_MB));
        let future_reserved_bytes = reserved_bytes
            .checked_add(affine_bytes)
            .ok_or_else(|| anyhow::anyhow!("paged attention device memory reservation overflow"))?;
        let future_reserved_mb = future_reserved_bytes.div_ceil(SIZE_IN_MB);

        #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
        let mut mem_gpu_mb = match mem_gpu {
            MemoryGpuConfig::MbAmount(v) => v,
            MemoryGpuConfig::BestEffortMbAmount { target_mb, min_mb } => {
                if let Some(min_mb) = min_mb {
                    if target_mb < min_mb {
                        anyhow::bail!(
                            "Best-effort PagedAttention KV cache target {target_mb} MB is below the required minimum {min_mb} MB."
                        );
                    }
                }
                target_mb
            }
            MemoryGpuConfig::Utilization(f) => {
                let memory = match post_load_memory {
                    Some(memory) => memory,
                    None => MemoryUsage.query(device)?,
                };
                let total = memory.total() as f32 / SIZE_IN_MB as f32;
                eprintln!(
                    "[cache] total={}MB avail={}MB f={} model_weight={}MB post_load={}",
                    total,
                    memory.available() as f32 / SIZE_IN_MB as f32,
                    f,
                    model_weight_per_device_mb,
                    post_load_memory.is_some()
                );
                if model_weight_size_in_bytes.is_some() {
                    // Pre-loading: compute budget from total memory and known model size.
                    utilization_kv_budget_mb(
                        total as f64,
                        f,
                        model_weight_per_device_mb as f64,
                        future_reserved_mb,
                    )
                } else {
                    let used = (memory.total() - memory.available()) as f32 / SIZE_IN_MB as f32;
                    utilization_kv_budget_mb(total as f64, f, used as f64, future_reserved_mb)
                }
            }
            MemoryGpuConfig::ContextSize(0) => {
                anyhow::bail!("PagedAttention context length must be greater than zero.");
            }
            MemoryGpuConfig::ContextSize(toks) => {
                // ContextSize is demand-driven (bytes needed for N tokens), not a memory budget, so model weight does not apply here.
                ctxt_to_blocks!(toks, bytes_per_token).div_ceil(SIZE_IN_MB)
            }
        };
        if let Some(memory) = post_load_memory {
            let available_mb = device_memory_cap(memory.available(), device)
                .saturating_sub(future_reserved_bytes)
                / SIZE_IN_MB;
            mem_gpu_mb = fit_post_load_cache_budget(
                mem_gpu,
                mem_gpu_mb,
                available_mb,
                fit_ctx,
                bytes_per_token,
            )?;
        }
        min_mem_gpu = min_mem_gpu.min(mem_gpu_mb);
    }
    if affine_reserved_mb > 0 && !silent {
        info!("Reserving {affine_reserved_mb} MB per GPU for packed GGUF affine weights.");
    }
    if primary_device_memory_reservation_mb > 0 && !silent {
        info!(
            "Reserving {primary_device_memory_reservation_mb} MB on the primary device for runtime components and activations."
        );
    }
    if secondary_device_memory_reservation_mb > 0 && !silent && num_devices > 1 {
        info!(
            "Reserving {secondary_device_memory_reservation_mb} MB on each mapped device for runtime components and activations."
        );
    }

    // Cap the pool at the model's native context: capacity past native is
    // unusable for attention on any device role.
    #[allow(unused_mut, unused_variables)]
    let cap_utilization_budget = matches!(mem_gpu, MemoryGpuConfig::Utilization(_));
    let mut mem_gpu = min_mem_gpu;
    // Cap the pool at the model's native context on every device role, not
    // just unified memory: KV capacity past native is unusable for attention
    // (a 40k-native model on a 24GB card must not reserve a 256k pool).
    // Hip role devices are unified-memory in every rocm shape; is_integrated_gpu
    // has no dual arm, so the hip check goes through the role helper to keep
    // the cap live in cuda,rocm builds too. The gate below stays as the
    // (now always-true) record of which roles were audited for the cap.
    //
    // Only heuristic Utilization budgets clamp: exact specs (ContextSize,
    // MbAmount, BestEffort) are honored as written, so YaRN-extended models
    // (rope_scaling widens usable context past declared native, which
    // max_seq_len does not reflect) can still opt into a bigger pool via
    // an explicit per-model context_len.
    let cap_to_model_context = cap_utilization_budget;
    if cap_to_model_context {
        let native = config.max_seq_len();
        let max_tokens = max_num_tokens
            .filter(|&n| n > 0)
            .map(|n| n.min(native))
            .unwrap_or(native);
        let mem_for_tokens = ctxt_to_blocks!(max_tokens, bytes_per_token) / SIZE_IN_MB;
        if mem_for_tokens < mem_gpu {
            if !silent {
                info!(
                    "Capping KV cache to model context from {} MB to {} MB ({} tokens).",
                    mem_gpu, mem_for_tokens, max_tokens
                );
            }
            mem_gpu = mem_for_tokens;
        }
    }

    let num_gpu_blocks = mb_to_blocks!(mem_gpu * SIZE_IN_MB, bytes_per_token, block_size);
    if num_gpu_blocks == 0 {
        anyhow::bail!("Num GPU blocks is 0. This means there is not enough memory. Either reduce the memory amount/utilization/context size or disable PagedAttention.");
    }

    if !silent {
        let available_context_tokens = num_gpu_blocks.saturating_sub(1) * block_size;
        info!("Allocating {mem_gpu} MB for PagedAttention KV cache per GPU");
        if k_type == v_type {
            info!("PagedAttention KV cache type is {k_type:?}");
        } else {
            info!("PagedAttention KV cache types are K={k_type:?} V={v_type:?}");
        }
        info!("Using PagedAttention with block size {block_size} and {num_gpu_blocks} GPU blocks: available context length is {available_context_tokens} tokens");
    }
    Ok(CacheConfig {
        block_size,
        num_gpu_blocks,
        cache_type,
        k_cache_type,
        v_cache_type,
        kv_cache_group_ids: config.kv_cache_group_ids(),
    })
}
