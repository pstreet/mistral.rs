//! PagedAttention configuration options
//!
//! Unified design replacing the confusing 5-flag system with clear semantics.

use clap::{Args, ValueEnum};
use mistralrs_core::PagedCacheType;
use serde::Deserialize;

/// Cache and attention configuration
#[derive(Args, Clone, Deserialize, Default)]
pub struct CacheOptions {
    #[command(flatten)]
    pub paged_attn: PagedAttentionOptions,
}

/// PagedAttention configuration
#[derive(Args, Clone, Deserialize)]
pub struct PagedAttentionOptions {
    /// PagedAttention mode
    /// - auto: enabled on CUDA/ROCm, disabled on Metal/CPU (default)
    /// - on: force enable (fails if unsupported)
    /// - off: force disable
    #[arg(long = "paged-attn", default_value = "auto", value_enum)]
    #[serde(default)]
    pub mode: PagedAttnMode,

    /// Allocate KV cache for this context length (total tokens the KV pool can hold).
    /// Overrides the model's native `max_seq_len` from GGUF metadata.
    #[arg(long = "pa-context-len", value_parser = super::model::parse_positive_usize)]
    pub context_len: Option<usize>,

    /// Alias for `context_len` — matches the GGUF `max_seq_len` field name.
    #[allow(dead_code)]
    #[serde(alias = "max_seq_len")]
    pub _max_seq_len_alias: Option<usize>,

    /// GPU memory to allocate in MBs (alternative to context-len)
    #[arg(long = "pa-memory-mb", conflicts_with = "context_len")]
    pub memory_mb: Option<usize>,

    /// GPU memory utilization fraction 0.0-1.0 (alternative to context-len/memory-mb)
    #[arg(long = "pa-memory-fraction", conflicts_with_all = ["context_len", "memory_mb"])]
    pub memory_fraction: Option<f32>,

    /// Tokens per block (default: 32 on CUDA/ROCm)
    #[arg(long = "pa-block-size")]
    pub block_size: Option<usize>,

    /// Shrink-to-fit: when the configured KV pool does not fit post-load
    /// memory, cut it (loudly) instead of refusing to load. Off by default.
    #[arg(long = "fit-ctx")]
    #[serde(default)]
    pub fit_ctx: bool,

    /// KV cache quantization type
    #[arg(long = "pa-cache-type", default_value = "auto", value_parser = parse_cache_type)]
    #[serde(default)]
    pub cache_type: PagedCacheType,

    /// K cache quantization type override (`cache_type` when unset)
    #[arg(long = "pa-k-cache-type", value_parser = parse_cache_type)]
    #[serde(default)]
    pub k_cache_type: Option<PagedCacheType>,

    /// V cache quantization type override (`cache_type` when unset)
    #[arg(long = "pa-v-cache-type", value_parser = parse_cache_type)]
    #[serde(default)]
    pub v_cache_type: Option<PagedCacheType>,
}

impl Default for PagedAttentionOptions {
    fn default() -> Self {
        Self {
            mode: PagedAttnMode::Auto,
            context_len: None,
            _max_seq_len_alias: None,
            memory_mb: None,
            memory_fraction: None,
            block_size: None,
            fit_ctx: false,
            cache_type: PagedCacheType::Auto,
            k_cache_type: None,
            v_cache_type: None,
        }
    }
}

/// PagedAttention operation mode
#[derive(Clone, Copy, ValueEnum, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PagedAttnMode {
    /// Automatic: enabled on CUDA/ROCm, disabled on Metal/CPU
    #[default]
    Auto,
    /// Force enable (error if device doesn't support it)
    On,
    /// Force disable
    Off,
}

impl PagedAttentionOptions {
    /// Convert to the flags expected by MistralRsForServerBuilder
    pub fn into_builder_flags(self) -> PagedAttnBuilderFlags {
        let enable = match self.mode {
            PagedAttnMode::Auto => None,
            PagedAttnMode::On => Some(true),
            PagedAttnMode::Off => Some(false),
        };

        // Merge max_seq_len alias into context_len (max_seq_len wins if both set)
        let context_len = self._max_seq_len_alias.or(self.context_len);

        (
            enable,
            self.memory_mb,
            self.memory_fraction,
            context_len,
            self.block_size,
            self.cache_type,
            self.k_cache_type,
            self.v_cache_type,
            self.fit_ctx,
        )
    }
}

fn parse_cache_type(s: &str) -> Result<PagedCacheType, String> {
    s.parse()
}

/// PagedAttention builder flags type alias
pub type PagedAttnBuilderFlags = (
    Option<bool>,           // paged_attn enable flag
    Option<usize>,          // gpu_mem (MBs)
    Option<f32>,            // gpu_mem_usage (fraction)
    Option<usize>,          // context_len
    Option<usize>,          // block_size
    PagedCacheType,         // cache_type
    Option<PagedCacheType>, // k_cache_type override
    Option<PagedCacheType>, // v_cache_type override
    bool,                   // fit_ctx (shrink-to-fit)
);
