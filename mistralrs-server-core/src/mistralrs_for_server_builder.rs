//! ## mistral.rs instance for server builder.

use std::{num::NonZeroUsize, sync::Arc};

use anyhow::{Context, Result};
use candle_core::Device;
use mistralrs_core::{
    get_auto_device_map_params, get_model_dtype, get_tgt_non_granular_index, paged_attn_supported,
    parse_isq_value, plan_paged_kv, reserve_external_mtp_memory_with_runtime, AutoDeviceMapParams,
    DefaultSchedulerMethod, DeviceLayerMapMetadata, DeviceMapMetadata, DeviceMapSetting,
    HfConfigOverrides, Loader, LoaderBuilder, McpClientConfig, MemoryGpuConfig, MistralRsBuilder,
    ModelLoaderConfig, ModelSelected, MtpConfig, MtpRuntimeConfig, PagedAttentionConfig,
    PagedCacheType, PagedKvModelRequest, SchedulerConfig, SearchCallback, SearchEmbeddingModel,
    TokenSource,
};
use tracing::{debug, info, warn};

use crate::types::{LoadedPipeline, SharedMistralRsState};
use std::collections::{HashMap, HashSet};

/// Configuration for a single model in a multi-model setup
#[derive(Clone, serde::Deserialize)]
pub struct ModelConfig {
    /// Configuration key for this model (human-friendly label)
    pub model_id: String,
    /// Optional alias used as the API model ID
    pub alias: Option<String>,
    /// Model selector
    pub model: ModelSelected,
    /// Model-specific chat template
    pub chat_template: Option<String>,
    /// Model-specific JINJA template
    pub jinja_explicit: Option<String>,
    #[serde(default)]
    pub max_model_len: Option<usize>,
    #[serde(default)]
    pub hf_config_overrides: Option<HfConfigOverrides>,
    /// Model-specific device layers
    pub num_device_layers: Option<Vec<String>>,
    /// Model-specific in-situ quantization
    pub in_situ_quant: Option<String>,
    #[serde(default)]
    pub encoder_cache_memory_bytes: Option<NonZeroUsize>,
    /// Register without loading weights. The model appears as unloaded and
    /// loads on first request (auto-reload) or explicit `/v1/models/reload`.
    /// Honored for non-first models; when every model is lazy the instance
    /// boots headless with no seed engine.
    #[serde(default)]
    pub lazy: bool,
    /// MTP speculative decoding. `None` inherits the global flag. Honored
    /// for the first model and lazy entries only.
    #[serde(default)]
    pub mtp: Option<bool>,
    /// Per-model device string ("cpu", "cuda:N", "hip:N"). `None` inherits
    /// the global device (auto-selected when that is unset too).
    #[serde(default)]
    pub device_spec: Option<mistralrs_core::device_spec::DeviceSpec>,
    /// Per-model KV cache type. `None` inherits the global `[paged_attn]`
    /// base; setting it also resets inherited global K/V side overrides
    /// unless the side is set explicitly below.
    #[serde(default)]
    pub cache_type: Option<PagedCacheType>,
    /// Per-model K cache type. `None` inherits the global side override,
    /// else the effective base.
    #[serde(default)]
    pub k_cache_type: Option<PagedCacheType>,
    /// Per-model V cache type. Same inheritance as `k_cache_type`.
    #[serde(default)]
    pub v_cache_type: Option<PagedCacheType>,
    /// Per-model KV context length. `None` inherits the global
    /// `[paged_attn] context_len`. When set, overrides the model's
    /// GGUF `max_seq_len` — pool may be smaller (cap) or larger (YaRN extend).
    #[serde(default, alias = "paged_ctxt_len")]
    pub context_len: Option<usize>,
    /// Per-model KV pool size in MB. `None` inherits the global
    /// `[paged_attn] memory_mb`. Mutually exclusive with
    /// `context_len` (context wins, same as global).
    #[serde(default)]
    pub paged_attn_gpu_mem: Option<usize>,
    /// Per-model shrink-to-fit. `None` inherits the global `fit_ctx`.
    #[serde(default)]
    pub fit_ctx: Option<bool>,
    /// Per-model serving concurrency cap. `None` inherits the global
    /// `[runtime] max_seqs`.
    #[serde(default)]
    pub max_seqs: Option<usize>,
    /// Per-model recurrent prefix-cache depth. `None` inherits the global
    /// `[runtime] prefix_cache_n`.
    #[serde(default)]
    pub prefix_cache_n: Option<usize>,
    /// Per-model MTP draft length. `None` inherits the global
    /// `[runtime] mtp_n_predict`. Applies when this entry attaches MTP.
    #[serde(default)]
    pub mtp_n_predict: Option<usize>,
    /// MoE expert placement. `None` keeps experts on the entry's device;
    /// `Some("cpu")` puts cold experts in system RAM (llama.cpp
    /// `--cpu-moe` style). Only `cpu` is supported.
    #[serde(default)]
    pub expert_device: Option<String>,
    /// Hot-expert VRAM cache budget (MB) for expert-split entries.
    #[serde(default)]
    pub expert_hot_cache_mb: Option<usize>,
}

impl ModelConfig {
    pub fn new(model_id: String, model: ModelSelected) -> Self {
        Self {
            model_id,
            alias: None,
            model,
            chat_template: None,
            jinja_explicit: None,
            max_model_len: None,
            hf_config_overrides: None,
            num_device_layers: None,
            in_situ_quant: None,
            encoder_cache_memory_bytes: None,
            lazy: false,
            mtp: None,
            device_spec: None,
            cache_type: None,
            k_cache_type: None,
            v_cache_type: None,
            context_len: None,
            paged_attn_gpu_mem: None,
            fit_ctx: None,
            max_seqs: None,
            prefix_cache_n: None,
            expert_device: None,
            expert_hot_cache_mb: None,
            mtp_n_predict: None,
        }
    }

    pub fn with_lazy(mut self, lazy: bool) -> Self {
        self.lazy = lazy;
        self
    }

    pub fn with_mtp(mut self, mtp: bool) -> Self {
        self.mtp = Some(mtp);
        self
    }

    /// Set this model's device explicitly ("cpu", "cuda:N", "hip:N");
    /// parsed and validated eagerly so config errors surface at boot.
    pub fn with_device_str(mut self, device: impl Into<String>) -> Result<Self> {
        let spec = mistralrs_core::device_spec::DeviceSpec::parse(&device.into())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        self.device_spec = Some(spec);
        Ok(self)
    }

    pub fn with_cache_type(mut self, cache_type: PagedCacheType) -> Self {
        self.cache_type = Some(cache_type);
        self
    }

    pub fn with_k_cache_type(mut self, k_cache_type: PagedCacheType) -> Self {
        self.k_cache_type = Some(k_cache_type);
        self
    }

    pub fn with_v_cache_type(mut self, v_cache_type: PagedCacheType) -> Self {
        self.v_cache_type = Some(v_cache_type);
        self
    }

    pub fn with_context_len(mut self, context_len: usize) -> Self {
        self.context_len = Some(context_len);
        self
    }

    pub fn with_paged_attn_gpu_mem(mut self, paged_attn_gpu_mem: usize) -> Self {
        self.paged_attn_gpu_mem = Some(paged_attn_gpu_mem);
        self
    }

    pub fn with_fit_ctx(mut self, fit_ctx: bool) -> Self {
        self.fit_ctx = Some(fit_ctx);
        self
    }

    pub fn with_max_seqs(mut self, max_seqs: usize) -> Self {
        self.max_seqs = Some(max_seqs);
        self
    }

    pub fn with_prefix_cache_n(mut self, prefix_cache_n: usize) -> Self {
        self.prefix_cache_n = Some(prefix_cache_n);
        self
    }

    pub fn with_mtp_n_predict(mut self, mtp_n_predict: usize) -> Self {
        self.mtp_n_predict = Some(mtp_n_predict);
        self
    }

    pub fn with_expert_device(mut self, expert_device: Option<String>) -> Self {
        self.expert_device = expert_device;
        self
    }

    pub fn with_expert_hot_cache_mb(mut self, expert_hot_cache_mb: Option<usize>) -> Self {
        self.expert_hot_cache_mb = expert_hot_cache_mb;
        self
    }

    pub fn with_chat_template(mut self, chat_template: String) -> Self {
        self.chat_template = Some(chat_template);
        self
    }

    pub fn with_alias(mut self, alias: String) -> Self {
        self.alias = Some(alias);
        self
    }

    pub fn with_jinja_explicit(mut self, jinja_explicit: String) -> Self {
        self.jinja_explicit = Some(jinja_explicit);
        self
    }

    pub fn with_max_model_len(mut self, max_model_len: usize) -> Self {
        assert!(max_model_len > 0, "maximum model length must be nonzero");
        self.max_model_len = Some(max_model_len);
        self
    }

    pub fn with_hf_config_overrides(mut self, overrides: HfConfigOverrides) -> Self {
        self.hf_config_overrides = Some(overrides);
        self
    }

    pub fn with_num_device_layers(mut self, num_device_layers: Vec<String>) -> Self {
        self.num_device_layers = Some(num_device_layers);
        self
    }

    pub fn with_in_situ_quant(mut self, in_situ_quant: String) -> Self {
        self.in_situ_quant = Some(in_situ_quant);
        self
    }

    pub fn with_encoder_cache_memory_bytes(mut self, max_bytes: usize) -> Self {
        self.encoder_cache_memory_bytes = Some(
            NonZeroUsize::new(max_bytes).expect("encoder cache memory capacity must be nonzero"),
        );
        self
    }
}

pub mod defaults {
    use super::SearchEmbeddingModel;
    // Provides the default values used for the mistral.rs instance for server.
    // These defaults can be used for CLI argument fallbacks, config loading, or general initialization.

    use std::sync::Arc;

    use mistralrs_core::{
        PagedCacheType, DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL, DEFAULT_MAX_NUM_BATCHED_TOKENS,
        DEFAULT_MAX_PREFILL_CHUNK_TOKENS,
    };

    pub const DEVICE: Option<candle_core::Device> = None;
    pub const SEED: Option<u64> = None;
    pub const LOG: Option<String> = None;
    pub const MODEL: Option<mistralrs_core::ModelSelected> = None;
    pub const MAX_SEQS: usize = 16;
    pub const MAX_NUM_BATCHED_TOKENS: usize = DEFAULT_MAX_NUM_BATCHED_TOKENS;
    pub const MAX_PREFILL_CHUNK_TOKENS: usize = DEFAULT_MAX_PREFILL_CHUNK_TOKENS;
    pub const MAX_DECODE_STEPS_BEFORE_PREFILL: usize = DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL;
    pub const NO_KV_CACHE: bool = false;
    pub const CHAT_TEMPLATE: Option<String> = None;
    pub const JINJA_EXPLICIT: Option<String> = None;
    pub const INTERACTIVE_MODE: bool = false;
    pub const PREFIX_CACHE_N: usize = 16;
    pub const PREFILL_CHUNK_SIZE: usize = 0; // 0 = use DEFAULT_PAGED_PREFILL_CHUNK_SIZE
    pub const NUM_DEVICE_LAYERS: Option<Vec<String>> = None;
    pub const IN_SITU_QUANT: Option<String> = None;
    pub const PAGED_ATTN_GPU_MEM: Option<usize> = None;
    pub const PAGED_ATTN_GPU_MEM_USAGE: Option<f32> = None;
    pub const PAGED_CTXT_LEN: Option<usize> = None;
    pub const PAGED_ATTN_BLOCK_SIZE: Option<usize> = None;
    pub const PAGED_ATTN: Option<bool> = None;
    pub const PAGED_ATTN_CPU: bool = false;
    pub const PAGED_ATTN_CUDA: bool = true;
    pub const PAGED_ATTN_METAL: bool = false;
    pub const CPU: bool = false;
    pub const ENABLE_SEARCH: bool = false;
    pub const SEARCH_EMBEDDING_MODEL: Option<SearchEmbeddingModel> = None;
    pub const TOKEN_SOURCE: mistralrs_core::TokenSource = mistralrs_core::TokenSource::CacheToken;
    pub const SEARCH_CALLBACK: Option<Arc<mistralrs_core::SearchCallback>> = None;
    pub const PAGED_CACHE_TYPE: PagedCacheType = PagedCacheType::Auto;
    pub const MTP_CONFIG: Option<mistralrs_core::MtpConfig> = None;
}

/// A builder for creating a mistral.rs instance with configured options for the mistral.rs server.
///
/// ### Examples
///
/// Basic usage:
/// ```ignore
/// use mistralrs_server_core::mistralrs_for_server_builder::MistralRsForServerBuilder;
///
/// let args = Args::parse();
///
/// let mistralrs = MistralRsForServerBuilder::new()
///        .with_model(args.model)
///        .with_max_seqs(args.max_seqs)
///        .with_no_kv_cache(args.no_kv_cache)
///        .with_token_source(args.token_source)
///        .with_interactive_mode(args.interactive_mode)
///        .with_prefix_cache_n(args.prefix_cache_n)
///        .with_paged_attn(args.paged_attn)
///        .with_cpu(args.cpu)
///        .with_enable_search(args.enable_search)
///        .with_seed_optional(args.seed)
///        .with_log_optional(args.log)
///        .with_chat_template_optional(args.chat_template)
///        .with_jinja_explicit_optional(args.jinja_explicit)
///        .with_num_device_layers_optional(args.num_device_layers)
///        .with_in_situ_quant_optional(args.in_situ_quant)
///        .with_paged_attn_gpu_mem_optional(args.paged_attn_gpu_mem)
///        .with_paged_attn_gpu_mem_usage_optional(args.paged_attn_gpu_mem_usage)
///        .with_context_len_optional(args.context_len)
///        .with_paged_attn_block_size_optional(args.paged_attn_block_size)
///        .build()
///        .await?;
/// ```
pub struct MistralRsForServerBuilder {
    /// The Candle device to use for model execution (CPU, CUDA, Metal, etc.).
    device: Option<Device>,

    /// Integer seed to ensure reproducible random number generation.
    seed: Option<u64>,

    /// Log all responses and requests to this file
    log: Option<String>,

    /// Model selector (for single-model mode, deprecated in favor of models)
    model: Option<ModelSelected>,

    /// Optional API id override for single-model mode.
    model_id_override: Option<String>,

    /// Multiple model configurations (for multi-model mode)
    models: Vec<ModelConfig>,

    /// Default model ID to use when none is specified in requests
    default_model_id: Option<String>,

    /// Maximum running sequences at any time. If the `tgt_non_granular_index` flag is set for X-LoRA models, this will be set to 1.
    max_seqs: usize,

    /// Maximum tokens processed by one paged-attention scheduler step.
    max_num_batched_tokens: NonZeroUsize,

    /// Maximum chunkable CUDA text-prompt tokens in one paged-attention scheduler step.
    max_prefill_chunk_tokens: NonZeroUsize,

    /// Maximum decode steps before a waiting prefill batch is admitted.
    max_decode_steps_before_prefill: NonZeroUsize,

    /// Use no KV cache.
    no_kv_cache: bool,

    /// Chat template file with a JINJA file with `messages`, `add_generation_prompt`, `bos_token`, `eos_token`, and `unk_token` as inputs.
    /// Used if the automatic deserialization fails. If this ends with `.json` (ie., it is a file) then that template is loaded.
    chat_template: Option<String>,

    /// Explicit JINJA chat template file (.jinja) to be used. If specified, this overrides all other chat templates.
    jinja_explicit: Option<String>,

    /// Optional runtime context length applied by the selected model loader.
    max_model_len: Option<usize>,

    /// Optional recursively merged Hugging Face config.json overrides.
    hf_config_overrides: Option<HfConfigOverrides>,

    /// Source of the token for authentication.
    /// Can be in the formats: `literal:<value>`, `env:<value>`, `path:<value>`, `cache` to use a cached token, or `none` to use no token.
    /// Defaults to `cache`.
    token_source: TokenSource,

    /// Enter interactive mode instead of serving a chat server.
    interactive_mode: bool,

    /// Number of prefix caches to hold on the device. Other caches are evicted to the CPU based on a LRU strategy.
    prefix_cache_n: usize,

    /// NOTE: This can be omitted to use automatic device mapping!
    /// Number of device layers to load and run on GPU(s). All others will be on the CPU.
    /// If one GPU is used, then this value should be an integer. Otherwise, it follows the following pattern:
    /// ORD:NUM;... Where ORD is a unique device ordinal and NUM is the number of layers for that device.
    num_device_layers: Option<Vec<String>>,

    /// In-situ quantization to apply.
    in_situ_quant: Option<String>,

    /// GPU memory to allocate for KV cache with PagedAttention in MBs.
    /// PagedAttention is supported on CUDA/ROCm and Metal. It is automatically activated on CUDA/ROCm but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    paged_attn_gpu_mem: Option<usize>,

    /// Percentage of GPU memory to utilize after allocation of KV cache with PagedAttention, from 0 to 1.
    /// If this is not set and the device is CUDA/ROCm, it will default to `0.9`.
    /// PagedAttention is supported on CUDA/ROCm and Metal. It is automatically activated on CUDA/ROCm but not on Metal.
    /// The priority is as follows: `pa-ctxt-len` > `pa-gpu-mem-usage` > `pa-gpu-mem`.
    paged_attn_gpu_mem_usage: Option<f32>,

    /// Total context length to allocate the KV cache for (total number of tokens which the KV cache can hold).
    /// Overrides the model's native `max_seq_len` from GGUF metadata.
    /// When unset, defaults to 90% of available VRAM.
    context_len: Option<usize>,

    /// Shrink-to-fit: when the configured KV pool does not fit post-load
    /// memory, cut it (loudly) instead of refusing to load. Off by default.
    /// Per-model `fit_ctx` overrides this.
    fit_ctx: bool,

    /// Block size (number of tokens per block) for PagedAttention. If this is not set and the device is CUDA/ROCm, it will default to 32.
    /// PagedAttention is supported on CUDA, ROCm, and Metal. It is automatically activated on CUDA/ROCm but not on Metal.
    paged_attn_block_size: Option<usize>,

    /// Enables or disables PagedAttention. By default, PagedAttention is enabled on CUDA/ROCm and disabled on Metal (and not supported on CPU). Use this to override the default behavior.
    paged_attn: Option<bool>,

    /// Use CPU only
    cpu: bool,

    /// Explicit device selection ("cpu", "cuda:N", "hip:N"); parsed
    /// upstream. `None` auto-selects (probe-gated).
    device_spec: Option<mistralrs_core::device_spec::DeviceSpec>,

    /// Enable searching compatible with the OpenAI `web_search_options` setting. This loads the selected search embedding reranker (EmbeddingGemma by default).
    enable_search: bool,

    /// Specify which built-in search embedding model to load.
    search_embedding_model: Option<SearchEmbeddingModel>,

    /// Optional override search callback
    search_callback: Option<Arc<SearchCallback>>,

    /// Optional MCP client configuration
    mcp_client_config: Option<McpClientConfig>,

    /// PagedAttention KV cache type
    paged_cache_type: PagedCacheType,

    /// Per-side KV cache type overrides (`None` inherits `paged_cache_type`)
    paged_k_cache_type: Option<PagedCacheType>,
    paged_v_cache_type: Option<PagedCacheType>,

    /// Optional MTP assistant configuration.
    mtp_config: Option<MtpConfig>,
    /// Optional expert-split device for the eager (first) model.
    expert_device: Option<String>,
    /// Optional hot-expert VRAM cache budget (MB) for the eager (first) model.
    expert_hot_cache_mb: Option<usize>,
    /// Fallback MTP config for per-entry `mtp = true` opt-ins when the
    /// global flag is off. Never applied to the seed or eager models; only
    /// lazy entries read it.
    mtp_entry_fallback: Option<MtpConfig>,
    /// Router policy for demand-load eviction and load-wait behavior.
    router_policy: mistralrs_core::RouterPolicy,
    encoder_cache_memory_bytes: Option<usize>,

    /// Prefill chunk size in tokens for paged attention. 0 = use default (4096).
    prefill_chunk_size: usize,

    /// Disable EOS token stopping (generate until max_len regardless of EOS)
    disable_eos_stop: bool,

    /// Python code execution configuration
    code_exec_config: Option<mistralrs_core::CodeExecutionConfig>,
    /// Shell execution configuration
    shell_config: Option<mistralrs_core::ShellConfig>,
}

impl Default for MistralRsForServerBuilder {
    /// Creates a new builder with default configuration.
    fn default() -> Self {
        Self {
            device: defaults::DEVICE,
            seed: defaults::SEED,
            log: defaults::LOG,
            model: defaults::MODEL,
            model_id_override: None,
            models: Vec::new(),
            default_model_id: None,
            max_seqs: defaults::MAX_SEQS,
            max_num_batched_tokens: NonZeroUsize::new(defaults::MAX_NUM_BATCHED_TOKENS).unwrap(),
            max_prefill_chunk_tokens: NonZeroUsize::new(defaults::MAX_PREFILL_CHUNK_TOKENS)
                .unwrap(),
            max_decode_steps_before_prefill: NonZeroUsize::new(
                defaults::MAX_DECODE_STEPS_BEFORE_PREFILL,
            )
            .unwrap(),
            no_kv_cache: defaults::NO_KV_CACHE,
            chat_template: defaults::CHAT_TEMPLATE,
            jinja_explicit: defaults::JINJA_EXPLICIT,
            max_model_len: None,
            hf_config_overrides: None,
            token_source: defaults::TOKEN_SOURCE,
            interactive_mode: defaults::INTERACTIVE_MODE,
            prefix_cache_n: defaults::PREFIX_CACHE_N,
            num_device_layers: defaults::NUM_DEVICE_LAYERS,
            in_situ_quant: defaults::IN_SITU_QUANT,
            paged_attn_gpu_mem: defaults::PAGED_ATTN_GPU_MEM,
            paged_attn_gpu_mem_usage: defaults::PAGED_ATTN_GPU_MEM_USAGE,
            context_len: defaults::PAGED_CTXT_LEN,
            fit_ctx: false,
            paged_attn_block_size: defaults::PAGED_ATTN_BLOCK_SIZE,
            paged_attn: defaults::PAGED_ATTN,
            cpu: defaults::CPU,
            device_spec: None,
            enable_search: defaults::ENABLE_SEARCH,
            search_embedding_model: defaults::SEARCH_EMBEDDING_MODEL,
            search_callback: defaults::SEARCH_CALLBACK,
            mcp_client_config: None,
            paged_cache_type: defaults::PAGED_CACHE_TYPE,
            paged_k_cache_type: None,
            paged_v_cache_type: None,
            mtp_config: defaults::MTP_CONFIG,
            expert_device: None,
            expert_hot_cache_mb: None,
            mtp_entry_fallback: None,
            router_policy: mistralrs_core::RouterPolicy::default(),
            encoder_cache_memory_bytes: None,
            prefill_chunk_size: defaults::PREFILL_CHUNK_SIZE,
            disable_eos_stop: false,
            code_exec_config: None,
            shell_config: None,
        }
    }
}

/// Resolve the effective MTP config for one model entry. `None` inherits the
/// global flag; an explicit `true` without any available config is a boot
/// error rather than a silent plain load. Free function (not a method) so
/// call sites can use it after `self.device` is moved out.
fn resolve_entry_mtp_config(
    global: &Option<MtpConfig>,
    fallback: &Option<MtpConfig>,
    entry_mtp: Option<bool>,
    entry_mtp_n_predict: Option<usize>,
    config_key: &str,
) -> Result<Option<MtpConfig>> {
    if entry_mtp.unwrap_or(global.is_some()) {
        let mut base = global
            .clone()
            .or_else(|| fallback.clone())
            .map(Some)
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "Model '{config_key}' requests MTP but no MTP configuration is available (global [runtime] mtp is off and no fallback was provided)."
                )
            })?;
        if let (Some(config), Some(n_predict)) = (base.as_mut(), entry_mtp_n_predict) {
            config.n_predict = Some(n_predict);
        }
        Ok(base)
    } else {
        Ok(None)
    }
}

/// Shared per-boot inputs for lazy registration, callable from both the
/// seeded loop and the all-lazy branch.
struct LazyRegisterShared<'a> {
    mistralrs: &'a mistralrs_core::MistralRs,
    device: &'a Device,
    no_paged_attn: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
}
impl MistralRsForServerBuilder {
    /// Creates a new `MistralRsForServerBuilder` with default settings.
    ///
    /// This is equivalent to calling `Default::default()`.
    ///
    /// ### Examples
    ///
    /// ```ignore
    /// use mistralrs_server_core::mistralrs_for_server_builder::MistralRsForServerBuilder;
    ///
    /// let builder = mistralrs_server_core::mistralrs_for_server_builder::MistralRsForServerBuilder::new();
    /// ```
    pub fn new() -> Self {
        Default::default()
    }

    /// Sets the Candle device to use for model execution.
    pub fn with_device(mut self, device: Device) -> Self {
        self.device = Some(device);
        self
    }

    /// Sets the random seed for deterministic model behavior.
    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets the random seed if provided.
    pub fn with_seed_optional(mut self, seed: Option<u64>) -> Self {
        if let Some(seed) = seed {
            self = self.with_seed(seed);
        }
        self
    }

    /// Sets the logging configuration.
    pub fn with_log(mut self, log: String) -> Self {
        self.log = Some(log);
        self
    }

    /// Sets the logging configuration if provided.
    pub fn with_log_optional(mut self, log: Option<String>) -> Self {
        if let Some(log) = log {
            self = self.with_log(log);
        }
        self
    }

    /// Sets the model to be used.
    pub fn with_model(mut self, model: ModelSelected) -> Self {
        self.model = Some(model);
        self
    }

    /// Set the API id presented to clients in single-model mode.
    pub fn with_model_id_override(mut self, id: impl Into<String>) -> Self {
        self.model_id_override = Some(id.into());
        self
    }

    /// Optional variant of [`Self::with_model_id_override`].
    pub fn with_model_id_override_optional(mut self, id: Option<String>) -> Self {
        if let Some(id) = id {
            self.model_id_override = Some(id);
        }
        self
    }

    /// Add a model to the multi-model configuration.
    pub fn with_model_config(mut self, model_config: ModelConfig) -> Self {
        self.models.push(model_config);
        self
    }

    /// Add multiple models to the multi-model configuration.
    pub fn with_model_configs(mut self, model_configs: Vec<ModelConfig>) -> Self {
        self.models.extend(model_configs);
        self
    }

    /// Set the default model ID to use when none is specified in requests.
    pub fn with_default_model_id(mut self, default_model_id: String) -> Self {
        self.default_model_id = Some(default_model_id);
        self
    }

    /// Add a model configuration.
    pub fn add_model_config(mut self, config: ModelConfig) -> Self {
        self.models.push(config);
        self
    }

    /// Add a model with just an ID and ModelSelected (convenience method).
    pub fn add_model(mut self, model_id: String, model: ModelSelected) -> Self {
        self.models.push(ModelConfig::new(model_id, model));
        self
    }

    /// Add a model with a custom alias used for API requests.
    pub fn add_model_with_alias(
        mut self,
        model_id: String,
        alias: String,
        model: ModelSelected,
    ) -> Self {
        self.models
            .push(ModelConfig::new(model_id, model).with_alias(alias));
        self
    }

    /// Sets the maximum number of concurrent sequences.
    pub fn with_max_seqs(mut self, max_seqs: usize) -> Self {
        self.max_seqs = max_seqs;
        self
    }

    pub fn with_encoder_cache_memory_bytes(mut self, max_bytes: usize) -> Self {
        assert!(
            max_bytes > 0,
            "encoder cache memory capacity must be nonzero"
        );
        self.encoder_cache_memory_bytes = Some(max_bytes);
        self
    }

    /// Sets the maximum number of tokens processed by one paged-attention scheduler step.
    pub fn with_max_num_batched_tokens(mut self, max_num_batched_tokens: NonZeroUsize) -> Self {
        self.max_num_batched_tokens = max_num_batched_tokens;
        self
    }

    /// Sets the maximum chunkable CUDA text-prompt tokens in one scheduler step.
    pub fn with_max_prefill_chunk_tokens(mut self, max_prefill_chunk_tokens: NonZeroUsize) -> Self {
        self.max_prefill_chunk_tokens = max_prefill_chunk_tokens;
        self
    }

    /// Sets the maximum decode steps before a waiting prefill batch is admitted.
    pub fn with_max_decode_steps_before_prefill(
        mut self,
        max_decode_steps_before_prefill: NonZeroUsize,
    ) -> Self {
        self.max_decode_steps_before_prefill = max_decode_steps_before_prefill;
        self
    }

    /// Sets whether to disable the key-value cache.
    pub fn with_no_kv_cache(mut self, no_kv_cache: bool) -> Self {
        self.no_kv_cache = no_kv_cache;
        self
    }

    /// Sets the chat template configuration.
    pub fn with_chat_template(mut self, chat_template: String) -> Self {
        self.chat_template = Some(chat_template);
        self
    }

    /// Sets the chat template configuration if provided.
    pub fn with_chat_template_optional(mut self, chat_template: Option<String>) -> Self {
        if let Some(chat_template) = chat_template {
            self = self.with_chat_template(chat_template);
        }
        self
    }

    /// Sets an explicit JINJA chat template file.
    pub fn with_jinja_explicit(mut self, jinja_explicit: String) -> Self {
        self.jinja_explicit = Some(jinja_explicit);
        self
    }

    /// Sets an explicit JINJA chat template file if provided.
    pub fn with_jinja_explicit_optional(mut self, jinja_explicit: Option<String>) -> Self {
        if let Some(jinja_explicit) = jinja_explicit {
            self = self.with_jinja_explicit(jinja_explicit);
        }
        self
    }

    /// Sets the runtime model context length.
    pub fn with_max_model_len(mut self, max_model_len: usize) -> Self {
        assert!(max_model_len > 0, "maximum model length must be nonzero");
        self.max_model_len = Some(max_model_len);
        self
    }

    /// Sets the runtime model context length if provided.
    pub fn with_max_model_len_optional(mut self, max_model_len: Option<usize>) -> Self {
        if let Some(max_model_len) = max_model_len {
            self = self.with_max_model_len(max_model_len);
        }
        self
    }

    /// Sets recursively merged Hugging Face config.json overrides.
    pub fn with_hf_config_overrides(mut self, overrides: HfConfigOverrides) -> Self {
        self.hf_config_overrides = Some(overrides);
        self
    }

    /// Sets Hugging Face config.json overrides if provided.
    pub fn with_hf_config_overrides_optional(
        mut self,
        overrides: Option<HfConfigOverrides>,
    ) -> Self {
        if let Some(overrides) = overrides {
            self = self.with_hf_config_overrides(overrides);
        }
        self
    }

    /// Sets the token source for authentication.
    pub fn with_token_source(mut self, token_source: TokenSource) -> Self {
        self.token_source = token_source;
        self
    }

    /// Sets whether to run in interactive mode.
    pub fn with_interactive_mode(mut self, interactive_mode: bool) -> Self {
        self.interactive_mode = interactive_mode;
        self
    }

    /// Sets the number of prefix caches to hold on the device.
    pub fn with_prefix_cache_n(mut self, prefix_cache_n: usize) -> Self {
        self.prefix_cache_n = prefix_cache_n;
        self
    }

    /// Sets the device layer mapping
    pub fn with_num_device_layers(mut self, num_device_layers: Vec<String>) -> Self {
        self.num_device_layers = Some(num_device_layers);
        self
    }

    /// Sets the device layer mapping if provided.
    pub fn with_num_device_layers_optional(
        mut self,
        num_device_layers: Option<Vec<String>>,
    ) -> Self {
        if let Some(num_device_layers) = num_device_layers {
            self = self.with_num_device_layers(num_device_layers);
        }
        self
    }

    /// Sets the in-situ quantization method.
    pub fn with_in_situ_quant(mut self, in_situ_quant: String) -> Self {
        self.in_situ_quant = Some(in_situ_quant);
        self
    }

    /// Sets the in-situ quantization method if provided.
    pub fn with_in_situ_quant_optional(mut self, in_situ_quant: Option<String>) -> Self {
        if let Some(in_situ_quant) = in_situ_quant {
            self = self.with_in_situ_quant(in_situ_quant);
        }
        self
    }

    /// Sets PagedAttention.
    ///
    /// Unlike other `with_PROP` or `with_PROP_optional` methods, this method
    /// sets the value to whatever `Option<bool>` is passed in as `None`, `Some(true)`
    /// and `Some(false)` have different implications.
    ///
    /// `None`: default behavior for target device (e.g. enable for CUDA/ROCm, disable for Metal)
    /// `Some(true)`: enable (if supported by target device)
    /// `Some(false)`: disable
    pub fn set_paged_attn(mut self, paged_attn: Option<bool>) -> Self {
        self.paged_attn = paged_attn;
        self
    }

    /// Sets the GPU memory allocation for PagedAttention KV cache.
    pub fn with_paged_attn_gpu_mem(mut self, paged_attn_gpu_mem: usize) -> Self {
        self.paged_attn_gpu_mem = Some(paged_attn_gpu_mem);
        self
    }

    /// Sets the GPU memory allocation for PagedAttention KV cache if provided.
    pub fn with_paged_attn_gpu_mem_optional(mut self, paged_attn_gpu_mem: Option<usize>) -> Self {
        if let Some(paged_attn_gpu_mem) = paged_attn_gpu_mem {
            self = self.with_paged_attn_gpu_mem(paged_attn_gpu_mem);
        }
        self
    }

    /// Sets the percentage of GPU memory to utilize for PagedAttention.
    pub fn with_paged_attn_gpu_mem_usage(mut self, paged_attn_gpu_mem_usage: f32) -> Self {
        self.paged_attn_gpu_mem_usage = Some(paged_attn_gpu_mem_usage);
        self
    }

    /// Sets the percentage of GPU memory to utilize for PagedAttention if provided.
    pub fn with_paged_attn_gpu_mem_usage_optional(
        mut self,
        paged_attn_gpu_mem_usage: Option<f32>,
    ) -> Self {
        if let Some(paged_attn_gpu_mem_usage) = paged_attn_gpu_mem_usage {
            self = self.with_paged_attn_gpu_mem_usage(paged_attn_gpu_mem_usage);
        }
        self
    }

    /// Sets the total context length for KV cache allocation.
    /// Overrides the model's native `max_seq_len` from GGUF metadata.
    pub fn with_context_len(mut self, context_len: usize) -> Self {
        self.context_len = Some(context_len);
        self
    }

    /// Sets the total context length for KV cache allocation if provided.
    pub fn with_context_len_optional(mut self, context_len: Option<usize>) -> Self {
        if let Some(context_len) = context_len {
            self = self.with_context_len(context_len);
        }
        self
    }

    /// Shrink-to-fit for the KV pool (see `fit_ctx`).
    pub fn with_fit_ctx(mut self, fit_ctx: bool) -> Self {
        self.fit_ctx = fit_ctx;
        self
    }

    /// Sets the block size for PagedAttention.
    pub fn with_paged_attn_block_size(mut self, paged_attn_block_size: usize) -> Self {
        self.paged_attn_block_size = Some(paged_attn_block_size);
        self
    }

    /// Sets the block size for PagedAttention.
    pub fn with_paged_attn_cache_type(mut self, cache_type: PagedCacheType) -> Self {
        self.paged_cache_type = cache_type;
        self
    }

    /// Per-side KV cache type overrides (`None` inherits the base type).
    pub fn with_paged_attn_kv_cache_types(
        mut self,
        k_cache_type: Option<PagedCacheType>,
        v_cache_type: Option<PagedCacheType>,
    ) -> Self {
        self.paged_k_cache_type = k_cache_type;
        self.paged_v_cache_type = v_cache_type;
        self
    }

    /// Attach an MTP assistant after the target model loads.
    pub fn with_mtp_config(mut self, config: MtpConfig) -> Self {
        self.mtp_config = Some(config);
        self
    }

    /// Attach an MTP assistant if provided.
    pub fn with_mtp_config_optional(mut self, config: Option<MtpConfig>) -> Self {
        if let Some(config) = config {
            self = self.with_mtp_config(config);
        }
        self
    }

    /// Fallback MTP config for per-entry opt-ins when the global flag is off.
    pub fn with_mtp_config_fallback_optional(mut self, config: Option<MtpConfig>) -> Self {
        self.mtp_entry_fallback = config;
        self
    }

    /// Router policy for demand-load eviction and load-wait behavior.
    pub fn with_router_policy(mut self, policy: mistralrs_core::RouterPolicy) -> Self {
        self.router_policy = policy;
        self
    }

    /// Set prefill chunk size in tokens for paged attention.
    pub fn with_prefill_chunk_size(mut self, size: usize) -> Self {
        self.prefill_chunk_size = size;
        self
    }

    /// Set prefill chunk size if provided.
    pub fn with_prefill_chunk_size_optional(mut self, size: Option<usize>) -> Self {
        if let Some(size) = size {
            self.prefill_chunk_size = size;
        }
        self
    }

    /// Disable EOS token stopping (generate until max_len regardless of EOS).
    pub fn with_disable_eos_stop(mut self, disable: bool) -> Self {
        self.disable_eos_stop = disable;
        self
    }

    /// Sets the block size for PagedAttention if provided.
    pub fn with_paged_attn_block_size_optional(
        mut self,
        paged_attn_block_size: Option<usize>,
    ) -> Self {
        if let Some(paged_attn_block_size) = paged_attn_block_size {
            self = self.with_paged_attn_block_size(paged_attn_block_size);
        }
        self
    }

    /// Sets whether to force CPU-only execution.
    pub fn with_cpu(mut self, cpu: bool) -> Self {
        self.cpu = cpu;
        self
    }

    /// Set the explicit device ("cpu", "cuda:N", "hip:N"); parsed and
    /// validated eagerly so config errors surface at boot. Overrides
    /// auto-selection; `--cpu` and an explicit non-cpu device conflict.
    pub fn with_device_str(mut self, device: impl Into<String>) -> Result<Self> {
        let spec = mistralrs_core::device_spec::DeviceSpec::parse(&device.into())
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        self.device_spec = Some(spec);
        Ok(self)
    }

    pub fn with_device_spec(
        mut self,
        spec: Option<mistralrs_core::device_spec::DeviceSpec>,
    ) -> Self {
        self.device_spec = spec;
        self
    }

    /// Sets whether to enable web search functionality.
    pub fn with_enable_search(mut self, enable_search: bool) -> Self {
        self.enable_search = enable_search;
        self
    }

    /// Sets the embedding model used for web search assistance.
    pub fn with_search_embedding_model(
        mut self,
        search_embedding_model: SearchEmbeddingModel,
    ) -> Self {
        self.search_embedding_model = Some(search_embedding_model);
        self
    }

    /// Override the search function used when `web_search_options` is enabled.
    pub fn with_search_callback(mut self, callback: Arc<SearchCallback>) -> Self {
        self.search_callback = Some(callback);
        self
    }

    /// Sets the MCP client configuration.
    pub fn with_mcp_config(mut self, mcp_config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(mcp_config);
        self
    }

    /// Sets the MCP client configuration if provided.
    pub fn with_mcp_config_optional(mut self, mcp_config: Option<McpClientConfig>) -> Self {
        if let Some(mcp_config) = mcp_config {
            self = self.with_mcp_config(mcp_config);
        }
        self
    }

    /// Sets the Python code execution configuration.
    pub fn with_code_exec_config(mut self, config: mistralrs_core::CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    /// Sets the Python code execution configuration if present.
    pub fn with_code_exec_config_optional(
        mut self,
        config: Option<mistralrs_core::CodeExecutionConfig>,
    ) -> Self {
        self.code_exec_config = config;
        self
    }

    pub fn with_shell_config(mut self, config: mistralrs_core::ShellConfig) -> Self {
        self.shell_config = Some(config);
        self
    }

    pub fn with_shell_config_optional(
        mut self,
        config: Option<mistralrs_core::ShellConfig>,
    ) -> Self {
        self.shell_config = config;
        self
    }

    /// Builds the configured mistral.rs instance.
    ///
    /// ### Examples
    ///
    /// ```ignore
    /// use mistralrs_server_core::mistralrs_for_server_builder::MistralRsForServerBuilder;
    ///
    /// let shared_mistralrs = MistralRsForServerBuilder::new()
    ///     .with_model(model)
    ///     .with_in_situ_quant("8".to_string())
    ///     .set_paged_attn(Some(true))
    ///     .build()
    ///     .await?;
    /// ```
    pub async fn build(self) -> Result<SharedMistralRsState> {
        candle_core::utils::init_global_threadpool();
        // Determine if we're in single-model or multi-model mode
        if !self.models.is_empty() {
            self.build_multi_model().await
        } else {
            self.build_single_model().await
        }
    }

    /// Build a single-model instance (legacy mode)
    async fn build_single_model(mut self) -> Result<SharedMistralRsState> {
        let mtp_runtime = MtpRuntimeConfig::new(self.prefix_cache_n);
        let model = self.model.context("Model was None")?;

        let tgt_non_granular_index = get_tgt_non_granular_index(&model);
        let dtype = get_model_dtype(&model)?;
        let auto_device_map_params = get_auto_device_map_params(&model)?;

        if tgt_non_granular_index.is_some() {
            self.max_seqs = 1;
        }

        let device = if let Some(device) = self.device {
            device
        } else {
            init_device(self.cpu, self.device_spec.as_ref(), self.seed)?
        };

        let mapper = init_mapper(&self.num_device_layers, &auto_device_map_params);
        let paged_attn = configure_paged_attn(&device, self.paged_attn);

        let cache_config = reserve_external_mtp_memory_with_runtime(
            init_cache_config(
                self.paged_attn_block_size,
                self.paged_attn_gpu_mem,
                self.paged_attn_gpu_mem_usage,
                self.context_len,
                self.paged_cache_type,
                self.paged_k_cache_type,
                self.paged_v_cache_type,
                !paged_attn,
            )?
            .map(|config| config.with_serving_capacity(self.max_seqs))
            .transpose()?
            .map(|config| config.with_recurrent_prefix_capacity(self.prefix_cache_n))
            .map(|config| config.with_fit_ctx(self.fit_ctx)),
            self.mtp_config.as_ref(),
            mtp_runtime,
            &dtype,
            &device,
        )?;

        // Clone values needed for loader config before they're moved
        let model_for_config = model.clone();
        let token_source_for_config = self.token_source.clone();
        let mapper_for_config = mapper.clone();
        let chat_template_for_config = self.chat_template.clone();
        let jinja_explicit_for_config = self.jinja_explicit.clone();
        let hf_config_overrides_for_config = self.hf_config_overrides.clone();

        // Configure this last to prevent arg moves
        let loader: Box<dyn Loader> = LoaderBuilder::new(model)
            .with_no_kv_cache(self.no_kv_cache)
            .with_chat_template(self.chat_template)
            .with_jinja_explicit(self.jinja_explicit)
            .with_max_model_len(self.max_model_len)
            .with_hf_config_overrides(self.hf_config_overrides)
            .with_mtp(self.mtp_config.as_ref().is_some_and(MtpConfig::is_builtin))
            .with_expert_device(self.expert_device.clone())
            .with_expert_hot_cache_mb(self.expert_hot_cache_mb)
            .with_encoder_cache_memory_bytes(self.encoder_cache_memory_bytes)
            .build()?;

        mistralrs_instance_info(&*loader);

        if self.prefill_chunk_size > 0 {
            mistralrs_core::set_override_prefill_chunk_size(self.prefill_chunk_size);
        }

        let isq = self
            .in_situ_quant
            .as_ref()
            .map(|isq| parse_isq_value(isq, Some(&device)).map_err(|e| anyhow::anyhow!("{e}")))
            .transpose()?;

        let pipeline: LoadedPipeline = loader.load_model_from_hf(
            None,
            self.token_source,
            &dtype,
            &device,
            false,
            mapper,
            isq,
            cache_config,
        )?;
        info!("Model loaded.");

        if let Some(mtp_config) = self.mtp_config.clone() {
            let draft_head_isq = mtp_config.draft_lm_head_isq.or(isq);
            pipeline.lock().await.attach_speculative_with_runtime(
                mistralrs_core::SpeculativeConfig::Mtp(
                    mtp_config.with_draft_lm_head_isq(draft_head_isq),
                ),
                mtp_runtime,
            )?;
        }

        let scheduler_config = init_scheduler_config(
            &cache_config,
            &pipeline,
            self.max_seqs,
            self.max_num_batched_tokens.get(),
            self.max_prefill_chunk_tokens.get(),
            self.max_decode_steps_before_prefill.get(),
        )
        .await;

        let search_embedding_model =
            get_search_embedding_model(self.enable_search, self.search_embedding_model);

        // Create loader config for unload/reload support
        let loader_config = ModelLoaderConfig {
            model_selected: model_for_config,
            token_source: token_source_for_config,
            hf_revision: None,
            dtype,
            device: device.clone(),
            device_map_setting: mapper_for_config,
            isq,
            paged_attn_config: cache_config,
            silent: false,
            chat_template: chat_template_for_config,
            jinja_explicit: jinja_explicit_for_config,
            max_model_len: self.max_model_len,
            hf_config_overrides: hf_config_overrides_for_config,
            mtp_config: self.mtp_config.clone(),
            expert_device: self.expert_device.clone(),
            expert_hot_cache_mb: self.expert_hot_cache_mb,
            encoder_cache_memory_bytes: self.encoder_cache_memory_bytes,
        };

        let mut builder = MistralRsBuilder::new(
            pipeline,
            scheduler_config,
            !self.interactive_mode,
            search_embedding_model,
        )
        .with_opt_log(self.log)
        .with_no_kv_cache(self.no_kv_cache)
        .with_prefix_cache_n(self.prefix_cache_n)
        .with_disable_eos_stop(self.disable_eos_stop)
        .with_router_policy(self.router_policy)
        .with_loader_config(loader_config);

        if let Some(id) = self.model_id_override {
            builder = builder.with_model_id(id);
        }

        // Add MCP client configuration if provided
        if let Some(mcp_config) = self.mcp_client_config {
            builder = builder.with_mcp_client(mcp_config);
        }

        if let Some(code_exec_config) = self.code_exec_config {
            builder = builder.with_code_execution(code_exec_config);
        }
        if let Some(shell_config) = self.shell_config {
            builder = builder.with_shell_execution(shell_config);
        }

        let mistralrs = builder.build().await;

        Ok(mistralrs)
    }

    /// Resolve the effective MTP config for one model entry (see the free
    /// function below for semantics).
    fn resolve_entry_mtp(
        &self,
        entry_mtp: Option<bool>,
        entry_mtp_n_predict: Option<usize>,
        config_key: &str,
    ) -> Result<Option<MtpConfig>> {
        resolve_entry_mtp_config(
            &self.mtp_config,
            &self.mtp_entry_fallback,
            entry_mtp,
            entry_mtp_n_predict,
            config_key,
        )
    }

    /// Resolve the effective serving concurrency for one entry. `None`
    /// inherits the global `[runtime] max_seqs`.
    fn resolve_entry_max_seqs(&self, model_config: &ModelConfig) -> usize {
        model_config.max_seqs.unwrap_or(self.max_seqs)
    }

    /// Resolve the effective recurrent prefix-cache depth for one entry.
    /// `None` inherits the global `[runtime] prefix_cache_n`.
    fn resolve_entry_prefix_cache_n(&self, model_config: &ModelConfig) -> usize {
        model_config.prefix_cache_n.unwrap_or(self.prefix_cache_n)
    }

    /// Resolve the effective paged cache config for one entry. A per-entry
    /// `cache_type` resets side inheritance to that base; a per-entry side
    /// falls back to the global side override, else the effective base.
    /// Per-entry `context_len` / `paged_attn_gpu_mem` / `fit_ctx`
    /// override the corresponding globals the same way.
    fn resolve_entry_cache_config(
        &self,
        model_config: &ModelConfig,
        no_paged_attn: bool,
    ) -> Result<Option<PagedAttentionConfig>> {
        let (base_type, inherit_k, inherit_v) = match model_config.cache_type {
            Some(base) => (base, None, None),
            None => (
                self.paged_cache_type,
                self.paged_k_cache_type,
                self.paged_v_cache_type,
            ),
        };
        let Some(config) = init_cache_config(
            self.paged_attn_block_size,
            model_config.paged_attn_gpu_mem.or(self.paged_attn_gpu_mem),
            self.paged_attn_gpu_mem_usage,
            model_config.context_len.or(self.context_len),
            base_type,
            model_config.k_cache_type.or(inherit_k),
            model_config.v_cache_type.or(inherit_v),
            no_paged_attn,
        )?
        else {
            return Ok(None);
        };
        Ok(Some(
            config
                .with_serving_capacity(self.resolve_entry_max_seqs(model_config))?
                .with_recurrent_prefix_capacity(self.resolve_entry_prefix_cache_n(model_config))
                .with_fit_ctx(model_config.fit_ctx.unwrap_or(self.fit_ctx)),
        ))
    }

    /// Register one lazy entry as unloaded (weights load on first request).
    /// Mirrors the eager path's addressability: alias or config key resolves
    /// from boot; the pipeline name is unknown until first load.
    async fn register_lazy_entry(
        &self,
        shared: &LazyRegisterShared<'_>,
        model_config: &ModelConfig,
        registered_ids: &mut HashSet<String>,
        used_names: &mut HashSet<String>,
        loaded_model_ids: &mut Vec<String>,
    ) -> Result<()> {
        // No pipeline name exists pre-load, so the alias (or config
        // key) is the canonical ID. The pipeline name is not
        // registered as an alias; address lazy models by these.
        let primary_id = model_config
            .alias
            .clone()
            .unwrap_or_else(|| model_config.model_id.clone());

        if !registered_ids.insert(primary_id.clone()) {
            anyhow::bail!(
                "Model ID conflict: '{}' is already registered (config key: {}).",
                primary_id,
                model_config.model_id
            );
        }
        used_names.insert(primary_id.clone());

        let model = model_config.model.clone();
        let model_category = model.category();
        let dtype = get_model_dtype(&model)?;
        let auto_device_map_params = get_auto_device_map_params(&model)?;
        let chat_template = model_config
            .chat_template
            .clone()
            .or(self.chat_template.clone());
        let jinja_explicit = model_config
            .jinja_explicit
            .clone()
            .or(self.jinja_explicit.clone());
        let max_model_len = model_config.max_model_len.or(self.max_model_len);
        let hf_config_overrides = model_config
            .hf_config_overrides
            .clone()
            .or(self.hf_config_overrides.clone());
        let mapper_for_config = init_mapper(
            &model_config
                .num_device_layers
                .clone()
                .or(self.num_device_layers.clone()),
            &auto_device_map_params,
        );
        let isq = model_config
            .in_situ_quant
            .as_ref()
            .or(self.in_situ_quant.as_ref())
            .map(|isq| {
                parse_isq_value(isq, Some(shared.device)).map_err(|e| anyhow::anyhow!("{e}"))
            })
            .transpose()?;

        // Full requested budget, not a fair-share slice (none was
        // reserved above). Reload swaps in the realized config.
        let entry_cache_config =
            self.resolve_entry_cache_config(model_config, shared.no_paged_attn)?;
        let entry_max_seqs = self.resolve_entry_max_seqs(model_config);
        let scheduler_config = match entry_cache_config {
            Some(config) => SchedulerConfig::PagedAttentionPlanned {
                max_num_seqs: entry_max_seqs,
                max_num_batched_tokens: self.max_num_batched_tokens.get(),
                max_prefill_chunk_tokens: self.max_prefill_chunk_tokens.get(),
                max_decode_steps_before_prefill: self.max_decode_steps_before_prefill.get(),
                config,
            },
            None => SchedulerConfig::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(entry_max_seqs.try_into().unwrap()),
            },
        };
        let engine_config = mistralrs_core::EngineConfig {
            no_kv_cache: self.no_kv_cache,
            no_prefix_cache: false,
            prefix_cache_n: self.resolve_entry_prefix_cache_n(model_config),
            prefill_chunk_size: if self.prefill_chunk_size == 0 {
                None
            } else {
                Some(self.prefill_chunk_size)
            },
            disable_eos_stop: self.disable_eos_stop,
            throughput_logging_enabled: !self.interactive_mode,
            search_embedding_model: shared.search_embedding_model,
            search_callback: self.search_callback.clone(),
            tool_callbacks: HashMap::new(),
        };
        let entry_mtp_config = resolve_entry_mtp_config(
            &self.mtp_config,
            &self.mtp_entry_fallback,
            model_config.mtp,
            model_config.mtp_n_predict,
            &model_config.model_id,
        )?;
        let loader_config = ModelLoaderConfig {
            model_selected: model,
            token_source: self.token_source.clone(),
            hf_revision: None,
            dtype,
            device: shared.device.clone(),
            device_map_setting: mapper_for_config,
            isq,
            paged_attn_config: entry_cache_config,
            silent: false,
            chat_template,
            jinja_explicit,
            max_model_len,
            hf_config_overrides,
            // Reload attaches the draft head from this config
            // (builtin needs no extra reservation: reserve_* is a
            // no-op for it).
            mtp_config: entry_mtp_config,
            expert_device: model_config.expert_device.clone(),
            expert_hot_cache_mb: model_config.expert_hot_cache_mb,
            encoder_cache_memory_bytes: model_config
                .encoder_cache_memory_bytes
                .map(NonZeroUsize::get)
                .or(self.encoder_cache_memory_bytes),
        };
        shared
            .mistralrs
            .add_unloaded_model(
                primary_id.clone(),
                mistralrs_core::UnloadedModelState {
                    loader_config,
                    scheduler_config,
                    engine_config,
                    mcp_client_config: self.mcp_client_config.clone(),
                    category: Some(model_category),
                    mistralrs_config: None,
                },
            )
            .map_err(|e| anyhow::anyhow!("Failed to register lazy model {primary_id}: {e}"))?;

        // Addressable by config key too (mirrors the eager path's
        // pipeline-name alias; the real pipeline name is unknown
        // until first load). A duplicate config key keeps its first
        // registration; the model stays reachable via its alias.
        if model_config.model_id != primary_id {
            if used_names.insert(model_config.model_id.clone()) {
                shared
                    .mistralrs
                    .register_model_alias(model_config.model_id.clone(), &primary_id)
                    .map_err(|e| anyhow::anyhow!(e))?;
            } else {
                info!(
                    "Config key '{}' already registered; model `{}` reachable by alias only",
                    model_config.model_id, primary_id
                );
            }
        }

        info!(
            "Model `{}` registered as unloaded/lazy (from config key: {})",
            primary_id, model_config.model_id
        );
        loaded_model_ids.push(primary_id);
        Ok(())
    }

    /// Build a multi-model instance
    async fn build_multi_model(mut self) -> Result<SharedMistralRsState> {
        if self.models.is_empty() {
            anyhow::bail!("No models configured for multi-model mode");
        }
        if self.models.iter().all(|m| m.lazy) {
            return self.build_all_lazy().await;
        }
        mistralrs_core::distributed::begin_tensor_parallel_session(self.models.len())?;

        // Use the first model as the base configuration
        let first_model = &self.models[0];
        if first_model.lazy {
            anyhow::bail!(
                "Model '{}' is marked lazy, but the first model seeds the instance and must load eagerly. Put an eager model first or mark every model lazy.",
                first_model.model_id
            );
        }
        // Resolve before `self.device` is moved out below.
        let first_mtp_config = self.resolve_entry_mtp(
            first_model.mtp,
            first_model.mtp_n_predict,
            &first_model.model_id,
        )?;
        let first_max_seqs = self.resolve_entry_max_seqs(first_model);
        let first_mtp_runtime =
            MtpRuntimeConfig::new(self.resolve_entry_prefix_cache_n(first_model));
        let model = first_model.model.clone();
        let model_for_config = model.clone();
        let first_chat_template = first_model
            .chat_template
            .clone()
            .or(self.chat_template.clone());
        let first_jinja_explicit = first_model
            .jinja_explicit
            .clone()
            .or(self.jinja_explicit.clone());
        let first_max_model_len = first_model.max_model_len.or(self.max_model_len);
        let first_hf_config_overrides = first_model
            .hf_config_overrides
            .clone()
            .or(self.hf_config_overrides.clone());

        let tgt_non_granular_index = get_tgt_non_granular_index(&model);
        let dtype = get_model_dtype(&model)?;
        let auto_device_map_params = get_auto_device_map_params(&model)?;

        if tgt_non_granular_index.is_some() {
            self.max_seqs = 1;
        }

        // Cloned, not moved: the lazy loop below calls back into `self`.
        // The first model's explicit device wins over the global spec.
        let device = if let Some(device) = self.device.clone() {
            device
        } else {
            let first_spec = first_model.device_spec.or(self.device_spec);
            init_device(self.cpu, first_spec.as_ref(), self.seed)?
        };

        // Create the first model's pipeline
        let first_encoder_cache_memory_bytes = first_model
            .encoder_cache_memory_bytes
            .map(NonZeroUsize::get)
            .or(self.encoder_cache_memory_bytes);
        let loader: Box<dyn Loader> = LoaderBuilder::new(model)
            .with_no_kv_cache(self.no_kv_cache)
            .with_chat_template(first_chat_template.clone())
            .with_jinja_explicit(first_jinja_explicit.clone())
            .with_max_model_len(first_max_model_len)
            .with_hf_config_overrides(first_hf_config_overrides.clone())
            .with_mtp(first_mtp_config.as_ref().is_some_and(MtpConfig::is_builtin))
            .with_expert_device(first_model.expert_device.clone())
            .with_expert_hot_cache_mb(first_model.expert_hot_cache_mb)
            .with_encoder_cache_memory_bytes(first_encoder_cache_memory_bytes)
            .build()?;

        mistralrs_instance_info(&*loader);

        if self.prefill_chunk_size > 0 {
            mistralrs_core::set_override_prefill_chunk_size(self.prefill_chunk_size);
        }

        let mapper = init_mapper(
            &first_model
                .num_device_layers
                .clone()
                .or(self.num_device_layers.clone()),
            &auto_device_map_params,
        );
        let mapper_for_config = mapper.clone();
        let paged_attn = configure_paged_attn(&device, self.paged_attn);

        let entry_cache_configs: Vec<Option<PagedAttentionConfig>> = self
            .models
            .iter()
            .map(|m| {
                if m.lazy {
                    Ok(None)
                } else {
                    self.resolve_entry_cache_config(m, !paged_attn)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let mut paged_kv_plan = plan_paged_kv(
            &self
                .models
                .iter()
                .zip(&entry_cache_configs)
                // Lazy models hold no KV cache until loaded; giving them a
                // fair-share slice would shrink every eager model's budget.
                .map(|(m, config)| PagedKvModelRequest {
                    paged_attn: if m.lazy { None } else { *config },
                    max_num_seqs: self.resolve_entry_max_seqs(m),
                })
                .collect::<Vec<_>>(),
            Default::default(),
        )?;
        if let Some(first) = paged_kv_plan.paged_attn.first_mut() {
            *first = reserve_external_mtp_memory_with_runtime(
                *first,
                first_mtp_config.as_ref(),
                first_mtp_runtime,
                &dtype,
                &device,
            )?;
        }
        let first_cache_config = paged_kv_plan.paged_attn[0];

        let isq = first_model
            .in_situ_quant
            .as_ref()
            .or(self.in_situ_quant.as_ref())
            .map(|isq| parse_isq_value(isq, Some(&device)).map_err(|e| anyhow::anyhow!("{e}")))
            .transpose()?;

        let mut loaded_model_ids = Vec::new();
        let mut registered_ids = HashSet::new();
        // Every primary ID plus every registered alias. Key-alias
        // registration consults this so duplicate config keys (two entries
        // sharing one model_id) degrade to alias-only addressing with a log
        // line instead of failing the boot.
        let mut used_names = HashSet::new();

        let pipeline: LoadedPipeline = loader.load_model_from_hf(
            None,
            self.token_source.clone(),
            &dtype,
            &device,
            false,
            mapper,
            isq,
            first_cache_config,
        )?;
        if let Some(mtp_config) = first_mtp_config.clone() {
            let draft_head_isq = mtp_config.draft_lm_head_isq.or(isq);
            pipeline.lock().await.attach_speculative_with_runtime(
                mistralrs_core::SpeculativeConfig::Mtp(
                    mtp_config.with_draft_lm_head_isq(draft_head_isq),
                ),
                first_mtp_runtime,
            )?;
        }
        let first_pipeline_name = pipeline.lock().await.name();
        let first_primary_id = first_model
            .alias
            .clone()
            .unwrap_or_else(|| first_pipeline_name.clone());

        if !registered_ids.insert(first_primary_id.clone()) {
            anyhow::bail!(
                "Model ID conflict: '{}' is already registered (config key: {}).",
                first_primary_id,
                first_model.model_id
            );
        }

        if first_primary_id == first_pipeline_name {
            info!(
                "First model loaded: `{}` (from config key: {})",
                first_primary_id, first_model.model_id
            );
        } else {
            info!(
                "First model loaded: `{}` (pipeline: `{}`; config key: {})",
                first_primary_id, first_pipeline_name, first_model.model_id
            );
        }
        loaded_model_ids.push(first_primary_id.clone());

        let scheduler_config = init_scheduler_config(
            &first_cache_config,
            &pipeline,
            first_max_seqs,
            self.max_num_batched_tokens.get(),
            self.max_prefill_chunk_tokens.get(),
            self.max_decode_steps_before_prefill.get(),
        )
        .await;
        let search_embedding_model =
            get_search_embedding_model(self.enable_search, self.search_embedding_model);
        let first_loader_config = ModelLoaderConfig {
            model_selected: model_for_config,
            token_source: self.token_source.clone(),
            hf_revision: None,
            dtype,
            device: device.clone(),
            device_map_setting: mapper_for_config,
            isq,
            paged_attn_config: first_cache_config,
            silent: false,
            chat_template: first_chat_template,
            jinja_explicit: first_jinja_explicit,
            max_model_len: first_max_model_len,
            hf_config_overrides: first_hf_config_overrides,
            mtp_config: first_mtp_config.clone(),
            expert_device: None,
            expert_hot_cache_mb: None,
            encoder_cache_memory_bytes: first_encoder_cache_memory_bytes,
        };

        // Create the first MistralRs instance with the first model
        let mut builder = MistralRsBuilder::new(
            pipeline,
            scheduler_config.clone(),
            !self.interactive_mode,
            search_embedding_model,
        )
        .with_opt_log(self.log.clone())
        .with_no_kv_cache(self.no_kv_cache)
        .with_prefix_cache_n(self.resolve_entry_prefix_cache_n(first_model))
        .with_disable_eos_stop(self.disable_eos_stop)
        .with_deferred_daemon_start(true)
        .with_router_policy(self.router_policy)
        .with_loader_config(first_loader_config);
        if first_primary_id != first_pipeline_name {
            builder = builder.with_model_id(first_primary_id.clone());
        }

        // Add MCP client configuration if provided
        if let Some(mcp_config) = self.mcp_client_config.clone() {
            builder = builder.with_mcp_client(mcp_config);
        }

        if let Some(code_exec_config) = self.code_exec_config.clone() {
            builder = builder.with_code_execution(code_exec_config);
        }
        if let Some(shell_config) = self.shell_config.clone() {
            builder = builder.with_shell_execution(shell_config);
        }

        let mistralrs = builder.build().await;

        if let Some(alias) = first_model.alias.as_ref() {
            if alias != &first_pipeline_name {
                mistralrs
                    .register_model_alias(first_pipeline_name.clone(), &first_primary_id)
                    .map_err(|e| anyhow::anyhow!(e))?;
                used_names.insert(first_pipeline_name.clone());
            }
        }
        used_names.insert(first_primary_id.clone());

        // Load additional models
        for (model_index, model_config) in self.models.iter().enumerate().skip(1) {
            info!(
                "Loading additional model from config key: {}",
                model_config.model_id
            );

            // Per-model device: the entry's explicit spec wins over the
            // shared device (global spec or auto), with a caps log line.
            // A lazy entry whose hardware is absent (e.g. a cuda:0 alias
            // with no NVIDIA card) stays unregistered with a loud warn
            // instead of aborting boot; requests to it fail ModelNotFound.
            let entry_device = match model_config.device_spec {
                Some(spec) => match mistralrs_core::device_spec::resolve_and_report(Some(&spec)) {
                    Ok(device) => device,
                    Err(err) if model_config.lazy => {
                        warn!(
                                "Skipping lazy model '{}': device unavailable ({}); restart with the hardware present to serve it",
                                model_config.model_id, err,
                            );
                        continue;
                    }
                    Err(err) => return Err(err.into()),
                },
                None => device.clone(),
            };

            if model_config.lazy {
                let shared = LazyRegisterShared {
                    mistralrs: &mistralrs,
                    device: &entry_device,
                    no_paged_attn: !paged_attn,
                    search_embedding_model,
                };
                self.register_lazy_entry(
                    &shared,
                    model_config,
                    &mut registered_ids,
                    &mut used_names,
                    &mut loaded_model_ids,
                )
                .await?;
                continue;
            }

            if model_config.mtp == Some(true) {
                anyhow::bail!(
                    "Model '{}' requests MTP, which is currently supported for the first model and lazy entries only.",
                    model_config.model_id
                );
            }

            let model = model_config.model.clone();
            let model_for_config = model.clone();
            let dtype = get_model_dtype(&model)?;
            let auto_device_map_params = get_auto_device_map_params(&model)?;
            let chat_template = model_config
                .chat_template
                .clone()
                .or(self.chat_template.clone());
            let jinja_explicit = model_config
                .jinja_explicit
                .clone()
                .or(self.jinja_explicit.clone());
            let max_model_len = model_config.max_model_len.or(self.max_model_len);
            let hf_config_overrides = model_config
                .hf_config_overrides
                .clone()
                .or(self.hf_config_overrides.clone());

            let loader: Box<dyn Loader> = LoaderBuilder::new(model)
                .with_no_kv_cache(self.no_kv_cache)
                .with_chat_template(chat_template.clone())
                .with_jinja_explicit(jinja_explicit.clone())
                .with_max_model_len(max_model_len)
                .with_hf_config_overrides(hf_config_overrides.clone())
                .with_expert_device(model_config.expert_device.clone())
                .with_expert_hot_cache_mb(model_config.expert_hot_cache_mb)
                .with_encoder_cache_memory_bytes(
                    model_config
                        .encoder_cache_memory_bytes
                        .map(NonZeroUsize::get)
                        .or(self.encoder_cache_memory_bytes),
                )
                .build()?;

            let mapper = init_mapper(
                &model_config
                    .num_device_layers
                    .clone()
                    .or(self.num_device_layers.clone()),
                &auto_device_map_params,
            );
            let mapper_for_config = mapper.clone();

            let isq = model_config
                .in_situ_quant
                .as_ref()
                .or(self.in_situ_quant.as_ref())
                .map(|isq| {
                    parse_isq_value(isq, Some(&entry_device)).map_err(|e| anyhow::anyhow!("{e}"))
                })
                .transpose()?;

            let paged_attn_config = paged_kv_plan.paged_attn[model_index];
            let pipeline: LoadedPipeline = loader.load_model_from_hf(
                None,
                self.token_source.clone(),
                &dtype,
                &entry_device,
                false,
                mapper,
                isq,
                paged_attn_config,
            )?;

            // Each model gets its own scheduler
            let scheduler_config = init_scheduler_config(
                &paged_kv_plan.paged_attn[model_index],
                &pipeline,
                self.resolve_entry_max_seqs(model_config),
                self.max_num_batched_tokens.get(),
                self.max_prefill_chunk_tokens.get(),
                self.max_decode_steps_before_prefill.get(),
            )
            .await;

            // Use the pipeline's name() as the canonical ID, but allow an alias.
            let pipeline_name = pipeline.lock().await.name();
            let primary_id = model_config
                .alias
                .clone()
                .unwrap_or_else(|| pipeline_name.clone());

            if !registered_ids.insert(primary_id.clone()) {
                anyhow::bail!(
                    "Model ID conflict: '{}' is already registered (config key: {}).",
                    primary_id,
                    model_config.model_id
                );
            }
            used_names.insert(primary_id.clone());

            // Add the model to the MistralRs instance
            let engine_config = mistralrs_core::EngineConfig {
                no_kv_cache: self.no_kv_cache,
                no_prefix_cache: false,
                prefix_cache_n: self.resolve_entry_prefix_cache_n(model_config),
                prefill_chunk_size: if self.prefill_chunk_size == 0 {
                    None
                } else {
                    Some(self.prefill_chunk_size)
                },
                disable_eos_stop: self.disable_eos_stop,
                throughput_logging_enabled: !self.interactive_mode,
                search_embedding_model,
                search_callback: self.search_callback.clone(),
                tool_callbacks: HashMap::new(),
            };

            let loader_config = ModelLoaderConfig {
                model_selected: model_for_config,
                token_source: self.token_source.clone(),
                hf_revision: None,
                dtype,
                device: device.clone(),
                device_map_setting: mapper_for_config,
                isq,
                paged_attn_config,
                silent: false,
                chat_template,
                jinja_explicit,
                max_model_len,
                hf_config_overrides,
                mtp_config: None,
                expert_device: None,
                expert_hot_cache_mb: None,
                encoder_cache_memory_bytes: model_config
                    .encoder_cache_memory_bytes
                    .map(NonZeroUsize::get)
                    .or(self.encoder_cache_memory_bytes),
            };
            let mut add_model_config = mistralrs_core::AddModelConfig::new(engine_config)
                .with_loader_config(loader_config);
            if let Some(mcp_config) = self.mcp_client_config.clone() {
                add_model_config = add_model_config.with_mcp_config(mcp_config);
            }
            if let Some(code_exec_config) = self.code_exec_config.clone() {
                add_model_config = add_model_config.with_code_execution(code_exec_config);
            }
            if let Some(shell_config) = self.shell_config.clone() {
                add_model_config = add_model_config.with_shell_execution(shell_config);
            }

            mistralrs
                .add_model(
                    primary_id.clone(),
                    pipeline,
                    scheduler_config.clone(),
                    add_model_config,
                )
                .await
                .map_err(|e| anyhow::anyhow!("Failed to add model {}: {}", primary_id, e))?;

            if let Some(alias) = model_config.alias.as_ref() {
                if alias != &pipeline_name {
                    mistralrs
                        .register_model_alias(pipeline_name.clone(), &primary_id)
                        .map_err(|e| anyhow::anyhow!(e))?;
                    used_names.insert(pipeline_name.clone());
                }
            }

            if primary_id == pipeline_name {
                info!(
                    "Model `{}` registered successfully (from config key: {})",
                    primary_id, model_config.model_id
                );
            } else {
                info!(
                    "Model `{}` registered successfully (pipeline: `{}`; config key: {})",
                    primary_id, pipeline_name, model_config.model_id
                );
            }
            loaded_model_ids.push(primary_id);
        }

        // Set the default model if specified
        if let Some(ref default_model_id) = self.default_model_id {
            mistralrs
                .set_default_model_id(default_model_id)
                .map_err(|e| anyhow::anyhow!("Failed to set default model: {}", e))?;
        }

        // Log all models registered (eager loaded + lazy unloaded)
        info!("All models registered: `{}`", loaded_model_ids.join("`, `"));

        // Log default model
        if let Some(ref default_id) = self.default_model_id {
            info!("Default model: {}", default_id);
        } else {
            info!(
                "Default model: {} (first model, from config key: {})",
                loaded_model_ids[0], self.models[0].model_id
            );
        }

        if mistralrs_core::distributed::is_daemon() {
            mistralrs.run_daemon_replicator_forever();
        }

        Ok(mistralrs)
    }

    /// All-lazy boot: no seed engine. Every entry registers unloaded, so
    /// metadata routes answer immediately and weights load on first request.
    async fn build_all_lazy(self) -> Result<SharedMistralRsState> {
        if mistralrs_core::distributed::is_daemon() {
            anyhow::bail!(
                "All-lazy boot cannot seed a daemon replicator; put an eager model first."
            );
        }
        mistralrs_core::distributed::begin_tensor_parallel_session(self.models.len())?;

        let device = if let Some(device) = self.device.clone() {
            device
        } else {
            init_device(self.cpu, self.device_spec.as_ref(), self.seed)?
        };
        let paged_attn = configure_paged_attn(&device, self.paged_attn);

        let mistralrs =
            mistralrs_core::MistralRs::new_headless(self.router_policy, self.log.clone());
        let search_embedding_model =
            get_search_embedding_model(self.enable_search, self.search_embedding_model);
        let mut registered_ids = HashSet::new();
        let mut used_names = HashSet::new();
        let mut loaded_model_ids = Vec::new();
        for model_config in &self.models {
            info!(
                "Registering lazy model from config key: {}",
                model_config.model_id
            );
            // Per-model device: the entry's explicit spec wins over the
            // shared device (global spec or auto), with a caps log line.
            // Without this the all-lazy path silently drops per-model
            // `device` and serves everything on the global device.
            // Absent hardware skips the entry loudly (see the seeded
            // path); an explicit default pointing at it still fails.
            let entry_device = match model_config.device_spec {
                Some(spec) => match mistralrs_core::device_spec::resolve_and_report(Some(&spec)) {
                    Ok(device) => device,
                    Err(err) => {
                        warn!(
                                "Skipping lazy model '{}': device unavailable ({}); restart with the hardware present to serve it",
                                model_config.model_id, err,
                            );
                        continue;
                    }
                },
                None => device.clone(),
            };
            let shared_entry = LazyRegisterShared {
                mistralrs: &mistralrs,
                device: &entry_device,
                no_paged_attn: !paged_attn,
                search_embedding_model: search_embedding_model.clone(),
            };
            self.register_lazy_entry(
                &shared_entry,
                model_config,
                &mut registered_ids,
                &mut used_names,
                &mut loaded_model_ids,
            )
            .await?;
        }

        // First entry stays the default without an explicit default, mirroring
        // the seeded path. Unloaded defaults demand-load on first request.
        let default_id = self
            .default_model_id
            .clone()
            .or_else(|| loaded_model_ids.first().cloned());
        if let Some(default_id) = default_id {
            mistralrs
                .set_default_model_id(&default_id)
                .map_err(|e| anyhow::anyhow!("Failed to set default model: {}", e))?;
            info!("Default model: {default_id}");
        }
        info!("All models registered: `{}`", loaded_model_ids.join("`, `"));
        Ok(mistralrs)
    }
}

/// Initializes the device to be used for computation: an explicit spec when
/// given (probe-gated, with a per-device capability log line), else automatic
/// selection; `force_cpu` keeps its legacy meaning and conflicts with an
/// explicit non-cpu device.
fn init_device(
    force_cpu: bool,
    spec: Option<&mistralrs_core::device_spec::DeviceSpec>,
    seed: Option<u64>,
) -> Result<candle_core::Device> {
    if force_cpu && spec.is_some_and(|s| *s != mistralrs_core::device_spec::DeviceSpec::Cpu) {
        anyhow::bail!("--cpu and an explicit device conflict: pass one or the other");
    }
    #[cfg(feature = "metal")]
    let device = match spec {
        Some(mistralrs_core::device_spec::DeviceSpec::Cpu) | None if force_cpu => Device::Cpu,
        Some(spec) => mistralrs_core::device_spec::resolve(&spec)?,
        None => Device::new_metal(0)?,
    };
    #[cfg(not(feature = "metal"))]
    let device = match spec {
        Some(spec) => mistralrs_core::device_spec::resolve_and_report(Some(&spec))?,
        None if force_cpu || mistralrs_core::distributed::use_nccl() => Device::Cpu,
        None => mistralrs_core::device_spec::resolve_and_report(None)?,
    };

    if let Some(seed) = seed {
        device.set_seed(seed)?;
    }

    Ok(device)
}

/// Initializes the device mapping configuration for distributing model layers.
fn init_mapper(
    num_device_layers: &Option<Vec<String>>,
    auto_device_map_params: &AutoDeviceMapParams,
) -> DeviceMapSetting {
    // Parse device mapper
    if let Some(device_layers) = num_device_layers {
        if device_layers.len() == 1 && device_layers[0].parse::<usize>().is_ok() {
            let layers = device_layers[0].parse::<usize>().unwrap();
            DeviceMapSetting::Map(DeviceMapMetadata::from_num_device_layers(vec![
                DeviceLayerMapMetadata { ordinal: 0, layers },
            ]))
        } else {
            let mut mapping = Vec::new();
            for layer in device_layers {
                let split = layer.splitn(2, ':').collect::<Vec<_>>();
                if split.len() < 2 {
                    panic!("Expected layer to be of format ORD:NUM, got {layer}");
                }
                let ord = split[0]
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("Failed to parse {} as integer.", split[0]));
                let num = split[1]
                    .parse::<usize>()
                    .unwrap_or_else(|_| panic!("Failed to parse {} as integer.", split[1]));
                for DeviceLayerMapMetadata { ordinal, layers: _ } in &mapping {
                    if *ordinal == ord {
                        panic!("Duplicate ordinal {ord}");
                    }
                }
                mapping.push(DeviceLayerMapMetadata {
                    ordinal: ord,
                    layers: num,
                });
            }
            DeviceMapSetting::Map(DeviceMapMetadata::from_num_device_layers(mapping))
        }
    } else {
        DeviceMapSetting::Auto(auto_device_map_params.clone())
    }
}

/// Logs hardware feature information and the model's sampling strategy and kind.
fn mistralrs_instance_info(loader: &dyn Loader) {
    debug!(
        "avx: {}, neon: {}, simd128: {}, f16c: {}",
        candle_core::utils::with_avx(),
        candle_core::utils::with_neon(),
        candle_core::utils::with_simd128(),
        candle_core::utils::with_f16c()
    );

    debug!("Sampling method: penalties -> temperature -> topk -> topp -> minp -> multinomial");
    debug!("Model kind is: {}", loader.get_kind().to_string());
}

/// Determines whether paged attention should be enabled based on device type and preferences.
fn configure_paged_attn(device: &Device, paged_attn: Option<bool>) -> bool {
    if mistralrs_core::no_kv_offload() {
        if paged_attn == Some(true) {
            warn!("--no-kv-offload keeps the KV cache in RAM: PagedAttention stays off.");
        }
        info!("--no-kv-offload: PagedAttention off, KV cache in RAM, attention on the CPU.");
        return false;
    }
    if mistralrs_core::distributed::use_nccl() {
        return paged_attn.unwrap_or(defaults::PAGED_ATTN_CUDA);
    }
    if device.is_cpu() {
        if paged_attn == Some(true) {
            warn!("Paged attention is not supported on CPU.");
        }
        return defaults::PAGED_ATTN_CPU;
    }
    #[cfg(feature = "rocm")]
    if device.is_hip() {
        // Every rocm build serves the AMD role as Device::Hip; without this
        // arm the auto default falls through to `false` and every
        // paged-attn dependent feature (prefix cache, MTP) silently
        // disables.
        return paged_attn.unwrap_or(defaults::PAGED_ATTN_CUDA);
    }
    if device.is_cuda() {
        return paged_attn.unwrap_or(defaults::PAGED_ATTN_CUDA);
    }
    if device.is_metal() {
        return paged_attn.unwrap_or(defaults::PAGED_ATTN_METAL);
    }
    false
}

/// Initializes the cache configuration for paged attention based on provided parameters.
#[allow(clippy::too_many_arguments)]
fn init_cache_config(
    paged_attn_block_size: Option<usize>,
    paged_attn_gpu_mem: Option<usize>,
    paged_attn_gpu_mem_usage: Option<f32>,
    context_len: Option<usize>,
    cache_type: PagedCacheType,
    k_cache_type: Option<PagedCacheType>,
    v_cache_type: Option<PagedCacheType>,
    no_paged_attn: bool,
) -> Result<Option<PagedAttentionConfig>> {
    let with_types = |config: PagedAttentionConfig| {
        config
            .with_k_cache_type(k_cache_type)
            .with_v_cache_type(v_cache_type)
    };
    match (
        paged_attn_block_size,
        paged_attn_gpu_mem,
        paged_attn_gpu_mem_usage,
        context_len,
        paged_attn_supported(),
        no_paged_attn,
    ) {
        (block_size, None, None, None, true, false) => Ok(Some(with_types(
            PagedAttentionConfig::new(block_size, MemoryGpuConfig::Utilization(0.9), cache_type)?,
        ))),
        (block_size, None, None, Some(ctxt), true, false) => Ok(Some(with_types(
            PagedAttentionConfig::new(block_size, MemoryGpuConfig::ContextSize(ctxt), cache_type)?,
        ))),
        (block_size, None, Some(f), None, true, false) => Ok(Some(with_types(
            PagedAttentionConfig::new(block_size, MemoryGpuConfig::Utilization(f), cache_type)?,
        ))),
        (block_size, Some(m), None, None, true, false) => Ok(Some(with_types(
            PagedAttentionConfig::new(block_size, MemoryGpuConfig::MbAmount(m), cache_type)?,
        ))),
        (block_size, Some(_m), Some(f), None, true, false) => {
            warn!("Both memory size and usage were specified, defaulting to the usage value.");
            Ok(Some(with_types(PagedAttentionConfig::new(
                block_size,
                MemoryGpuConfig::Utilization(f),
                cache_type,
            )?)))
        }
        (block_size, Some(_m), None, Some(ctxt), true, false) => {
            warn!(
                "Both memory size and context length were specified, defaulting to context length."
            );
            Ok(Some(with_types(PagedAttentionConfig::new(
                block_size,
                MemoryGpuConfig::ContextSize(ctxt),
                cache_type,
            )?)))
        }
        (block_size, None, Some(f), Some(_ctxt), true, false) => {
            warn!("Both context length and usage were specified, defaulting to the usage value.");
            Ok(Some(with_types(PagedAttentionConfig::new(
                block_size,
                MemoryGpuConfig::Utilization(f),
                cache_type,
            )?)))
        }
        (_, _, _, _, _, _) => Ok(None),
    }
}

/// Initializes the scheduler configuration based on cache settings and pipeline metadata.
async fn init_scheduler_config(
    cache_config: &Option<PagedAttentionConfig>,
    pipeline: &LoadedPipeline,
    args_max_seqs: usize,
    max_num_batched_tokens: usize,
    max_prefill_chunk_tokens: usize,
    max_decode_steps_before_prefill: usize,
) -> SchedulerConfig {
    if cache_config.is_some() {
        // Handle case where we may have device mapping
        if let Some(ref cache_config) = pipeline.lock().await.get_metadata().cache_config {
            SchedulerConfig::PagedAttentionMeta {
                max_num_seqs: args_max_seqs,
                max_num_batched_tokens,
                max_prefill_chunk_tokens,
                max_decode_steps_before_prefill,
                config: cache_config.clone(),
            }
        } else {
            SchedulerConfig::DefaultScheduler {
                method: DefaultSchedulerMethod::Fixed(args_max_seqs.try_into().unwrap()),
            }
        }
    } else {
        SchedulerConfig::DefaultScheduler {
            method: DefaultSchedulerMethod::Fixed(args_max_seqs.try_into().unwrap()),
        }
    }
}

/// Configures PagedAttention based on two flags.
///
/// This function resolves the tri-state PagedAttention configuration from
/// the mutually exclusive `paged_attn` and `no_paged_attn` flags.
pub fn configure_paged_attn_from_flags(
    paged_attn: bool,
    no_paged_attn: bool,
) -> Result<Option<bool>> {
    match (paged_attn, no_paged_attn) {
        (true, true) => {
            anyhow::bail!("Error: `--paged-attn` and `--no-paged-attn` cannot be used together.");
        }
        (true, false) => Ok(Some(true)),
        (false, true) => Ok(Some(false)),
        (false, false) => Ok(None),
    }
}

/// Creates a search embedding model configuration for agentic search reranking.
pub fn get_search_embedding_model(
    enable_search: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
) -> Option<SearchEmbeddingModel> {
    if enable_search {
        Some(search_embedding_model.unwrap_or_default())
    } else {
        None
    }
}

#[cfg(all(
    test,
    any(
        all(feature = "cuda", target_family = "unix"),
        feature = "rocm",
        feature = "metal"
    )
))]
mod tests {
    use super::*;

    fn resolve(entry: ModelConfig, no_paged_attn: bool) -> Option<PagedAttentionConfig> {
        let builder = MistralRsForServerBuilder::new()
            .with_paged_attn_cache_type(PagedCacheType::Q8_0)
            .with_paged_attn_kv_cache_types(None, Some(PagedCacheType::Q4_0));
        builder
            .resolve_entry_cache_config(&entry, no_paged_attn)
            .unwrap()
    }

    fn entry() -> ModelConfig {
        ModelConfig::new(
            "test".to_string(),
            ModelSelected::Toml {
                file: "unused.toml".to_string(),
            },
        )
    }

    #[test]
    fn entry_without_overrides_inherits_global_sides() {
        let config = resolve(entry(), false).unwrap();
        assert_eq!(config.k_type(), PagedCacheType::Q8_0);
        assert_eq!(config.v_type(), PagedCacheType::Q4_0);
    }

    #[test]
    fn entry_base_resets_inherited_sides() {
        let config = resolve(entry().with_cache_type(PagedCacheType::BF16), false).unwrap();
        assert_eq!(config.k_type(), PagedCacheType::BF16);
        assert_eq!(config.v_type(), PagedCacheType::BF16);
    }

    #[test]
    fn entry_side_override_keeps_other_global_side() {
        let config = resolve(entry().with_k_cache_type(PagedCacheType::Q4_0), false).unwrap();
        assert_eq!(config.k_type(), PagedCacheType::Q4_0);
        assert_eq!(config.v_type(), PagedCacheType::Q4_0);
    }

    #[test]
    fn entry_base_and_side_combine() {
        let config = resolve(
            entry()
                .with_cache_type(PagedCacheType::Q4_0)
                .with_v_cache_type(PagedCacheType::Q8_0),
            false,
        )
        .unwrap();
        assert_eq!(config.k_type(), PagedCacheType::Q4_0);
        assert_eq!(config.v_type(), PagedCacheType::Q8_0);
    }

    #[test]
    fn paged_attn_disabled_yields_none() {
        assert!(resolve(entry(), true).is_none());
    }

    #[test]
    fn entry_capacity_knobs_inherit_global_by_default() {
        let builder = MistralRsForServerBuilder::new();
        let entry = entry();
        assert_eq!(builder.resolve_entry_max_seqs(&entry), defaults::MAX_SEQS);
        assert_eq!(
            builder.resolve_entry_prefix_cache_n(&entry),
            defaults::PREFIX_CACHE_N
        );
    }

    #[test]
    fn entry_capacity_knobs_override_global() {
        let builder = MistralRsForServerBuilder::new();
        let entry = entry().with_max_seqs(2).with_prefix_cache_n(4);
        assert_eq!(builder.resolve_entry_max_seqs(&entry), 2);
        assert_eq!(builder.resolve_entry_prefix_cache_n(&entry), 4);
    }

    #[test]
    fn entry_mtp_n_predict_overrides_global() {
        let global = Some(mistralrs_core::MtpConfig::builtin(Some(2)));
        let resolved = resolve_entry_mtp_config(&global, &None, Some(true), Some(3), "test")
            .unwrap()
            .unwrap();
        assert_eq!(resolved.n_predict, Some(3));
        let inherited = resolve_entry_mtp_config(&global, &None, Some(true), None, "test")
            .unwrap()
            .unwrap();
        assert_eq!(inherited.n_predict, Some(2));
    }
}
