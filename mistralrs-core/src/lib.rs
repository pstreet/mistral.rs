#![deny(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
use candle_core::{DType, Device, DeviceLocation};
use engine::Engine;
pub use engine::{
    agentic_session::{AgenticSessionStore, SerializedSession, SerializedVideo},
    get_engine_terminate_flag, reset_engine_terminate_flag, should_terminate_engine_sequences,
    EngineInstruction, IntervalLogger, SearchEmbeddingModel, DEFAULT_MAX_TOOL_ROUNDS,
    ENGINE_INSTRUCTIONS, TERMINATE_ALL_NEXT_STEP,
};
use hf_hub::Cache;
pub use lora::Ordering;
pub use pipeline::CalibrationStatus;
pub use pipeline::ModelCategory;
pub use pipeline::Pipeline;
#[cfg(feature = "pyo3_macros")]
use pyo3::exceptions::PyValueError;
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;
use std::time::{Duration, Instant};
use std::{
    cell::RefCell,
    error::Error,
    fs::OpenOptions,
    io::Write,
    path::PathBuf,
    sync::{atomic::AtomicBool, Arc, Condvar, Mutex, RwLock},
    thread::{self, JoinHandle},
    time::{SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc::{channel, Sender};
use tracing::{debug, info, warn};

fn build_engine_runtime() -> Runtime {
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(candle_core::utils::get_num_threads())
        .on_thread_start(candle_core::utils::set_thread_affinity)
        .build()
        .unwrap()
}

pub const MISTRALRS_GIT_REVISION: &str = match option_env!("MISTRALRS_GIT_REVISION") {
    Some(value) => value,
    None => "unknown",
};
pub const MISTRALRS_VERSION: &str = env!("CARGO_PKG_VERSION");

/// Extra headroom beyond the estimated weights + KV bytes a demand-load
/// needs: decode-graph arenas, MTP draft state, allocator fragmentation.
const EVICT_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// How long concurrent demand-load waiters block for an in-flight load
/// before giving up (single 30B-class GGUF loads take minutes).
const LOAD_WAIT_TIMEOUT: Duration = Duration::from_secs(15 * 60);
/// Upper bound on KV bytes counted for eviction estimates, mirroring the
/// loader's unified-memory token cap. The loader min()s KV against free
/// memory at load time regardless, so underestimating only shrinks context,
/// never risks OOM.
const UNIFIED_KV_TOKEN_CAP_BYTES: u64 = 16 * 1024 * 1024 * 1024;
/// How long a demand-load waits for busy residents to go idle before
/// giving up (single generations can run minutes; the waiter holds the
/// reload marker, so concurrent requesters pile onto the load-wait CV).
const EVICT_BUSY_WAIT: Duration = Duration::from_secs(5 * 60);
/// Poll cadence while waiting for busy residents.
const EVICT_BUSY_POLL: Duration = Duration::from_millis(500);
/// Grace after an eviction during which the loop keeps waiting even with no
/// residents: the engine thread exits async on Terminate, so its weights and
/// KV cache only show up in memory stats later.
const EVICT_RECLAIM_GRACE: Duration = Duration::from_secs(10);
/// Poll cadence when a demand-load hits the loader's own fit check with an
/// eviction's teardown still in flight.
const RELOAD_FIT_POLL: Duration = Duration::from_secs(1);
/// Consecutive fit-check refusals with an unchanged device (no residents,
/// no reclaim, flat free memory) before the reload loop declares the load
/// doomed: nothing on the device can change the answer, so polling the full
/// wait budget would only spin.
const RELOAD_FIT_DOOMED_RETRIES: u32 = 3;
/// Default idle time before the TTL task may unload an engine. Reserved for
/// the idle-eviction pass; no task reads it yet.
const DEFAULT_IDLE_TTL: Duration = Duration::from_secs(30 * 60);

/// Router policy: demand-load behavior knobs. Served from `[router]`
/// (from-config) or the server builder; defaults preserve historical
/// behavior except auto-evict, which is new.
#[derive(Clone, Copy, Debug)]
pub struct RouterPolicy {
    /// LRU-unload residents to fit demand-loads. Default on.
    pub auto_evict: bool,
    /// Headroom added to every demand-load footprint estimate.
    pub evict_headroom_bytes: u64,
    /// How long concurrent demand-loads wait on an in-flight load.
    pub load_wait_timeout: Duration,
    /// How long a demand-load waits for busy residents to go idle before
    /// failing the request. Zero disables the wait (fail fast).
    pub evict_busy_wait: Duration,
    /// Idle time before TTL eviction may unload an engine (future use).
    pub idle_ttl: Duration,
}

impl Default for RouterPolicy {
    fn default() -> Self {
        Self {
            auto_evict: true,
            evict_headroom_bytes: EVICT_HEADROOM_BYTES,
            load_wait_timeout: LOAD_WAIT_TIMEOUT,
            evict_busy_wait: EVICT_BUSY_WAIT,
            idle_ttl: DEFAULT_IDLE_TTL,
        }
    }
}
pub const DEFAULT_ENGINE_REQUEST_QUEUE_CAPACITY: usize = 10_000;
pub const REQUEST_QUEUE_DURATION_METRIC: &str = "mistralrs_request_queue_duration_seconds";

mod adapter;
mod agent_approval;
mod cuda;
mod device_map;
pub mod device_spec;
mod engine;
mod lora;
mod metal;
#[cfg(feature = "rocm")]
mod rocm;
pub use metal::warmup_metal_kernels;
mod model_loader;
mod moe;
mod ops;
mod video_input;
pub use model_loader::{
    get_auto_device_map_params, get_model_dtype, get_tgt_non_granular_index, LoaderBuilder,
};
pub use video_input::{
    sample_frame_indices, VideoFrameSampling, VideoInput, DEFAULT_VIDEO_FRAME_LIMIT,
};
mod embedding_models;
mod flashinfer;
mod kv_cache;
mod search;

mod model_selected;
pub use model_selected::ModelSelected;
pub use toml_selector::{get_toml_selected_model_device_map_params, get_toml_selected_model_dtype};

mod amoe;
mod attention;
mod block_diffusion;
#[cfg(feature = "cuda")]
mod cuda_plugin;
mod diagnostics;
mod diffusion_models;
pub mod distributed;
pub mod files;
mod gdn;
mod gguf;
#[cfg(feature = "rocm")]
mod hip_plugin;
mod host_alloc;
mod host_embedding;
mod kernel_decl;
pub mod layers;
mod layers_masker;
mod layers_utils;
pub mod matformer;
mod mla;
pub mod model_metadata;
mod models;
mod paged_attention;
pub use host_embedding::set_cpu_embeddings;
pub use kv_cache::{no_kv_offload, set_no_kv_offload};
pub use moe::{
    cpu_moe_layers, set_cpu_moe_layers, set_elastic_hot_cache, set_expert_hot_cache_bytes,
    CPU_MOE_ALL_LAYERS,
};
pub use vision_models::qwen4_exp::set_cpu_ple;
mod perf_flags;
mod phase_profile;
mod pipeline;
pub use pipeline::set_override_prefill_chunk_size;
mod prefix_cacher;
pub mod reasoning_parsers;
mod request;
pub mod resource_plan;
mod response;
mod sampler;
mod scheduler;
mod sequence;
pub mod speculative;
mod speech_models;
mod toml_selector;
mod tools;
mod topology;
mod utils;
mod vision_models;
mod xlora_models;

pub use diagnostics::{
    check_hf_gated_access, collect_system_info, run_doctor, BuildInfo, CpuInfo, DeviceInfo,
    DoctorCheck, DoctorReport, DoctorStatus, HfConnectivityInfo, MemoryInfo, SystemInfo,
};
mod tuning;
pub use tuning::{
    auto_tune, AutoTuneRequest, AutoTuneResult, FitStatus, QualityTier, TuneCandidate, TuneProfile,
};

pub(crate) use adapter::AdapterLease;
#[doc(hidden)]
pub use adapter::DynamicLoraRuntime;
pub use adapter::{
    AdapterGenerationId, AdapterGenerationParseError, AdapterSelection, LoraAdapterError,
    LoraAdapterFiles, LoraAdapterInfo, LoraAdapterLoadPolicy, LoraAdapterRoute, LoraAdapterSpec,
    LoraAdapterSpecParseError, LoraResidentGenerationInfo, LoraRuntimeConfig, LoraRuntimeStatus,
    DEFAULT_LORA_MAX_ADAPTERS, DEFAULT_LORA_MAX_BYTES, DEFAULT_LORA_MAX_RANK, MAX_LORA_ALIAS_BYTES,
};
pub use agent_approval::{
    AgentToolApproval, AgentToolApprovalAsyncCallback, AgentToolApprovalCallback,
    AgentToolApprovalDecision, AgentToolApprovalFuture, AgentToolApprovalHandler,
};
pub use amoe::{AnyMoeConfig, AnyMoeExpertType};
pub use device_map::{
    DeviceLayerMapMetadata, DeviceMapMetadata, DeviceMapSetting, LayerDeviceMapper,
};
pub use files::{
    format_from_name, is_text_mime, mime_for_format, File, FileContent, FileSource, FileStore,
    RequestedFile, FILE_PURPOSE_AGENT_OUTPUT, FILE_PURPOSE_USER_DATA, MODEL_INLINE_BYTES,
    WIRE_EMBED_LIMIT_BYTES,
};
pub use gguf::{GGUFArchitecture, GGUF_MULTI_FILE_DELIMITER};
pub use mistralrs_audio::AudioInput;
pub use mistralrs_code_exec::{
    CodeExecutionApproval, CodeExecutionApprovalCallback, CodeExecutionConfig, ShellConfig,
    DEFAULT_CODE_EXEC_TIMEOUT_SECS, DEFAULT_SHELL_TIMEOUT_SECS,
};
pub use mistralrs_mcp::{
    AgentPermission, AgentToolApprovalNotifier, AgentToolApprovalRequest, AgentToolKind,
    AgentToolMetadata, AgentToolSource, CalledFunction, CodeExecutionApprovalNotifier,
    CodeExecutionApprovalRequest, CodeExecutionPermission, Function, MultimodalToolCallback,
    ShellOptions, ShellSkillMount, Tool, ToolCallContext, ToolCallback, ToolCallbackKind,
    ToolCallbackWithTool, ToolOutput, ToolType,
};
pub use mistralrs_mcp::{
    McpClient, McpClientConfig, McpServerConfig, McpServerSource, McpToolInfo,
};
pub use mistralrs_quant::{IsqBits, IsqType};
pub use mistralrs_sandbox::{NetworkMode, SandboxPolicy};
use paged_attention::UTILIZATION_RUNTIME_RESERVE_PERCENT;
pub use paged_attention::{MemoryGpuConfig, PagedAttentionConfig, PagedCacheType};
pub use pipeline::hf::{
    get_model_file, hf_home_dir, hf_hub_cache_dir, hf_token_path, is_hf_hub_offline,
    list_model_files, probe_hf_repo_files, read_model_file_range, try_get_model_file,
    HF_HUB_OFFLINE_ENV,
};
pub use pipeline::{
    chat_template::{is_chat_template_request_error, ChatTemplate},
    expand_isq_value, expand_uqff_shards, parse_isq_value, parse_uqff_shard,
    resolve_uqff_report_output, resolve_uqff_shorthand, AdapterPaths, AnyMoeLoader, AnyMoePipeline,
    AutoDeviceMapParams, AutoLoader, AutoLoaderBuilder, DiffusionGenerationParams, DiffusionLoader,
    DiffusionLoaderBuilder, DiffusionLoaderType, EmbeddingLoader, EmbeddingLoaderBuilder,
    EmbeddingLoaderType, EmbeddingModelPaths, EmbeddingSpecificConfig, GGMLLoader,
    GGMLLoaderBuilder, GGMLSpecificConfig, GGUFLoader, GGUFLoaderBuilder, GGUFSpecificConfig,
    GemmaLoader, HfConfigOverrides, Idefics2Loader, IsqOrganization, LLaVALoader, LLaVANextLoader,
    LlamaLoader, Loader, LocalModelPaths, MistralLoader, MixtralLoader, Modalities, ModelKind,
    ModelPaths, MultimodalLoader, MultimodalLoaderBuilder, MultimodalLoaderType,
    MultimodalPromptPrefixer, MultimodalSpecificConfig, NormalLoader, NormalLoaderBuilder,
    NormalLoaderType, NormalSpecificConfig, Phi2Loader, Phi3Loader, Phi3VLoader, Qwen2Loader,
    RerankerLoader, RerankerLoaderBuilder, RerankerSpecificConfig, ResolvedLoraAdapter,
    SpeechLoader, SpeechPipeline, Starcoder2Loader, SupportedModality, TokenSource,
    UqffWriteConfig, UQFF_MULTI_FILE_DELIMITER,
};
pub use request::{
    resolve_reasoning_controls, ApproximateUserLocation, CalibrationAction, CalibrationRequest,
    Constraint, DetokenizationRequest, ImageGenerationResponseFormat, LlguidanceGrammar,
    MessageContent, NormalRequest, ReasoningControlError, ReasoningEffort,
    ReasoningEffortParseError, Request, RequestMessage, ResolvedReasoningControls,
    SearchContextSize, TokenizationRequest, WebSearchContentType, WebSearchFilters,
    WebSearchImageSettings, WebSearchOptions, WebSearchReturnTokenBudget, WebSearchUserLocation,
    DEFAULT_ENABLE_THINKING,
};
pub use resource_plan::{
    plan_paged_kv, PagedKvModelRequest, PagedKvPlan, PagedKvPolicy, RuntimeResourcePlanOptions,
};
pub use response::*;
pub use sampler::{
    CustomLogitsProcessor, DrySamplingParams, ModelGenerationDefaults, SamplingParams, StopTokens,
    TopLogprob,
};
pub use scheduler::{
    DefaultSchedulerMethod, SchedulerConfig, DEFAULT_MAX_DECODE_STEPS_BEFORE_PREFILL,
    DEFAULT_MAX_NUM_BATCHED_TOKENS, DEFAULT_MAX_PREFILL_CHUNK_TOKENS,
};
pub use search::{SearchCallback, SearchFunctionParameters, SearchResult};
use serde::Serialize;
pub use speculative::{
    reserve_external_mtp_memory, reserve_external_mtp_memory_with_runtime, MtpConfig,
    MtpDraftSamplingMethod, MtpRuntimeConfig, SpeculativeConfig,
};
pub use speech_models::{utils as speech_utils, SpeechGenerationConfig, SpeechLoaderType};
use tokio::runtime::Runtime;
use toml_selector::{TomlLoaderArgs, TomlSelector};
pub use tools::{
    AllowedToolChoice, AllowedToolsMode, AllowedToolsToolChoice, AllowedToolsToolChoiceType,
    BuiltinToolChoice, BuiltinToolChoiceType, NamedFunctionToolChoice, ToolCallResponse,
    ToolCallType, ToolCallbacks, ToolChoice,
};
pub use topology::{LayerTopology, Topology};
pub use utils::debug::{
    default_mistralrs_filter, initialize_logging, initialize_logging_with_filter,
    initialize_mistralrs_logging, LogVerbosity,
};
pub use utils::memory_usage::MemoryUsage;
pub use utils::normal::{ModelDType, TryIntoDType};
pub use utils::{paged_attn_supported, using_flash_attn};

// re-export llguidance for easier LlguidanceGrammar construction
pub use llguidance;

/// `true` if `MISTRALRS_DEBUG=1`
pub(crate) static DEBUG: AtomicBool = AtomicBool::new(false);
pub static GLOBAL_HF_CACHE: OnceLock<Cache> = OnceLock::new();

/// Set the process-wide Hugging Face cache path before model discovery.
pub fn set_hf_cache_path(path: impl Into<PathBuf>) {
    GLOBAL_HF_CACHE.get_or_init(|| Cache::new(path.into()));
}

/// Synchronize every CUDA execution device and trim its async-pool cache
/// so a speculative attach finds contiguous room. Called between model
/// load and MTP attach (the load's ISQ/weight transients otherwise sit
/// in the cache and fragment it), and again before a settle-retry.
#[cfg(any(feature = "cuda", feature = "rocm"))]
fn settle_cuda_allocator_for_speculative_attach(pipeline: &dyn Pipeline) {
    for device in pipeline.execution_devices() {
        // In this fork `is_cuda()` matches the NVIDIA variant only, so the
        // hip role must be gated in explicitly or its settle is inert.
        if !crate::utils::memory_usage::device_has_driver_pool(&device) {
            continue;
        }
        if let Err(err) = device.synchronize() {
            warn!("MTP attach settle: device synchronize failed: {err}");
            continue;
        }
        match MemoryUsage.trim_cuda_memory_pool(&device, 0) {
            Ok(true) => debug!("MTP attach settle: trimmed device memory pool"),
            Ok(false) => (),
            Err(err) => warn!("MTP attach settle: pool trim failed: {err}"),
        }
    }
}

/// Return teardown to the driver: dropped tensors sit in the device caching
/// pool, which `available()` cannot see, so evictions and failed loads wedge
/// the demand-load fit loops on memory that never reappears unless the free
/// blocks are trimmed back out here.
#[cfg(any(feature = "cuda", feature = "rocm"))]
pub(crate) fn settle_device_after_teardown(device: &Device) {
    if !crate::utils::memory_usage::device_has_driver_pool(device) {
        return;
    }
    if let Err(err) = device.synchronize() {
        warn!("Post-teardown settle: device synchronize failed: {err}");
        return;
    }
    match MemoryUsage.trim_cuda_memory_pool(device, 0) {
        Ok(true) => debug!("Post-teardown settle: trimmed device memory pool"),
        Ok(false) => (),
        Err(err) => warn!("Post-teardown settle: pool trim failed: {err}"),
    }
}

/// True when an attach error looks like transient capacity pressure
/// (worth one settle-then-retry) rather than a genuine failure.
fn is_oom_attach_error(err: &candle_core::Error) -> bool {
    let msg = err.to_string().to_lowercase();
    [
        "out of memory",
        "num gpu blocks is 0",
        "0 gpu blocks",
        "hip error 2",
        "cuda error 2",
        "memory allocation failed",
        "failed to allocate",
    ]
    .iter()
    .any(|sig| msg.contains(sig))
}

/// Configuration for creating an engine instance
#[derive(Clone)]
pub struct EngineConfig {
    pub no_kv_cache: bool,
    pub no_prefix_cache: bool,
    pub prefix_cache_n: usize,
    pub prefill_chunk_size: Option<usize>,
    pub disable_eos_stop: bool,
    pub throughput_logging_enabled: bool,
    pub search_embedding_model: Option<SearchEmbeddingModel>,
    pub search_callback: Option<Arc<SearchCallback>>,
    pub tool_callbacks: tools::ToolCallbacksWithTools,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            no_kv_cache: false,
            no_prefix_cache: false,
            prefix_cache_n: 16,
            prefill_chunk_size: None,
            disable_eos_stop: false,
            throughput_logging_enabled: true,
            search_embedding_model: None,
            search_callback: None,
            tool_callbacks: HashMap::new(),
        }
    }
}

/// Configuration for adding a model to MistralRs
#[derive(Clone)]
pub struct AddModelConfig {
    pub engine_config: EngineConfig,
    pub mcp_client_config: Option<McpClientConfig>,
    /// Optional loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub loader_config: Option<ModelLoaderConfig>,
    pub code_exec_config: Option<CodeExecutionConfig>,
    pub shell_config: Option<ShellConfig>,
}

impl AddModelConfig {
    pub fn new(engine_config: EngineConfig) -> Self {
        Self {
            engine_config,
            mcp_client_config: None,
            loader_config: None,
            code_exec_config: None,
            shell_config: None,
        }
    }

    pub fn with_mcp_config(mut self, mcp_config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(mcp_config);
        self
    }

    pub fn with_code_execution(mut self, config: CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    pub fn with_shell_execution(mut self, config: ShellConfig) -> Self {
        self.shell_config = Some(config);
        self
    }

    /// Set the loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub fn with_loader_config(mut self, loader_config: ModelLoaderConfig) -> Self {
        self.loader_config = Some(loader_config);
        self
    }
}

#[derive(Clone)]
pub struct MistralRsConfig {
    pub kind: ModelKind,
    pub device: Device,
    pub category: ModelCategory,
    pub modalities: Modalities,
    pub max_seq_len: Option<usize>,
    pub generation_defaults: Option<ModelGenerationDefaults>,
}

/// Configuration for recreating a model loader when reloading an unloaded model.
/// This captures the essential parameters needed to reconstruct a loader.
#[derive(Clone)]
pub struct ModelLoaderConfig {
    /// The model selection configuration (Plain, GGUF, Multimodal, etc.)
    pub model_selected: ModelSelected,
    /// Source of the HF token
    pub token_source: TokenSource,
    /// Optional HF revision
    pub hf_revision: Option<String>,
    /// Model data type
    pub dtype: ModelDType,
    /// Device to load the model on
    pub device: Device,
    /// Device mapping setting
    pub device_map_setting: DeviceMapSetting,
    /// In-situ quantization type
    pub isq: Option<IsqType>,
    /// Paged attention configuration
    pub paged_attn_config: Option<PagedAttentionConfig>,
    /// Whether to suppress logging during loading
    pub silent: bool,
    /// Chat template override
    pub chat_template: Option<String>,
    /// Explicit Jinja template path
    pub jinja_explicit: Option<String>,
    /// Optional runtime context cap applied by loaders that support it.
    pub max_model_len: Option<usize>,
    /// Optional recursively merged Hugging Face config.json overrides.
    pub hf_config_overrides: Option<HfConfigOverrides>,
    /// Optional speculative decoding attachment to recreate after reload.
    pub mtp_config: Option<MtpConfig>,
    /// MoE expert placement to recreate after reload.
    pub expert_device: Option<String>,
    /// Hot-expert VRAM cache budget (MB) to recreate after reload.
    pub expert_hot_cache_mb: Option<usize>,
    /// Optional logical tensor byte budget for multimodal encoder outputs.
    pub encoder_cache_memory_bytes: Option<usize>,
}

/// State preserved when a model is unloaded.
/// This contains all the information needed to reload the model on demand.
#[derive(Clone)]
pub struct UnloadedModelState {
    /// Configuration to recreate the loader
    pub loader_config: ModelLoaderConfig,
    /// Scheduler configuration
    pub scheduler_config: SchedulerConfig,
    /// Engine configuration
    pub engine_config: EngineConfig,
    /// MCP client configuration
    pub mcp_client_config: Option<McpClientConfig>,
    /// Model category (Text, Multimodal, etc.). `None` for models registered
    /// lazy (never loaded yet): nothing on the reload path reads this, and
    /// the real category is derived from the pipeline at load time.
    pub category: Option<ModelCategory>,
    /// Model metadata configuration. `None` for lazy-registered models,
    /// same reasoning as `category`.
    pub mistralrs_config: Option<MistralRsConfig>,
}

/// Internal structure to hold per-engine state
struct EngineInstance {
    sender: Sender<Request>,
    engine_handler: Option<JoinHandle<()>>,
    reboot_state: RebootState,
    adapter_runtime: Option<Arc<DynamicLoraRuntime>>,
    config: MistralRsConfig,
    category: ModelCategory,
    logger: Arc<IntervalLogger>,
    /// Shared with the engine so the SDK/HTTP layer can read/write sessions out of band.
    session_store: Arc<std::sync::Mutex<engine::agentic_session::AgenticSessionStore>>,
    /// Shared with the engine for fetch-by-id from the SDK/HTTP layer.
    pub(crate) file_store: files::FileStore,
}

impl Drop for EngineInstance {
    fn drop(&mut self) {
        // Free decode graphs (they capture the engine thread's cuTile modules) before it exits when `sender` drops.
        if let Ok(pipeline) = self.reboot_state.pipeline.try_lock() {
            pipeline.cleanup_cuda_graphs();
        }
    }
}

impl EngineInstance {
    fn is_finished(&self) -> bool {
        self.engine_handler
            .as_ref()
            .is_none_or(JoinHandle::is_finished)
    }

    fn terminate(&self) {
        let _ = self.sender.try_send(Request::Terminate);
    }

    fn join(&mut self) {
        if let Some(handle) = self.engine_handler.take() {
            if handle.join().is_err() {
                warn!("Engine thread panicked during shutdown.");
            }
        }
    }
}

/// The MistralRs struct handles sending requests to multiple engines.
/// It is the core multi-threaded component of mistral.rs, and uses `mpsc`
/// `Sender` and `Receiver` primitives to send and receive requests to the
/// appropriate engine based on model ID.
///
/// ## Lock Ordering Convention
///
/// This struct uses multiple `RwLock`s. To prevent deadlocks, locks must be
/// acquired in this order:
/// 1. `reloading_models`
/// 2. `engines`
/// 3. `unloaded_models`
/// 4. `default_engine_id`
/// 5. `model_aliases`
///
/// Use scope-based lock management and explicit `drop()` calls.
pub struct MistralRs {
    engines: RwLock<HashMap<String, EngineInstance>>,
    /// Models that have been unloaded but can be reloaded on demand
    unloaded_models: RwLock<HashMap<String, UnloadedModelState>>,
    /// Models currently being reloaded (to prevent concurrent reloads)
    reloading_models: RwLock<HashSet<String>>,
    /// Bumped on every completed (or failed) reload; demand-load waiters
    /// sleep on this and re-check the maps. Spurious wakeups are harmless.
    /// Standalone: never held together with any lock below.
    reload_cv: Arc<(Mutex<u64>, Condvar)>,
    /// Last dispatch time per loaded engine, for LRU eviction. Leaf: take
    /// after `engines`, drop before calling unload.
    last_used: RwLock<HashMap<String, Instant>>,
    /// Router policy for demand-load eviction and load-wait behavior.
    /// Set once at build; read-only afterwards.
    router_policy: RouterPolicy,
    default_engine_id: RwLock<Option<String>>,
    /// Default engine for /v1/embeddings when model="default" is requested.
    default_embedding_engine_id: RwLock<Option<String>>,
    /// Default engine for /v1/rerank when model="default" is requested.
    default_reranker_engine_id: RwLock<Option<String>>,
    /// Alternate IDs that resolve to primary model IDs.
    model_aliases: RwLock<HashMap<String, String>>,
    log: Option<String>,
    id: String,
    creation_time: u64,
    next_request_id: Mutex<RefCell<usize>>,
}

#[derive(Clone)]
struct RebootState {
    pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
    method: SchedulerConfig,
    no_kv_cache: bool,
    no_prefix_cache: bool,
    prefix_cache_n: usize,
    disable_eos_stop: bool,
    throughput_logging_enabled: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
    search_callback: Option<Arc<search::SearchCallback>>,
    tool_callbacks: tools::ToolCallbacksWithTools,
    mcp_client_config: Option<McpClientConfig>,
    /// Optional loader config for reloading after unload
    loader_config: Option<ModelLoaderConfig>,
    /// Routing id (alias override) for engine log lines; falls back to the pipeline name.
    model_label: Option<String>,
}

/// Model status for loaded/unloaded state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelStatus {
    Loaded,
    Unloaded,
    Reloading,
}

impl std::fmt::Display for ModelStatus {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelStatus::Loaded => write!(f, "loaded"),
            ModelStatus::Unloaded => write!(f, "unloaded"),
            ModelStatus::Reloading => write!(f, "reloading"),
        }
    }
}

#[derive(Debug, thiserror::Error)]
pub enum MistralRsError {
    #[error("engine state lock is poisoned")]
    EnginePoisoned,
    #[error("request engine is unavailable")]
    SenderPoisoned,
    /// The requested model was not found (neither loaded nor unloaded)
    #[error("model `{0}` was not found")]
    ModelNotFound(String),
    /// The model is currently being reloaded
    #[error("model `{0}` is being reloaded")]
    ModelReloading(String),
    /// Failed to reload the model
    #[error("failed to reload model: {0}")]
    ReloadFailed(String),
    /// Model does not have loader config for reloading
    #[error("model `{0}` has no loader configuration")]
    NoLoaderConfig(String),
    /// Model is already loaded
    #[error("model `{0}` is already loaded")]
    ModelAlreadyLoaded(String),
    /// Model is already unloaded
    #[error("model `{0}` is already unloaded")]
    ModelAlreadyUnloaded(String),
    #[error(transparent)]
    LoraAdapter(#[from] LoraAdapterError),
    /// Other error with a message.
    #[error("{0}")]
    Other(String),
}

#[cfg(feature = "pyo3_macros")]
impl From<MistralRsError> for pyo3::PyErr {
    fn from(value: MistralRsError) -> Self {
        PyValueError::new_err(value.to_string())
    }
}

/// The MistralRsBuilder takes the pipeline and a scheduler method and constructs
/// an Engine and a MistralRs instance. The Engine runs on a separate thread, and the MistralRs
/// instance stays on the calling thread.
pub struct MistralRsBuilder {
    pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
    method: SchedulerConfig,
    model_id_override: Option<String>,
    log: Option<String>,
    no_kv_cache: Option<bool>,
    no_prefix_cache: Option<bool>,
    prefix_cache_n: Option<usize>,
    disable_eos_stop: Option<bool>,
    throughput_logging_enabled: bool,
    search_embedding_model: Option<SearchEmbeddingModel>,
    search_callback: Option<Arc<SearchCallback>>,
    tool_callbacks: tools::ToolCallbacksWithTools,
    mcp_client_config: Option<McpClientConfig>,
    loader_config: Option<ModelLoaderConfig>,
    code_exec_config: Option<CodeExecutionConfig>,
    shell_config: Option<ShellConfig>,
    defer_daemon_start: bool,
    router_policy: RouterPolicy,
}

impl MistralRsBuilder {
    /// Creates a new builder with the given pipeline, scheduler method, logging flag,
    /// and optional embedding model for web search. To override the search callback,
    /// use `.with_search_callback(...)` on the builder.
    pub fn new(
        pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        method: SchedulerConfig,
        throughput_logging: bool,
        search_embedding_model: Option<SearchEmbeddingModel>,
    ) -> Self {
        Self {
            pipeline,
            method,
            model_id_override: None,
            log: None,
            no_kv_cache: None,
            no_prefix_cache: None,
            prefix_cache_n: None,
            disable_eos_stop: None,
            throughput_logging_enabled: throughput_logging,
            search_embedding_model,
            search_callback: None,
            tool_callbacks: HashMap::new(),
            mcp_client_config: None,
            loader_config: None,
            code_exec_config: None,
            shell_config: None,
            defer_daemon_start: false,
            router_policy: RouterPolicy::default(),
        }
    }

    /// Override the model ID used by MistralRs. Defaults to the pipeline name.
    pub fn with_model_id(mut self, model_id: impl Into<String>) -> Self {
        self.model_id_override = Some(model_id.into());
        self
    }

    /// Set the loader config for enabling model unload/reload support.
    /// Without this, models cannot be unloaded and reloaded.
    pub fn with_loader_config(mut self, loader_config: ModelLoaderConfig) -> Self {
        self.loader_config = Some(loader_config);
        self
    }

    /// Router policy for demand-load eviction and load-wait behavior.
    pub fn with_router_policy(mut self, policy: RouterPolicy) -> Self {
        self.router_policy = policy;
        self
    }
    pub fn with_log(mut self, log: String) -> Self {
        self.log = Some(log);
        self
    }
    pub fn with_opt_log(mut self, log: Option<String>) -> Self {
        self.log = log;
        self
    }
    pub fn with_no_kv_cache(mut self, no_kv_cache: bool) -> Self {
        self.no_kv_cache = Some(no_kv_cache);
        self
    }
    pub fn with_no_prefix_cache(mut self, no_prefix_cache: bool) -> Self {
        self.no_prefix_cache = Some(no_prefix_cache);
        self
    }
    pub fn with_prefix_cache_n(mut self, prefix_cache_n: usize) -> Self {
        self.prefix_cache_n = Some(prefix_cache_n);
        self
    }
    pub fn with_disable_eos_stop(mut self, disable_eos_stop: bool) -> Self {
        self.disable_eos_stop = Some(disable_eos_stop);
        self
    }

    /// Use a custom callback to gather search results.
    pub fn with_search_callback(mut self, search_callback: Arc<SearchCallback>) -> Self {
        self.search_callback = Some(search_callback);
        self
    }

    /// Register a custom callback for the specified tool name.
    pub fn with_tool_callback(
        mut self,
        name: impl Into<String>,
        tool_callback: Arc<ToolCallback>,
    ) -> Self {
        let name = name.into();
        // Wrap bare callback with a minimal tool definition.
        self.tool_callbacks.insert(
            name.clone(),
            ToolCallbackWithTool {
                callback: ToolCallbackKind::Text(tool_callback),
                tool: Tool {
                    tp: ToolType::Function,
                    function: Function {
                        description: None,
                        name,
                        parameters: None,
                        strict: None,
                    },
                },
            },
        );
        self
    }

    /// Register a custom callback with its associated Tool definition. The Tool will be
    /// automatically added to requests when tool callbacks are active.
    pub fn with_tool_callback_and_tool(
        mut self,
        name: impl Into<String>,
        tool_callback: Arc<ToolCallback>,
        tool: Tool,
    ) -> Self {
        let name = name.into();
        self.tool_callbacks.insert(
            name,
            ToolCallbackWithTool {
                callback: ToolCallbackKind::Text(tool_callback),
                tool,
            },
        );
        self
    }

    /// Register a pre-built tool callback with its Tool definition.
    pub fn with_tool_callback_with_tool(
        mut self,
        name: impl Into<String>,
        callback_with_tool: ToolCallbackWithTool,
    ) -> Self {
        self.tool_callbacks.insert(name.into(), callback_with_tool);
        self
    }

    /// Configure MCP client to connect to external MCP servers.
    pub fn with_mcp_client(mut self, config: McpClientConfig) -> Self {
        self.mcp_client_config = Some(config);
        self
    }

    /// Enable Python code execution. **Security**: lets the model run arbitrary code on the host with full network and filesystem access.
    pub fn with_code_execution(mut self, config: CodeExecutionConfig) -> Self {
        self.code_exec_config = Some(config);
        self
    }

    pub fn with_shell_execution(mut self, config: ShellConfig) -> Self {
        self.shell_config = Some(config);
        self
    }

    pub fn with_deferred_daemon_start(mut self, defer_daemon_start: bool) -> Self {
        self.defer_daemon_start = defer_daemon_start;
        self
    }

    pub async fn build(self) -> Arc<MistralRs> {
        MistralRs::new(self).await
    }
}

impl Drop for MistralRs {
    fn drop(&mut self) {
        let Ok(engines) = self.engines.get_mut() else {
            return;
        };
        // Use try_send instead of blocking_send to avoid runtime panics
        for engine in engines.values() {
            engine.terminate();
        }
        // Join so each engine thread finishes dropping its device before process
        // exit; otherwise atexit can finalize the HIP runtime mid-drop and segfault.
        for engine in engines.values_mut() {
            engine.join();
        }
    }
}

/// Borrow-view of a resident engine for eviction picks. Evicting an
/// off-device resident frees nothing on the target device, so picks are
/// always scoped to one location.
struct ResidentView<'a> {
    id: &'a str,
    location: DeviceLocation,
    running: usize,
    last_used: Option<Instant>,
}

/// Least-recently-used idle resident on `location`, excluding `for_model`
/// and `tried`. Idle means no admitted sequences; never-touched residents
/// sort before touched ones, as before.
fn lru_idle_pick<'a>(
    residents: impl IntoIterator<Item = ResidentView<'a>>,
    location: &DeviceLocation,
    for_model: &str,
    tried: &HashSet<String>,
) -> Option<String> {
    residents
        .into_iter()
        .filter(|r| r.id != for_model && !tried.contains(r.id))
        .filter(|r| &r.location == location && r.running == 0)
        .min_by_key(|r| r.last_used)
        .map(|r| r.id.to_string())
}

impl MistralRs {
    fn lora_runtime_now(
        &self,
        model_id: Option<&str>,
    ) -> Result<(String, Arc<DynamicLoraRuntime>), MistralRsError> {
        let resolved_model_id = self.resolve_alias_or_default(model_id, None)?;
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        let engine = engines
            .get(&resolved_model_id)
            .ok_or_else(|| MistralRsError::ModelNotFound(resolved_model_id.clone()))?;
        let runtime =
            engine
                .adapter_runtime
                .clone()
                .ok_or_else(|| LoraAdapterError::RuntimeUnavailable {
                    model_id: resolved_model_id.clone(),
                })?;
        Ok((resolved_model_id, runtime))
    }

    async fn lora_runtime(
        &self,
        model_id: Option<&str>,
    ) -> Result<(String, Arc<DynamicLoraRuntime>), MistralRsError> {
        self.lora_runtime_now(model_id)
    }

    fn lora_runtime_blocking(
        &self,
        model_id: Option<&str>,
    ) -> Result<(String, Arc<DynamicLoraRuntime>), MistralRsError> {
        self.lora_runtime_now(model_id)
    }

    async fn ensure_lora_runtime_current(
        &self,
        model_id: &str,
        expected: &Arc<DynamicLoraRuntime>,
    ) -> Result<(), MistralRsError> {
        let (_, current) = self.lora_runtime(Some(model_id)).await?;
        if !Arc::ptr_eq(&current, expected) {
            return Err(LoraAdapterError::RuntimeChanged {
                model_id: model_id.to_string(),
            }
            .into());
        }
        Ok(())
    }

    fn ensure_lora_runtime_current_blocking(
        &self,
        model_id: &str,
        expected: &Arc<DynamicLoraRuntime>,
    ) -> Result<(), MistralRsError> {
        let (_, current) = self.lora_runtime_blocking(Some(model_id))?;
        if !Arc::ptr_eq(&current, expected) {
            return Err(LoraAdapterError::RuntimeChanged {
                model_id: model_id.to_string(),
            }
            .into());
        }
        Ok(())
    }

    fn log_lora_load(model_id: &str, info: &LoraAdapterInfo, policy: LoraAdapterLoadPolicy) {
        info!(
            model_id,
            alias = %info.alias,
            generation = %info.generation,
            rank = info.rank,
            bytes = info.bytes,
            ?policy,
            "LoRA adapter published"
        );
    }

    fn log_lora_unload(model_id: &str, info: &LoraAdapterInfo) {
        info!(
            model_id,
            alias = %info.alias,
            generation = %info.generation,
            rank = info.rank,
            bytes = info.bytes,
            "LoRA adapter alias removed"
        );
    }

    /// Load a local LoRA adapter directory when its alias is not already registered.
    /// Once admitted to the blocking loader, the operation completes even if this future is dropped.
    pub async fn load_lora_adapter(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        adapter_dir: impl Into<PathBuf>,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        self.load_lora_adapter_with_policy(
            model_id,
            alias,
            adapter_dir,
            LoraAdapterLoadPolicy::Create,
        )
        .await
    }

    /// Load a local LoRA adapter directory using an atomic publication policy.
    pub async fn load_lora_adapter_with_policy(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        adapter_dir: impl Into<PathBuf>,
        policy: LoraAdapterLoadPolicy,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        let (resolved_model_id, runtime) = self.lora_runtime(model_id).await?;
        if !runtime.supports_live_updates() {
            return Err(LoraAdapterError::TensorParallelUnsupported {
                model_id: resolved_model_id,
            }
            .into());
        }
        let alias = alias.into();
        let adapter_dir = adapter_dir.into();
        let expected = runtime.clone();
        let permit = DynamicLoraRuntime::try_acquire_load_permit()?;
        let info = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            runtime.load_from_directory_with_policy(alias, adapter_dir, policy)
        })
        .await
        .map_err(LoraAdapterError::Task)?
        .map_err(MistralRsError::from)?;
        self.ensure_lora_runtime_current(&resolved_model_id, &expected)
            .await?;
        Self::log_lora_load(&resolved_model_id, &info, policy);
        Ok(info)
    }

    /// Load already-open LoRA files when their alias is not already registered.
    /// Once admitted to the blocking loader, the operation completes even if this future is dropped.
    pub async fn load_lora_adapter_files(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        files: LoraAdapterFiles,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        self.load_lora_adapter_files_with_policy(
            model_id,
            alias,
            files,
            LoraAdapterLoadPolicy::Create,
        )
        .await
    }

    /// Load already-open LoRA files using an atomic publication policy.
    pub async fn load_lora_adapter_files_with_policy(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        files: LoraAdapterFiles,
        policy: LoraAdapterLoadPolicy,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        let (resolved_model_id, runtime) = self.lora_runtime(model_id).await?;
        if !runtime.supports_live_updates() {
            return Err(LoraAdapterError::TensorParallelUnsupported {
                model_id: resolved_model_id,
            }
            .into());
        }
        let alias = alias.into();
        let expected = runtime.clone();
        let permit = DynamicLoraRuntime::try_acquire_load_permit()?;
        let info = tokio::task::spawn_blocking(move || {
            let _permit = permit;
            runtime.load_from_files_with_policy(alias, files, policy)
        })
        .await
        .map_err(LoraAdapterError::Task)?
        .map_err(MistralRsError::from)?;
        self.ensure_lora_runtime_current(&resolved_model_id, &expected)
            .await?;
        Self::log_lora_load(&resolved_model_id, &info, policy);
        Ok(info)
    }

    /// Blocking variant of [`Self::load_lora_adapter`].
    pub fn load_lora_adapter_blocking(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        adapter_dir: impl Into<PathBuf>,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        self.load_lora_adapter_blocking_with_policy(
            model_id,
            alias,
            adapter_dir,
            LoraAdapterLoadPolicy::Create,
        )
    }

    /// Blocking variant of [`Self::load_lora_adapter_with_policy`].
    pub fn load_lora_adapter_blocking_with_policy(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        adapter_dir: impl Into<PathBuf>,
        policy: LoraAdapterLoadPolicy,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        let (resolved_model_id, runtime) = self.lora_runtime_blocking(model_id)?;
        if !runtime.supports_live_updates() {
            return Err(LoraAdapterError::TensorParallelUnsupported {
                model_id: resolved_model_id,
            }
            .into());
        }
        let _permit = DynamicLoraRuntime::try_acquire_load_permit()?;
        let info = runtime
            .load_from_directory_with_policy(alias, adapter_dir.into(), policy)
            .map_err(MistralRsError::from)?;
        self.ensure_lora_runtime_current_blocking(&resolved_model_id, &runtime)?;
        Self::log_lora_load(&resolved_model_id, &info, policy);
        Ok(info)
    }

    /// Blocking variant of [`Self::load_lora_adapter_files`].
    pub fn load_lora_adapter_files_blocking(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        files: LoraAdapterFiles,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        self.load_lora_adapter_files_blocking_with_policy(
            model_id,
            alias,
            files,
            LoraAdapterLoadPolicy::Create,
        )
    }

    /// Blocking variant of [`Self::load_lora_adapter_files_with_policy`].
    pub fn load_lora_adapter_files_blocking_with_policy(
        &self,
        model_id: Option<&str>,
        alias: impl Into<String>,
        files: LoraAdapterFiles,
        policy: LoraAdapterLoadPolicy,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        let (resolved_model_id, runtime) = self.lora_runtime_blocking(model_id)?;
        if !runtime.supports_live_updates() {
            return Err(LoraAdapterError::TensorParallelUnsupported {
                model_id: resolved_model_id,
            }
            .into());
        }
        let _permit = DynamicLoraRuntime::try_acquire_load_permit()?;
        let info = runtime
            .load_from_files_with_policy(alias, files, policy)
            .map_err(MistralRsError::from)?;
        self.ensure_lora_runtime_current_blocking(&resolved_model_id, &runtime)?;
        Self::log_lora_load(&resolved_model_id, &info, policy);
        Ok(info)
    }

    /// Unregister an adapter alias while allowing admitted requests to finish.
    pub async fn unload_lora_adapter(
        &self,
        model_id: Option<&str>,
        alias: &str,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        self.unload_lora_adapter_if_generation(model_id, alias, None)
            .await
    }

    /// Unregister an alias only if it still points at the expected generation.
    pub async fn unload_lora_adapter_if_generation(
        &self,
        model_id: Option<&str>,
        alias: &str,
        expected_generation: Option<AdapterGenerationId>,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        let (resolved_model_id, runtime) = self.lora_runtime(model_id).await?;
        if !runtime.supports_live_updates() {
            return Err(LoraAdapterError::TensorParallelUnsupported {
                model_id: resolved_model_id,
            }
            .into());
        }
        let alias = alias.to_string();
        let expected = runtime.clone();
        let info = tokio::task::spawn_blocking(move || {
            runtime.unload_if_generation(&alias, expected_generation)
        })
        .await
        .map_err(LoraAdapterError::Task)?
        .map_err(MistralRsError::from)?;
        self.ensure_lora_runtime_current(&resolved_model_id, &expected)
            .await?;
        Self::log_lora_unload(&resolved_model_id, &info);
        Ok(info)
    }

    /// Blocking variant of [`Self::unload_lora_adapter`].
    pub fn unload_lora_adapter_blocking(
        &self,
        model_id: Option<&str>,
        alias: &str,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        self.unload_lora_adapter_blocking_if_generation(model_id, alias, None)
    }

    /// Blocking variant of [`Self::unload_lora_adapter_if_generation`].
    pub fn unload_lora_adapter_blocking_if_generation(
        &self,
        model_id: Option<&str>,
        alias: &str,
        expected_generation: Option<AdapterGenerationId>,
    ) -> Result<LoraAdapterInfo, MistralRsError> {
        let (resolved_model_id, runtime) = self.lora_runtime_blocking(model_id)?;
        if !runtime.supports_live_updates() {
            return Err(LoraAdapterError::TensorParallelUnsupported {
                model_id: resolved_model_id,
            }
            .into());
        }
        let info = runtime
            .unload_if_generation(alias, expected_generation)
            .map_err(MistralRsError::from)?;
        self.ensure_lora_runtime_current_blocking(&resolved_model_id, &runtime)?;
        Self::log_lora_unload(&resolved_model_id, &info);
        Ok(info)
    }

    /// List loaded adapter aliases for a model.
    pub async fn list_lora_adapters(
        &self,
        model_id: Option<&str>,
    ) -> Result<Vec<LoraAdapterInfo>, MistralRsError> {
        let (_, runtime) = self.lora_runtime(model_id).await?;
        Ok(runtime.list())
    }

    /// Blocking variant of [`Self::list_lora_adapters`].
    pub fn list_lora_adapters_blocking(
        &self,
        model_id: Option<&str>,
    ) -> Result<Vec<LoraAdapterInfo>, MistralRsError> {
        let (_, runtime) = self.lora_runtime_blocking(model_id)?;
        Ok(runtime.list())
    }

    /// Return loaded aliases and complete resident-generation capacity usage.
    pub async fn lora_adapter_status(
        &self,
        model_id: Option<&str>,
    ) -> Result<LoraRuntimeStatus, MistralRsError> {
        let (_, runtime) = self.lora_runtime(model_id).await?;
        Ok(runtime.status())
    }

    /// Blocking variant of [`Self::lora_adapter_status`].
    pub fn lora_adapter_status_blocking(
        &self,
        model_id: Option<&str>,
    ) -> Result<LoraRuntimeStatus, MistralRsError> {
        let (_, runtime) = self.lora_runtime_blocking(model_id)?;
        Ok(runtime.status())
    }

    /// List every loaded adapter together with its owning base model.
    pub fn list_lora_adapter_routes(&self) -> Result<Vec<LoraAdapterRoute>, MistralRsError> {
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        let mut routes = Vec::new();
        for (model_id, engine) in engines.iter() {
            if let Some(runtime) = &engine.adapter_runtime {
                routes.extend(runtime.list().into_iter().map(|adapter| LoraAdapterRoute {
                    model_id: model_id.clone(),
                    adapter,
                }));
            }
        }
        routes.sort_by(|left, right| {
            (&left.model_id, &left.adapter.alias).cmp(&(&right.model_id, &right.adapter.alias))
        });
        Ok(routes)
    }

    fn prepare_request_dispatch(
        &self,
        request: &mut Request,
    ) -> Result<Sender<Request>, MistralRsError> {
        if let Request::Normal(request) = &mut *request {
            request.mark_enqueued();
        }
        let requested_model = match &*request {
            Request::Normal(request) => request.model_id.clone(),
            _ => None,
        };
        // Category of the request, used to pick a per-category default engine
        // when the caller sends model="default" (model_id == None).
        let preferred_category = match &*request {
            Request::Normal(request) => match &request.messages {
                RequestMessage::Embedding { .. } | RequestMessage::EmbeddingTokens { .. } => {
                    Some(ModelCategory::Embedding)
                }
                RequestMessage::Rerank { .. } => Some(ModelCategory::Reranker),
                _ => None,
            },
            _ => None,
        };
        self.get_sender(requested_model.as_deref(), preferred_category.clone())?;

        let model_id =
            self.resolve_alias_or_default(requested_model.as_deref(), preferred_category)?;
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        let engine = engines
            .get(&model_id)
            .ok_or_else(|| MistralRsError::ModelNotFound(model_id.clone()))?;
        if let Request::Normal(request) = request {
            if let Some(selection) = request.adapter.as_mut() {
                let runtime = engine.adapter_runtime.as_ref().ok_or_else(|| {
                    LoraAdapterError::RuntimeUnavailable {
                        model_id: model_id.clone(),
                    }
                })?;
                selection.pin(runtime)?;
                if let Some(generation) = selection.resolved_generation() {
                    debug!(model_id, %generation, "admitted LoRA adapter request");
                }
            }
        }
        Ok(engine.sender.clone())
    }

    pub async fn shutdown(self: Arc<Self>) -> Result<(), String> {
        let mut this =
            Arc::try_unwrap(self).map_err(|_| "Cannot shutdown while MistralRs is shared")?;
        let engines = this
            .engines
            .get_mut()
            .map_err(|_| "Failed to get mutable access to engines during shutdown")?;
        let mut engines = std::mem::take(engines);

        let senders = engines
            .values()
            .map(|engine| engine.sender.clone())
            .collect::<Vec<_>>();
        for sender in senders {
            let _ = sender.send(Request::Terminate).await;
        }

        for engine in engines.values_mut() {
            engine.join();
        }

        Ok(())
    }

    /// Create an engine instance with the given configuration
    fn create_engine_instance(
        pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        method: SchedulerConfig,
        config: EngineConfig,
        reboot_state: RebootState,
    ) -> Result<EngineInstance, String> {
        let (tx, rx) = channel(DEFAULT_ENGINE_REQUEST_QUEUE_CAPACITY);

        let pipeline_guard = pipeline.try_lock().unwrap();
        let category = pipeline_guard.category();
        let metadata = pipeline_guard.get_metadata();
        let kind = metadata.kind.clone();
        let device = pipeline_guard.device();
        let pipeline_name = pipeline_guard.name();
        let modalities = metadata.modalities.clone();
        let max_seq_len = match &category {
            ModelCategory::Diffusion | ModelCategory::Speech => None,
            _ => Some(metadata.max_seq_len),
        };
        let generation_defaults = pipeline_guard.generation_defaults();
        let encoder_cache_counters = pipeline_guard.encoder_cache_counters();
        let adapter_runtime = pipeline_guard.adapter_runtime();
        drop(pipeline_guard);

        // cuTile kernels JIT-compile into a thread-local cache, so warmup must run on the engine thread.
        #[cfg(feature = "cutile")]
        let warmup_device = device.clone();

        let logger = Arc::new(IntervalLogger::new(
            Duration::from_secs(5),
            encoder_cache_counters,
            format!(
                "[{} @ {:?}]",
                reboot_state
                    .model_label
                    .as_deref()
                    .unwrap_or(&pipeline_name),
                device
            ),
        ));
        let logger_for_engine = logger.clone();

        info!("Pipeline input modalities are {:?}", &modalities.input);
        info!("Pipeline output modalities are {:?}", &modalities.output);

        let mistralrs_config = MistralRsConfig {
            kind,
            device,
            category: category.clone(),
            modalities,
            max_seq_len,
            generation_defaults,
        };

        // Shared between engine and EngineInstance so the SDK/HTTP API
        // can access sessions without going through the request channel.
        let session_store = Arc::new(std::sync::Mutex::new(
            engine::agentic_session::AgenticSessionStore::new(),
        ));
        let session_store_for_engine = Arc::clone(&session_store);
        let file_store = files::FileStore::new();
        let file_store_for_engine = file_store.clone();

        let tx_for_engine = tx.clone();
        // Propagate Engine::new's outcome so a creation failure is a clean load error, not a zombie-engine panic.
        let (ready_tx, ready_rx) = std::sync::mpsc::sync_channel::<Result<(), String>>(1);
        let engine_handler = thread::spawn(move || {
            candle_core::utils::init_global_threadpool();
            #[cfg(feature = "metal")]
            objc::rc::autoreleasepool(move || {
                let rt = build_engine_runtime();
                rt.block_on(async move {
                    file_store_for_engine.spawn_cleanup_task();
                    let engine = match Engine::new(
                        tx_for_engine,
                        rx,
                        pipeline,
                        method,
                        config.no_kv_cache,
                        config.no_prefix_cache,
                        config.prefix_cache_n,
                        config.disable_eos_stop,
                        config.throughput_logging_enabled,
                        config.search_embedding_model,
                        config.search_callback.clone(),
                        config.tool_callbacks.clone(),
                        logger_for_engine,
                        session_store_for_engine,
                        file_store_for_engine,
                    ) {
                        Ok(engine) => {
                            let _ = ready_tx.send(Ok(()));
                            engine
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(format!("{e:#}")));
                            return;
                        }
                    };
                    #[cfg(feature = "cutile")]
                    if let Err(err) = mistralrs_quant::cutile::warmup_moe_kernels(&warmup_device) {
                        warn!("Failed to warm up cuTile MoE kernels: {err}");
                    }
                    Arc::new(engine).run().await;
                })
            });

            #[cfg(not(feature = "metal"))]
            {
                let rt = build_engine_runtime();
                rt.block_on(async move {
                    file_store_for_engine.spawn_cleanup_task();
                    let engine = match Engine::new(
                        tx_for_engine,
                        rx,
                        pipeline,
                        method,
                        config.no_kv_cache,
                        config.no_prefix_cache,
                        config.prefix_cache_n,
                        config.disable_eos_stop,
                        config.throughput_logging_enabled,
                        config.search_embedding_model,
                        config.search_callback.clone(),
                        config.tool_callbacks.clone(),
                        logger_for_engine,
                        session_store_for_engine,
                        file_store_for_engine,
                    ) {
                        Ok(engine) => {
                            let _ = ready_tx.send(Ok(()));
                            engine
                        }
                        Err(e) => {
                            let _ = ready_tx.send(Err(format!("{e:#}")));
                            return;
                        }
                    };
                    #[cfg(feature = "cutile")]
                    if let Err(err) = mistralrs_quant::cutile::warmup_moe_kernels(&warmup_device) {
                        warn!("Failed to warm up cuTile MoE kernels: {err}");
                    }
                    Arc::new(engine).run().await;
                })
            }
        });

        // Wait for the engine thread to report whether Engine::new succeeded
        // Propagate failures here instead of leaving a dead engine that looks loaded and then panics on the first request.
        match ready_rx.recv() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(format!("Engine creation failed: {e}")),
            Err(_) => return Err("Engine thread exited before reporting readiness".to_string()),
        }

        Ok(EngineInstance {
            sender: tx,
            engine_handler: Some(engine_handler),
            reboot_state,
            adapter_runtime,
            config: mistralrs_config,
            category,
            logger,
            session_store,
            file_store,
        })
    }

    /// Initialize MCP and code-execution tool callbacks and merge them into `tool_callbacks`.
    /// Used by both `MistralRsBuilder::new` and `add_model` so dynamically added models pick up
    /// the same external tools as the boot-time model.
    async fn init_external_tool_callbacks(
        #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))] pipeline: &Arc<
            tokio::sync::Mutex<dyn Pipeline>,
        >,
        tool_callbacks: &mut tools::ToolCallbacksWithTools,
        mcp_client_config: Option<&McpClientConfig>,
        #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))]
        code_exec_config: Option<&CodeExecutionConfig>,
        #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))] shell_config: Option<
            &ShellConfig,
        >,
    ) {
        if let Some(config) = mcp_client_config {
            let mut mcp_client = McpClient::new(config.clone());
            let total_servers = config.servers.len();

            match mcp_client.initialize().await {
                Ok(()) => {
                    let mcp_callbacks_with_tools = mcp_client.get_tool_callbacks_with_tools();
                    let tools_count = mcp_callbacks_with_tools.len();

                    for (name, callback_with_tool) in mcp_callbacks_with_tools {
                        tool_callbacks.insert(name.clone(), callback_with_tool.clone());
                    }

                    if tools_count == 0 {
                        warn!(
                            "MCP client initialized but no tools were registered from {} servers",
                            total_servers
                        );
                    } else {
                        info!(
                            "MCP client initialized successfully with {} tools from {} servers",
                            tools_count, total_servers
                        );
                    }
                }
                Err(e) => {
                    warn!(
                        "Failed to initialize MCP client with {} configured servers: {}",
                        total_servers, e
                    );
                    warn!("Continuing without MCP functionality. Check your MCP configuration and server availability.");
                }
            }
        }

        #[cfg(feature = "code-execution")]
        if let Some(code_exec_cfg) = code_exec_config {
            let exec_config = code_exec_cfg.clone();
            match mistralrs_code_exec::CodeExecutionManager::new(exec_config).await {
                Ok(manager) => {
                    let input_modalities: Vec<mistralrs_code_exec::InputModality> = {
                        let pipe = get_mut_arcmutex!(pipeline);
                        pipe.get_metadata()
                            .modalities
                            .input
                            .iter()
                            .filter_map(|m| match m {
                                pipeline::SupportedModality::Text => {
                                    Some(mistralrs_code_exec::InputModality::Text)
                                }
                                pipeline::SupportedModality::Vision => {
                                    Some(mistralrs_code_exec::InputModality::Vision)
                                }
                                pipeline::SupportedModality::Audio => {
                                    Some(mistralrs_code_exec::InputModality::Audio)
                                }
                                pipeline::SupportedModality::Video => {
                                    Some(mistralrs_code_exec::InputModality::Video)
                                }
                                _ => None,
                            })
                            .collect()
                    };
                    let effective = manager.effective_protection();
                    let network = manager.network_mode();
                    let callbacks = manager.get_tool_callbacks(&input_modalities);
                    let count = callbacks.len();
                    for (name, cb) in callbacks {
                        tool_callbacks.insert(name, cb);
                    }
                    warn!("============================================================");
                    warn!("  CODE EXECUTION IS ENABLED");
                    warn!("  The model can execute arbitrary Python code on this machine.");
                    if effective.any() {
                        let fs = if effective.fs_isolated {
                            "workdir + system libs only"
                        } else {
                            "NOT restricted"
                        };
                        let net = if effective.network_isolated {
                            match network {
                                Some(mistralrs_sandbox::NetworkMode::None) => "denied",
                                Some(mistralrs_sandbox::NetworkMode::Loopback) => "loopback only",
                                _ => "NOT restricted",
                            }
                        } else {
                            "NOT restricted"
                        };
                        warn!(
                            "  Sandbox: on. Filesystem: {fs}. Network: {net}. rlimits: {}.",
                            if effective.rlimits_applied {
                                "applied"
                            } else {
                                "not applied"
                            }
                        );
                        if !effective.fs_isolated || !effective.network_isolated {
                            warn!("  Some layers are inactive on this host. Use --sandbox on to make missing layers a hard error.");
                        }
                    } else {
                        warn!("  Sandbox: OFF. Network and filesystem are NOT restricted.");
                        warn!("  Pass a sandbox_policy (or --sandbox on at the CLI) to enable isolation.");
                    }
                    warn!("  See: https://docs.mistralrs.dev/reference/sandbox/");
                    warn!("============================================================");
                    info!("Code execution initialized with {count} tools");
                }
                Err(e) => {
                    warn!("Failed to initialize code execution: {e}");
                    warn!("Continuing without code execution functionality.");
                }
            }
        }

        #[cfg(feature = "code-execution")]
        if let Some(shell_cfg) = shell_config {
            let shell_config = shell_cfg.clone();
            match mistralrs_code_exec::ShellManager::new(shell_config).await {
                Ok(manager) => {
                    let effective = manager.effective_protection();
                    let network = manager.network_mode();
                    let callbacks = manager.get_tool_callbacks();
                    let count = callbacks.len();
                    for (name, cb) in callbacks {
                        tool_callbacks.insert(name, cb);
                    }
                    warn!("============================================================");
                    warn!("  SHELL EXECUTION IS ENABLED");
                    warn!("  The model can execute arbitrary shell commands on this machine.");
                    if effective.any() {
                        let fs = if effective.fs_isolated {
                            "workdir + system libs only"
                        } else {
                            "NOT restricted"
                        };
                        let net = if effective.network_isolated {
                            match network {
                                Some(mistralrs_sandbox::NetworkMode::None) => "denied",
                                Some(mistralrs_sandbox::NetworkMode::Loopback) => "loopback only",
                                _ => "NOT restricted",
                            }
                        } else {
                            "NOT restricted"
                        };
                        warn!(
                            "  Sandbox: on. Filesystem: {fs}. Network: {net}. rlimits: {}.",
                            if effective.rlimits_applied {
                                "applied"
                            } else {
                                "not applied"
                            }
                        );
                    } else {
                        warn!("  Sandbox: OFF. Network and filesystem are NOT restricted.");
                    }
                    warn!("  See: https://docs.mistralrs.dev/reference/sandbox/");
                    warn!("============================================================");
                    info!("Shell execution initialized with {count} tool");
                }
                Err(e) => {
                    warn!("Failed to initialize shell execution: {e}");
                    warn!("Continuing without shell execution functionality.");
                }
            }
        }
    }

    async fn new(config: MistralRsBuilder) -> Arc<Self> {
        info!("mistral.rs version: {MISTRALRS_VERSION}");
        info!("git revision: {MISTRALRS_GIT_REVISION}");
        let MistralRsBuilder {
            pipeline,
            method,
            model_id_override,
            log,
            no_kv_cache,
            no_prefix_cache,
            prefix_cache_n,
            disable_eos_stop,
            throughput_logging_enabled,
            search_embedding_model,
            search_callback,
            mut tool_callbacks,
            mcp_client_config,
            loader_config,
            #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))]
            code_exec_config,
            #[cfg_attr(not(feature = "code-execution"), allow(unused_variables))]
            shell_config,
            defer_daemon_start,
            router_policy,
        } = config;

        let device = get_mut_arcmutex!(pipeline).device();
        mistralrs_quant::cublaslt::maybe_init_cublas_lt_wrapper(device.clone());
        #[cfg(feature = "cuda")]
        match cuda::preload::preload_candle_ptx(&device) {
            Ok(count) if count > 0 => info!("Preloaded {count} Candle CUDA PTX functions."),
            Ok(_) => {}
            Err(err) => warn!("Failed to preload Candle CUDA PTX functions: {err}"),
        }

        let no_kv_cache = no_kv_cache.unwrap_or(false);
        let no_prefix_cache = no_prefix_cache.unwrap_or(false);
        let prefix_cache_n = prefix_cache_n.unwrap_or(16);
        let disable_eos_stop = disable_eos_stop.unwrap_or(false);

        Self::init_external_tool_callbacks(
            &pipeline,
            &mut tool_callbacks,
            mcp_client_config.as_ref(),
            code_exec_config.as_ref(),
            shell_config.as_ref(),
        )
        .await;

        let reboot_state = RebootState {
            pipeline: pipeline.clone(),
            method: method.clone(),
            model_label: model_id_override.clone(),
            no_kv_cache,
            no_prefix_cache,
            prefix_cache_n,
            disable_eos_stop,
            throughput_logging_enabled,
            search_embedding_model,
            search_callback: search_callback.clone(),
            tool_callbacks: tool_callbacks.clone(),
            mcp_client_config: mcp_client_config.clone(),
            loader_config,
        };

        let engine_config = EngineConfig {
            no_kv_cache,
            no_prefix_cache,
            prefix_cache_n,
            prefill_chunk_size: None,
            disable_eos_stop,
            throughput_logging_enabled,
            search_embedding_model,
            search_callback,
            tool_callbacks,
        };

        let engine_instance =
            Self::create_engine_instance(pipeline.clone(), method, engine_config, reboot_state)
                .expect("Failed to create engine instance");

        // The engine thread holds the pipeline lock through warmup; block
        // instead of racing it with try_lock.
        let pipeline_name = pipeline.lock().await.name();
        let (id, alias_map) = match model_id_override {
            Some(override_id) => {
                let mut alias_map = HashMap::new();
                if override_id != pipeline_name {
                    alias_map.insert(pipeline_name.clone(), override_id.clone());
                }
                (override_id, alias_map)
            }
            None => (pipeline_name.clone(), HashMap::new()),
        };

        if distributed::is_daemon() && !defer_daemon_start {
            let request_sender = engine_instance.sender.clone();

            if cfg!(feature = "ring") {
                // Ring daemon replicator
                distributed::ring_daemon_replicator(request_sender);
            } else {
                // NCCL daemon replicator
                distributed::nccl_daemon_replicator(request_sender);
            }

            #[allow(clippy::empty_loop)]
            loop {}
        }

        // Determine if the current runtime is multi-threaded, as blocking operations are not allowed in single-threaded mode
        let is_multi_threaded = tokio::runtime::Handle::try_current()
            .is_ok_and(|h| h.runtime_flavor() != tokio::runtime::RuntimeFlavor::CurrentThread);

        // Do a dummy run; skip UQFF writes, whose CPU-resident model cannot serve requests.
        let loaded_for_uqff_write = get_mut_arcmutex!(pipeline)
            .get_metadata()
            .loaded_for_uqff_write;
        if !distributed::is_daemon()
            && is_multi_threaded
            && !loaded_for_uqff_write
            && matches!(
                engine_instance.category,
                ModelCategory::Text | ModelCategory::Multimodal { .. }
            )
        {
            let clone_sender = engine_instance.sender.clone();
            tokio::task::block_in_place(|| {
                let (tx, mut rx) = channel(1);
                let req = Request::Normal(Box::new(NormalRequest {
                    id: 0,
                    queued_at: None,
                    messages: RequestMessage::Completion {
                        text: "hello".to_string(),
                        echo_prompt: false,
                        best_of: None,
                    },
                    sampling_params: SamplingParams {
                        max_len: Some(1),
                        ..SamplingParams::deterministic()
                    },
                    seed: None,
                    response: tx,
                    return_logprobs: false,
                    is_streaming: false,
                    constraint: Constraint::None,
                    suffix: None,
                    tool_choice: None,
                    tools: None,
                    logits_processors: None,
                    return_raw_logits: false,
                    web_search_options: None,
                    enable_code_execution: false,
                    enable_shell: false,
                    shell_options: None,
                    code_execution_permission: None,
                    code_execution_approval_notifier: None,
                    agent_permission: None,
                    agent_approval_handler: None,
                    agent_approval_notifier: None,
                    max_tool_rounds: None,
                    tool_dispatch_url: None,
                    model_id: None,
                    adapter: None,
                    truncate_sequence: false,
                    session_id: None,
                    files: None,
                    input_files: Vec::new(),
                }));
                debug!("Beginning dummy run.");
                let start = Instant::now();
                clone_sender.blocking_send(req).unwrap();

                // Drain all responses from the channel until it's closed
                let mut received_any = false;
                while let Some(_resp) = rx.blocking_recv() {
                    received_any = true;
                }

                if received_any {
                    let end = Instant::now();
                    debug!(
                        "Dummy run completed in {}s.",
                        end.duration_since(start).as_secs_f64()
                    );
                } else {
                    warn!("Dummy run failed!");
                }
            });

            // Reset logger counters so the dummy run doesn't pollute stats
            engine_instance.logger.reset();
        }
        moe::elastic::model_loaded();

        // Create engines map with the first engine
        let seed_category = engine_instance.category.clone();
        let mut engines = HashMap::new();
        engines.insert(id.clone(), engine_instance);

        Arc::new(Self {
            engines: RwLock::new(engines),
            unloaded_models: RwLock::new(HashMap::new()),
            reloading_models: RwLock::new(HashSet::new()),
            reload_cv: Arc::new((Mutex::new(0), Condvar::new())),
            last_used: RwLock::new(HashMap::from([(id.clone(), Instant::now())])),
            router_policy,
            default_engine_id: RwLock::new(Some(id.clone())),
            default_embedding_engine_id: RwLock::new(
                if seed_category == ModelCategory::Embedding {
                    Some(id.clone())
                } else {
                    None
                },
            ),
            default_reranker_engine_id: RwLock::new(if seed_category == ModelCategory::Reranker {
                Some(id.clone())
            } else {
                None
            }),
            model_aliases: RwLock::new(alias_map),
            log,
            id,
            creation_time: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time travel has occurred!")
                .as_secs(),
            next_request_id: Mutex::new(RefCell::new(1)),
        })
    }

    /// Headless instance: no seed engine. All models register lazy and load
    /// on first request; metadata routes (/health, /v1/models) work with
    /// zero residents. Daemon replication needs a seed engine, so headless
    /// boot refuses daemon mode at the server builder.
    pub fn new_headless(router_policy: RouterPolicy, log: Option<String>) -> Arc<Self> {
        info!("mistral.rs version: {MISTRALRS_VERSION}");
        info!("git revision: {MISTRALRS_GIT_REVISION}");
        Arc::new(Self {
            engines: RwLock::new(HashMap::new()),
            unloaded_models: RwLock::new(HashMap::new()),
            reloading_models: RwLock::new(HashSet::new()),
            reload_cv: Arc::new((Mutex::new(0), Condvar::new())),
            last_used: RwLock::new(HashMap::new()),
            router_policy,
            default_engine_id: RwLock::new(None),
            default_embedding_engine_id: RwLock::new(None),
            default_reranker_engine_id: RwLock::new(None),
            model_aliases: RwLock::new(HashMap::new()),
            log,
            id: "unseeded".to_string(),
            creation_time: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .expect("Time travel has occurred!")
                .as_secs(),
            next_request_id: Mutex::new(RefCell::new(1)),
        })
    }

    /// Attempts to reboot a specific engine by model_id
    fn reboot_engine(&self, model_id: &str) -> Result<(), MistralRsError> {
        let mut engines = self.engines.write().map_err(|_| {
            tracing::warn!("Couldn't get write lock on engines during reboot attempt");
            MistralRsError::EnginePoisoned
        })?;

        if let Some(engine_instance) = engines.get(model_id) {
            if !engine_instance.is_finished() {
                tracing::info!("Engine {} already running, returning ok", model_id);
                return Ok(());
            }

            let reboot_state = engine_instance.reboot_state.clone();
            let engine_config = EngineConfig {
                no_kv_cache: reboot_state.no_kv_cache,
                no_prefix_cache: reboot_state.no_prefix_cache,
                prefix_cache_n: reboot_state.prefix_cache_n,
                prefill_chunk_size: None,
                disable_eos_stop: reboot_state.disable_eos_stop,
                throughput_logging_enabled: reboot_state.throughput_logging_enabled,
                search_embedding_model: reboot_state.search_embedding_model,
                search_callback: reboot_state.search_callback.clone(),
                tool_callbacks: reboot_state.tool_callbacks.clone(),
            };
            let new_engine_instance = Self::create_engine_instance(
                reboot_state.pipeline.clone(),
                reboot_state.method.clone(),
                engine_config,
                reboot_state,
            )
            .map_err(|e| {
                tracing::error!("Failed to create new engine instance: {}", e);
                MistralRsError::EnginePoisoned
            })?;

            engines.insert(model_id.to_string(), new_engine_instance);
            tracing::info!("Successfully rebooted engine {}", model_id);
            Ok(())
        } else {
            Err(MistralRsError::EnginePoisoned)
        }
    }

    fn engine_dead(&self, model_id: &str) -> Result<bool, MistralRsError> {
        let engines = self.engines.read().map_err(|_| {
            tracing::warn!("Couldn't get read lock on engines!");
            MistralRsError::EnginePoisoned
        })?;

        if let Some(engine_instance) = engines.get(model_id) {
            Ok(engine_instance.is_finished())
        } else {
            Err(MistralRsError::EnginePoisoned)
        }
    }

    /// Get sender for a specific model. If model_id is None, uses default engine.
    /// If the model is unloaded, it is reloaded on demand: room is evicted
    /// first (LRU, see `evict_for_request`), and concurrent requests for the
    /// same model wait on the in-flight load instead of erroring.
    pub fn get_sender(
        &self,
        model_id: Option<&str>,
        preferred: Option<ModelCategory>,
    ) -> Result<Sender<Request>, MistralRsError> {
        let resolved_model_id = self.resolve_alias_or_default(model_id, preferred)?;

        loop {
            // Check if model is loaded
            let is_loaded = {
                let engines = self
                    .engines
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                engines.contains_key(&resolved_model_id)
            };

            if is_loaded {
                // Check if engine is dead and needs reboot
                if self.engine_dead(&resolved_model_id)? {
                    tracing::warn!("Engine {} is dead, rebooting", resolved_model_id);
                    self.reboot_engine(&resolved_model_id)?
                }

                let engines = self
                    .engines
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                if let Some(engine_instance) = engines.get(&resolved_model_id) {
                    self.touch_model(&resolved_model_id);
                    return Ok(engine_instance.sender.clone());
                }
            }

            // Check if model is unloaded - trigger auto-reload
            let is_unloaded = {
                let unloaded = self
                    .unloaded_models
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                unloaded.contains_key(&resolved_model_id)
            };

            if is_unloaded {
                // Atomically claim the loader role: whoever holds the write
                // lock and finds no marker inserts one. Everyone else waits
                // on the in-flight load. The claim releases in
                // `reload_claimed` (load attempted) or below (eviction
                // refused), always with a waiter wakeup.
                let claimed = {
                    let mut reloading = self
                        .reloading_models
                        .write()
                        .map_err(|_| MistralRsError::EnginePoisoned)?;
                    if reloading.contains(&resolved_model_id) {
                        false
                    } else {
                        reloading.insert(resolved_model_id.clone());
                        true
                    }
                };
                if !claimed {
                    self.wait_for_reload(&resolved_model_id)?;
                    continue;
                }
                tracing::info!(
                    "Model {} is unloaded, triggering auto-reload",
                    resolved_model_id
                );
                if let Err(e) = self.evict_for_request(&resolved_model_id) {
                    warn!("Demand-load of {resolved_model_id} refused: eviction failed ({e})");
                    self.release_reload_claim(&resolved_model_id);
                    return Err(e);
                }
                // Marker held: errors propagate, marker releases inside.
                if let Err(e) = self.reload_claimed_blocking(&resolved_model_id) {
                    warn!("Demand-load of {resolved_model_id} failed during load: {e}");
                    return Err(e);
                }
                self.touch_model(&resolved_model_id);
                continue;
            }

            // Loaded nowhere and not registered as unloaded: a load may
            // still be in flight (entry removed at the very end of reload).
            let is_reloading = self
                .reloading_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?
                .contains(&resolved_model_id);
            if is_reloading {
                return Err(MistralRsError::ModelReloading(resolved_model_id));
            }

            return Err(MistralRsError::ModelNotFound(resolved_model_id));
        }
    }

    /// Record a dispatch against an engine for LRU eviction. Best-effort:
    /// a poisoned lock must not fail the request it was looked up for.
    fn touch_model(&self, model_id: &str) {
        if let Ok(mut last_used) = self.last_used.write() {
            last_used.insert(model_id.to_string(), Instant::now());
        }
    }

    /// Wake all demand-load waiters. Called after every reload attempt,
    /// success or failure, so waiters re-check the maps instead of timing out.
    fn bump_reload_cv(&self) {
        let (lock, cv) = &*self.reload_cv;
        if let Ok(mut gen) = lock.lock() {
            *gen = gen.wrapping_add(1);
            cv.notify_all();
        }
    }

    /// Block until the in-flight load of `model_id` completes (or the
    /// policy load-wait timeout elapses). The caller re-checks the maps
    /// after every wake, so unrelated completions just cause another wait.
    fn wait_for_reload(&self, model_id: &str) -> Result<(), MistralRsError> {
        let timeout = self.router_policy.load_wait_timeout;
        let (lock, cv) = &*self.reload_cv;
        let gen = lock.lock().map_err(|_| MistralRsError::EnginePoisoned)?;
        let start = *gen;
        let (_guard, res) = cv
            .wait_timeout_while(gen, timeout, |g| {
                *g == start
                    && self
                        .reloading_models
                        .read()
                        .map(|reloading| reloading.contains(model_id))
                        .unwrap_or(false)
            })
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if res.timed_out() {
            return Err(MistralRsError::ReloadFailed(format!(
                "Timed out waiting for model {model_id} to reload"
            )));
        }
        Ok(())
    }

    /// Make room for a demand-load: engines idle past the router TTL go
    /// first, then the footprint estimate drives LRU eviction until it fits
    /// (plus headroom). Engines with admitted sequences are never evicted;
    /// models whose footprint can't be estimated (remote weights) load
    /// without eviction, as before. Explicit `/v1/models/reload` does not
    /// evict. No-op when the router policy disables auto-evict.
    fn evict_for_request(&self, model_id: &str) -> Result<(), MistralRsError> {
        if !self.router_policy.auto_evict {
            return Ok(());
        }
        self.evict_idle(model_id)?;
        let (device, need_bytes) = {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            let state = unloaded
                .get(model_id)
                .ok_or_else(|| MistralRsError::ModelNotFound(model_id.to_string()))?;
            let device = state.loader_config.device.clone();
            let memory = MemoryUsage.query(&device).map_err(|e| {
                MistralRsError::ReloadFailed(format!("Failed to query device memory: {e}"))
            })?;
            let Some(need) = estimate_load_bytes(
                &state.loader_config,
                memory.available() as u64,
                memory.total() as u64,
                self.router_policy.evict_headroom_bytes,
            ) else {
                warn!("Model {model_id} footprint unknown; loading without eviction");
                return Ok(());
            };
            (device, need)
        };

        let mut skipped = HashSet::new();
        let deadline = Instant::now() + self.router_policy.evict_busy_wait;
        let mut last_evicted: Option<Instant> = None;
        let mut wait_logged = false;
        loop {
            let available = MemoryUsage
                .query(&device)
                .map_err(|e| {
                    MistralRsError::ReloadFailed(format!("Failed to query device memory: {e}"))
                })?
                .available() as u64;
            info!(
                "evict check {model_id}: available ~{} MB vs need ~{} MB",
                available / 1024 / 1024,
                need_bytes / 1024 / 1024
            );
            if available >= need_bytes {
                return Ok(());
            }
            let (candidate, any_busy) = {
                let engines = self
                    .engines
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                let last_used = self
                    .last_used
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                let location = device.location();
                // Busy residents on other devices never free target-device
                // memory, so only same-device activity justifies waiting.
                let any_busy = engines.iter().any(|(id, inst)| {
                    *id != model_id
                        && inst.config.device.location() == location
                        && inst.logger.num_running() > 0
                });
                let candidate = lru_idle_pick(
                    engines.iter().map(|(id, inst)| ResidentView {
                        id,
                        location: inst.config.device.location(),
                        running: inst.logger.num_running(),
                        last_used: last_used.get(id).copied(),
                    }),
                    &location,
                    model_id,
                    &skipped,
                );
                (candidate, any_busy)
            };
            if let Some(candidate) = candidate {
                info!(
                    "Evicting LRU model {candidate} to make room for {model_id} (need ~{} MB)",
                    need_bytes / 1024 / 1024
                );
                if let Err(e) = self.unload_model(&candidate) {
                    warn!("Eviction of {candidate} failed ({e}); trying next candidate");
                    skipped.insert(candidate);
                } else {
                    last_evicted = Some(Instant::now());
                }
            } else {
                let reclaiming = last_evicted.is_some_and(|t| t.elapsed() < EVICT_RECLAIM_GRACE);
                if (any_busy || reclaiming) && Instant::now() < deadline {
                    if !wait_logged {
                        warn!(
                            "Demand-load of {model_id} waiting for memory: busy residents or evicted teardown (need ~{} MB)",
                            need_bytes / 1024 / 1024
                        );
                        wait_logged = true;
                    }
                    // Eviction teardown frees into the caching pool; trim so
                    // this poll actually observes the reclaimed memory.
                    #[cfg(any(feature = "cuda", feature = "rocm"))]
                    settle_device_after_teardown(&device);
                    std::thread::sleep(EVICT_BUSY_POLL);
                } else {
                    return Err(MistralRsError::ReloadFailed(format!(
                        "Insufficient device memory for model {model_id} (need ~{} MB) and no evictable resident model",
                        need_bytes / 1024 / 1024
                    )));
                }
            }
        }
    }

    /// Evict the LRU idle resident on `device` (excluding `for_model` and
    /// `tried`) to make room for a fit-rejected demand-load. The loader's
    /// fit check is the precise oracle, so this drives eviction for models
    /// whose pre-load footprint estimate is unknown (remote weights, exotic
    /// GGUF layouts). `Ok(None)` when nothing evictable remains on the
    /// device; unload failures move to `tried` and the next candidate is
    /// attempted.
    fn evict_lru_idle_on_device(
        &self,
        device: &Device,
        for_model: &str,
        tried: &mut HashSet<String>,
    ) -> Result<Option<String>, MistralRsError> {
        if !self.router_policy.auto_evict {
            return Ok(None);
        }
        loop {
            let candidate = {
                let engines = self
                    .engines
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                let last_used = self
                    .last_used
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                lru_idle_pick(
                    engines.iter().map(|(id, inst)| ResidentView {
                        id,
                        location: inst.config.device.location(),
                        running: inst.logger.num_running(),
                        last_used: last_used.get(id).copied(),
                    }),
                    &device.location(),
                    for_model,
                    tried,
                )
            };
            let Some(candidate) = candidate else {
                return Ok(None);
            };
            info!("Evicting LRU idle model {candidate} on {device:?} to make room for {for_model}");
            if let Err(e) = self.unload_model(&candidate) {
                warn!("Eviction of {candidate} failed ({e}); trying next candidate");
                tried.insert(candidate);
                continue;
            }
            return Ok(Some(candidate));
        }
    }

    /// Unload resident engines idle longer than the router TTL. Runs on
    /// demand-loads only, ahead of the fit-check loop; `ZERO` disables.
    /// Busy engines and the model being loaded are never TTL victims.
    fn evict_idle(&self, except: &str) -> Result<(), MistralRsError> {
        let ttl = self.router_policy.idle_ttl;
        if ttl.is_zero() {
            return Ok(());
        }
        let stale: Vec<String> = {
            let engines = self
                .engines
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            let last_used = self
                .last_used
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            engines
                .iter()
                .filter(|(id, _)| *id != except)
                .filter(|(_, inst)| inst.logger.num_running() == 0)
                .filter(|(id, _)| last_used.get(*id).is_some_and(|t| t.elapsed() > ttl))
                .map(|(id, _)| id.clone())
                .collect()
        };
        for id in stale {
            info!("Evicting idle model {id} (TTL {}s)", ttl.as_secs());
            if let Err(e) = self.unload_model(&id) {
                warn!("TTL eviction of {id} failed ({e})");
            }
        }
        Ok(())
    }

    /// Look up a file across all loaded engines. `None` if missing or expired.
    pub fn find_file(&self, id: &str) -> Option<Arc<files::File>> {
        self.try_find_file(id).ok().flatten()
    }

    /// Fallible variant of [`Self::find_file`].
    pub fn try_find_file(&self, id: &str) -> Result<Option<Arc<files::File>>, MistralRsError> {
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        for instance in engines.values() {
            if let Some(f) = instance.file_store.get(id) {
                return Ok(Some(f));
            }
        }
        Ok(None)
    }

    /// Every non-expired file across all loaded engines, including session-less runs. Order unspecified.
    pub fn list_files(&self) -> Vec<Arc<files::File>> {
        self.try_list_files().unwrap_or_default()
    }

    /// Fallible variant of [`Self::list_files`].
    pub fn try_list_files(&self) -> Result<Vec<Arc<files::File>>, MistralRsError> {
        let mut out = Vec::new();
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        for instance in engines.values() {
            out.extend(instance.file_store.list_all());
        }
        Ok(out)
    }

    /// Returns whether the file existed.
    pub fn remove_file(&self, id: &str) -> bool {
        self.try_remove_file(id).unwrap_or(false)
    }

    /// Fallible variant of [`Self::remove_file`].
    pub fn try_remove_file(&self, id: &str) -> Result<bool, MistralRsError> {
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        for instance in engines.values() {
            if instance.file_store.remove(id) {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub fn insert_file(
        &self,
        model_id: Option<&str>,
        file: files::File,
        session_id: Option<String>,
    ) -> Result<(), MistralRsError> {
        self.get_file_store(model_id)?.insert(file, session_id);
        Ok(())
    }

    pub fn attach_file_to_session(
        &self,
        model_id: Option<&str>,
        id: &str,
        session_id: &str,
    ) -> Result<bool, MistralRsError> {
        Ok(self
            .get_file_store(model_id)?
            .attach_to_session(id, session_id))
    }

    /// Agentic session store for `model_id` (or the default model). Returns an `Arc` to lock for inspect/mutate.
    pub fn get_session_store(
        &self,
        model_id: Option<&str>,
    ) -> Result<Arc<std::sync::Mutex<engine::agentic_session::AgenticSessionStore>>, MistralRsError>
    {
        let resolved_model_id = self.resolve_alias_or_default(model_id, None)?;
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        engines
            .get(&resolved_model_id)
            .map(|e| Arc::clone(&e.session_store))
            .ok_or(MistralRsError::ModelNotFound(resolved_model_id))
    }

    fn get_file_store(&self, model_id: Option<&str>) -> Result<files::FileStore, MistralRsError> {
        let resolved_model_id = self.resolve_alias_or_default(model_id, None)?;
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        engines
            .get(&resolved_model_id)
            .map(|e| e.file_store.clone())
            .ok_or(MistralRsError::ModelNotFound(resolved_model_id))
    }

    /// Export an agentic session by ID. Bundles the session's files (full bodies). `None` if missing.
    pub fn export_session(
        &self,
        model_id: Option<&str>,
        session_id: &str,
    ) -> Result<Option<engine::agentic_session::SerializedSession>, MistralRsError> {
        let store = self.get_session_store(model_id)?;
        let exported = {
            let mut guard = store.lock().map_err(|_| MistralRsError::EnginePoisoned)?;
            guard
                .export(session_id)
                .map_err(|e| MistralRsError::Other(e.to_string()))?
        };
        let Some(mut session) = exported else {
            return Ok(None);
        };
        let file_store = self.get_file_store(model_id)?;
        session.files = file_store
            .list_for_session(session_id)
            .into_iter()
            .map(|arc| (*arc).clone())
            .collect();
        Ok(Some(session))
    }

    /// Replaces any existing session with the same ID. Restores its files into the file store.
    pub fn import_session(
        &self,
        model_id: Option<&str>,
        session_id: String,
        session: engine::agentic_session::SerializedSession,
    ) -> Result<(), MistralRsError> {
        let files = session.files.clone();
        let store = self.get_session_store(model_id)?;
        {
            let mut guard = store.lock().map_err(|_| MistralRsError::EnginePoisoned)?;
            guard
                .import(session_id.clone(), session)
                .map_err(|e| MistralRsError::Other(e.to_string()))?;
        }
        let file_store = self.get_file_store(model_id)?;
        for f in files {
            file_store.insert(f, Some(session_id.clone()));
        }
        Ok(())
    }

    /// Clone the first `num_turns` complete turns from `src` into `dest`. A turn ends at the
    /// first assistant message without `tool_calls`. Used for branching: the new session diverges
    /// cleanly from the truncated prefix, so the branch's later edits don't bleed back.
    pub fn fork_session(
        &self,
        model_id: Option<&str>,
        src_session_id: &str,
        dest_session_id: String,
        num_turns: usize,
    ) -> Result<(), MistralRsError> {
        let store = self.get_session_store(model_id)?;
        let mut guard = store.lock().map_err(|_| MistralRsError::EnginePoisoned)?;
        guard
            .fork(src_session_id, dest_session_id, num_turns)
            .map_err(|e| MistralRsError::Other(e.to_string()))
    }

    /// Delete an agentic session. Returns whether the session existed.
    pub fn delete_session(
        &self,
        model_id: Option<&str>,
        session_id: &str,
    ) -> Result<bool, MistralRsError> {
        let store = self.get_session_store(model_id)?;
        let mut guard = store.lock().map_err(|_| MistralRsError::EnginePoisoned)?;
        Ok(guard.delete(session_id))
    }

    /// All stored session IDs. SDK-only, not exposed via HTTP.
    pub fn list_session_ids(&self, model_id: Option<&str>) -> Result<Vec<String>, MistralRsError> {
        let store = self.get_session_store(model_id)?;
        let guard = store.lock().map_err(|_| MistralRsError::EnginePoisoned)?;
        Ok(guard.list_ids())
    }

    pub fn get_id(&self) -> String {
        self.id.clone()
    }

    pub fn get_creation_time(&self) -> u64 {
        self.creation_time
    }

    fn resolve_alias(&self, model_id: &str) -> Result<String, MistralRsError> {
        let aliases = self
            .model_aliases
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if let Some(primary_id) = aliases.get(model_id) {
            Ok(primary_id.clone())
        } else {
            Ok(model_id.to_string())
        }
    }

    fn resolve_alias_or_default(
        &self,
        model_id: Option<&str>,
        preferred: Option<ModelCategory>,
    ) -> Result<String, MistralRsError> {
        match model_id {
            Some(id) => self.resolve_alias(id),
            None => {
                // Pick the default engine for the request's category, falling
                // back to the global default and then to a scan of loaded
                // engines so single-purpose servers (embedding-only or
                // reranker-only) still resolve model="default".
                let slot = match preferred {
                    Some(ModelCategory::Embedding) => &self.default_embedding_engine_id,
                    Some(ModelCategory::Reranker) => &self.default_reranker_engine_id,
                    _ => &self.default_engine_id,
                };
                if let Some(id) = slot
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?
                    .clone()
                {
                    return Ok(id);
                }
                // Scan loaded engines for a matching category.
                let engines = self
                    .engines
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                let scan_cat = preferred.unwrap_or(ModelCategory::Text);
                for (id, engine) in engines.iter() {
                    if engine.category == scan_cat {
                        return Ok(id.clone());
                    }
                }
                let unloaded = self
                    .unloaded_models
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                for (id, state) in unloaded.iter() {
                    let cat = state
                        .category
                        .clone()
                        .unwrap_or_else(|| state.loader_config.model_selected.category());
                    if cat == scan_cat {
                        return Ok(id.clone());
                    }
                }
                // Final fallback: global default, then first loaded engine, then
                // first unloaded model.
                if let Some(id) = self
                    .default_engine_id
                    .read()
                    .map_err(|_| MistralRsError::EnginePoisoned)?
                    .clone()
                {
                    return Ok(id);
                }
                if let Some(id) = engines.keys().next().cloned() {
                    return Ok(id);
                }
                unloaded
                    .keys()
                    .next()
                    .cloned()
                    .ok_or_else(|| MistralRsError::ModelNotFound("default".to_string()))
            }
        }
    }

    /// Register an alternate model ID that resolves to an existing model.
    pub fn register_model_alias(
        &self,
        alias: impl Into<String>,
        model_id: &str,
    ) -> Result<(), String> {
        let alias = alias.into();
        let resolved_model_id = self.resolve_alias(model_id).map_err(|e| e.to_string())?;

        if alias == resolved_model_id {
            return Ok(());
        }

        let reloading = self
            .reloading_models
            .read()
            .map_err(|_| "Failed to acquire read lock on reloading_models")?;
        let model_reloading = reloading.contains(&resolved_model_id);
        let alias_conflict = reloading.contains(&alias);
        drop(reloading);

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        let model_loaded = engines.contains_key(&resolved_model_id);
        let alias_conflict = alias_conflict || engines.contains_key(&alias);
        drop(engines);

        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| "Failed to acquire read lock on unloaded_models")?;
        let model_unloaded = unloaded.contains_key(&resolved_model_id);
        let alias_conflict = alias_conflict || unloaded.contains_key(&alias);
        drop(unloaded);

        if !(model_loaded || model_unloaded || model_reloading) {
            return Err(format!("Model {resolved_model_id} not found"));
        }

        if alias_conflict {
            return Err(format!(
                "Alias '{}' conflicts with an existing model ID",
                alias
            ));
        }

        let mut aliases = self
            .model_aliases
            .write()
            .map_err(|_| "Failed to acquire write lock on model_aliases")?;
        if let Some(existing) = aliases.get(&alias) {
            if existing == &resolved_model_id {
                return Ok(());
            }
            return Err(format!(
                "Alias '{}' is already assigned to model '{}'",
                alias, existing
            ));
        }
        aliases.insert(alias, resolved_model_id);
        Ok(())
    }

    /// Check if a model is known (loaded, unloaded, or reloading), resolving aliases if needed.
    pub fn model_exists(&self, model_id: &str) -> Result<bool, MistralRsError> {
        let resolved_model_id = self.resolve_alias(model_id)?;

        let reloading = self
            .reloading_models
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if reloading.contains(&resolved_model_id) {
            return Ok(true);
        }
        drop(reloading);

        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if engines.contains_key(&resolved_model_id) {
            return Ok(true);
        }
        drop(engines);

        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if unloaded.contains_key(&resolved_model_id) {
            return Ok(true);
        }

        Ok(false)
    }

    /// Get the interval logger for a specific model. If model_id is None, uses default engine.
    pub fn get_logger(
        &self,
        model_id: Option<&str>,
    ) -> Result<Arc<IntervalLogger>, MistralRsError> {
        let resolved_model_id = self.resolve_alias_or_default(model_id, None)?;

        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.logger.clone())
        } else {
            Err(MistralRsError::EnginePoisoned)
        }
    }

    /// Get model category for a specific model. If model_id is None, uses default engine.
    pub fn get_model_category(
        &self,
        model_id: Option<&str>,
    ) -> Result<ModelCategory, MistralRsError> {
        let resolved_model_id = self.resolve_alias_or_default(model_id, None)?;

        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.category.clone())
        } else {
            Err(MistralRsError::EnginePoisoned)
        }
    }

    /// Get the maximum supported sequence length for a model, if applicable.
    pub fn max_sequence_length(
        &self,
        model_id: Option<&str>,
    ) -> Result<Option<usize>, MistralRsError> {
        let resolved_model_id = self.resolve_alias_or_default(model_id, None)?;

        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.config.max_seq_len)
        } else {
            Err(MistralRsError::EnginePoisoned)
        }
    }

    pub fn next_request_id(&self) -> usize {
        let l = self.next_request_id.lock().unwrap();
        let last = &mut *l.borrow_mut();
        let last_v = *last;
        *last += 1;
        last_v
    }

    /// Add a new model engine to the MistralRs instance
    pub async fn add_model(
        &self,
        model_id: String,
        pipeline: Arc<tokio::sync::Mutex<dyn Pipeline>>,
        method: SchedulerConfig,
        config: AddModelConfig,
    ) -> Result<(), String> {
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| "Failed to acquire read lock on reloading_models")?;
            if reloading.contains(&model_id) {
                return Err(format!("Model {model_id} is currently reloading"));
            }
        }
        {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            if engines.contains_key(&model_id) {
                return Err(format!("Model {model_id} already exists"));
            }
        }
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| "Failed to acquire read lock on unloaded_models")?;
            if unloaded.contains_key(&model_id) {
                return Err(format!("Model {model_id} already exists (unloaded)"));
            }
        }
        {
            let aliases = self
                .model_aliases
                .read()
                .map_err(|_| "Failed to acquire read lock on model_aliases")?;
            if aliases.contains_key(&model_id) {
                return Err(format!(
                    "Model ID '{}' conflicts with an existing alias",
                    model_id
                ));
            }
        }

        let mut engine_config = config.engine_config;
        Self::init_external_tool_callbacks(
            &pipeline,
            &mut engine_config.tool_callbacks,
            config.mcp_client_config.as_ref(),
            config.code_exec_config.as_ref(),
            config.shell_config.as_ref(),
        )
        .await;

        let reboot_state = RebootState {
            pipeline: pipeline.clone(),
            method: method.clone(),
            no_kv_cache: engine_config.no_kv_cache,
            no_prefix_cache: engine_config.no_prefix_cache,
            prefix_cache_n: engine_config.prefix_cache_n,
            disable_eos_stop: engine_config.disable_eos_stop,
            throughput_logging_enabled: engine_config.throughput_logging_enabled,
            search_embedding_model: engine_config.search_embedding_model,
            search_callback: engine_config.search_callback.clone(),
            tool_callbacks: engine_config.tool_callbacks.clone(),
            mcp_client_config: config.mcp_client_config.clone(),
            model_label: Some(model_id.clone()),
            loader_config: config.loader_config.clone(),
        };

        let engine_instance =
            Self::create_engine_instance(pipeline, method, engine_config, reboot_state)?;

        let engine_category = engine_instance.category.clone();

        let mut engines = self
            .engines
            .write()
            .map_err(|_| "Failed to acquire write lock on engines")?;
        engines.insert(model_id.clone(), engine_instance);

        // First model overall stays the global default (backward compat for
        // chat/completion requests that send model="default").
        if engines.len() == 1 {
            let mut default_lock = self
                .default_engine_id
                .write()
                .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
            if default_lock.is_none() {
                *default_lock = Some(model_id.clone());
                info!("First model added, setting '{}' as default", model_id);
            }
        }
        // Per-category defaults so model="default" resolves to a compatible
        // engine for embedding/rerank requests too.
        match engine_category {
            ModelCategory::Embedding => {
                let mut lock = self
                    .default_embedding_engine_id
                    .write()
                    .map_err(|_| "Failed to acquire write lock on default_embedding_engine_id")?;
                if lock.is_none() {
                    *lock = Some(model_id.clone());
                    info!(
                        "First embedding model added, setting '{}' as default for embeddings",
                        model_id
                    );
                }
            }
            ModelCategory::Reranker => {
                let mut lock = self
                    .default_reranker_engine_id
                    .write()
                    .map_err(|_| "Failed to acquire write lock on default_reranker_engine_id")?;
                if lock.is_none() {
                    *lock = Some(model_id.clone());
                    info!(
                        "First reranker model added, setting '{}' as default for rerank",
                        model_id
                    );
                }
            }
            _ => {
                let mut lock = self
                    .default_engine_id
                    .write()
                    .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
                if lock.is_none() {
                    *lock = Some(model_id.clone());
                    info!(
                        "First text-capable model added, setting '{}' as default",
                        model_id
                    );
                }
            }
        }
        drop(engines);
        self.touch_model(&model_id);

        Ok(())
    }

    /// Register a model as unloaded without loading any weights.
    /// The model appears in listings as unloaded and is loaded on demand by
    /// the existing auto-reload path (`get_sender`) or an explicit
    /// `/v1/models/reload` call. Unlike `add_model` this never touches the
    /// default engine: with no running engine there is nothing to default to.
    pub fn add_unloaded_model(
        &self,
        model_id: String,
        state: UnloadedModelState,
    ) -> Result<(), String> {
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| "Failed to acquire read lock on reloading_models")?;
            if reloading.contains(&model_id) {
                return Err(format!("Model {model_id} is currently reloading"));
            }
        }
        {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            if engines.contains_key(&model_id) {
                return Err(format!("Model {model_id} already exists"));
            }
        }
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| "Failed to acquire read lock on unloaded_models")?;
            if unloaded.contains_key(&model_id) {
                return Err(format!("Model {model_id} already exists (unloaded)"));
            }
        }
        {
            let aliases = self
                .model_aliases
                .read()
                .map_err(|_| "Failed to acquire read lock on model_aliases")?;
            if aliases.contains_key(&model_id) {
                return Err(format!(
                    "Model ID '{}' conflicts with an existing alias",
                    model_id
                ));
            }
        }

        let mut unloaded = self
            .unloaded_models
            .write()
            .map_err(|_| "Failed to acquire write lock on unloaded_models")?;
        unloaded.insert(model_id.clone(), state);

        info!("Model '{model_id}' registered as unloaded (lazy)");
        Ok(())
    }

    /// Remove a model engine from the MistralRs instance
    pub fn remove_model(&self, model_id: &str) -> Result<(), String> {
        let resolved_model_id = self.resolve_alias(model_id).map_err(|e| e.to_string())?;
        let mut engines = self
            .engines
            .write()
            .map_err(|_| "Failed to acquire write lock on engines")?;

        if engines.len() <= 1 {
            return Err("Cannot remove the last model from MistralRs".to_string());
        }

        if let Some(engine_instance) = engines.remove(&resolved_model_id) {
            // Send terminate signal to the engine
            let _ = engine_instance.sender.blocking_send(Request::Terminate);

            // If this was the default engine, set a new default
            let mut default_lock = self
                .default_engine_id
                .write()
                .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
            if let Some(ref default_id) = *default_lock {
                if default_id == &resolved_model_id {
                    // Set the first available engine as the new default
                    *default_lock = engines.keys().next().cloned();
                }
            }
            drop(default_lock);
            drop(engines);

            // Remove any aliases pointing to the removed model
            let mut aliases = self
                .model_aliases
                .write()
                .map_err(|_| "Failed to acquire write lock on model_aliases")?;
            aliases.retain(|_, target| target != &resolved_model_id);
            drop(aliases);
            if let Ok(mut last_used) = self.last_used.write() {
                last_used.remove(&resolved_model_id);
            }

            Ok(())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// List all available model IDs
    pub fn list_models(&self) -> Result<Vec<String>, String> {
        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        Ok(engines.keys().cloned().collect())
    }

    /// Get the current default model ID
    pub fn get_default_model_id(&self) -> Result<Option<String>, String> {
        let default_lock = self
            .default_engine_id
            .read()
            .map_err(|_| "Failed to acquire read lock on default_engine_id")?;
        Ok(default_lock.clone())
    }

    /// Set the default model ID. Accepts loaded and lazy-registered
    /// (unloaded) models; requests without an explicit model trigger
    /// auto-reload for the latter.
    pub fn set_default_model_id(&self, model_id: &str) -> Result<(), String> {
        let resolved_model_id = self.resolve_alias(model_id).map_err(|e| e.to_string())?;
        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if !engines.contains_key(&resolved_model_id) {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| "Failed to acquire read lock on unloaded_models")?;
            if !unloaded.contains_key(&resolved_model_id) {
                return Err(format!("Model {resolved_model_id} not found"));
            }
        }
        drop(engines);

        let mut default_lock = self
            .default_engine_id
            .write()
            .map_err(|_| "Failed to acquire write lock on default_engine_id")?;
        let old_default = default_lock.clone();
        *default_lock = Some(resolved_model_id.clone());

        // Mirror the choice into the per-category default slot when the model
        // is already loaded, so model="default" keeps resolving to a compatible
        // engine for embedding/rerank requests too. Lazy (unloaded) models get
        // their category slot populated on first load via add_model.
        let category = {
            let engines = self
                .engines
                .read()
                .map_err(|_| "Failed to acquire read lock on engines")?;
            engines.get(&resolved_model_id).map(|e| e.category.clone())
        };
        if let Some(cat) = category {
            match cat {
                ModelCategory::Embedding => {
                    let mut lock = self.default_embedding_engine_id.write().map_err(|_| {
                        "Failed to acquire write lock on default_embedding_engine_id"
                    })?;
                    *lock = Some(resolved_model_id.clone());
                }
                ModelCategory::Reranker => {
                    let mut lock = self.default_reranker_engine_id.write().map_err(|_| {
                        "Failed to acquire write lock on default_reranker_engine_id"
                    })?;
                    *lock = Some(resolved_model_id.clone());
                }
                _ => {}
            }
        }

        // Log the change
        info!(
            "Default model changed: {:?} -> {:?}",
            old_default, resolved_model_id
        );

        Ok(())
    }

    /// Dispatch a request to the appropriate engine based on the model_id in the request
    pub fn send_request(&self, mut request: Request) -> Result<(), MistralRsError> {
        let sender = self.prepare_request_dispatch(&mut request)?;
        sender
            .blocking_send(request)
            .map_err(|_| MistralRsError::SenderPoisoned)
    }

    pub async fn send_request_async(&self, mut request: Request) -> Result<(), MistralRsError> {
        let sender = self.prepare_request_dispatch(&mut request)?;
        sender
            .send(request)
            .await
            .map_err(|_| MistralRsError::SenderPoisoned)
    }

    pub fn run_daemon_replicator_forever(self: Arc<Self>) -> ! {
        if cfg!(feature = "ring") {
            distributed::ring_daemon_replicator_mistralrs(self);
        } else {
            distributed::nccl_daemon_replicator_mistralrs(self);
        }

        #[allow(clippy::empty_loop)]
        loop {}
    }

    pub fn maybe_log_request(this: Arc<Self>, repr: String) {
        if let Some(file) = &this.log {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true) // Optionally create the file if it doesn't already exist
                .open(file)
                .expect("Unable to open file");
            let time = chrono::offset::Local::now();
            f.write_all(format!("Request at {time}: {repr}\n\n").as_bytes())
                .expect("Unable to write data");
        }
    }

    pub fn maybe_log_response<T: Serialize>(this: Arc<Self>, resp: &T) {
        if let Some(file) = &this.log {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true) // Optionally create the file if it doesn't already exist
                .open(file)
                .expect("Unable to open file");
            let time = chrono::offset::Local::now();
            let repr = serde_json::to_string(resp).expect("Serialization of response failed.");
            f.write_all(format!("Response at {time}: {repr}\n\n").as_bytes())
                .expect("Unable to write data");
        }
    }

    pub fn maybe_log_error(this: Arc<Self>, err: &dyn Error) {
        if let Some(file) = &this.log {
            let mut f = OpenOptions::new()
                .append(true)
                .create(true) // Optionally create the file if it doesn't already exist
                .open(file)
                .expect("Unable to open file");
            let time = chrono::offset::Local::now();
            f.write_all(format!("Error response at {time}: {err}\n\n").as_bytes())
                .expect("Unable to write data");
        }
    }

    /// Get the number of tools available for a specific model (including MCP tools)
    pub fn get_tools_count(&self, model_id: Option<&str>) -> Result<usize, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id, None)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.reboot_state.tool_callbacks.len())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// MCP-provided tools registered for `model_id`. Excludes built-ins (web search, code exec). Returns `(name, description)` per tool.
    pub fn list_mcp_tools(
        &self,
        model_id: Option<&str>,
    ) -> Result<Vec<(String, Option<String>)>, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id, None)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        let engine_instance = engines
            .get(&resolved_model_id)
            .ok_or_else(|| format!("Model {resolved_model_id} not found"))?;

        let mut tools: Vec<(String, Option<String>)> = engine_instance
            .reboot_state
            .tool_callbacks
            .values()
            .filter(|cb| {
                let name = &cb.tool.function.name;
                // Exclude built-in tools; everything else came from MCP.
                !search::search_tool_called(name) && {
                    #[cfg(feature = "code-execution")]
                    {
                        !mistralrs_code_exec::code_exec_tool_called(name)
                    }
                    #[cfg(not(feature = "code-execution"))]
                    {
                        true
                    }
                }
            })
            .map(|cb| {
                (
                    cb.tool.function.name.clone(),
                    cb.tool.function.description.clone(),
                )
            })
            .collect();
        tools.sort_by(|a, b| a.0.cmp(&b.0));
        Ok(tools)
    }

    /// Check if MCP client is configured for a specific model
    pub fn has_mcp_client(&self, model_id: Option<&str>) -> Result<bool, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id, None)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.reboot_state.mcp_client_config.is_some())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// Get config for a specific model
    pub fn config(&self, model_id: Option<&str>) -> Result<MistralRsConfig, String> {
        let resolved_model_id = self
            .resolve_alias_or_default(model_id, None)
            .map_err(|e| e.to_string())?;

        let engines = self
            .engines
            .read()
            .map_err(|_| "Failed to acquire read lock on engines")?;
        if let Some(engine_instance) = engines.get(&resolved_model_id) {
            Ok(engine_instance.config.clone())
        } else {
            Err(format!("Model {resolved_model_id} not found"))
        }
    }

    /// Unload a model from memory while preserving its configuration for later reload.
    /// The model can be reloaded automatically when a request is sent to it, or manually
    /// using `reload_model()`.
    ///
    /// Note: The model must have been added with a `ModelLoaderConfig` for auto-reload to work.
    /// Models added via `MistralRsBuilder` without explicit loader config cannot be reloaded.
    pub fn unload_model(&self, model_id: &str) -> Result<(), MistralRsError> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        // Check if already unloaded
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            if unloaded.contains_key(&resolved_model_id) {
                return Err(MistralRsError::ModelAlreadyUnloaded(
                    resolved_model_id.clone(),
                ));
            }
        }

        // Get the engine instance and create UnloadedModelState
        let mut engines = self
            .engines
            .write()
            .map_err(|_| MistralRsError::EnginePoisoned)?;

        let engine_instance = engines
            .get(&resolved_model_id)
            .ok_or_else(|| MistralRsError::ModelNotFound(resolved_model_id.clone()))?;

        let loader_config = engine_instance
            .reboot_state
            .loader_config
            .clone()
            .ok_or_else(|| MistralRsError::NoLoaderConfig(resolved_model_id.clone()))?;
        let mut engine_instance = engines
            .remove(&resolved_model_id)
            .expect("engine was present while holding the write lock");

        // Create the unloaded state
        let unloaded_state = UnloadedModelState {
            loader_config,
            scheduler_config: engine_instance.reboot_state.method.clone(),
            engine_config: EngineConfig {
                no_kv_cache: engine_instance.reboot_state.no_kv_cache,
                no_prefix_cache: engine_instance.reboot_state.no_prefix_cache,
                prefix_cache_n: engine_instance.reboot_state.prefix_cache_n,
                prefill_chunk_size: None,
                disable_eos_stop: engine_instance.reboot_state.disable_eos_stop,
                throughput_logging_enabled: engine_instance.reboot_state.throughput_logging_enabled,
                search_embedding_model: engine_instance.reboot_state.search_embedding_model,
                search_callback: engine_instance.reboot_state.search_callback.clone(),
                tool_callbacks: engine_instance.reboot_state.tool_callbacks.clone(),
            },
            mcp_client_config: engine_instance.reboot_state.mcp_client_config.clone(),
            category: Some(engine_instance.category.clone()),
            mistralrs_config: Some(engine_instance.config.clone()),
        };

        // Send terminate signal to the engine
        let _ = engine_instance.sender.try_send(Request::Terminate);

        drop(engines);

        // Wait for the engine thread to exit, then drop the engine instance
        // (which frees CUDA graphs and the last pipeline Arc -> tensors) and
        // only THEN trim the device caching pool back to the driver. Trimming
        // before the tensors are freed releases nothing, which is why the
        // previous attempt left the RTX 3090 (and the AMD pool) holding memory.
        engine_instance.join();
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let device = engine_instance.config.device.clone();
        drop(engine_instance);
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        settle_device_after_teardown(&device);

        // Store the unloaded state
        let mut unloaded = self
            .unloaded_models
            .write()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        unloaded.insert(resolved_model_id.to_string(), unloaded_state);
        drop(unloaded);
        if let Ok(mut last_used) = self.last_used.write() {
            last_used.remove(&resolved_model_id);
        }

        // the default binding survives unload: the model stays lazily reloadable
        // (re-inserted above) and request-time auto-reload resolves it
        info!("Model {} unloaded successfully", resolved_model_id);
        Ok(())
    }

    /// Manually reload a previously unloaded model.
    /// This is also called automatically by `get_sender()` when a request targets an unloaded model.
    pub async fn reload_model(&self, model_id: &str) -> Result<(), MistralRsError> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        // Check if already reloading
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            if reloading.contains(&resolved_model_id) {
                return Err(MistralRsError::ModelReloading(resolved_model_id.clone()));
            }
        }

        // Mark as reloading
        {
            let mut reloading = self
                .reloading_models
                .write()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            reloading.insert(resolved_model_id.clone());
        }

        self.reload_claimed(&resolved_model_id).await
    }

    /// Reload with the `reloading_models` marker already held by the caller.
    /// Removes the marker and wakes waiters on every outcome.
    async fn reload_claimed(&self, resolved_model_id: &str) -> Result<(), MistralRsError> {
        // Get the unloaded state
        let unloaded_state = {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            unloaded
                .get(resolved_model_id)
                .cloned()
                .ok_or_else(|| MistralRsError::ModelNotFound(resolved_model_id.to_string()))?
        };

        // Attempt to reload
        // Failed loads drop partial pipelines into the caching pool; settle
        // so the next attempt's fit check sees the freed blocks.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let reload_device = unloaded_state.loader_config.device.clone();
        let result = self
            .do_reload_model(resolved_model_id, unloaded_state)
            .await;
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if result.is_err() {
            crate::settle_device_after_teardown(&reload_device);
        }

        // Remove from reloading set and wake demand-load waiters (they
        // re-check the maps, so this runs on success and failure).
        {
            let mut reloading = self
                .reloading_models
                .write()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            reloading.remove(resolved_model_id);
        }
        self.bump_reload_cv();

        result
    }

    /// Internal method to perform the actual model reload
    async fn do_reload_model(
        &self,
        model_id: &str,
        unloaded_state: UnloadedModelState,
    ) -> Result<(), MistralRsError> {
        use crate::model_loader::LoaderBuilder;

        info!("Reloading model: {}", model_id);

        let loader_config = &unloaded_state.loader_config;

        // Boot-time BLAS init is skipped by headless boot; first load covers it.
        mistralrs_quant::cublaslt::maybe_init_cublas_lt_wrapper(loader_config.device.clone());

        // Build the loader from the stored config
        let loader = LoaderBuilder::new(loader_config.model_selected.clone())
            .with_chat_template(loader_config.chat_template.clone())
            .with_jinja_explicit(loader_config.jinja_explicit.clone())
            .with_max_model_len(loader_config.max_model_len)
            .with_hf_config_overrides(loader_config.hf_config_overrides.clone())
            .with_no_kv_cache(unloaded_state.engine_config.no_kv_cache)
            .with_mtp(
                loader_config
                    .mtp_config
                    .as_ref()
                    .is_some_and(MtpConfig::is_builtin),
            )
            .with_encoder_cache_memory_bytes(loader_config.encoder_cache_memory_bytes)
            .with_expert_device(loader_config.expert_device.clone())
            .build()
            .map_err(|e| MistralRsError::ReloadFailed(format!("Failed to build loader: {e}")))?;
        // free memory, which can lag async eviction teardown; retry that
        // specific refusal until the demand-load wait budget lapses. The
        // fit check is the precise capacity oracle, so it also drives
        // eviction for models whose pre-load footprint is unknown (remote
        // weights, exotic GGUF layouts), where refusing to evict would
        // strand residents.
        let fit_deadline = Instant::now() + self.router_policy.evict_busy_wait;
        let mut evict_tried: HashSet<String> = HashSet::new();
        let mut last_evicted: Option<Instant> = None;
        let mut wait_logged = false;
        let mut last_free: Option<u64> = None;
        let mut doomed_refusals: u32 = 0;
        let pipeline = loop {
            match loader.load_model_from_hf(
                loader_config.hf_revision.clone(),
                loader_config.token_source.clone(),
                &loader_config.dtype,
                &loader_config.device,
                loader_config.silent,
                loader_config.device_map_setting.clone(),
                loader_config.isq,
                loader_config.paged_attn_config,
            ) {
                Ok(pipeline) => break pipeline,
                Err(e) => {
                    let msg = e.to_string();
                    let fit_rejected = msg.contains("does not fit on the devices")
                        || msg.contains("Num GPU blocks is 0")
                        || msg.contains("cannot fit its fixed model components");
                    if !fit_rejected {
                        return Err(MistralRsError::ReloadFailed(format!(
                            "Failed to load model: {e}"
                        )));
                    }
                    let reclaiming =
                        last_evicted.is_some_and(|t| t.elapsed() < EVICT_RECLAIM_GRACE);
                    if !reclaiming {
                        if let Some(evicted) = self.evict_lru_idle_on_device(
                            &loader_config.device,
                            model_id,
                            &mut evict_tried,
                        )? {
                            info!(
                                "Fit check rejected for {model_id}; evicted {evicted}, retrying load"
                            );
                            last_evicted = Some(Instant::now());
                            wait_logged = false;
                            last_free = None;
                            doomed_refusals = 0;
                            continue;
                        }
                    }
                    if Instant::now() < fit_deadline {
                        // Doomed-spin detection: with no residents on the
                        // target device and no eviction reclaiming, free
                        // memory cannot change between retries. A repeated
                        // refusal with flat availability means the model
                        // itself does not fit; bail instead of polling out
                        // the whole wait budget. Busy residents keep the
                        // wait alive (they can idle out and be evicted).
                        let any_resident = self
                            .engines
                            .read()
                            .map(|engines| {
                                engines.values().any(|inst| {
                                    inst.config.device.location() == loader_config.device.location()
                                })
                            })
                            .unwrap_or(true);
                        if !reclaiming && !any_resident {
                            let free = MemoryUsage
                                .query(&loader_config.device)
                                .ok()
                                .map(|memory| memory.available() as u64);
                            if free.is_some() && free == last_free {
                                doomed_refusals += 1;
                                if doomed_refusals >= RELOAD_FIT_DOOMED_RETRIES {
                                    return Err(MistralRsError::ReloadFailed(format!(
                                        "Demand-load of {model_id}: fit check rejected with ~{} MB free, no residents to evict, and no change across retries; the model does not fit on {:?}",
                                        free.unwrap_or(0) / 1024 / 1024,
                                        loader_config.device
                                    )));
                                }
                            } else {
                                doomed_refusals = 0;
                            }
                            last_free = free;
                        } else {
                            doomed_refusals = 0;
                            last_free = None;
                        }
                        if !wait_logged {
                            warn!(
                                "Demand-load of {model_id}: loader fit check rejected (evicted memory still reclaiming), retrying in {RELOAD_FIT_POLL:?}"
                            );
                            wait_logged = true;
                        }
                        // Prior attempts and evictions free into the caching
                        // pool; trim so the next fit check sees the blocks.
                        #[cfg(any(feature = "cuda", feature = "rocm"))]
                        settle_device_after_teardown(&loader_config.device);
                        tokio::time::sleep(RELOAD_FIT_POLL).await;
                    } else {
                        return Err(MistralRsError::ReloadFailed(format!(
                            "Failed to load model: fit check rejected and no idle resident left to evict on {:?}",
                            loader_config.device
                        )));
                    }
                }
            }
        };

        let realized_cache_config = {
            let mut pipeline = pipeline.lock().await;
            if let Some(mtp_config) = loader_config.mtp_config.clone() {
                let prefix_cache_capacity = if unloaded_state.engine_config.no_prefix_cache {
                    0
                } else {
                    unloaded_state.engine_config.prefix_cache_n
                };
                // Settle-then-attach: the load's ISQ/weight transients
                // still sit in the device allocator's cache at attach
                // instant, fragmenting the contiguous room the draft
                // head and checkpoint lanes need (the known 24GB-3090
                // attach-OOM mode). Synchronize + trim before the first
                // attempt, and retry once after a second settle when the
                // first attempt dies with an OOM signature. Genuine
                // errors fail fast, as before.
                #[cfg(any(feature = "cuda", feature = "rocm"))]
                settle_cuda_allocator_for_speculative_attach(&*pipeline);
                if let Err(first_err) = pipeline.attach_speculative_with_runtime(
                    SpeculativeConfig::Mtp(
                        mtp_config.clone().with_draft_lm_head_isq(loader_config.isq),
                    ),
                    MtpRuntimeConfig::new(prefix_cache_capacity),
                ) {
                    if !is_oom_attach_error(&first_err) {
                        return Err(MistralRsError::ReloadFailed(format!(
                            "Failed to attach MTP speculative decoding: {first_err}"
                        )));
                    }
                    warn!(
                        "MTP attach for {model_id} OOM'd at load instant ({first_err}); settling allocator and retrying once"
                    );
                    #[cfg(any(feature = "cuda", feature = "rocm"))]
                    settle_cuda_allocator_for_speculative_attach(&*pipeline);
                    pipeline
                        .attach_speculative_with_runtime(
                            SpeculativeConfig::Mtp(
                                mtp_config.with_draft_lm_head_isq(loader_config.isq),
                            ),
                            MtpRuntimeConfig::new(prefix_cache_capacity),
                        )
                        .map_err(|e| {
                            MistralRsError::ReloadFailed(format!(
                                "Failed to attach MTP speculative decoding (after settle retry): {e}"
                            ))
                        })?;
                }
                // Pre-warm the sparse kernels now, while the GPU is idle:
                // their first launch freezes the HSA executable, which
                // hung mid-serve behind a busy GPU once. Non-fatal;
                // serving continues if it fails. Solo-rocm serves via
                // the workspace path (no direct fn), so only cuda builds.
                #[cfg(feature = "cuda")]
                for device in pipeline.execution_devices() {
                    if let Err(err) =
                        crate::cuda::speculative_rejection::prewarm_sparse_rejection_kernels(
                            &device,
                        )
                    {
                        warn!(
                            "MTP sparse-kernel pre-warm on {device:?} failed (serving continues): {err}"
                        );
                    }
                }
            }
            pipeline.get_metadata().cache_config.clone()
        };
        let mut scheduler_config = unloaded_state.scheduler_config;
        scheduler_config
            .refresh_paged_cache_config(realized_cache_config)
            .map_err(|e| {
                MistralRsError::ReloadFailed(format!(
                    "Failed to refresh scheduler cache configuration: {e}"
                ))
            })?;

        // Create the reboot state
        let reboot_state = RebootState {
            pipeline: pipeline.clone(),
            method: scheduler_config.clone(),
            no_kv_cache: unloaded_state.engine_config.no_kv_cache,
            no_prefix_cache: unloaded_state.engine_config.no_prefix_cache,
            prefix_cache_n: unloaded_state.engine_config.prefix_cache_n,
            disable_eos_stop: unloaded_state.engine_config.disable_eos_stop,
            throughput_logging_enabled: unloaded_state.engine_config.throughput_logging_enabled,
            search_embedding_model: unloaded_state.engine_config.search_embedding_model,
            search_callback: unloaded_state.engine_config.search_callback.clone(),
            tool_callbacks: unloaded_state.engine_config.tool_callbacks.clone(),
            mcp_client_config: unloaded_state.mcp_client_config.clone(),
            model_label: Some(model_id.to_string()),
            loader_config: Some(unloaded_state.loader_config.clone()),
        };

        let engine_instance = Self::create_engine_instance(
            pipeline,
            scheduler_config,
            unloaded_state.engine_config,
            reboot_state,
        )
        .map_err(|e| MistralRsError::ReloadFailed(format!("Failed to create engine: {e}")))?;

        // Add to engines map
        let reloaded_category = engine_instance.category.clone();
        {
            let mut engines = self
                .engines
                .write()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            engines.insert(model_id.to_string(), engine_instance);
        }

        // Populate per-category defaults on (re)load so lazy models become the
        // default for their lane once they are actually resident.
        match reloaded_category {
            ModelCategory::Embedding => {
                let mut lock = self
                    .default_embedding_engine_id
                    .write()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                if lock.is_none() {
                    *lock = Some(model_id.to_string());
                }
            }
            ModelCategory::Reranker => {
                let mut lock = self
                    .default_reranker_engine_id
                    .write()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                if lock.is_none() {
                    *lock = Some(model_id.to_string());
                }
            }
            _ => {
                let mut lock = self
                    .default_engine_id
                    .write()
                    .map_err(|_| MistralRsError::EnginePoisoned)?;
                if lock.is_none() {
                    *lock = Some(model_id.to_string());
                }
            }
        }

        // Remove from unloaded map
        {
            let mut unloaded = self
                .unloaded_models
                .write()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            unloaded.remove(model_id);
        }

        info!("Model {} reloaded successfully", model_id);
        self.touch_model(model_id);
        Ok(())
    }

    /// Synchronous version of reload_model for use in non-async contexts.
    ///
    /// This method handles different runtime contexts appropriately:
    /// - If called from a multi-threaded tokio runtime, uses `block_in_place`
    /// - If called from a single-threaded runtime, returns an error (use `reload_model()` instead)
    /// - If called outside any runtime, creates a temporary runtime
    pub fn reload_model_blocking(&self, model_id: &str) -> Result<(), MistralRsError> {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread {
                    Err(MistralRsError::ReloadFailed(
                        "Cannot reload model blocking from single-threaded runtime. Use reload_model() instead.".to_string()
                    ))
                } else {
                    tokio::task::block_in_place(|| handle.block_on(self.reload_model(model_id)))
                }
            }
            Err(_) => {
                let rt = tokio::runtime::Runtime::new().map_err(|e| {
                    MistralRsError::ReloadFailed(format!("Failed to create runtime: {e}"))
                })?;
                rt.block_on(self.reload_model(model_id))
            }
        }
    }

    /// Blocking `reload_claimed`: same runtime handling as
    /// `reload_model_blocking`, but the caller holds the reloading marker.
    fn reload_claimed_blocking(&self, resolved_model_id: &str) -> Result<(), MistralRsError> {
        match tokio::runtime::Handle::try_current() {
            Ok(handle) => {
                if handle.runtime_flavor() == tokio::runtime::RuntimeFlavor::CurrentThread {
                    Err(MistralRsError::ReloadFailed(
                        "Cannot reload model blocking from single-threaded runtime. Use reload_model() instead.".to_string()
                    ))
                } else {
                    tokio::task::block_in_place(|| {
                        handle.block_on(self.reload_claimed(resolved_model_id))
                    })
                }
            }
            Err(_) => {
                let rt = tokio::runtime::Runtime::new().map_err(|e| {
                    MistralRsError::ReloadFailed(format!("Failed to create runtime: {e}"))
                })?;
                rt.block_on(self.reload_claimed(resolved_model_id))
            }
        }
    }

    /// Release a reloading marker claimed in `get_sender` when the load
    /// cannot proceed (eviction failure), and wake waiters so they move on
    /// instead of timing out.
    fn release_reload_claim(&self, resolved_model_id: &str) {
        info!("Reload claim for {resolved_model_id} released, load aborted");
        if let Ok(mut reloading) = self.reloading_models.write() {
            reloading.remove(resolved_model_id);
        }
        self.bump_reload_cv();
    }

    /// List all unloaded model IDs
    pub fn list_unloaded_models(&self) -> Result<Vec<String>, MistralRsError> {
        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        Ok(unloaded.keys().cloned().collect())
    }

    /// Check if a model is currently loaded (as opposed to unloaded)
    pub fn is_model_loaded(&self, model_id: &str) -> Result<bool, MistralRsError> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        Ok(engines.contains_key(&resolved_model_id))
    }

    /// Get the status of a model, or None if not found
    pub fn get_model_status(&self, model_id: &str) -> Result<Option<ModelStatus>, MistralRsError> {
        let resolved_model_id = self.resolve_alias(model_id)?;
        // Check if reloading
        {
            let reloading = self
                .reloading_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            if reloading.contains(&resolved_model_id) {
                return Ok(Some(ModelStatus::Reloading));
            }
        }

        // Check if loaded
        {
            let engines = self
                .engines
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            if engines.contains_key(&resolved_model_id) {
                return Ok(Some(ModelStatus::Loaded));
            }
        }

        // Check if unloaded
        {
            let unloaded = self
                .unloaded_models
                .read()
                .map_err(|_| MistralRsError::EnginePoisoned)?;
            if unloaded.contains_key(&resolved_model_id) {
                return Ok(Some(ModelStatus::Unloaded));
            }
        }

        Ok(None)
    }

    /// List all models with their status
    pub fn list_models_with_status(&self) -> Result<Vec<(String, ModelStatus)>, MistralRsError> {
        let mut result = Vec::new();

        // Get reloading models
        let reloading = self
            .reloading_models
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        for model_id in reloading.iter() {
            result.push((model_id.clone(), ModelStatus::Reloading));
        }
        drop(reloading);

        // Get loaded models
        let engines = self
            .engines
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        for model_id in engines.keys() {
            result.push((model_id.clone(), ModelStatus::Loaded));
        }
        drop(engines);

        // Get unloaded models
        let unloaded = self
            .unloaded_models
            .read()
            .map_err(|_| MistralRsError::EnginePoisoned)?;
        for model_id in unloaded.keys() {
            // Skip if already in reloading
            if !result.iter().any(|(id, _)| id == model_id) {
                result.push((model_id.clone(), ModelStatus::Unloaded));
            }
        }

        Ok(result)
    }
}

/// Estimated device bytes a demand-load needs: local weight files plus the
/// planned KV budget plus headroom. `None` when either side is unknowable
/// pre-load (remote weights, context-sized KV); callers then skip eviction.
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
fn estimate_load_bytes(
    loader_config: &ModelLoaderConfig,
    _available_now: u64,
    total_bytes: u64,
    headroom_bytes: u64,
) -> Option<u64> {
    let on_disk = gguf_local_weight_bytes(&loader_config.model_selected)?;
    // Expert-split lanes hold their MoE expert tensors in host RAM, so the
    // device charge excludes them; the header scan keeps this gate in sync
    // with the loader's own post-offload fit check. A failed scan keeps the
    // full charge (refuses, never OOMs).
    let expert_host = match loader_config.expert_device.as_deref() {
        Some("cpu") => gguf_expert_host_bytes(&loader_config.model_selected),
        _ => None,
    };
    // ISQ quantizes in flight, so the device holds the target dtype, not the
    // file bytes. Scale down (never up: the transient can still hold
    // source-sized buffers, and overestimating only refuses, never OOMs).
    let weights = match loader_config.isq {
        None => on_disk.saturating_sub(expert_host.unwrap_or(0)),
        Some(target) => {
            let ratio = isq_bits_per_weight(target)
                / gguf_source_bits_per_weight(&loader_config.model_selected);
            let scaled = ((on_disk as f64 * ratio).ceil() as u64).min(on_disk);
            let expert_scaled = (expert_host.unwrap_or(0) as f64 * ratio).ceil() as u64;
            scaled.saturating_sub(expert_scaled)
        }
    };
    // NO_MMAP shards read straight into a host Vec while the device copy
    // catches up, so a load transiently holds weights twice. Charge it or the
    // loader's own fit check runs against ~25 GB less than the gate saw.
    let staging = if std::env::var("MISTRALRS_GGUF_NO_MMAP").ok().as_deref() == Some("1") {
        weights
    } else {
        0
    };
    let kv = match &loader_config.paged_attn_config {
        None => 0,
        Some(planned) => match planned.mem_gpu {
            MemoryGpuConfig::MbAmount(v) => v as u64 * 1024 * 1024,
            MemoryGpuConfig::BestEffortMbAmount { target_mb, .. } => target_mb as u64 * 1024 * 1024,
            // Mirror the loader chain for Utilization KV: planned = total*f - weights,
            // minus the runtime reserve (activations + graph arena) so the pool cannot
            // eat the share the runtime needs to actually serve (2026-10-14: a 4B on a
            // 24GB card planned a 15.4GB pool and starved decode graphs into OOM), and
            // unified-memory devices cap KV at the model-context byte ceiling (observed
            // 16 GiB for the deployed hybrid lineup). The loader min()s KV against
            // post-load free memory at load time, so underestimating here only shrinks
            // context window, never OOMs.
            MemoryGpuConfig::Utilization(f) => {
                let planned = (total_bytes as f64 * f as f64 - weights as f64).max(0.0) as u64;
                let runtime_reserve =
                    (total_bytes / 100).saturating_mul(UTILIZATION_RUNTIME_RESERVE_PERCENT as u64);
                planned
                    .saturating_sub(runtime_reserve)
                    .min(UNIFIED_KV_TOKEN_CAP_BYTES)
            }
            // Exact-size pools are deterministic: tokens x per-token KV bytes
            // from the GGUF headers. Charging every block overestimates
            // hybrids whose recurrent layers hold no paged KV, which only
            // refuses; the loader fit check stays the precise oracle.
            MemoryGpuConfig::ContextSize(tokens) => {
                let act_dtype = match loader_config.dtype {
                    ModelDType::Auto | ModelDType::BF16 => DType::BF16,
                    ModelDType::F16 => DType::F16,
                    ModelDType::F32 => DType::F32,
                };
                let k_bits = planned.k_type().bits_per_elem(act_dtype) as u64;
                let v_bits = planned.v_type().bits_per_elem(act_dtype) as u64;
                let per_token = gguf_kv_bytes_per_token_estimate(
                    &loader_config.model_selected,
                    k_bits,
                    v_bits,
                )?;
                tokens as u64 * per_token
            }
        },
    };
    Some(
        weights
            .saturating_add(staging)
            .saturating_add(kv)
            .saturating_add(headroom_bytes),
    )
}

pub(crate) const fn isq_bits_per_weight(t: IsqType) -> f64 {
    match t {
        IsqType::Q4_0 | IsqType::Q4_1 | IsqType::Q4K | IsqType::HQQ4 | IsqType::AFQ4 => 4.5,
        IsqType::Q5_0 | IsqType::Q5_1 | IsqType::Q5K => 5.5,
        IsqType::Q2K | IsqType::AFQ2 => 2.6,
        IsqType::Q3K | IsqType::AFQ3 => 3.9,
        IsqType::Q6K | IsqType::AFQ6 => 6.6,
        IsqType::Q8K => 8.5,
        _ => 8.0,
    }
}

// Nominal source bits parsed from the GGUF filename tag. Unknown tags fall
// back to 16 (fp16): overestimating only refuses loads, underestimating OOMs.
fn gguf_source_bits_per_weight(selected: &ModelSelected) -> f64 {
    let name = match selected {
        ModelSelected::GGUF {
            quantized_filename, ..
        }
        | ModelSelected::XLoraGGUF {
            quantized_filename, ..
        }
        | ModelSelected::LoraGGUF {
            quantized_filename, ..
        } => quantized_filename.to_uppercase(),
        _ => return 16.0,
    };
    for (tag, bits) in [
        ("Q8_0", 8.0),
        ("Q8_1", 8.0),
        ("Q4_0", 4.5),
        ("Q4_1", 4.5),
        ("Q2K", 2.6),
        ("Q3K", 3.9),
        ("Q4K", 4.5),
        ("Q5K", 5.5),
        ("Q6K", 6.6),
        ("Q8K", 8.5),
        ("F16", 16.0),
        ("BF16", 16.0),
        ("FP16", 16.0),
        ("F32", 32.0),
        ("FP32", 32.0),
    ] {
        if name.contains(tag) {
            return bits;
        }
    }
    16.0
}

/// Per-token paged KV bytes from the first local GGUF shard's headers
/// (headers only; tensor payloads are never touched). KV heads fall back
/// to query heads, value length to key length; hybrid blocks without
/// paged KV are still charged, so the result overestimates rather than
/// under. `None` for hub ids, unreadable files, and layouts missing the
/// generic attention keys.
fn gguf_kv_bytes_per_token_estimate(
    selected: &ModelSelected,
    k_bits: u64,
    v_bits: u64,
) -> Option<u64> {
    let (base, files) = match selected {
        ModelSelected::GGUF {
            quantized_model_id,
            quantized_filename,
            ..
        }
        | ModelSelected::XLoraGGUF {
            quantized_model_id,
            quantized_filename,
            ..
        }
        | ModelSelected::LoraGGUF {
            quantized_model_id,
            quantized_filename,
            ..
        } => (quantized_model_id, quantized_filename),
        _ => return None,
    };
    let first = files.split(';').next()?;
    let file = std::fs::File::open(std::path::Path::new(base).join(first)).ok()?;
    let metadata =
        candle_core::quantized::gguf_file::Content::read(&mut std::io::BufReader::new(file))
            .ok()?
            .metadata;
    let arch = metadata
        .get("general.architecture")?
        .to_string()
        .ok()?
        .clone();
    let field = |name: &str| {
        metadata
            .get(&format!("{arch}.{name}"))
            .and_then(|v| v.to_u64().ok())
    };
    let n_layers = field("block_count")?;
    let head_count = field("attention.head_count")?;
    let head_count_kv = field("attention.head_count_kv").unwrap_or(head_count);
    let key_len = field("attention.key_length")?;
    let value_len = field("attention.value_length").unwrap_or(key_len);
    Some(n_layers * head_count_kv * (key_len * k_bits + value_len * v_bits) / 8)
}

/// On-disk bytes of local GGUF weight files (shards + projector). `None`
/// for hub repo ids, missing files, and non-GGUF selections.
fn gguf_local_weight_bytes(selected: &ModelSelected) -> Option<u64> {
    let (base, files, mmproj) = match selected {
        ModelSelected::GGUF {
            quantized_model_id,
            quantized_filename,
            mmproj_filename,
            ..
        } => (
            quantized_model_id,
            quantized_filename,
            mmproj_filename.as_ref(),
        ),
        ModelSelected::XLoraGGUF {
            quantized_model_id,
            quantized_filename,
            ..
        }
        | ModelSelected::LoraGGUF {
            quantized_model_id,
            quantized_filename,
            ..
        } => (quantized_model_id, quantized_filename, None),
        _ => return None,
    };
    let base_path = std::path::Path::new(base);
    if !base_path.is_dir() {
        return None;
    }
    let mut names: Vec<&str> = files.split(';').collect();
    if let Some(m) = mmproj {
        names.extend(m.split(';'));
    }
    let mut total = 0u64;
    for name in names {
        total = total.saturating_add(std::fs::metadata(base_path.join(name)).ok()?.len());
    }
    Some(total)
}

/// Bytes of GGUF expert tensors (the MoE roles the loader routes to
/// `expert_device`): the canonical llama.cpp stacked names plus the
/// Granite sparse-MoE form. `None` when the archive cannot be scanned,
/// which callers treat as "charge everything" (refuse, never OOM).
fn gguf_expert_host_bytes(selected: &ModelSelected) -> Option<u64> {
    let (base, files) = match selected {
        ModelSelected::GGUF {
            quantized_model_id,
            quantized_filename,
            ..
        } => (quantized_model_id, quantized_filename),
        ModelSelected::XLoraGGUF {
            quantized_model_id,
            quantized_filename,
            ..
        }
        | ModelSelected::LoraGGUF {
            quantized_model_id,
            quantized_filename,
            ..
        } => (quantized_model_id, quantized_filename),
        _ => return None,
    };
    let base_path = std::path::Path::new(base);
    if !base_path.is_dir() {
        return None;
    }
    let mut total = 0u64;
    for name in files.split(';') {
        let archive = mistralrs_quant::GgufArchive::open_file(base_path.join(name)).ok()?;
        for info in archive.tensors().values() {
            if gguf_tensor_is_expert(info.name()) {
                total = total.saturating_add(info.byte_len()? as u64);
            }
        }
    }
    Some(total)
}

fn gguf_tensor_is_expert(name: &str) -> bool {
    name.contains("ffn_gate_exps")
        || name.contains("ffn_up_exps")
        || name.contains("ffn_down_exps")
        || name.contains("ffn_gate_up_exps")
        || name.contains("block_sparse_moe")
}

#[cfg(test)]
#[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};

    fn empty_state() -> MistralRs {
        MistralRs {
            engines: RwLock::new(HashMap::new()),
            unloaded_models: RwLock::new(HashMap::new()),
            reloading_models: RwLock::new(HashSet::new()),
            reload_cv: Arc::new((Mutex::new(0), Condvar::new())),
            last_used: RwLock::new(HashMap::new()),
            router_policy: RouterPolicy::default(),
            default_engine_id: RwLock::new(None),
            default_embedding_engine_id: RwLock::new(None),
            default_reranker_engine_id: RwLock::new(None),
            model_aliases: RwLock::new(HashMap::new()),
            log: None,
            id: "test".to_string(),
            creation_time: 0,
            next_request_id: Mutex::new(RefCell::new(1)),
        }
    }

    #[test]
    fn missing_default_sender_is_model_not_found() {
        assert!(matches!(
            empty_state().get_sender(None, None),
            Err(MistralRsError::ModelNotFound(model)) if model == "default"
        ));
        assert!(matches!(
            empty_state().get_sender(Some("wrong-model"), None),
            Err(MistralRsError::ModelNotFound(model)) if model == "wrong-model"
        ));
    }

    #[test]
    fn reloading_sender_preserves_model_state_error() {
        let state = empty_state();
        state
            .reloading_models
            .write()
            .unwrap()
            .insert("model".to_string());
        assert!(matches!(
            state.get_sender(Some("model"), None),
            Err(MistralRsError::ModelReloading(model)) if model == "model"
        ));
    }

    #[test]
    fn fallible_file_helpers_preserve_poisoned_engine_error() {
        let state = empty_state();

        let result = catch_unwind(AssertUnwindSafe(|| {
            let _guard = state.engines.write().unwrap();
            panic!("poison engines lock");
        }));
        assert!(result.is_err());

        assert!(matches!(
            state.try_find_file("file-id"),
            Err(MistralRsError::EnginePoisoned)
        ));
        assert!(matches!(
            state.try_list_files(),
            Err(MistralRsError::EnginePoisoned)
        ));
        assert!(matches!(
            state.try_remove_file("file-id"),
            Err(MistralRsError::EnginePoisoned)
        ));
    }

    // P0-4: demand-load router estimator coverage. estimate_load_bytes gates
    // every lazy load; these pin its arithmetic with local fixtures, no GPU.

    static ESTIMATE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// Force MISTRALRS_GGUF_NO_MMAP on/off for one test, restoring the
    /// previous value on drop. The estimator reads process env, and Rust
    /// runs tests in one process, so callers must hold ESTIMATE_ENV_LOCK.
    struct NoMmapEnv {
        prev: Option<String>,
    }

    impl NoMmapEnv {
        fn set(value: Option<&str>) -> Self {
            let key = "MISTRALRS_GGUF_NO_MMAP";
            let prev = std::env::var(key).ok();
            match value {
                Some(v) => std::env::set_var(key, v),
                None => std::env::remove_var(key),
            }
            Self { prev }
        }
    }

    impl Drop for NoMmapEnv {
        fn drop(&mut self) {
            match &self.prev {
                Some(v) => std::env::set_var("MISTRALRS_GGUF_NO_MMAP", v),
                None => std::env::remove_var("MISTRALRS_GGUF_NO_MMAP"),
            }
        }
    }

    fn write_sized(dir: &std::path::Path, name: &str, bytes: usize) {
        std::fs::write(dir.join(name), vec![0xABu8; bytes]).unwrap();
    }

    fn gguf_loader_config(
        dir: &std::path::Path,
        files: &str,
        mmproj: Option<&str>,
        paged: Option<PagedAttentionConfig>,
    ) -> ModelLoaderConfig {
        ModelLoaderConfig {
            model_selected: ModelSelected::gguf_for_tests(dir, files, mmproj),
            token_source: TokenSource::None,
            hf_revision: None,
            dtype: ModelDType::Auto,
            device: Device::Cpu,
            device_map_setting: DeviceMapSetting::Auto(AutoDeviceMapParams::Text {
                max_seq_len: AutoDeviceMapParams::DEFAULT_MAX_SEQ_LEN,
                max_batch_size: AutoDeviceMapParams::DEFAULT_MAX_BATCH_SIZE,
            }),
            isq: None,
            paged_attn_config: paged,
            silent: true,
            chat_template: None,
            jinja_explicit: None,
            max_model_len: None,
            hf_config_overrides: None,
            mtp_config: None,
            expert_device: None,
            expert_hot_cache_mb: None,
            encoder_cache_memory_bytes: None,
        }
    }

    fn mb_paged_config(mem_gpu: MemoryGpuConfig) -> PagedAttentionConfig {
        PagedAttentionConfig::new(None, mem_gpu, PagedCacheType::Q8_0).unwrap()
    }

    const EST_WEIGHT_BYTES: u64 = 10 * 1024 * 1024;
    const EST_HEADROOM_BYTES: u64 = 2 * 1024 * 1024 * 1024;

    #[test]
    fn estimate_weights_plus_headroom_without_paged() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, None);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_heap_staging_doubles_weights() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(Some("1"));
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, None);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(2 * EST_WEIGHT_BYTES + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_sums_shards_and_mmproj() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "a.gguf", 6 * 1024 * 1024);
        write_sized(dir.path(), "b.gguf", 4 * 1024 * 1024);
        write_sized(dir.path(), "p.gguf", 2 * 1024 * 1024);
        let cfg = gguf_loader_config(dir.path(), "a.gguf;b.gguf", Some("p.gguf"), None);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(12 * 1024 * 1024 + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_isq_scales_weights_down() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        // F16 source quantized to Q4K in flight: device holds ~4.5/16 of file.
        write_sized(dir.path(), "w-F16.gguf", EST_WEIGHT_BYTES as usize);
        let mut cfg = gguf_loader_config(dir.path(), "w-F16.gguf", None, None);
        cfg.isq = Some(IsqType::Q4K);
        let scaled = ((EST_WEIGHT_BYTES as f64 * 4.5 / 16.0).ceil() as u64).min(EST_WEIGHT_BYTES);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(scaled + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_isq_never_exceeds_file() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        // Q2K source with a "bigger" ISQ target: clamped to on-disk bytes.
        write_sized(dir.path(), "w-Q2K.gguf", EST_WEIGHT_BYTES as usize);
        let mut cfg = gguf_loader_config(dir.path(), "w-Q2K.gguf", None, None);
        cfg.isq = Some(IsqType::Q8K);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_isq_unknown_tag_treats_source_as_f16() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w-MYSTERIOUS.gguf", EST_WEIGHT_BYTES as usize);
        let mut cfg = gguf_loader_config(dir.path(), "w-MYSTERIOUS.gguf", None, None);
        cfg.isq = Some(IsqType::Q4K);
        let scaled = ((EST_WEIGHT_BYTES as f64 * 4.5 / 16.0).ceil() as u64).min(EST_WEIGHT_BYTES);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(scaled + EST_HEADROOM_BYTES)
        );
    }

    /// Minimal single-file GGUF v3 writer for the estimator tests: the u32
    /// alignment key plus F32 tensors laid out per the spec (offsets
    /// aligned, data padded), so the archive scan is byte-exact.
    fn write_min_gguf(path: &std::path::Path, tensors: &[(&str, usize)]) {
        const ALIGN: usize = 32;
        fn put_u32(out: &mut Vec<u8>, value: u32) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        fn put_u64(out: &mut Vec<u8>, value: u64) {
            out.extend_from_slice(&value.to_le_bytes());
        }
        fn put_str(out: &mut Vec<u8>, value: &str) {
            put_u64(out, value.len() as u64);
            out.extend_from_slice(value.as_bytes());
        }
        let mut offsets = Vec::new();
        let mut next = 0usize;
        for &(_, bytes) in tensors {
            offsets.push(next);
            next += bytes.div_ceil(ALIGN) * ALIGN;
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        put_u32(&mut out, 3);
        put_u64(&mut out, tensors.len() as u64);
        put_u64(&mut out, 1); // metadata count
        put_str(&mut out, "general.alignment");
        put_u32(&mut out, 4); // U32
        put_u32(&mut out, ALIGN as u32);
        for ((name, bytes), offset) in tensors.iter().zip(&offsets) {
            put_str(&mut out, name);
            put_u32(&mut out, 1); // ndims
            put_u64(&mut out, *bytes as u64 / 4); // F32 elems
            put_u32(&mut out, 0); // F32
            put_u64(&mut out, *offset as u64);
        }
        out.resize(out.len().div_ceil(ALIGN) * ALIGN, 0);
        for &(_, bytes) in tensors {
            out.extend(std::iter::repeat_n(0u8, bytes.div_ceil(ALIGN) * ALIGN));
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn estimate_excludes_expert_bytes_for_cpu_expert_split() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_min_gguf(
            &dir.path().join("w.gguf"),
            &[
                ("blk.0.attn_q.weight", 4 * 1024 * 1024),
                ("blk.0.ffn_gate_exps.weight", 4 * 1024 * 1024),
                ("blk.0.ffn_up_exps.weight", 2 * 1024 * 1024),
            ],
        );
        let expert_bytes: u64 = 6 * 1024 * 1024;
        let file_len = std::fs::metadata(dir.path().join("w.gguf")).unwrap().len();
        let mut cfg = gguf_loader_config(dir.path(), "w.gguf", None, None);
        // Without the split the whole file charges the device.
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(file_len + EST_HEADROOM_BYTES)
        );
        // With experts on the host only the dense share charges.
        cfg.expert_device = Some("cpu".to_string());
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(file_len - expert_bytes + EST_HEADROOM_BYTES)
        );
        // An unscannable file keeps the full charge (refuses, never OOMs).
        write_sized(dir.path(), "bad.gguf", EST_WEIGHT_BYTES as usize);
        let mut cfg = gguf_loader_config(dir.path(), "bad.gguf", None, None);
        cfg.expert_device = Some("cpu".to_string());
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_mb_kv_budget() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let paged = mb_paged_config(MemoryGpuConfig::MbAmount(512));
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, Some(paged));
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + 512 * 1024 * 1024 + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_best_effort_kv_uses_target() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let paged = mb_paged_config(MemoryGpuConfig::BestEffortMbAmount {
            target_mb: 1024,
            min_mb: Some(256),
        });
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, Some(paged));
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + 1024 * 1024 * 1024 + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_utilization_below_cap() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let paged = mb_paged_config(MemoryGpuConfig::Utilization(0.5));
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, Some(paged));
        let total = 8u64 * 1024 * 1024 * 1024;
        let planned = (total as f64 * 0.5 - EST_WEIGHT_BYTES as f64).max(0.0) as u64;
        let reserve = (total / 100) * UTILIZATION_RUNTIME_RESERVE_PERCENT as u64;
        let kv = planned.saturating_sub(reserve);
        assert!(kv < 16 * 1024 * 1024 * 1024);
        assert_eq!(
            estimate_load_bytes(&cfg, total, total, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + kv + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_utilization_capped_at_16gib() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let paged = mb_paged_config(MemoryGpuConfig::Utilization(0.9));
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, Some(paged));
        let total = 200u64 * 1024 * 1024 * 1024;
        assert_eq!(
            estimate_load_bytes(&cfg, total, total, EST_HEADROOM_BYTES),
            Some(EST_WEIGHT_BYTES + 16 * 1024 * 1024 * 1024 + EST_HEADROOM_BYTES)
        );
    }

    /// Header-only GGUF: magic, version 2, no tensors, u32 metadata
    /// entries plus the architecture string (gguf_file::write's layout).
    fn write_header_gguf(path: &std::path::Path, arch: &str, fields: &[(&str, u32)]) {
        let mut out = Vec::new();
        out.extend_from_slice(&0x46554747u32.to_le_bytes());
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(fields.len() as u64 + 1).to_le_bytes());
        let entry = |out: &mut Vec<u8>, name: &str| {
            out.extend_from_slice(&(name.len() as u64).to_le_bytes());
            out.extend_from_slice(name.as_bytes());
        };
        entry(&mut out, "general.architecture");
        out.extend_from_slice(&8u32.to_le_bytes());
        out.extend_from_slice(&(arch.len() as u64).to_le_bytes());
        out.extend_from_slice(arch.as_bytes());
        for (name, val) in fields {
            entry(&mut out, name);
            out.extend_from_slice(&4u32.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        }
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn estimate_contextsize_kv_from_headers() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        // 4 blocks, 8 query heads / 4 KV heads, K=V=64: Q8_0 both sides
        // (mb_paged_config) gives 4*4*(64*8+64*8)/8 = 2048 B/token.
        write_header_gguf(
            &dir.path().join("w.gguf"),
            "qwen3",
            &[
                ("qwen3.block_count", 4),
                ("qwen3.attention.head_count", 8),
                ("qwen3.attention.head_count_kv", 4),
                ("qwen3.attention.key_length", 64),
            ],
        );
        let on_disk = std::fs::metadata(dir.path().join("w.gguf")).unwrap().len();
        let paged = mb_paged_config(MemoryGpuConfig::ContextSize(32_768));
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, Some(paged));
        let kv = 32_768u64 * 2048;
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            Some(on_disk + kv + EST_HEADROOM_BYTES)
        );
    }

    #[test]
    fn estimate_contextsize_garbage_layout_is_unknown() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        write_sized(dir.path(), "w.gguf", EST_WEIGHT_BYTES as usize);
        let paged = mb_paged_config(MemoryGpuConfig::ContextSize(131_072));
        let cfg = gguf_loader_config(dir.path(), "w.gguf", None, Some(paged));
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            None
        );
    }

    #[test]
    fn estimate_missing_file_is_unknown() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let dir = tempfile::tempdir().unwrap();
        let cfg = gguf_loader_config(dir.path(), "nope.gguf", None, None);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            None
        );
    }

    #[test]
    fn estimate_missing_dir_is_unknown() {
        let _lock = ESTIMATE_ENV_LOCK.lock().unwrap();
        let _env = NoMmapEnv::set(None);
        let missing = std::path::Path::new("/definitely/not/here-xyz");
        let cfg = gguf_loader_config(missing, "w.gguf", None, None);
        assert_eq!(
            estimate_load_bytes(&cfg, u64::MAX, u64::MAX, EST_HEADROOM_BYTES),
            None
        );
    }

    #[test]
    fn evict_for_request_respects_disabled_policy() {
        let mut state = empty_state();
        state.router_policy.auto_evict = false;
        assert!(state.evict_for_request("anything").is_ok());
    }

    #[test]
    fn evict_for_request_unknown_model_is_not_found() {
        let state = empty_state();
        assert!(matches!(
            state.evict_for_request("ghost"),
            Err(MistralRsError::ModelNotFound(m)) if m == "ghost"
        ));
    }

    #[test]
    fn evict_idle_empty_state_is_noop() {
        let mut state = empty_state();
        state.router_policy.idle_ttl = Duration::ZERO;
        assert!(state.evict_idle("anything").is_ok());
        state.router_policy.idle_ttl = Duration::from_secs(60);
        assert!(state.evict_idle("anything").is_ok());
    }

    fn resident(
        id: &str,
        location: DeviceLocation,
        running: usize,
        last_used: Option<Instant>,
    ) -> ResidentView<'_> {
        ResidentView {
            id,
            location,
            running,
            last_used,
        }
    }

    #[test]
    fn lru_pick_prefers_least_recently_used_on_device() {
        let now = Instant::now();
        let older = now - Duration::from_secs(100);
        let loc = DeviceLocation::Cpu;
        let tried = HashSet::new();
        assert_eq!(
            lru_idle_pick(
                [
                    resident("new", loc.clone(), 0, Some(now)),
                    resident("old", loc.clone(), 0, Some(older)),
                ],
                &loc,
                "loader",
                &tried,
            ),
            Some("old".to_string())
        );
    }

    #[test]
    fn lru_pick_skips_other_devices_busy_self_and_tried() {
        let now = Instant::now();
        let here = DeviceLocation::Cpu;
        let elsewhere = DeviceLocation::Cuda { gpu_id: 0 };
        let tried: HashSet<String> = ["tried".to_string()].into_iter().collect();
        assert_eq!(
            lru_idle_pick(
                [
                    resident("off-device", elsewhere, 0, Some(now)),
                    resident("busy", here.clone(), 1, Some(now)),
                    resident("self", here.clone(), 0, Some(now)),
                    resident("tried", here.clone(), 0, Some(now)),
                    resident("idle", here.clone(), 0, Some(now)),
                ],
                &here,
                "self",
                &tried,
            ),
            Some("idle".to_string())
        );
        assert_eq!(
            lru_idle_pick(
                [resident("off-device", elsewhere, 0, Some(now))],
                &here,
                "loader",
                &HashSet::new(),
            ),
            None
        );
    }
}
