//! `--n-cpu-moe` / `--cpu-moe`: a Qwen3-MoE whose routed experts live in RAM gives the logits and
//! the greedy tokens of the same model kept whole on `hip:0`. Tiny random model, eager cache.
//! `--moe-hot-cache-mb` too, with GGUF experts: some run from VRAM slots, the rest on the CPU.

use std::{collections::HashMap, sync::Arc};

use candle_core::quantized::{GgmlDType, QTensor};
use candle_core::{DType, Device, IndexOp, Result, Tensor};
use mistralrs_quant::{
    GgufMatMul, QuantMethod, QuantMethodConfig, QuantizedWeightSource, Shard, ShardedSafeTensors,
};
use serde_json::json;

use super::multi_token_parity::{base_config, fresh, with, RandomWeights, VOCAB};
use super::qwen3_moe::{Config, Model};
use crate::{
    device_map::DeviceMapSetting,
    moe,
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoadingMetadata,
        NormalModel,
    },
};

const LAYERS: usize = 4;
const EXPERTS: usize = 8;
const PROMPT: [u32; 6] = [3, 17, 42, 9, 28, 51];
const STEPS: usize = 8;

fn config() -> Result<Config> {
    config_with(json!({}))
}

fn config_with(extra: serde_json::Value) -> Result<Config> {
    let moe = with(
        base_config(),
        json!({
            "num_hidden_layers": LAYERS,
            "max_window_layers": LAYERS,
            "use_sliding_window": false,
            "num_experts": EXPERTS,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 32,
            "decoder_sparse_step": 1,
            "mlp_only_layers": [],
            "norm_topk_prob": true,
        }),
    );
    serde_json::from_value(with(moe, extra)).map_err(candle_core::Error::wrap)
}

fn weights() -> Result<RandomWeights> {
    let weights = fresh();
    for layer in 0..LAYERS {
        for expert in 0..EXPERTS {
            let at = format!("model.layers.{layer}.mlp.experts.{expert}");
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                weights.seed(&format!("{at}.{proj}.weight"), &[32, 32])?;
            }
        }
    }
    Ok(weights)
}

/// Stacked `[experts, 32, 32]` routed expert projections served as Q8_0 GGUF tensors, as a GGUF
/// archive serves `ffn_*_exps`: the experts take the Fast backend the hot cache needs.
struct GgufExperts(HashMap<String, Tensor>);

impl GgufExperts {
    /// `dim` is both the hidden and the expert intermediate size.
    fn new(dim: usize) -> Result<Self> {
        let mut stacks = HashMap::new();
        for layer in 0..LAYERS {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let w = Tensor::randn(0f32, 0.3, (EXPERTS, dim, dim), &Device::Cpu)?;
                stacks.insert(format!("model.layers.{layer}.mlp.experts.{proj}"), w);
            }
        }
        Ok(Self(stacks))
    }
}

impl QuantizedWeightSource for GgufExperts {
    fn contains(&self, name: &str) -> bool {
        name.strip_suffix(".weight")
            .is_some_and(|key| self.0.contains_key(key))
    }

    fn load_linear(
        &self,
        key: &str,
        device: &Device,
        _shard: Shard,
    ) -> Result<Option<Arc<dyn QuantMethod>>> {
        let Some(w) = self.0.get(key) else {
            return Ok(None);
        };
        let q_weight = Arc::new(QTensor::quantize_onto(w, GgmlDType::Q8_0, device)?);
        Ok(Some(Arc::new(GgufMatMul::new(QuantMethodConfig::Gguf {
            q_weight,
            b: None,
        })?)))
    }

    fn load_optional_tensor(&self, _name: &str, _device: &Device) -> Result<Option<Tensor>> {
        Ok(None)
    }

    fn shard_alignment(&self, _key: &str) -> Result<usize> {
        Ok(32)
    }

    fn pack_factor(&self, _dtype: DType) -> Result<usize> {
        Ok(1)
    }

    fn pack_factor_for(&self, _key: &str, _dtype: DType) -> Result<Option<usize>> {
        Ok(Some(1))
    }
}

fn build(
    weights: &RandomWeights,
    experts: Option<&Arc<GgufExperts>>,
    device: &Device,
    dtype: DType,
    cpu_moe: usize,
) -> Result<Model> {
    moe::set_cpu_moe_layers(cpu_moe);
    load(
        Load {
            config: config()?,
            weights,
            experts,
            dtype,
            attention: AttentionImplementation::Eager,
        },
        device,
    )
}

struct Load<'a> {
    config: Config,
    weights: &'a RandomWeights,
    experts: Option<&'a Arc<GgufExperts>>,
    dtype: DType,
    attention: AttentionImplementation,
}

fn load(load: Load, device: &Device) -> Result<Model> {
    let Load {
        config,
        weights,
        experts,
        dtype,
        attention,
    } = load;
    let metadata = NormalLoadingMetadata {
        mapper: DeviceMapSetting::dummy().into_mapper(
            LAYERS,
            device,
            None,
            std::slice::from_ref(device),
        )?,
        loading_isq: false,
        real_device: device.clone(),
        multi_progress: Arc::new(crate::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    };
    let mut vb = ShardedSafeTensors::wrap(weights.clone(), dtype, device.clone());
    if let Some(experts) = experts {
        vb = vb.with_weight_source(experts.clone());
    }
    Model::new(&config, vb, false, metadata, attention)
}

/// `[ids.len(), vocab]` f32 logits on the CPU of `ids` appended after `past` cached tokens.
fn step(model: &Model, device: &Device, ids: &[u32], past: usize) -> Result<Tensor> {
    let input = Tensor::new(ids, device)?.unsqueeze(0)?;
    let offsets = [past];
    let context_lens = [(0, ids.len())];
    let position_ids = [past + ids.len()];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    NormalModel::forward(model, &input, &mut ctx)?
        .squeeze(0)?
        .to_dtype(DType::F32)?
        .to_device(&Device::Cpu)
}

/// Logits of the prompt and of every greedy step, and the greedy tokens.
fn greedy(model: &Model, device: &Device) -> Result<(Tensor, Vec<u32>)> {
    let mut logits = step(model, device, &PROMPT, 0)?;
    let mut rows = vec![logits.clone()];
    let mut tokens = Vec::new();
    for past in PROMPT.len()..PROMPT.len() + STEPS {
        let next = logits
            .i(logits.dim(0)? - 1)?
            .argmax(0)?
            .to_scalar::<u32>()?;
        tokens.push(next);
        logits = step(model, device, &[next], past)?;
        rows.push(logits.clone());
    }
    Ok((Tensor::cat(&rows, 0)?, tokens))
}

fn check(dtype: DType, bound: f32) -> Result<()> {
    let hip = Device::new_hip(0)?;
    let weights = weights()?;
    let (reference, reference_tokens) = greedy(&build(&weights, None, &hip, dtype, 0)?, &hip)?;
    let spread = (reference.max_all()? - reference.min_all()?)?.to_scalar::<f32>()?;
    assert!(
        spread > 1e-3,
        "constant logits, the weights were not randomized"
    );
    for (layers, name) in [(1, "--n-cpu-moe 1"), (moe::CPU_MOE_ALL_LAYERS, "--cpu-moe")] {
        let result = greedy(&build(&weights, None, &hip, dtype, layers)?, &hip);
        moe::set_cpu_moe_layers(0);
        let (logits, tokens) = result?;
        let diff = (logits - &reference)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?;
        println!("{dtype:?} {name}: max_abs_diff {diff:e} over a logit spread of {spread}");
        assert!(
            diff < bound,
            "{dtype:?} {name}: logits differ by {diff} (bound {bound})"
        );
        assert_eq!(
            tokens, reference_tokens,
            "{dtype:?} {name}: greedy tokens differ"
        );
    }
    assert!(crate::moe::cpu_moe_placed(), "no expert was placed in RAM");
    Ok(())
}

/// GGUF experts in RAM with a hot cache of half the experts of each layer, so that one step
/// mixes experts run from VRAM with experts run on the CPU, against the same experts on `hip:0`
/// and against the same experts in RAM without the cache. The CPU Q8_0 kernels already part from
/// the GPU ones (and greedy tokens part at near-ties of these random models), so the cache is
/// held to the prompt logits of the RAM path, not to the GPU's tokens.
fn check_hot_cache(dtype: DType) -> Result<HotRun> {
    use crate::moe::HOT_EXPERT_FORWARDS as HOT_FORWARDS;
    use std::sync::atomic::Ordering;

    let hip = Device::new_hip(0)?;
    let weights = weights()?;
    let experts = Arc::new(GgufExperts::new(32)?);
    let (reference, reference_tokens) =
        greedy(&build(&weights, Some(&experts), &hip, dtype, 0)?, &hip)?;
    let spread = (reference.max_all()? - reference.min_all()?)?.to_scalar::<f32>()?;
    let compare = |logits: &Tensor| -> Result<(f32, f32)> {
        let diff = (logits - &reference)?.abs()?;
        Ok((
            diff.narrow(0, 0, PROMPT.len())?
                .max_all()?
                .to_scalar::<f32>()?,
            diff.max_all()?.to_scalar::<f32>()?,
        ))
    };

    let cold = build(
        &weights,
        Some(&experts),
        &hip,
        dtype,
        moe::CPU_MOE_ALL_LAYERS,
    );
    moe::set_cpu_moe_layers(0);
    let (cold_logits, cold_tokens) = greedy(&cold?, &hip)?;
    let (cold_prompt, cold_all) = compare(&cold_logits)?;

    moe::set_expert_hot_cache_bytes(LAYERS * (EXPERTS / 2) * 6 * 32 * 32);
    let model = build(
        &weights,
        Some(&experts),
        &hip,
        dtype,
        moe::CPU_MOE_ALL_LAYERS,
    );
    moe::set_expert_hot_cache_bytes(0);
    moe::set_cpu_moe_layers(0);
    let model = model?;
    // The first pass fills the slots on the cache worker; the second runs from them.
    greedy(&model, &hip)?;
    std::thread::sleep(std::time::Duration::from_millis(500));
    for cache in model.cache().normal().0.iter_mut() {
        cache.reset();
    }
    let before = HOT_FORWARDS.load(Ordering::Relaxed);
    let (logits, tokens) = greedy(&model, &hip)?;
    let hot = HOT_FORWARDS.load(Ordering::Relaxed) - before;
    let (hot_prompt, hot_all) = compare(&logits)?;
    println!(
        "{dtype:?} GGUF experts, logit spread {spread}: in RAM max_abs_diff {cold_prompt:e}          (prompt) {cold_all:e} (all), same tokens {}; hot cache {hot} MoE blocks from the          slots, max_abs_diff {hot_prompt:e} (prompt) {hot_all:e} (all), same tokens {}",
        cold_tokens == reference_tokens,
        tokens == reference_tokens
    );
    Ok(HotRun {
        hot,
        prompt_diff: hot_prompt,
        ram_prompt_diff: cold_prompt,
        spread,
    })
}

struct HotRun {
    hot: usize,
    prompt_diff: f32,
    ram_prompt_diff: f32,
    spread: f32,
}

/// Every routed expert in RAM, decoded through PagedAttention one token at a time: replaying the
/// segmented decode graph (one graph per stretch between MoE blocks, the expert hop run eagerly
/// between them) gives the logits and greedy tokens of the eager steps. `hot_experts` of each
/// layer run from the VRAM slots, the others on the CPU.
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
fn check_segmented_decode_graph(hot_experts: usize) -> Result<()> {
    use crate::paged_attention::{
        block_table_rows::BlockTableSnapshot, CacheConfig, CacheEngine, PagedCacheType,
    };
    use crate::pipeline::cuda_graph::{
        capture_cuda_decode_graph, CudaDecodeGraphCaptureCtx, CudaDecodeGraphKey,
        CudaDecodeGraphReplayInput, CudaDecodeGraphState, CudaGraphDecodeStep,
    };
    use crate::pipeline::text_models_inputs_processor::DecodePagedRows;
    use crate::pipeline::RecurrentBatchKind;

    const BLOCK: usize = 32;
    // Its own stream: a capture on the shared one would swallow other tests' kernels.
    let hip = Device::new_hip_with_stream(0)?;
    let weights = weights()?;
    let experts = Arc::new(GgufExperts::new(32)?);
    // The HIP paged attention kernels start at a head size of 64.
    let config = config_with(json!({ "head_dim": 64 }))?;
    let kv_heads = config.num_key_value_heads;
    moe::set_cpu_moe_layers(moe::CPU_MOE_ALL_LAYERS);
    moe::set_expert_hot_cache_bytes(LAYERS * hot_experts * 6 * 32 * 32);
    let model = load(
        Load {
            config,
            weights: &weights,
            experts: Some(&experts),
            dtype: DType::BF16,
            attention: AttentionImplementation::PagedAttention,
        },
        &hip,
    );
    moe::set_expert_hot_cache_bytes(0);
    moe::set_cpu_moe_layers(0);
    let model = model?;
    let engine = CacheEngine::new(
        NormalModel::config(&model),
        &CacheConfig {
            block_size: BLOCK,
            num_gpu_blocks: 1,
            cache_type: PagedCacheType::Auto,
            k_cache_type: None,
            v_cache_type: None,
            kv_cache_group_ids: vec![0],
        },
        DType::BF16,
        &hip,
        vec![None; LAYERS],
    )?;
    let kv_cache = engine.get_kv_cache().clone();

    // Token `pos` of the one sequence, in slot `pos` of block 0.
    let decode_step = |token: u32, pos: usize| -> Result<CudaGraphDecodeStep> {
        let metadata = Arc::new(DecodePagedRows {
            slot_mappings: vec![vec![pos as i64]],
            block_tables: BlockTableSnapshot::from_owned_sequence_tables(vec![vec![0]], 1),
            context_lens: vec![pos + 1],
            full_context_lens: vec![pos + 1],
            query_len: 1,
            block_size: BLOCK,
            use_standard_metadata: true,
            max_paged_context_len: BLOCK,
            sliding_window: None,
            decode_window: 1,
            devices: vec![hip.clone()],
            num_kv_heads: kv_heads,
        })
        .build_materialized()
        .map_err(candle_core::Error::msg)?;
        Ok(CudaGraphDecodeStep {
            input_ids: Tensor::new(&[[token]], &hip)?,
            seqlen_offsets: vec![pos],
            context_lens: vec![(0, 1)],
            position_ids: vec![pos + 1],
            metadata,
            state_indices: None,
            real_batch: 1,
        })
    };
    let flash = FlashParams::empty(true);
    let eager = |step: &CudaGraphDecodeStep| -> Result<Tensor> {
        let mut ctx = ModelForwardContext::new(
            &step.seqlen_offsets,
            &step.context_lens,
            &step.position_ids,
            Some((kv_cache.as_slice(), &step.metadata)),
            &flash,
        );
        NormalModel::forward(&model, &step.input_ids, &mut ctx)
    };
    // One sequence, one query token: the logits are a single vocab row.
    let last_row = |logits: &Tensor| -> Result<Tensor> {
        logits
            .flatten_all()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)
    };
    // Greedy decode after the prompt; `graph` replays one captured decode graph for every step.
    // Also the wall time of every step after the first (the one a graph run captures in).
    let run = |graph: bool| -> Result<(Vec<Tensor>, Vec<u32>, Vec<f64>)> {
        let mut logits = Tensor::zeros(1, DType::F32, &Device::Cpu)?;
        for (pos, &token) in PROMPT.iter().enumerate() {
            logits = last_row(&eager(&decode_step(token, pos)?)?)?;
        }
        let mut state = CudaDecodeGraphState::default();
        let mut key = None;
        let (mut rows, mut tokens, mut step_ms) = (Vec::new(), Vec::new(), Vec::new());
        for pos in PROMPT.len()..PROMPT.len() + STEPS {
            let next = logits.argmax(0)?.to_scalar::<u32>()?;
            tokens.push(next);
            let step = decode_step(next, pos)?;
            let started = std::time::Instant::now();
            logits = if !graph {
                last_row(&eager(&step)?)?
            } else {
                if key.is_none() {
                    let step_key = CudaDecodeGraphKey::new(
                        &step.input_ids,
                        &step.metadata,
                        BLOCK,
                        RecurrentBatchKind::Decode,
                    )?;
                    let warmup_logits = eager(&step)?;
                    let entry = capture_cuda_decode_graph(
                        CudaDecodeGraphCaptureCtx {
                            key: step_key.clone(),
                            input_ids: &step.input_ids,
                            seqlen_offsets: &step.seqlen_offsets,
                            position_ids: &step.position_ids,
                            block_size: BLOCK,
                            kv_cache: kv_cache.as_slice(),
                            metadata: &step.metadata,
                            model_metadata: None,
                            activation_dtype: DType::BF16,
                            warmup_logits: &warmup_logits,
                            state_indices: None,
                            real_batch: 1,
                            arena_bytes: 0,
                        },
                        |input_ids, metadata| {
                            let mut ctx = ModelForwardContext::new(
                                &step.seqlen_offsets,
                                &step.context_lens,
                                &step.position_ids,
                                Some((kv_cache.as_slice(), metadata)),
                                &flash,
                            );
                            NormalModel::forward(&model, input_ids, &mut ctx)
                        },
                        &mut state,
                    )?;
                    state.insert(entry);
                    key = Some(step_key);
                }
                let replay = state
                    .replay(
                        key.as_ref().unwrap(),
                        &step,
                        CudaDecodeGraphReplayInput::Host,
                    )?
                    .expect("the decode graph key holds for every step of this block");
                last_row(&replay.logits)?
            };
            if pos > PROMPT.len() {
                step_ms.push(started.elapsed().as_secs_f64() * 1e3);
            }
            rows.push(logits.clone());
        }
        Ok((rows, tokens, step_ms))
    };
    let median = |mut ms: Vec<f64>| {
        ms.sort_by(f64::total_cmp);
        ms[ms.len() / 2]
    };
    // Prime the hot slots until two eager runs agree: the cache worker has finished its fills.
    const SETTLE_RUNS: usize = 20;
    let mut eager = run(false)?;
    for _ in 0..SETTLE_RUNS {
        std::thread::sleep(std::time::Duration::from_millis(100));
        let next = run(false)?;
        let settled = (Tensor::stack(&next.0, 0)? - Tensor::stack(&eager.0, 0)?)?
            .abs()?
            .max_all()?
            .to_scalar::<f32>()?
            == 0.0;
        eager = next;
        if settled {
            break;
        }
    }
    let (eager_rows, eager_tokens, eager_ms) = eager;
    let (graph_rows, graph_tokens, graph_ms) = run(true)?;
    let eager_rows = Tensor::stack(&eager_rows, 0)?;
    let spread = (eager_rows.max_all()? - eager_rows.min_all()?)?.to_scalar::<f32>()?;
    let diff = (Tensor::stack(&graph_rows, 0)? - &eager_rows)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    println!(
        "segmented decode graph, {hot_experts} hot experts per layer: max_abs_diff {diff:e} over a \
         logit spread of {spread}; median step {:.3} ms eager, {:.3} ms graph",
        median(eager_ms),
        median(graph_ms)
    );
    assert!(spread > 1e-3, "constant logits");
    assert!(
        diff <= 1e-3 * spread,
        "{hot_experts} hot experts: graph logits differ by {diff}"
    );
    assert_eq!(graph_tokens, eager_tokens, "greedy tokens differ");
    Ok(())
}

/// A 400-token prompt with every routed expert in RAM: past the streaming threshold the experts
/// run on the GPU, streamed in, and give the logits of the model kept whole on `hip:0` (same
/// kernels on the same blocks), while the CPU experts part from it by their Q8_K activations.
fn check_streamed_prefill() -> Result<()> {
    const PROMPT_LEN: usize = 400;
    // The grouped MMQ prefill of 32-wide experts is not reliable (NaN at times, resident or not):
    // experts of one Q8_0 block per 256 columns.
    const DIM: usize = 256;
    let hip = Device::new_hip(0)?;
    let weights = weights()?;
    let experts = Arc::new(GgufExperts::new(DIM)?);
    let prompt: Vec<u32> = (0..PROMPT_LEN)
        .map(|i| ((7 * i + 3) % VOCAB) as u32)
        .collect();
    let model = |cpu_moe: usize| -> Result<Model> {
        moe::set_cpu_moe_layers(cpu_moe);
        let model = load(
            Load {
                config: config_with(json!({
                    "max_position_embeddings": 1024,
                    "hidden_size": DIM,
                    "moe_intermediate_size": DIM,
                }))?,
                weights: &weights,
                experts: Some(&experts),
                dtype: DType::F32,
                attention: AttentionImplementation::Eager,
            },
            &hip,
        );
        moe::set_cpu_moe_layers(0);
        model
    };
    let reference = step(&model(0)?, &hip, &prompt, 0)?;
    let in_ram = model(moe::CPU_MOE_ALL_LAYERS)?;
    let prefill = |min_tokens: usize| -> Result<Tensor> {
        moe::set_gpu_prefill_min_tokens(min_tokens);
        for cache in in_ram.cache().normal().0.iter_mut() {
            cache.reset();
        }
        step(&in_ram, &hip, &prompt, 0)
    };
    let on_cpu = prefill(0);
    let streamed = prefill(PROMPT_LEN - 16);
    let on_cpu = on_cpu?;
    let streamed = streamed?;
    let spread = (reference.max_all()? - reference.min_all()?)?.to_scalar::<f32>()?;
    let diff = |logits: &Tensor| -> Result<f32> {
        (logits - &reference)?.abs()?.max_all()?.to_scalar::<f32>()
    };
    let (streamed_diff, cpu_diff) = (diff(&streamed)?, diff(&on_cpu)?);
    println!(
        "{PROMPT_LEN}-token prefill, logit spread {spread}: streamed max_abs_diff {streamed_diff:e}, \
         CPU experts {cpu_diff:e}"
    );
    assert!(
        streamed_diff < 1e-3 * spread,
        "streamed prefill logits differ by {streamed_diff}"
    );
    Ok(())
}

// One test: the placement policy is process-wide.
#[test]
fn routed_experts_in_ram_match_the_whole_gpu_model() -> Result<()> {
    let _placement = super::PLACEMENT_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    check(DType::F32, 1e-4)?;
    check(DType::BF16, 1e-2)?;
    // Three random models per dtype; every measure is printed before any assert.
    let mut runs = Vec::new();
    for dtype in [DType::F32, DType::BF16] {
        for _ in 0..3 {
            runs.push((dtype, check_hot_cache(dtype)?));
        }
    }
    // A slot read while it was being refilled with another expert gave 17% of the spread.
    for (dtype, run) in runs {
        assert!(
            run.hot > 0,
            "{dtype:?}: no MoE block ran from the hot slots"
        );
        let bound = (2.0 * run.ram_prompt_diff).max(0.03 * run.spread);
        assert!(
            run.prompt_diff < bound,
            "{dtype:?} hot cache: prompt logits differ by {} (bound {bound})",
            run.prompt_diff
        );
    }
    check_streamed_prefill()
}

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
#[test]
#[ignore = "captures decode graphs, which pause the HIP event tracking of the process: run alone"]
fn segmented_decode_graph_matches_eager_with_experts_in_ram() -> Result<()> {
    let _placement = super::PLACEMENT_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // All experts on the CPU, then all of them in the hot slots: a cache that holds every expert
    // never evicts, so the eager and graph runs take the same path for every pair.
    for hot_experts in [0, EXPERTS] {
        check_segmented_decode_graph(hot_experts)?;
    }
    Ok(())
}
