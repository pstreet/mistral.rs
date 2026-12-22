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

use super::multi_token_parity::{base_config, fresh, with, RandomWeights};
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
    serde_json::from_value(with(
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
    ))
    .map_err(candle_core::Error::wrap)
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
    fn new() -> Result<Self> {
        let mut stacks = HashMap::new();
        for layer in 0..LAYERS {
            for proj in ["gate_proj", "up_proj", "down_proj"] {
                let w = Tensor::randn(0f32, 0.3, (EXPERTS, 32, 32), &Device::Cpu)?;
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
    Model::new(
        &config()?,
        vb,
        false,
        metadata,
        AttentionImplementation::Eager,
    )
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
    let experts = Arc::new(GgufExperts::new()?);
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

// One test: the placement policy is process-wide.
#[test]
fn routed_experts_in_ram_match_the_whole_gpu_model() -> Result<()> {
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
    Ok(())
}
