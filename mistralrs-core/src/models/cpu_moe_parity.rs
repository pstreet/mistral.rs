//! `--n-cpu-moe` / `--cpu-moe`: a Qwen3-MoE whose routed experts live in RAM gives the logits and
//! the greedy tokens of the same model kept whole on `hip:0`. Tiny random model, eager cache.

use std::sync::Arc;

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use mistralrs_quant::ShardedSafeTensors;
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

fn build(weights: &RandomWeights, device: &Device, dtype: DType, cpu_moe: usize) -> Result<Model> {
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
    let vb = ShardedSafeTensors::wrap(weights.clone(), dtype, device.clone());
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
    let (reference, reference_tokens) = greedy(&build(&weights, &hip, dtype, 0)?, &hip)?;
    let spread = (reference.max_all()? - reference.min_all()?)?.to_scalar::<f32>()?;
    assert!(
        spread > 1e-3,
        "constant logits, the weights were not randomized"
    );
    for (layers, name) in [(1, "--n-cpu-moe 1"), (moe::CPU_MOE_ALL_LAYERS, "--cpu-moe")] {
        let result = greedy(&build(&weights, &hip, dtype, layers)?, &hip);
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

// One test: the placement policy is process-wide.
#[test]
fn routed_experts_in_ram_match_the_whole_gpu_model() -> Result<()> {
    check(DType::F32, 1e-4)?;
    check(DType::BF16, 1e-2)
}
