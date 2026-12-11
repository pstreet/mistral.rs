//! Prompt-lookup verification runs `q_len = n + 1` tokens through a decode step. For every model
//! that can attach it, that step must give the same logits as `n + 1` single-token steps: same
//! RoPE positions, same causal mask over the new tokens, same cache append. Tiny random models on
//! the CPU, eager cache, f32.

use std::{collections::HashMap, sync::Arc};

use candle_core::{DType, Device, Result, Shape, Tensor};
use candle_nn::{var_builder::SimpleBackend, Init, VarMap};
use mistralrs_quant::{ShardedSafeTensors, ShardedVarBuilder, TensorShapes};
use serde_json::json;

use crate::{
    device_map::DeviceMapSetting,
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoadingMetadata,
        NormalModel,
    },
};

pub(super) const VOCAB: usize = 64;
const LAYERS: usize = 2;
const PREFIX: usize = 5;
const DRAFT: usize = 6;

fn metadata() -> Result<NormalLoadingMetadata> {
    Ok(NormalLoadingMetadata {
        mapper: DeviceMapSetting::dummy().into_mapper(
            LAYERS,
            &Device::Cpu,
            None,
            &[Device::Cpu],
        )?,
        loading_isq: false,
        real_device: Device::Cpu,
        multi_progress: Arc::new(crate::utils::progress::new_multi_progress()),
        matformer_slicing_config: None,
        rope_pairing: None,
    })
}

/// Every `*.weight` an architecture asks for exists, drawn at random on first use; optional
/// tensors under other names (biases, scales) exist only when created by a `get`.
#[derive(Clone)]
pub(super) struct RandomWeights(VarMap);

const NOISE: Init = Init::Randn {
    mean: 0.,
    stdev: 0.5,
};

impl RandomWeights {
    /// Creates `name` up front: loaders that pick a layout from the known shapes (MoE experts)
    /// only see tensors that exist before the model is built.
    pub(super) fn seed(&self, name: &str, shape: &[usize]) -> Result<()> {
        self.0
            .get(shape, name, NOISE, DType::F32, &Device::Cpu)
            .map(drop)
    }
}

impl SimpleBackend for RandomWeights {
    fn get(&self, s: Shape, name: &str, _: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        // Drawn once in f32 on the CPU, so models built on other devices or dtypes share them.
        self.0
            .get(s, name, NOISE, DType::F32, &Device::Cpu)?
            .to_device(dev)?
            .to_dtype(dtype)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        match self.0.data().lock().unwrap().get(name) {
            Some(var) => var.as_tensor().to_device(dev)?.to_dtype(dtype),
            None => candle_core::bail!("{name}: shape unknown"),
        }
    }

    fn contains_tensor(&self, name: &str) -> bool {
        // GGUF-only RoPE factors would switch Llama to a converted-checkpoint path.
        (name.ends_with(".weight") && !name.contains("rope_freqs"))
            || self.0.data().lock().unwrap().contains_key(name)
    }
}

impl TensorShapes for RandomWeights {
    fn tensor_shapes(&self) -> HashMap<String, Vec<usize>> {
        self.0.tensor_shapes()
    }
}

/// Two instances (two independent caches) of one random model.
fn random_pair<M>(
    weights: RandomWeights,
    build: impl Fn(ShardedVarBuilder, NormalLoadingMetadata) -> Result<M>,
) -> Result<(M, M)> {
    let vb = || ShardedSafeTensors::wrap(weights.clone(), DType::F32, Device::Cpu);
    Ok((build(vb(), metadata()?)?, build(vb(), metadata()?)?))
}

/// `[q_len, vocab]` logits of `ids` appended after `past` cached tokens.
fn step(
    forward: &dyn Fn(&Tensor, &mut ModelForwardContext<'_>) -> Result<Tensor>,
    ids: &[u32],
    past: usize,
) -> Result<Tensor> {
    let input = Tensor::new(ids, &Device::Cpu)?.unsqueeze(0)?;
    let offsets = [past];
    let context_lens = [(0, ids.len())];
    let position_ids = [past + ids.len()];
    let flash = FlashParams::empty(true);
    let mut ctx = ModelForwardContext::new(&offsets, &context_lens, &position_ids, None, &flash);
    forward(&input, &mut ctx)?.squeeze(0)
}

fn assert_parity(
    name: &str,
    multi: &dyn Fn(&Tensor, &mut ModelForwardContext<'_>) -> Result<Tensor>,
    single: &dyn Fn(&Tensor, &mut ModelForwardContext<'_>) -> Result<Tensor>,
) -> Result<()> {
    let ids: Vec<u32> = (0..PREFIX + DRAFT)
        .map(|i| ((i * 7 + 3) % VOCAB) as u32)
        .collect();
    let (prefix, draft) = ids.split_at(PREFIX);

    step(multi, prefix, 0)?;
    let verified = step(multi, draft, PREFIX)?;

    step(single, prefix, 0)?;
    let rows = draft
        .iter()
        .enumerate()
        .map(|(i, id)| step(single, &[*id], PREFIX + i))
        .collect::<Result<Vec<_>>>()?;
    let sequential = Tensor::cat(&rows, 0)?;

    assert_eq!(verified.dims(), &[DRAFT, VOCAB], "{name}");
    let spread = (sequential.max_all()? - sequential.min_all()?)?.to_scalar::<f32>()?;
    assert!(
        spread > 1e-3,
        "{name}: constant logits, the weights were not randomized"
    );
    let diff = (verified - sequential)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    // f32 rounding grows with the logits of random weights; a wrong mask or position is off by
    // the whole spread.
    assert!(
        diff < 1e-4 * spread.max(1.0),
        "{name}: q_len = {DRAFT} differs from {DRAFT} single steps by {diff} (spread {spread})"
    );
    Ok(())
}

fn check_normal<C: serde::de::DeserializeOwned, M: NormalModel>(
    name: &str,
    config: serde_json::Value,
    weights: RandomWeights,
    new: fn(
        &C,
        ShardedVarBuilder,
        bool,
        NormalLoadingMetadata,
        AttentionImplementation,
    ) -> Result<M>,
) -> Result<()> {
    let cfg: C = serde_json::from_value(config).map_err(candle_core::Error::wrap)?;
    let (a, b) = random_pair(weights, |vb, meta| {
        new(&cfg, vb, false, meta, AttentionImplementation::Eager)
    })?;
    assert_parity(
        name,
        &|input, ctx| NormalModel::forward(&a, input, ctx),
        &|input, ctx| NormalModel::forward(&b, input, ctx),
    )
}

pub(super) fn base_config() -> serde_json::Value {
    json!({
        "vocab_size": VOCAB,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": LAYERS,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 8,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-6,
        "hidden_act": "silu",
        "tie_word_embeddings": false,
        "attention_bias": false,
    })
}

pub(super) fn fresh() -> RandomWeights {
    RandomWeights(VarMap::new())
}

pub(super) fn with(mut base: serde_json::Value, extra: serde_json::Value) -> serde_json::Value {
    let object = base.as_object_mut().unwrap();
    for (key, value) in extra.as_object().unwrap() {
        object.insert(key.clone(), value.clone());
    }
    base
}

#[test]
fn qwen2_verify_step_matches_single_steps() -> Result<()> {
    check_normal::<super::qwen2::Config, _>(
        "Qwen2",
        with(
            base_config(),
            json!({"max_window_layers": LAYERS, "use_sliding_window": false}),
        ),
        fresh(),
        super::qwen2::Model::new,
    )
}

#[test]
fn llama_verify_step_matches_single_steps() -> Result<()> {
    check_normal::<super::llama::Config, _>(
        "Llama",
        base_config(),
        fresh(),
        super::llama::Llama::new,
    )
}

#[test]
fn mistral_verify_step_matches_single_steps() -> Result<()> {
    check_normal::<super::mistral::Config, _>(
        "Mistral",
        with(base_config(), json!({"sliding_window": null})),
        fresh(),
        super::mistral::Model::new,
    )
}

#[test]
fn qwen3_verify_step_matches_single_steps() -> Result<()> {
    check_normal::<super::qwen3::Config, _>(
        "Qwen3",
        with(
            base_config(),
            json!({"max_window_layers": LAYERS, "use_sliding_window": false}),
        ),
        fresh(),
        super::qwen3::Model::new,
    )
}

#[test]
fn qwen3_moe_verify_step_matches_single_steps() -> Result<()> {
    // Per-expert layout, known before the build.
    let experts = fresh();
    for layer in 0..LAYERS {
        for expert in 0..4 {
            let at = format!("model.layers.{layer}.mlp.experts.{expert}");
            experts.seed(&format!("{at}.gate_proj.weight"), &[32, 32])?;
            experts.seed(&format!("{at}.up_proj.weight"), &[32, 32])?;
            experts.seed(&format!("{at}.down_proj.weight"), &[32, 32])?;
        }
    }
    check_normal::<super::qwen3_moe::Config, _>(
        "Qwen3-MoE",
        with(
            base_config(),
            json!({
                "max_window_layers": LAYERS,
                "use_sliding_window": false,
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "moe_intermediate_size": 32,
                "decoder_sparse_step": 1,
                "mlp_only_layers": [],
                "norm_topk_prob": true,
            }),
        ),
        experts,
        super::qwen3_moe::Model::new,
    )
}
