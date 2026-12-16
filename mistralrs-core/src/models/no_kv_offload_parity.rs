//! `--no-kv-offload`: a Qwen2 whose layers are on `hip:0` keeps its K and V caches in RAM,
//! attends on the CPU, and gives the logits and the greedy tokens of the same model with its cache
//! on the GPU. Tiny random model, eager cache.

use std::sync::Arc;

use candle_core::{DType, Device, IndexOp, Result, Tensor};
use mistralrs_quant::ShardedSafeTensors;
use serde_json::json;

use super::multi_token_parity::{base_config, fresh, with, RandomWeights};
use super::qwen2::{Config, Model};
use crate::{
    device_map::DeviceMapSetting,
    kv_cache::set_no_kv_offload,
    paged_attention::AttentionImplementation,
    pipeline::{
        text_models_inputs_processor::FlashParams, ModelForwardContext, NormalLoadingMetadata,
        NormalModel,
    },
};

const LAYERS: usize = 2;
const PROMPT: [u32; 6] = [3, 17, 42, 9, 28, 51];
const STEPS: usize = 8;

fn build(weights: &RandomWeights, device: &Device, dtype: DType) -> Result<Model> {
    let config: Config = serde_json::from_value(with(
        base_config(),
        json!({"max_window_layers": LAYERS, "use_sliding_window": false}),
    ))
    .map_err(candle_core::Error::wrap)?;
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
    Model::new(&config, vb, false, metadata, AttentionImplementation::Eager)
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

/// Logits of the prompt and of every decode step, the tokens fed (greedy, or `forced`), and
/// where the cache is.
fn greedy(
    model: &Model,
    device: &Device,
    forced: Option<&[u32]>,
) -> Result<(Tensor, Vec<u32>, Vec<bool>)> {
    let mut logits = step(model, device, &PROMPT, 0)?;
    let mut rows = vec![logits.clone()];
    let mut tokens = Vec::new();
    for (i, past) in (PROMPT.len()..PROMPT.len() + STEPS).enumerate() {
        let next = match forced {
            Some(forced) => forced[i],
            None => logits
                .i(logits.dim(0)? - 1)?
                .argmax(0)?
                .to_scalar::<u32>()?,
        };
        tokens.push(next);
        logits = step(model, device, &[next], past)?;
        rows.push(logits.clone());
    }
    let on_cpu = model
        .cache()
        .normal()
        .0
        .iter()
        .map(|cache| {
            let k = cache.k()?.expect("a filled cache");
            let v = cache.v()?.expect("a filled cache");
            Ok(k.device().is_cpu() && v.device().is_cpu())
        })
        .collect::<Result<Vec<_>>>()?;
    Ok((Tensor::cat(&rows, 0)?, tokens, on_cpu))
}

/// `relative`: the bound on the logit difference as a share of the reference logit spread.
fn check(dtype: DType, relative: f32) -> Result<()> {
    let hip = Device::new_hip(0)?;
    let weights = fresh();
    let (reference, reference_tokens, reference_on_cpu) =
        greedy(&build(&weights, &hip, dtype)?, &hip, None)?;
    assert!(
        reference_on_cpu.iter().all(|&cpu| !cpu),
        "reference cache left the GPU"
    );

    set_no_kv_offload(true);
    let result = build(&weights, &hip, dtype).and_then(|model| {
        let weights_on_gpu = NormalModel::device(&model).is_hip();
        // Fed the reference tokens: a near-tie that greedy breaks the other way would make every
        // later step differ, so the logits are compared step by step on the same tokens.
        greedy(&model, &hip, Some(&reference_tokens)).map(|run| (run, weights_on_gpu))
    });
    set_no_kv_offload(false);
    let ((logits, _, on_cpu), weights_on_gpu) = result?;

    let diff = (logits - &reference)?
        .abs()?
        .max_all()?
        .to_scalar::<f32>()?;
    let spread = (reference.max_all()? - reference.min_all()?)?.to_scalar::<f32>()?;
    let bound = relative * spread;
    println!("{dtype:?} --no-kv-offload: max_abs_diff {diff:e} over a logit spread of {spread}");
    assert!(weights_on_gpu, "the weights left the GPU");
    assert!(
        on_cpu.iter().all(|&cpu| cpu),
        "a layer kept its cache on the GPU"
    );
    assert!(
        diff < bound,
        "{dtype:?}: logits differ by {diff} (bound {bound})"
    );
    Ok(())
}

// One test: the flag is process-wide.
#[test]
fn a_kv_cache_in_ram_matches_the_gpu_cache() -> Result<()> {
    let _placement = super::PLACEMENT_TEST_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    // A CPU cache stores F32 K and V in F16 (MISTRALRS_CPU_KV_F32=1 keeps F32): F16 rounding.
    // BF16: the CPU and HIP attention kernels round differently, a few BF16 ulps of the spread.
    check(DType::F32, 5e-3)?;
    check(DType::BF16, 3e-2)
}
