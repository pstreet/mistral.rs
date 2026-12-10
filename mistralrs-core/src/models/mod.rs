#[cfg(all(test, feature = "rocm"))]
mod cpu_moe_parity;
/// Held by the parity tests that switch a process-wide placement (`--n-cpu-moe`,
/// `--no-kv-offload`) around their model loads, so no other one loads a model meanwhile.
#[cfg(all(test, feature = "rocm"))]
static PLACEMENT_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
pub(crate) mod deepseek2;
pub(crate) mod deepseek3;
pub(crate) mod gemma;
pub(crate) mod gemma2;
pub(crate) mod glm4;
pub(crate) mod glm4_moe;
pub(crate) mod glm4_moe_lite;
pub(crate) mod gpt_oss;
pub(crate) mod granite;
mod hunyuan_rope;
pub(crate) mod hunyuan_v1_dense;
pub(crate) mod hunyuan_v1_moe;
pub(crate) mod lfm2;
pub(crate) mod llama;
pub(crate) mod mistral;
pub(crate) mod mixtral;
#[cfg(test)]
mod multi_token_parity;
#[cfg(all(test, feature = "rocm"))]
mod no_kv_offload_parity;
pub(crate) mod phi2;
pub(crate) mod phi3;
pub(crate) mod phi3_5_moe;
pub(crate) mod quantized_llama;
pub(crate) mod qwen2;
pub(crate) mod qwen3;
pub(crate) mod qwen3_moe;
pub(crate) mod qwen3_next;
pub(crate) mod smollm3;
pub(crate) mod starcoder2;
