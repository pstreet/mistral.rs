use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

const CUDA_GRAPHS_ENV: &str = "MISTRALRS_CUDA_GRAPHS";
const CUDA_GRAPHS_HIP_SOLO_ENV: &str = "MISTRALRS_CUDA_GRAPHS_HIP_SOLO";
const CUDA_GRAPHS_HIP_UNGATED_ENV: &str = "MISTRALRS_CUDA_GRAPHS_HIP_UNGATED";
const FLASHINFER_DECODE_ENV: &str = "MISTRALRS_FLASHINFER_DECODE";

static CUDA_GRAPHS_ENABLED: OnceLock<bool> = OnceLock::new();
static CUDA_GRAPHS_HIP_SOLO_ENABLED: OnceLock<bool> = OnceLock::new();
static CUDA_GRAPHS_HIP_UNGATED: OnceLock<bool> = OnceLock::new();
static FLASHINFER_DECODE_ENABLED: OnceLock<bool> = OnceLock::new();
// Both set before the first graph decision; together they turn decode graphs on by default.
static HYBRID_GRAPH_MODEL: AtomicBool = AtomicBool::new(false);
static SOLO_SERVING: AtomicBool = AtomicBool::new(false);

fn env_flag(name: &str, default: bool) -> bool {
    std::env::var(name)
        .map(|value| {
            if matches!(value.as_str(), "1" | "true" | "TRUE" | "yes" | "on") {
                true
            } else if matches!(value.as_str(), "0" | "false" | "FALSE" | "no" | "off") {
                false
            } else {
                default
            }
        })
        .unwrap_or(default)
}

/// A loaded model decodes with host hops (Qwen4-Exp with --n-cpu-moe or --cpu-ple): segmented
/// graphs replay the device work between them, about 3x faster than eager steps.
pub(crate) fn mark_hybrid_graph_model() {
    HYBRID_GRAPH_MODEL.store(true, Ordering::Relaxed);
}

/// The engine serves one sequence at a time, so every replay passes the HIP solo gate.
pub(crate) fn set_solo_serving(solo: bool) {
    SOLO_SERVING.store(solo, Ordering::Relaxed);
}

pub(crate) fn cuda_graphs_enabled() -> bool {
    // Default-off per the measured prod posture (2026-11-06): no decode win at agentic depths,
    // mixed-phase replay corrupts on this ROCm runtime. Hybrid solo serving is the exception.
    *CUDA_GRAPHS_ENABLED.get_or_init(|| {
        let hybrid_solo =
            HYBRID_GRAPH_MODEL.load(Ordering::Relaxed) && SOLO_SERVING.load(Ordering::Relaxed);
        env_flag(CUDA_GRAPHS_ENV, hybrid_solo)
    })
}

/// HIP decode graphs replay only on solo decode steps; on this runtime replay
/// corrupts under mixed prefill+decode batches. NVIDIA is unaffected. The gate
/// is the arming mechanism (see hip_decode_graph_replay_allowed), so default-on
/// here means HIP replays gated by default; set 0 to disable HIP replay entirely.
pub(crate) fn cuda_graphs_hip_solo_enabled() -> bool {
    *CUDA_GRAPHS_HIP_SOLO_ENABLED.get_or_init(|| env_flag(CUDA_GRAPHS_HIP_SOLO_ENV, true))
}

/// Ungated HIP replay fault-hunt lever: every capturable decode step replays with no solo verdict; gate is conc2, never prod.
pub(crate) fn cuda_graphs_hip_ungated() -> bool {
    *CUDA_GRAPHS_HIP_UNGATED.get_or_init(|| env_flag(CUDA_GRAPHS_HIP_UNGATED_ENV, false))
}

const GPU_MAX_HW_QUEUES_ENV: &str = "GPU_MAX_HW_QUEUES";
const GPU_MAX_HW_QUEUES_SAFE: &str = "1";

/// GPU_MAX_HW_QUEUES is consumed by the HIP runtime at init, not by this crate;
/// multi-queue corrupts single-sequence replay on this runtime. Called from
/// initialize_logging so every entry point lands it before first HIP init.
pub fn apply_env_defaults() {
    if std::env::var_os(GPU_MAX_HW_QUEUES_ENV).is_none() {
        std::env::set_var(GPU_MAX_HW_QUEUES_ENV, GPU_MAX_HW_QUEUES_SAFE);
    }
}

pub(crate) fn flashinfer_decode_enabled() -> bool {
    *FLASHINFER_DECODE_ENABLED.get_or_init(|| env_flag(FLASHINFER_DECODE_ENV, true))
}
