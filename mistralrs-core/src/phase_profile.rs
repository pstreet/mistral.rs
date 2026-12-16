//! `MISTRALRS_PHASE_PROFILE=1`: mean milliseconds per decode token spent in each phase of a step,
//! logged every [`REPORT_TOKENS`] decode tokens. GPU phases synchronize the device around
//! themselves, so profiling slows decode; eager steps time the model phases, graph replays time
//! the drain of each segment and the host boundaries between segments.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::{Duration, Instant};

use candle_core::{Device, Result};

const PHASE_PROFILE_ENV: &str = "MISTRALRS_PHASE_PROFILE";
const REPORT_TOKENS: u64 = 64;

#[derive(Clone, Copy)]
pub(crate) enum Phase {
    Ple,
    Mixer,
    MoeGpu,
    SharedExpert,
    LmHead,
    /// The host side of a graph launch call.
    GraphLaunch,
    /// GPU work of a replayed graph segment still queued when its launch call returns.
    SegmentDrain,
    /// A whole CPU MoE hop; the phases below split it.
    Hop,
    HopD2h,
    /// Enqueueing the hot experts' kernels.
    HopHot,
    HopCpu,
    /// The hot experts' GPU work the CPU experts did not hide.
    HopHotWait,
    HopH2d,
}

const PHASES: usize = 13;
const NAMES: [&str; PHASES] = [
    "ple",
    "gdn_qsa",
    "moe_gpu",
    "shared_expert",
    "lm_head",
    "graph_launch",
    "segment_drain",
    "cpu_moe_hop",
    "d2h",
    "hot_launch",
    "cpu",
    "hot_wait",
    "h2d",
];
// Phases whose sum is accounted against the step time; the hop splits are inside `Hop`.
const TOP_LEVEL: [Phase; 8] = [
    Phase::Ple,
    Phase::Mixer,
    Phase::MoeGpu,
    Phase::SharedExpert,
    Phase::LmHead,
    Phase::GraphLaunch,
    Phase::SegmentDrain,
    Phase::Hop,
];

// Nanoseconds of the step running now, folded into TOTAL once the engine says it decoded.
static STEP: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static TOTAL: [AtomicU64; PHASES] = [const { AtomicU64::new(0) }; PHASES];
static STEP_WALL: AtomicU64 = AtomicU64::new(0);
static TOKENS: AtomicU64 = AtomicU64::new(0);
// MoE hot-cache slot fills, counted as the phases are.
static STEP_FILLS: AtomicU64 = AtomicU64::new(0);
static TOTAL_FILLS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var(PHASE_PROFILE_ENV).as_deref() == Ok("1"))
}

/// Counts one MoE hot-cache slot fill.
pub(crate) fn count_fill() {
    if enabled() {
        STEP_FILLS.fetch_add(1, Ordering::Relaxed);
    }
}

fn add(phase: Phase, elapsed: Duration) {
    STEP[phase as usize].fetch_add(elapsed.as_nanos() as u64, Ordering::Relaxed);
}

/// A running phase; `stop` counts it. Dropped without `stop` (an error path), it counts nothing.
pub(crate) struct Timer {
    phase: Phase,
    start: Option<(Instant, Option<Device>)>,
}

impl Timer {
    /// Times GPU work: the device is synchronized at both ends. Off while a graph is captured.
    pub(crate) fn gpu(phase: Phase, device: &Device) -> Result<Self> {
        if !enabled() || crate::utils::gather_guard::is_capturing(device) {
            return Ok(Self { phase, start: None });
        }
        device.synchronize()?;
        Ok(Self {
            phase,
            start: Some((Instant::now(), Some(device.clone()))),
        })
    }

    /// Times host work, without synchronizing anything.
    pub(crate) fn host(phase: Phase) -> Self {
        Self {
            phase,
            start: enabled().then(|| (Instant::now(), None)),
        }
    }

    pub(crate) fn stop(self) -> Result<()> {
        if let Some((start, device)) = self.start {
            if let Some(device) = device {
                device.synchronize()?;
            }
            add(self.phase, start.elapsed());
        }
        Ok(())
    }
}

/// Counts in `phase` the wait for the work queued on `device`. Off while a graph is captured.
pub(crate) fn drain(phase: Phase, device: &Device) -> Result<()> {
    if !enabled() || crate::utils::gather_guard::is_capturing(device) {
        return Ok(());
    }
    let start = Instant::now();
    device.synchronize()?;
    add(phase, start.elapsed());
    Ok(())
}

/// Ends an engine step: a decode step of `tokens` tokens joins the report, a prompt step is dropped.
pub(crate) fn end_step(decode: bool, tokens: usize, wall: Duration) {
    if !enabled() {
        return;
    }
    let step: Vec<u64> = STEP
        .iter()
        .map(|ns| ns.swap(0, Ordering::Relaxed))
        .collect();
    let fills = STEP_FILLS.swap(0, Ordering::Relaxed);
    if !decode || tokens == 0 {
        return;
    }
    TOTAL_FILLS.fetch_add(fills, Ordering::Relaxed);
    for (total, ns) in TOTAL.iter().zip(step) {
        total.fetch_add(ns, Ordering::Relaxed);
    }
    STEP_WALL.fetch_add(wall.as_nanos() as u64, Ordering::Relaxed);
    let tokens = TOKENS.fetch_add(tokens as u64, Ordering::Relaxed) + tokens as u64;
    if tokens >= REPORT_TOKENS {
        report(tokens);
    }
}

fn report(tokens: u64) {
    TOKENS.store(0, Ordering::Relaxed);
    let ms = |ns: u64| ns as f64 / 1e6 / tokens as f64;
    let totals: Vec<u64> = TOTAL
        .iter()
        .map(|ns| ns.swap(0, Ordering::Relaxed))
        .collect();
    let wall = ms(STEP_WALL.swap(0, Ordering::Relaxed));
    let counted: f64 = TOP_LEVEL.iter().map(|&p| ms(totals[p as usize])).sum();
    let line = NAMES
        .iter()
        .zip(&totals)
        .filter(|(_, &ns)| ns > 0)
        .map(|(name, &ns)| format!("{name} {:.2}", ms(ns)))
        .collect::<Vec<_>>()
        .join(", ");
    let fills = TOTAL_FILLS.swap(0, Ordering::Relaxed) as f64 / tokens as f64;
    tracing::info!(
        "Phase profile, ms per decode token over {tokens} tokens: step {wall:.2} ({:.1} T/s), {line}, other {:.2}; hot fills {fills:.1} per token",
        1e3 / wall,
        wall - counted
    );
}
