//! Elastic expert hot cache: the VRAM slots of the layers whose experts are in RAM follow what the
//! whole machine uses, Windows applications included under WSL2, and stay under a ceiling.
// Byte counts far below 2^52, reported as f64 gauges.
#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

const MIB: u64 = 1 << 20;

static CEILING_BYTES: AtomicU64 = AtomicU64::new(0);
static MODEL_LOADED: AtomicBool = AtomicBool::new(false);
// Last controller tick, for the periodic log line.
static USED_BYTES: AtomicU64 = AtomicU64::new(0);
static HOT_BYTES: AtomicU64 = AtomicU64::new(0);
static HOT_SLOTS: AtomicU64 = AtomicU64::new(0);

/// Lets the expert hot cache (`--moe-hot-cache-mb`, its upper bound) shrink and grow at runtime so
/// that the VRAM in use on the machine stays under `ceiling_bytes`. ROCm builds only.
pub fn set_elastic_hot_cache(ceiling_bytes: usize) {
    CEILING_BYTES.store(ceiling_bytes as u64, Ordering::Relaxed);
}

/// The model, its KV cache and its warmup are in VRAM: the elastic cache, built at its full budget,
/// can settle to the size it rests at.
pub(crate) fn model_loaded() {
    MODEL_LOADED.store(true, Ordering::Relaxed);
}

/// The elastic cache and the measured VRAM, for the periodic throughput log; None when it is off.
pub(crate) fn log_summary() -> Option<String> {
    let slots = HOT_SLOTS.load(Ordering::Relaxed);
    (CEILING_BYTES.load(Ordering::Relaxed) > 0 && USED_BYTES.load(Ordering::Relaxed) > 0).then(
        || {
            format!(
                ", MoE elastic cache {slots} slots ({} MiB), VRAM {} MiB",
                HOT_BYTES.load(Ordering::Relaxed) / MIB,
                USED_BYTES.load(Ordering::Relaxed) / MIB
            )
        },
    )
}

#[cfg(feature = "rocm")]
pub(crate) use controller::{enabled, start};

#[cfg(any(feature = "rocm", test))]
mod policy {
    use std::time::{Duration, Instant};

    use super::MIB;

    // Shrink once the VRAM in use passes the ceiling minus this...
    pub(super) const SHRINK_MARGIN: u64 = 200 * MIB;
    // ...down to the ceiling minus this, so the next tick does not shrink again.
    pub(super) const SHRINK_TARGET_MARGIN: u64 = 500 * MIB;
    // Grow once the VRAM in use stays under the ceiling minus this for GROW_HOLD.
    pub(super) const GROW_MARGIN: u64 = 1700 * MIB;
    pub(super) const GROW_HOLD: Duration = Duration::from_millis(2750);
    // At most this much per growth; well under GROW_MARGIN - SHRINK_MARGIN, so it never shrinks back.
    pub(super) const GROW_STEP: u64 = 512 * MIB;
    // Over the ceiling plus this with an empty cache: WDDM pages VRAM out to shared memory.
    pub(super) const SATURATION_MARGIN: u64 = 200 * MIB;

    #[derive(Debug, PartialEq, Eq)]
    pub(super) enum Action {
        Hold,
        /// Resize the cache to this many bytes.
        Shrink(u64),
        Grow(u64),
    }

    /// Hysteresis between the VRAM the machine uses and the bytes of the cache.
    pub(super) struct Policy {
        ceiling: u64,
        below_since: Option<Instant>,
    }

    impl Policy {
        pub(super) fn new(ceiling: u64) -> Self {
            Self {
                ceiling,
                below_since: None,
            }
        }

        pub(super) fn next(&mut self, used: u64, hot: u64, hot_max: u64, now: Instant) -> Action {
            if used > self.ceiling.saturating_sub(SHRINK_MARGIN) {
                self.below_since = None;
                let excess = used - self.ceiling.saturating_sub(SHRINK_TARGET_MARGIN);
                return if hot > 0 {
                    Action::Shrink(hot.saturating_sub(excess))
                } else {
                    Action::Hold
                };
            }
            if used >= self.ceiling.saturating_sub(GROW_MARGIN) || hot >= hot_max {
                self.below_since = None;
                return Action::Hold;
            }
            let since = *self.below_since.get_or_insert(now);
            if now.duration_since(since) < GROW_HOLD {
                return Action::Hold;
            }
            // The next growth waits for its own hold, measured with this one's VRAM in.
            self.below_since = None;
            Action::Grow((hot + GROW_STEP).min(hot_max))
        }

        /// Once after the load: a cache above where growth would have stopped comes down to it, so
        /// prefill activations fit under the ceiling.
        pub(super) fn settle(&self, used: u64, hot: u64) -> Action {
            let rest = self.ceiling.saturating_sub(GROW_MARGIN) + GROW_STEP;
            if used > rest && hot > 0 {
                Action::Shrink(hot.saturating_sub(used - rest))
            } else {
                Action::Hold
            }
        }

        pub(super) fn saturated(&self, used: u64, hot: u64) -> bool {
            hot == 0 && used > self.ceiling + SATURATION_MARGIN
        }
    }

    /// Slots of each layer for `bytes` of cache shared evenly, from each layer's slot bytes and
    /// slot count.
    pub(super) fn caps_for(bytes: u64, layers: &[(usize, usize)]) -> Vec<usize> {
        let share = bytes / layers.len().max(1) as u64;
        layers
            .iter()
            .map(|&(slot_bytes, max_slots)| {
                ((share / slot_bytes.max(1) as u64) as usize).min(max_slots)
            })
            .collect()
    }
}

#[cfg(feature = "rocm")]
mod controller {
    use std::io::BufRead;
    use std::process::{Command, Stdio};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Once, OnceLock};
    use std::time::{Duration, Instant};

    use candle_core::{Device, Result};
    use tracing::{info, warn};

    use super::policy::{caps_for, Action, Policy};
    use super::{CEILING_BYTES, HOT_BYTES, HOT_SLOTS, MIB, MODEL_LOADED, USED_BYTES};
    use crate::moe::experts::{elastic_layers, ElasticLayer};

    const POLL: Duration = Duration::from_millis(400);
    // A Windows sample older than this (the probe died or stalls) gives way to hipMemGetInfo.
    const WINDOWS_SAMPLE_STALE: Duration = Duration::from_secs(3);
    // Interop path of Windows PowerShell when the Windows PATH is not appended under WSL2.
    const POWERSHELL_PATHS: [&str; 2] = [
        "powershell.exe",
        "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe",
    ];
    // One process for the whole run: the counter objects are opened once and sampled in a loop.
    // The busiest adapter is the GPU: an integrated one holds little dedicated memory.
    // A probe whose interop host died can outlive the server, blocked on a pipe nobody reads: it
    // exits once that host is gone.
    const WINDOWS_PROBE_SCRIPT: &str = "$ErrorActionPreference = 'Stop'
$host_pid = (Get-CimInstance Win32_Process -Filter \"ProcessId=$PID\").ParentProcessId
$category = New-Object System.Diagnostics.PerformanceCounterCategory('GPU Adapter Memory')
$counters = @($category.GetInstanceNames() | ForEach-Object {
  New-Object System.Diagnostics.PerformanceCounter('GPU Adapter Memory', 'Dedicated Usage', $_, $true)
})
while ($true) {
  if (-not (Get-Process -Id $host_pid -ErrorAction SilentlyContinue)) { exit }
  $max = 0.0
  foreach ($counter in $counters) { $value = $counter.NextValue(); if ($value -gt $max) { $max = $value } }
  [Console]::Out.WriteLine([int64]$max)
  [Console]::Out.Flush()
  Start-Sleep -Milliseconds 400
}";

    pub(crate) fn enabled() -> bool {
        CEILING_BYTES.load(Ordering::Relaxed) > 0
    }

    /// Starts the VRAM controller of the elastic caches, once per process.
    pub(crate) fn start() {
        static STARTED: Once = Once::new();
        STARTED.call_once(|| {
            let spawned = std::thread::Builder::new()
                .name("moe-elastic-vram".to_string())
                .spawn(run);
            if let Err(err) = spawned {
                warn!(
                    "MoE elastic cache controller did not start, the cache stays as built: {err}"
                );
            }
        });
    }

    #[derive(Clone, Copy)]
    enum Source {
        Windows,
        Hip,
    }

    impl Source {
        fn label(self) -> &'static str {
            match self {
                Self::Windows => "windows",
                Self::Hip => "hip",
            }
        }
    }

    /// The dedicated VRAM the Windows host reports for the GPU, sampled by one persistent
    /// PowerShell process; `hipMemGetInfo` when there is no Windows host or it stops answering.
    struct VramProbe {
        epoch: Instant,
        // Bytes and age (ms since `epoch`) of the last Windows sample; written by the reader thread.
        windows: &'static (AtomicU64, AtomicU64),
        // hipMemGetInfo misses the Windows applications' VRAM until the probe's first sample.
        windows_host: bool,
    }

    impl VramProbe {
        fn new() -> Self {
            static WINDOWS: (AtomicU64, AtomicU64) = (AtomicU64::new(0), AtomicU64::new(0));
            static EPOCH: OnceLock<Instant> = OnceLock::new();
            let epoch = *EPOCH.get_or_init(Instant::now);
            let child = POWERSHELL_PATHS.iter().find_map(|path| {
                Command::new(path)
                    .args([
                        "-NoProfile",
                        "-NonInteractive",
                        "-Command",
                        WINDOWS_PROBE_SCRIPT,
                    ])
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::null())
                    .spawn()
                    .ok()
            });
            let windows_host = match child.and_then(|mut child| child.stdout.take()) {
                Some(stdout) => {
                    std::thread::spawn(move || {
                        for line in std::io::BufReader::new(stdout).lines() {
                            let Some(bytes) = line.ok().and_then(|l| l.trim().parse::<u64>().ok())
                            else {
                                continue;
                            };
                            WINDOWS.0.store(bytes, Ordering::Relaxed);
                            WINDOWS
                                .1
                                .store(epoch.elapsed().as_millis() as u64, Ordering::Relaxed);
                        }
                        warn!("Windows VRAM probe exited; the elastic MoE cache falls back to hipMemGetInfo");
                    });
                    info!("MoE elastic cache: reading the Windows GPU dedicated memory counters");
                    true
                }
                None => {
                    info!("MoE elastic cache: no Windows host to query, VRAM from hipMemGetInfo");
                    false
                }
            };
            Self {
                epoch,
                windows: &WINDOWS,
                windows_host,
            }
        }

        fn used(&self, device: &Device) -> Result<(u64, Source)> {
            let sampled_at = Duration::from_millis(self.windows.1.load(Ordering::Relaxed));
            let fresh = sampled_at > Duration::ZERO
                && self.epoch.elapsed().saturating_sub(sampled_at) < WINDOWS_SAMPLE_STALE;
            if fresh {
                return Ok((self.windows.0.load(Ordering::Relaxed), Source::Windows));
            }
            let (free, total) = device
                .as_hip_device()?
                .cuda_stream()
                .context()
                .mem_get_info()
                .map_err(candle_core::Error::wrap)?;
            Ok(((total - free) as u64, Source::Hip))
        }
    }

    fn run() {
        let ceiling = CEILING_BYTES.load(Ordering::Relaxed);
        metrics::gauge!("mistralrs_moe_elastic_vram_ceiling_bytes").set(ceiling as f64);
        info!(
            "MoE elastic cache: VRAM ceiling {} MiB, shrinks above {} MiB, grows below {} MiB",
            ceiling / MIB,
            ceiling.saturating_sub(super::policy::SHRINK_MARGIN) / MIB,
            ceiling.saturating_sub(super::policy::GROW_MARGIN) / MIB
        );
        let probe = VramProbe::new();
        let mut policy = Policy::new(ceiling);
        let mut saturated = false;
        let mut settled = false;
        loop {
            std::thread::sleep(POLL);
            let layers = elastic_layers();
            let Some(first) = layers.first() else {
                continue;
            };
            let (used, source) = match probe.used(first.device()) {
                Ok(sample) => sample,
                Err(err) => {
                    warn!("MoE elastic cache: VRAM query failed: {err}");
                    continue;
                }
            };
            let caps = layers.iter().map(ElasticLayer::cap).collect::<Vec<_>>();
            let hot = bytes_of(&layers, &caps);
            let hot_max = bytes_of(
                &layers,
                &layers
                    .iter()
                    .map(ElasticLayer::max_slots)
                    .collect::<Vec<_>>(),
            );
            publish(used, source, hot, caps.iter().sum());

            let whole_machine = matches!(source, Source::Windows) || !probe.windows_host;
            let action = if !settled && whole_machine && MODEL_LOADED.load(Ordering::Relaxed) {
                settled = true;
                policy.settle(used, hot)
            } else {
                policy.next(used, hot, hot_max, Instant::now())
            };
            let (target, shrink) = match action {
                Action::Hold => (None, false),
                Action::Shrink(target) => (Some(target), true),
                Action::Grow(target) => (Some(target), false),
            };
            if let Some(target) = target {
                let shape = layers
                    .iter()
                    .map(|layer| (layer.slot_bytes(), layer.max_slots()))
                    .collect::<Vec<_>>();
                // A layer never moves against the action, whatever its slot size.
                let next = caps_for(target, &shape)
                    .into_iter()
                    .zip(&caps)
                    .map(|(next, &cap)| if shrink { next.min(cap) } else { next.max(cap) })
                    .collect::<Vec<_>>();
                let result = (next != caps).then(|| apply(&layers, &next, shrink));
                let caps = next;
                match result {
                    None => {}
                    Some(Ok(mapped)) => {
                        let slots = caps.iter().sum::<usize>();
                        if shrink {
                            metrics::counter!("mistralrs_moe_elastic_shrinks_total").increment(1);
                        } else {
                            metrics::counter!("mistralrs_moe_elastic_grows_total").increment(1);
                        }
                        info!(
                            "MoE elastic cache {}: VRAM {} MiB ({}), {} slots, {} MiB of slots in VRAM",
                            if shrink { "shrunk" } else { "grown" },
                            used / MIB,
                            source.label(),
                            slots,
                            mapped / MIB as usize
                        );
                        publish(used, source, bytes_of(&layers, &caps), slots);
                    }
                    Some(Err(err)) => warn!("MoE elastic cache resize failed: {err}"),
                }
            }

            let now_saturated = policy.saturated(used, HOT_BYTES.load(Ordering::Relaxed));
            if now_saturated && !saturated {
                metrics::counter!("mistralrs_moe_elastic_saturations_total").increment(1);
                warn!(
                    "VRAM saturated: {} MiB in use ({}) with the MoE hot cache empty, over the {} MiB ceiling. \
                     WDDM pages VRAM out to shared memory and decoding slows down: close the 3D application \
                     or move more layers to RAM (--n-cpu-moe)",
                    used / MIB,
                    source.label(),
                    ceiling / MIB
                );
            } else if saturated && !now_saturated {
                info!(
                    "VRAM back under saturation: {} MiB in use ({})",
                    used / MIB,
                    source.label()
                );
            }
            saturated = now_saturated;
            metrics::gauge!("mistralrs_moe_elastic_vram_saturated")
                .set(f64::from(u8::from(saturated)));
        }
    }

    fn bytes_of(layers: &[ElasticLayer], caps: &[usize]) -> u64 {
        layers
            .iter()
            .zip(caps)
            .map(|(layer, &cap)| (cap * layer.slot_bytes()) as u64)
            .sum()
    }

    fn publish(used: u64, source: Source, hot: u64, slots: usize) {
        USED_BYTES.store(used, Ordering::Relaxed);
        HOT_BYTES.store(hot, Ordering::Relaxed);
        HOT_SLOTS.store(slots as u64, Ordering::Relaxed);
        metrics::gauge!("mistralrs_moe_elastic_vram_used_bytes").set(used as f64);
        metrics::gauge!("mistralrs_moe_elastic_vram_from_windows")
            .set(f64::from(u8::from(matches!(source, Source::Windows))));
        metrics::gauge!("mistralrs_moe_elastic_hot_bytes").set(hot as f64);
        metrics::gauge!("mistralrs_moe_elastic_hot_slots").set(slots as f64);
    }

    /// Resizes every layer between two engine steps; a shrink then hands the pool's free blocks
    /// back too. Returns the VRAM bytes the slots hold.
    fn apply(layers: &[ElasticLayer], caps: &[usize], shrink: bool) -> Result<usize> {
        let _window = crate::pipeline::cuda_graph::enter_exclusive_device_window();
        let mut mapped = 0;
        for (layer, &cap) in layers.iter().zip(caps) {
            mapped += layer.resize(cap)?;
        }
        if shrink {
            let device = layers[0].device().as_hip_device()?;
            device
                .cuda_stream()
                .context()
                .trim_mem_pool(0)
                .map_err(candle_core::Error::wrap)?;
        }
        Ok(mapped)
    }
}

#[cfg(test)]
mod tests {
    use std::time::{Duration, Instant};

    use super::policy::*;
    use super::MIB;

    const CEILING: u64 = 15050 * MIB;
    const HOT_MAX: u64 = 4096 * MIB;

    #[test]
    fn shrinks_above_the_high_mark_down_to_the_target() {
        let mut policy = Policy::new(CEILING);
        let now = Instant::now();
        assert_eq!(
            policy.next(CEILING - SHRINK_MARGIN, HOT_MAX, HOT_MAX, now),
            Action::Hold
        );
        let used = CEILING + 300 * MIB;
        let excess = used - (CEILING - SHRINK_TARGET_MARGIN);
        assert_eq!(
            policy.next(used, HOT_MAX, HOT_MAX, now),
            Action::Shrink(HOT_MAX - excess)
        );
        // A heavy application takes more than the cache holds: empty it, nothing further.
        assert_eq!(
            policy.next(CEILING + 6000 * MIB, HOT_MAX, HOT_MAX, now),
            Action::Shrink(0)
        );
        assert_eq!(
            policy.next(CEILING + 6000 * MIB, 0, HOT_MAX, now),
            Action::Hold
        );
    }

    #[test]
    fn grows_one_step_per_hold_below_the_low_mark() {
        let mut policy = Policy::new(CEILING);
        let low = CEILING - GROW_MARGIN - MIB;
        let start = Instant::now();
        assert_eq!(policy.next(low, 0, HOT_MAX, start), Action::Hold);
        assert_eq!(
            policy.next(
                low,
                0,
                HOT_MAX,
                start + GROW_HOLD - Duration::from_millis(1)
            ),
            Action::Hold
        );
        let grown = start + GROW_HOLD;
        assert_eq!(policy.next(low, 0, HOT_MAX, grown), Action::Grow(GROW_STEP));
        // The next step needs a hold of its own.
        assert_eq!(
            policy.next(low, GROW_STEP, HOT_MAX, grown + Duration::from_millis(400)),
            Action::Hold
        );
        assert_eq!(
            policy.next(
                low,
                GROW_STEP,
                HOT_MAX,
                grown + Duration::from_millis(400) + GROW_HOLD
            ),
            Action::Grow(2 * GROW_STEP)
        );
        // Never past the configured budget.
        let near_max = HOT_MAX - MIB;
        let later = grown + 10 * GROW_HOLD;
        assert_eq!(policy.next(low, near_max, HOT_MAX, later), Action::Hold);
        assert_eq!(
            policy.next(low, near_max, HOT_MAX, later + GROW_HOLD),
            Action::Grow(HOT_MAX)
        );
        assert_eq!(
            policy.next(low, HOT_MAX, HOT_MAX, later + 3 * GROW_HOLD),
            Action::Hold
        );
    }

    #[test]
    fn a_tick_between_the_marks_restarts_the_hold() {
        let mut policy = Policy::new(CEILING);
        let low = CEILING - GROW_MARGIN - MIB;
        let between = CEILING - GROW_MARGIN + MIB;
        let start = Instant::now();
        assert_eq!(policy.next(low, 0, HOT_MAX, start), Action::Hold);
        assert_eq!(
            policy.next(between, 0, HOT_MAX, start + GROW_HOLD / 2),
            Action::Hold
        );
        assert_eq!(
            policy.next(low, 0, HOT_MAX, start + GROW_HOLD),
            Action::Hold
        );
        assert_eq!(
            policy.next(low, 0, HOT_MAX, start + 2 * GROW_HOLD),
            Action::Grow(GROW_STEP)
        );
    }

    #[test]
    fn settles_a_full_cache_down_to_where_growth_stops() {
        let policy = Policy::new(CEILING);
        let rest = CEILING - GROW_MARGIN + GROW_STEP;
        assert_eq!(
            policy.settle(rest + 1000 * MIB, HOT_MAX),
            Action::Shrink(HOT_MAX - 1000 * MIB)
        );
        assert_eq!(policy.settle(rest, HOT_MAX), Action::Hold);
        assert_eq!(policy.settle(rest + 1000 * MIB, 0), Action::Hold);
        assert_eq!(
            policy.settle(rest + HOT_MAX + MIB, HOT_MAX),
            Action::Shrink(0)
        );
    }

    #[test]
    fn saturation_needs_an_empty_cache_over_the_ceiling() {
        let policy = Policy::new(CEILING);
        let over = CEILING + SATURATION_MARGIN + MIB;
        assert!(policy.saturated(over, 0));
        assert!(!policy.saturated(over, MIB));
        assert!(!policy.saturated(CEILING + SATURATION_MARGIN, 0));
    }

    #[test]
    fn caps_share_the_bytes_evenly_within_each_layer_budget() {
        let layers = [
            (3 * MIB as usize, 40),
            (2 * MIB as usize, 40),
            (3 * MIB as usize, 2),
        ];
        assert_eq!(caps_for(36 * MIB, &layers), vec![4, 6, 2]);
        assert_eq!(caps_for(0, &layers), vec![0, 0, 0]);
        assert_eq!(caps_for(36 * MIB, &[]), Vec::<usize>::new());
    }
}
