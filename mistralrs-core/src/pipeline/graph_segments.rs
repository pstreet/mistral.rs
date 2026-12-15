//! Decode graphs split at host boundaries. A forward that hops to the CPU in the middle of a step
//! (routed MoE experts kept in RAM) cannot be recorded whole: the capture ends at the hop, the hop
//! is kept as a [`HostBoundary`], and the capture resumes in the same arena. A replay launches
//! every graph in order and runs each boundary eagerly between two of them.

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use std::cell::RefCell;
use std::sync::Arc;

use candle_core::{DType, Result, Shape, Tensor};

use super::cuda_graph::CudaGraphHandle;
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use super::graph_role::GraphStream;
use crate::phase_profile::{Phase, Timer};
#[cfg(all(feature = "rocm", not(feature = "cuda")))]
use candle_core::role::backend::cudarc::driver::CudaSlice as ArenaSlice;

/// Work a captured forward cannot record, run on the stream between two graphs. `inputs` are the
/// tensors the earlier graph produced; the result feeds the next graph.
pub(crate) trait HostBoundary: Send + Sync {
    fn run(&self, inputs: &[Tensor]) -> Result<Tensor>;
    /// Runs the boundary and leaves its result in `output`, the buffer the next graph reads.
    fn run_into(&self, inputs: &[Tensor], output: &Tensor) -> Result<()> {
        write_output(&self.run(inputs)?, output)
    }
    /// The profile phase a replay counts this boundary in.
    fn phase(&self) -> Phase;
}

/// Writes a boundary's result `ys` into `output` in place.
pub(crate) fn write_output(ys: &Tensor, output: &Tensor) -> Result<()> {
    let ys = ys
        .to_dtype(output.dtype())?
        .reshape(output.shape())?
        .contiguous()?;
    output.slice_set(&ys, 0, 0)
}

/// A captured graph and the host work that follows it.
pub(crate) struct GraphSegment {
    graph: CudaGraphHandle,
    boundary: Arc<dyn HostBoundary>,
    // Written by `graph` in the capture arena: fixed addresses across replays.
    inputs: Vec<Tensor>,
    // Allocated outside the arena between the two captures; the next graph reads it.
    output: Tensor,
}

impl GraphSegment {
    pub(crate) fn launch(&self) -> Result<()> {
        let launch = Timer::host(Phase::GraphLaunch);
        self.graph.launch()?;
        launch.stop()?;
        crate::phase_profile::drain(Phase::SegmentDrain, self.output.device())?;
        let hop = Timer::host(self.boundary.phase());
        self.boundary.run_into(&self.inputs, &self.output)?;
        hop.stop()
    }
}

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
struct Recorder {
    stream: GraphStream,
    // None between an overflowed attempt and its regrown arena.
    arena: Option<Arc<ArenaSlice<u8>>>,
    segments: Vec<GraphSegment>,
}

#[cfg(all(feature = "rocm", not(feature = "cuda")))]
thread_local! {
    static RECORDER: RefCell<Option<Recorder>> = const { RefCell::new(None) };
}

/// The open segmented capture of this thread. Dropping it discards the segments of a capture
/// that did not finish.
pub(crate) struct SegmentCapture(());

impl SegmentCapture {
    /// Records boundaries for the arena capture just begun on `stream`.
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    pub(crate) fn begin(stream: &GraphStream, arena: Arc<ArenaSlice<u8>>) -> Self {
        RECORDER.with(|recorder| {
            *recorder.borrow_mut() = Some(Recorder {
                stream: stream.clone(),
                arena: Some(arena),
                segments: Vec::new(),
            })
        });
        Self(())
    }

    /// Builds without segmented captures never split.
    #[cfg(not(all(feature = "rocm", not(feature = "cuda"))))]
    pub(crate) fn none() -> Self {
        Self(())
    }

    /// Drops the segments of an overflowed attempt and its arena, before the regrown one exists.
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    pub(crate) fn clear(&self) {
        RECORDER.with(|recorder| {
            if let Some(recorder) = recorder.borrow_mut().as_mut() {
                recorder.segments.clear();
                recorder.arena = None;
            }
        });
    }

    /// Records the next attempt in its regrown arena.
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    pub(crate) fn restart(&self, arena: Arc<ArenaSlice<u8>>) {
        RECORDER.with(|recorder| {
            if let Some(recorder) = recorder.borrow_mut().as_mut() {
                recorder.segments.clear();
                recorder.arena = Some(arena);
            }
        });
    }

    /// The segments recorded in order; the capture still open holds the tail of the forward.
    pub(crate) fn finish(self) -> Vec<GraphSegment> {
        #[cfg(all(feature = "rocm", not(feature = "cuda")))]
        return RECORDER
            .with(|recorder| recorder.borrow_mut().take())
            .map(|recorder| recorder.segments)
            .unwrap_or_default();
        #[cfg(not(all(feature = "rocm", not(feature = "cuda"))))]
        Vec::new()
    }
}

impl Drop for SegmentCapture {
    fn drop(&mut self) {
        #[cfg(all(feature = "rocm", not(feature = "cuda")))]
        RECORDER.with(|recorder| recorder.borrow_mut().take());
    }
}

/// Whether a segmented capture is open on this thread.
pub(crate) fn capture_open() -> bool {
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    return RECORDER.with(|recorder| recorder.borrow().is_some());
    #[cfg(not(all(feature = "rocm", not(feature = "cuda"))))]
    false
}

/// Splits the open capture at a host hop: ends the graph recorded so far, keeps `boundary` to run
/// after it on `inputs`, and resumes capturing in the same arena. Returns the `shape` x `dtype`
/// buffer the rest of the forward reads in place of the hop's result, or None when no segmented
/// capture is open on this thread (the caller runs the hop eagerly).
pub(crate) fn split_capture(
    boundary: Arc<dyn HostBoundary>,
    inputs: &[&Tensor],
    shape: &Shape,
    dtype: DType,
) -> Result<Option<Tensor>> {
    #[cfg(all(feature = "rocm", not(feature = "cuda")))]
    return RECORDER.with(|recorder| {
        let mut recorder = recorder.borrow_mut();
        let Some(recorder) = recorder.as_mut() else {
            return Ok(None);
        };
        let arena = recorder
            .arena
            .clone()
            .ok_or_else(|| candle_core::Error::msg("segmented capture lost its arena"))?;
        let offset = recorder.stream.capture_arena_consumed();
        let mut graph = CudaGraphHandle::end_capture(&recorder.stream)?.ok_or_else(|| {
            candle_core::Error::msg("decode graph segment capture returned no graph")
        })?;
        graph.set_arena(Some(arena.clone()));
        graph.upload()?;
        let device = inputs
            .first()
            .map(|input| input.device().clone())
            .ok_or_else(|| candle_core::Error::msg("a host boundary needs an input"))?;
        let output = Tensor::zeros(shape, dtype, &device)?;
        recorder
            .stream
            .resume_capture_arena(arena, offset)
            .map_err(candle_core::Error::wrap)?;
        recorder.segments.push(GraphSegment {
            graph,
            boundary,
            inputs: inputs.iter().map(|&input| input.clone()).collect(),
            output: output.clone(),
        });
        Ok(Some(output))
    });
    #[cfg(not(all(feature = "rocm", not(feature = "cuda"))))]
    {
        let _ = (boundary, inputs, shape, dtype);
        Ok(None)
    }
}
