//! `--cpu-embeddings` (`MISTRALRS_CPU_EMBEDDINGS=1`): the token embedding table stays in RAM.
//! Lookups run on the CPU and only the `[batch, seq, hidden]` activation goes to the model's
//! device. Decode graphs stay on: before each capture or replay the pipeline stages the step's
//! activation into a fixed device buffer per input shape, and the captured forward reads that
//! buffer instead of running the lookup.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, Weak};

use candle_core::{DType, Device, Result, Tensor};
use mistralrs_quant::{IsqType, QuantMethod, QuantMethodConfig, QuantizeOntoGuard, QuantizedSerde};

const ENV: &str = "MISTRALRS_CPU_EMBEDDINGS";

static ENABLED: AtomicBool = AtomicBool::new(false);
static REGISTRY: Mutex<Vec<Weak<HostEmbedding>>> = Mutex::new(Vec::new());

/// Turns host embeddings on (the CLI flag, or the automatic device mapper).
pub fn set_cpu_embeddings(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub(crate) fn enabled() -> bool {
    ENABLED.load(Ordering::Relaxed) || std::env::var(ENV).is_ok_and(|v| v == "1")
}

/// The automatic device mapper may turn them on unless `MISTRALRS_CPU_EMBEDDINGS=0`.
pub(crate) fn auto_allowed() -> bool {
    !std::env::var(ENV).is_ok_and(|v| v == "0")
}

fn live() -> Vec<Arc<HostEmbedding>> {
    let mut registry = REGISTRY.lock().expect("host embedding registry poisoned");
    registry.retain(|weak| weak.strong_count() > 0);
    registry.iter().filter_map(Weak::upgrade).collect()
}

/// Whether a loaded model looks its tokens up on the host: device-resident decode inputs
/// (the sampling lookahead) cannot feed it.
pub(crate) fn any_live() -> bool {
    !live().is_empty()
}

/// Copies the embeddings of `input_ids` into the graph input buffer of their shape. Call it
/// outside stream capture, before capturing or replaying a decode graph.
pub(crate) fn stage(input_ids: &Tensor) -> Result<()> {
    for embedding in live() {
        embedding.stage(input_ids)?;
    }
    Ok(())
}

/// `inner` holds the table on the CPU; activations go to `device`.
pub(crate) fn wrap(inner: Arc<dyn QuantMethod>, device: Device) -> Arc<dyn QuantMethod> {
    let embedding = Arc::new(HostEmbedding {
        inner,
        device,
        dtype: Mutex::new(None),
        staged: Mutex::new(HashMap::new()),
    });
    REGISTRY
        .lock()
        .expect("host embedding registry poisoned")
        .push(Arc::downgrade(&embedding));
    embedding
}

#[derive(Debug)]
pub struct HostEmbedding {
    inner: Arc<dyn QuantMethod>,
    device: Device,
    /// Output dtype of the last eager lookup, reused when staging.
    dtype: Mutex<Option<DType>>,
    /// Graph input buffers by `input_ids` shape; never freed, graphs keep their addresses.
    staged: Mutex<HashMap<Vec<usize>, Tensor>>,
}

impl HostEmbedding {
    fn lookup(&self, ids: &Tensor, dtype: DType) -> Result<Tensor> {
        let ids = ids.to_device(&Device::Cpu)?;
        self.inner
            .embedding_forward(&ids, dtype)?
            .to_device(&self.device)
    }

    fn stage(&self, ids: &Tensor) -> Result<()> {
        // No eager lookup yet: the capture's own warmup records the dtype first.
        let Some(dtype) = *self.dtype.lock().expect("poisoned") else {
            return Ok(());
        };
        let rows = self.lookup(ids, dtype)?;
        let mut staged = self.staged.lock().expect("poisoned");
        match staged.get(ids.dims()) {
            Some(buffer) => buffer.slice_set(&rows, 0, 0),
            None => {
                staged.insert(ids.dims().to_vec(), rows);
                Ok(())
            }
        }
    }

    fn capturing(&self) -> Result<bool> {
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        {
            use crate::pipeline::graph_role::GraphStream;
            #[cfg(not(all(feature = "cuda", feature = "rocm")))]
            use crate::pipeline::graph_role::GraphStreamExt;
            if crate::pipeline::cuda_graph::is_cuda_graph_device(&self.device) {
                return Ok(!GraphStream::from_graph_device(&self.device)?.capture_status_none()?);
            }
        }
        Ok(false)
    }
}

impl QuantMethod for HostEmbedding {
    fn new(_method: QuantMethodConfig) -> Result<Self>
    where
        Self: Sized,
    {
        candle_core::bail!("HostEmbedding is built by `host_embedding::wrap`")
    }

    fn embedding_forward(&self, ids: &Tensor, output_dtype: DType) -> Result<Tensor> {
        *self.dtype.lock().expect("poisoned") = Some(output_dtype);
        if self.capturing()? {
            return self
                .staged
                .lock()
                .expect("poisoned")
                .get(ids.dims())
                .cloned()
                .ok_or_else(|| {
                    candle_core::Error::msg(format!(
                        "no staged host embedding for input ids {:?}",
                        ids.dims()
                    ))
                });
        }
        self.lookup(ids, output_dtype)
    }

    fn embedding_forward_raw(&self, ids: &Tensor) -> Result<Tensor> {
        self.inner
            .embedding_forward_raw(&ids.to_device(&Device::Cpu)?)?
            .to_device(&self.device)
    }

    fn forward_raw(&self, a: &Tensor) -> Result<Tensor> {
        // Only a model that reuses the table as its head without saying so lands here.
        self.inner
            .forward_raw(&a.to_device(&Device::Cpu)?)?
            .to_device(a.device())
    }

    fn dequantize_w(&self) -> Result<Tensor> {
        self.inner.dequantize_w()
    }

    fn add_delta_w(&self, delta: &Tensor) -> Result<Arc<dyn QuantMethod>> {
        self.inner.add_delta_w(delta)
    }

    fn dtype_and_device(&self) -> (DType, Device) {
        self.inner.dtype_and_device()
    }

    fn quantized_act_type(&self) -> Option<DType> {
        self.inner.quantized_act_type()
    }

    fn plan_isq(
        &self,
        request: &mistralrs_quant::IsqRequest,
    ) -> Result<mistralrs_quant::IsqPlanParams> {
        self.inner.plan_isq(request)
    }

    fn get_qtensor(&self) -> Option<Arc<candle_core::quantized::QTensor>> {
        self.inner.get_qtensor()
    }

    fn apply_isq(
        self: Arc<Self>,
        _dtype: Option<IsqType>,
        _device: Device,
        _n_quantized: &AtomicUsize,
        _imatrix_weight: Option<Vec<f32>>,
        _guard: QuantizeOntoGuard,
    ) -> Result<Arc<dyn QuantMethod>> {
        // The table stays in RAM as loaded: ISQ would move it back to the device.
        Ok(self)
    }
}

impl QuantizedSerde for HostEmbedding {
    fn isq_serde_supported(&self) -> bool {
        self.inner.isq_serde_supported()
    }
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn uqff_type(&self) -> Option<IsqType> {
        self.inner.uqff_type()
    }
    fn serialize_uqff(
        &self,
        prefix: &str,
        ty: IsqType,
    ) -> Result<Vec<mistralrs_quant::UqffTensor>> {
        self.inner.serialize_uqff(prefix, ty)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mistralrs_quant::UnquantLinear;

    #[test]
    fn host_lookup_matches_the_table_and_stages_per_shape() -> Result<()> {
        let table = Tensor::arange(0f32, 24., &Device::Cpu)?.reshape((6, 4))?;
        let inner: Arc<dyn QuantMethod> = Arc::new(<UnquantLinear as QuantMethod>::new(
            QuantMethodConfig::Unquantized(candle_nn::Linear::new(table.clone(), None)),
        )?);
        let wrapped = wrap(inner, Device::Cpu);
        let ids = Tensor::new(&[[5u32, 0]], &Device::Cpu)?;
        let rows = wrapped.embedding_forward(&ids, DType::F32)?;
        assert_eq!(
            rows.to_vec3::<f32>()?,
            vec![vec![vec![20., 21., 22., 23.], vec![0., 1., 2., 3.]]]
        );

        assert!(any_live());
        stage(&ids)?;
        stage(&Tensor::new(&[[1u32, 2]], &Device::Cpu)?)?;
        // The second shape-(1, 2) staging overwrote the first buffer in place.
        let staged = live()
            .iter()
            .find_map(|e| e.staged.lock().unwrap().get(&vec![1, 2]).cloned())
            .expect("a staged buffer");
        assert_eq!(
            staged.to_vec3::<f32>()?,
            vec![vec![vec![4., 5., 6., 7.], vec![8., 9., 10., 11.]]]
        );
        drop(wrapped);
        assert!(!any_live());
        Ok(())
    }
}
