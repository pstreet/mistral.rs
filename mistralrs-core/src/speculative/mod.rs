pub mod autotuner;
pub(crate) mod builtin_mtp;
pub mod cache;
pub mod config;
pub mod dflash;
pub mod driver;
pub(crate) mod gdn_transitions;
pub(crate) mod hybrid_state;
pub mod logging;
pub(crate) mod paged_rows;
pub mod policy;
pub mod prompt_lookup;
pub mod proposer;
pub(crate) mod staging;
pub mod target;
pub mod verifier;

#[cfg(any(feature = "cuda", feature = "rocm"))]
#[doc(hidden)]
pub(crate) use crate::cuda::speculative_rejection::SparseRejectionWorkspace;
pub use config::{
    reserve_external_mtp_memory, reserve_external_mtp_memory_with_runtime, MtpConfig,
    MtpDraftSamplingMethod, MtpRuntimeConfig, SpeculativeConfig,
};
pub use dflash::DFlashDraftModel;
pub use logging::{SpeculativeAttachInfo, SpeculativeAttachKind};
pub use policy::{
    MtpAcceptanceTracker, SpeculativeBatchObservation, SpeculativeBatchPlan, SpeculativeGraphPlan,
};
pub use prompt_lookup::{PromptLookupConfig, PromptLookupGraphState};
pub(crate) use proposer::SpeculativeTapRouting;
pub use proposer::{
    SparseSpeculativeProbs, SpeculativeCommitRow, SpeculativeKvCache, SpeculativePrefillCtx,
    SpeculativeProposal, SpeculativeProposalBatch, SpeculativeProposalDistribution,
    SpeculativeProposeBatchCtx, SpeculativeProposePreparation, SpeculativeProposePrepareCtx,
    SpeculativeProposer, SpeculativeTokens, TargetAttentionInputs, TargetTokenEmbedder,
};
pub use target::{
    SpeculativeGraphState, SpeculativePrefixCheckpointPolicy, SpeculativePrefixReplay,
    SpeculativeTargetMixin,
};

#[cfg(test)]
mod tests {
    use super::{MtpConfig, MtpDraftSamplingMethod};

    #[test]
    fn mtp_config_supports_public_struct_literals() {
        let config = MtpConfig {
            model: Some("assistant".to_string()),
            n_predict: Some(3),
            draft_sampling_method: MtpDraftSamplingMethod::Probabilistic,
            draft_lm_head_isq: None,
        };

        assert_eq!(config.n_predict, Some(3));
    }
}
