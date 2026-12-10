//! Prompt-lookup speculative decoding: drafts come from an earlier occurrence of the sequence's
//! trailing n-gram, so there is no draft model and no proposer state. Code, JSON and edits that
//! repeat the context accept long runs; the target verifies every draft, so greedy output is
//! unchanged.

use candle_core::{Result, Tensor};

use super::{
    SpeculativeAttachInfo, SpeculativeBatchPlan, SpeculativeGraphState, SpeculativeProposal,
    SpeculativeProposalBatch, SpeculativeProposeBatchCtx, SpeculativeTokens,
};

/// Environment variable holding the draft length, optionally followed by the shortest n-gram
/// that may match (`5` or `5:3`); unset or 0 leaves speculation off.
pub const PROMPT_LOOKUP_ENV: &str = "MISTRALRS_PROMPT_LOOKUP";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PromptLookupConfig {
    pub n_predict: usize,
    pub min_ngram: usize,
    pub max_ngram: usize,
}

impl PromptLookupConfig {
    pub fn new(n_predict: usize) -> Self {
        Self {
            n_predict,
            min_ngram: 2,
            max_ngram: 4,
        }
    }

    pub fn from_env() -> Option<Self> {
        Self::parse(&std::env::var(PROMPT_LOOKUP_ENV).ok()?)
    }

    fn parse(value: &str) -> Option<Self> {
        let (n_predict, min_ngram) = match value.trim().split_once(':') {
            Some((n, min)) => (n.trim().parse().ok()?, Some(min.trim().parse().ok()?)),
            None => (value.trim().parse().ok()?, None),
        };
        let mut config = Self::new(n_predict);
        if let Some(min_ngram) = min_ngram {
            config.min_ngram = min_ngram;
            config.max_ngram = config.max_ngram.max(min_ngram);
        }
        (n_predict > 0 && config.min_ngram > 0).then_some(config)
    }

    pub fn attach_info(&self) -> SpeculativeAttachInfo {
        SpeculativeAttachInfo::prompt_lookup(self.n_predict)
    }

    pub fn plan(&self) -> SpeculativeBatchPlan {
        SpeculativeBatchPlan::new(self.n_predict).without_target_hiddens()
    }

    /// A sequence without a match gets an empty proposal, which the driver bypasses to a plain
    /// decode step.
    pub fn propose(&self, ctx: &SpeculativeProposeBatchCtx<'_>) -> SpeculativeProposalBatch {
        let proposals = ctx
            .sequences
            .iter()
            .map(|seq| SpeculativeProposal {
                tokens: SpeculativeTokens::Host(
                    lookup(
                        seq.get_toks(),
                        ctx.proposal_len,
                        self.min_ngram,
                        self.max_ngram,
                    )
                    .unwrap_or_default(),
                ),
                distribution: None,
            })
            .collect();
        SpeculativeProposalBatch::new(proposals)
    }
}

/// The `n_predict` tokens that followed the most recent earlier occurrence of the longest trailing
/// n-gram (`max_ngram` down to `min_ngram`) of `tokens`.
pub fn lookup(
    tokens: &[u32],
    n_predict: usize,
    min_ngram: usize,
    max_ngram: usize,
) -> Option<Vec<u32>> {
    let len = tokens.len();
    for n in (min_ngram.max(1)..=max_ngram).rev() {
        // The match must leave n_predict tokens after it, which also keeps it before the suffix.
        let Some(last_start) = len.checked_sub(n + n_predict) else {
            continue;
        };
        let suffix = &tokens[len - n..];
        if let Some(start) = (0..=last_start)
            .rev()
            .find(|&i| &tokens[i..i + n] == suffix)
        {
            return Some(tokens[start + n..start + n + n_predict].to_vec());
        }
    }
    None
}

/// Prompt lookup leaves nothing on the device for the proposer, so a decode graph replay has no
/// state to refresh.
pub struct PromptLookupGraphState;

impl SpeculativeGraphState for PromptLookupGraphState {
    fn tensors(&self) -> Vec<Tensor> {
        Vec::new()
    }

    fn with_tensors(&self, _tensors: Vec<Tensor>) -> Result<Box<dyn SpeculativeGraphState>> {
        Ok(Box::new(Self))
    }

    fn for_real_batch(&self, _real_batch: usize) -> Result<Box<dyn SpeculativeGraphState>> {
        Ok(Box::new(Self))
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

/// Attaches prompt lookup when `MISTRALRS_PROMPT_LOOKUP` asks for it. It has no weights or state,
/// so it attaches when the pipeline is built; a model or cache that cannot run it says so in one
/// line instead of ignoring the variable.
pub(crate) fn attach_from_env<M: super::SpeculativeTargetMixin + ?Sized>(
    model: &mut M,
    paged: bool,
    model_id: &str,
) {
    let Some(config) = PromptLookupConfig::from_env() else {
        return;
    };
    if !paged {
        tracing::warn!("{PROMPT_LOOKUP_ENV} needs PagedAttention; prompt lookup stays off");
        return;
    }
    match model.attach_speculative(super::SpeculativeConfig::PromptLookup(config)) {
        Ok(Some(info)) => model.log_speculative_attach(&info),
        Ok(None) => {}
        Err(err) => tracing::warn!("Prompt lookup stays off for `{model_id}`: {err}"),
    }
}

/// `SpeculativeTargetMixin` for a model whose only proposer is prompt lookup, kept in a
/// `prompt_lookup: Option<PromptLookupConfig>` field. The generic driver verifies the drafts on
/// the paged cache and rolls rejected rows back, so the model's forward only has to take a
/// `q_len = n + 1` decode step.
macro_rules! prompt_lookup_target {
    ($model:ty, $name:literal) => {
        impl $crate::speculative::SpeculativeTargetMixin for $model {
            fn attach_speculative(
                &mut self,
                config: $crate::speculative::SpeculativeConfig,
            ) -> candle_core::Result<Option<$crate::speculative::SpeculativeAttachInfo>> {
                match config {
                    $crate::speculative::SpeculativeConfig::Off => {
                        self.prompt_lookup = None;
                        Ok(None)
                    }
                    $crate::speculative::SpeculativeConfig::PromptLookup(config) => {
                        self.prompt_lookup = Some(config);
                        Ok(Some(config.attach_info()))
                    }
                    $crate::speculative::SpeculativeConfig::Mtp(_) => {
                        candle_core::bail!(concat!(
                            $name,
                            " has no MTP head; use prompt lookup instead."
                        ))
                    }
                }
            }

            fn has_speculative_proposer(&self) -> bool {
                self.prompt_lookup.is_some()
            }

            fn speculative_plan(
                &self,
                _batch_size: usize,
            ) -> Option<$crate::speculative::SpeculativeBatchPlan> {
                self.prompt_lookup
                    .as_ref()
                    .map($crate::speculative::PromptLookupConfig::plan)
            }

            fn speculative_propose(
                &mut self,
                ctx: $crate::speculative::SpeculativeProposeBatchCtx<'_>,
            ) -> candle_core::Result<Option<$crate::speculative::SpeculativeProposalBatch>> {
                Ok(self.prompt_lookup.map(|config| config.propose(&ctx)))
            }

            fn take_speculative_graph_state(
                &self,
            ) -> Option<Box<dyn $crate::speculative::SpeculativeGraphState>> {
                self.prompt_lookup.map(|_| {
                    Box::new($crate::speculative::PromptLookupGraphState)
                        as Box<dyn $crate::speculative::SpeculativeGraphState>
                })
            }
        }
    };
}
pub(crate) use prompt_lookup_target;

#[cfg(test)]
mod tests {
    use super::{lookup, PromptLookupConfig};

    #[test]
    fn env_value_sets_draft_length_and_shortest_ngram() {
        let config = PromptLookupConfig::parse("5").unwrap();
        assert_eq!(
            (config.n_predict, config.min_ngram, config.max_ngram),
            (5, 2, 4)
        );
        let config = PromptLookupConfig::parse(" 3:6 ").unwrap();
        assert_eq!(
            (config.n_predict, config.min_ngram, config.max_ngram),
            (3, 6, 6)
        );
        assert_eq!(PromptLookupConfig::parse("0"), None);
        assert_eq!(PromptLookupConfig::parse("4:0"), None);
        assert_eq!(PromptLookupConfig::parse("x"), None);
    }

    #[test]
    fn drafts_follow_the_most_recent_longest_match() {
        // Trailing 2-gram [1, 2] occurs at 0 and 4; the later one wins.
        let tokens = [1, 2, 3, 4, 1, 2, 5, 6, 7, 1, 2];
        assert_eq!(lookup(&tokens, 2, 2, 4), Some(vec![5, 6]));
        // The trailing 3-gram [7, 1, 2] never occurred earlier, so the 2-gram is used.
        assert_eq!(lookup(&tokens, 3, 2, 3), Some(vec![5, 6, 7]));
    }

    #[test]
    fn longer_ngrams_take_priority() {
        let tokens = [9, 1, 2, 8, 8, 0, 1, 2, 7, 7, 9, 1, 2];
        assert_eq!(lookup(&tokens, 2, 2, 3), Some(vec![8, 8]));
        assert_eq!(lookup(&tokens, 2, 2, 2), Some(vec![7, 7]));
    }

    #[test]
    fn no_draft_without_a_full_continuation() {
        assert_eq!(lookup(&[1, 2, 3, 1, 2], 4, 2, 4), None);
        assert_eq!(lookup(&[1, 2, 3, 4], 1, 2, 4), None);
        assert_eq!(lookup(&[], 3, 2, 4), None);
        // The suffix itself never matches.
        assert_eq!(lookup(&[5, 5], 1, 2, 2), None);
    }
}
