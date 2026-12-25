# SmolLM2 pretraining and the value of earlier context

[Checkpoint inventory](results/inventory.json) · [Results and exceptions](results/STATUS.md) · [Checkpoint means](results/means.csv) · [Matched token counts](results/matched_tokens.csv) · [Per-matrix records](results/records) · [Pinned plan](results/plan.json)

## Selection before measurement

Use the two official SmolLM2 base trajectories. The [135M](https://huggingface.co/HuggingFaceTB/SmolLM2-135M-intermediate-checkpoints) run has eight releases spaced 240,000 steps apart with 1,048,576 tokens per step. The [360M](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-intermediate-checkpoints) run has sixteen releases spaced 160,000 steps apart with 1,572,864 tokens per step. These are snapshots along one published run per size. The two runs have different batch sizes and training schedules.

Exclude the first release per run by convention. That checkpoint already represents 251.66B tokens, well after initialization. Keep all later numbered steps including any poor scores. Seven exposures match exactly between sizes. Matching tokens does not imply identical training data or learning rates. Freeze the revisions, tokenizers and weight hashes before scoring. Use only the original weight and configuration for each step. If a tokenizer is absent, use the pinned official base tokenizer of the same size and record the source. No remote model code or unrestricted deserialization.

## Measurements

Score the same sampled 16,384 next-token targets per run using 64 disjoint 256-target WikiText-2 raw test windows. Check NLL, target counts, loss, PPL, inputs and tokenizer before SVD. Record all per-window sums. Check for input drift within each run and for target identity at matched exposures.

For a second test, predict each window's final 64 tokens twice using the original prefix and a prefix shortened by removing the first 128 tokens. Verify the full-window score on replay. Positive short-minus-full loss on these same 4,096 targets measures the benefit of that earlier context. This is a predictive test. It does not by itself identify the mechanism, establish saturation or separate model size from training differences.

Use WeightWatcher 0.9.4 on seven projections per decoder block with the stored GQA shapes. Compare direct Gram effective-rank-weighted mean K+Q alpha against PPL within each trajectory using Spearman correlation, separately for WWFit MLE and Slope-MP. A positive correlation means lower alpha accompanies lower PPL. Report K, Q and all block projections separately and include unweighted means. Effective rank is exp of the entropy of normalized squared singular values. Retain every partial estimate and failure. Primary correlations require both estimates for every matrix in that group. The supplementary correlations_by_estimator.csv uses complete coverage per estimator independently. Require five usable checkpoints and rank variation. These time series are descriptive and dependent.

## Execution

A read-only job pins the plan. Run one job at a time on a standard CPU runner and archive each subset. Audit all returns before a separate job verifies the manifest and saves the outputs on the experiment branch. Reuse pinned revisions and preserve completed measurements in any repair. Do not merge.
