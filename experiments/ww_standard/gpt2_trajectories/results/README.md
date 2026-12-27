# GPT-2 FineWeb-Edu training checkpoints

Each publisher and model repository has a directory under the results root. The GitHub results root is experiments/ww_standard/gpt2_trajectories/results. The matching dataset root is [ww_standard/gpt2_trajectories](https://huggingface.co/datasets/charlesmartin14/weightwatcher-pretraining-ladders/tree/main/ww_standard/gpt2_trajectories).

* checkpoints.csv indexes saved, scored weights. Each run uses owner/model/final for the pinned publisher release and owner/model/step-N for verified intermediate weights. A release is not assumed to minimize held-out loss.
* inventory.csv and each history.json record the public refs, revisions and weight file digests. Duplicate uploads, documentation changes, conversions and quantizations do not create training steps. A new weight hash is a candidate until its step and provenance are established.
* Each checkpoint contains score.json, record.json, matrices.csv, metrics.parquet, summary.csv and SHA256SUMS. The raw score contains the per-window losses. No weights are redistributed.
* The five final records are reused from [52057787834](https://github.com/CalculatedContent/rg_optimizers/actions/runs/52057787834) after checking the original manifest. Preserve previously recorded failed fits. The protocol directory fixes the model pins, tokenizer, test windows and target hashes.

## Protocol

Run one checkpoint at a time on standard Ubuntu runners. Validate the weight hash, local GPT-2 architecture and tokenizer. Load data only. Score the same 64 × 256 WikiText-2 test targets with the full output vocabulary before fitting. Also save the common-vocabulary sensitivity check.

WeightWatcher 0.9.5 at 1bdc370e446a772f0c77f62ea8905817bab9ccc9 fits MLE and Slope-MP on each matrix. Keep the original MLE gap, old and new Slope-MP ERG gaps, and trap counts. Aggregate the 50 native matrices including tied embeddings once. Keep 36 derived Q/K/V slices separate. Report arithmetic and Gram effective-rank-weighted α for K, Q, K+Q, logical projections and native matrices. Count a trap once per matrix. Keep failed fits visible and exclude invalid α values from means.

The first checkpoint is retained for reproducibility even if excluded from training-curve plots. Do not infer a training step from upload order. No new pretraining is performed.
