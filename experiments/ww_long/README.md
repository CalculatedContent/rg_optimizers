# WeightWatcher through long pretraining

Each row in the overview is one training run. Open [the figures](results/Long_training_plots.pdf) to see separate plots of mean α on the horizontal axis and WikiText-2 validation perplexity on the vertical axis. The first page compares within-run Spearman correlations. Positive values mean that lower α tends to accompany lower perplexity. A negative value indicates the opposite association. A value near zero can also occur when a trajectory changes direction.

## Findings

All 286 planned checkpoints ran on GitHub Actions. Recomputing validation loss from the 16 window sums and independently recomputing all 1,536 rank correlations reproduced the reported values. Both estimators examined 46,676 block projections. MLE returned 46,676 valid estimates and Slope-MP returned 41,567 (89.1%).

| Median within-run Spearman ρ | K | Q | K + Q | All projections | Negative all-projection correlations |
|---|---:|---:|---:|---:|---:|
| MLE, frozen rank weights | −0.17 | −0.10 | −0.17 | −0.53 | 17/24 |
| Slope-MP, frozen rank weights | −0.24 | +0.21 | −0.22 | −0.38 | 18/24 |

The median whole-model correlation was negative for every averaging method and estimator. The Slope-MP tail-fraction result was nearly zero (−0.007). Under direct effective-rank weighting the medians were −0.61 for MLE and −0.50 for Slope-MP. Across all 24 trajectories there is no consistent rule linking a lower mean α to lower validation perplexity.

- [Hubble](results/Hubble_alpha.png) shows the strongest positive relationship in queries. The 100B schedule produced Slope-MP ρ of +1.00 for Q and +0.95 for K. Across the longer 500B schedule Q retained +0.88 while K gave −0.33. Final Q and K means were 2.03 and 2.79 on the latter schedule. Query coverage was 370/384 across both runs. Using only positions valid at every checkpoint gave Q correlations of +0.98 and +0.93.
- [Gemstones](results/Gemstone_training.png) gives a counterexample. Between steps 23,373 and 82,998 (approximately 98B to 348B tokens) perplexity fell on all five main runs while whole-model ERWAM α rose under both estimators. Every MLE weighting showed this direction on all five runs. The direction of individual K and Q changes varied by run. The endpoint comparison describes net change, and the PDF shows every sampled checkpoint.
- Both OpenELM sizes, both SmolLM2 sizes and all six Ettin sizes had negative ERWAM correlations across all block projections under both estimators. Some were very weak, such as −0.05 for Slope-MP on Ettin 1B.
- OLMo-1B and OLMo 2 showed positive whole-model Slope-MP correlations (+0.79 and +0.95) with only 64% and 58% valid fits. For OLMo 2, ρ fell to +0.50 on fixed valid positions. The earliest OLMo 2 checkpoint lacked a valid Q fit, so its Slope-MP Q result covers seven checkpoints. OLMo 2 has no Q position valid across all eight. Under MLE the whole-model correlations were −0.29 and +0.29.

## Design

- The [plan](plan.csv) fixes the 286 selected checkpoints in 24 runs before scoring. Training runs proceed one at a time in approximate size order. The worker pool divides up checkpoints within the current run. See [execution records](runs.csv) and the archived survey for provenance. The repository contains no model weights or evaluation text.
- The sample spans tagged training steps, including the first and last eligible pretraining releases available in the inventory where possible. We omit initialization, instruction tuning, extra phases and averaged weights. Sampling is sparse where many checkpoints exist. Ettin uses step tags, OLMo 2 uses stage 1 and OpenELM uses Apple's unaveraged CoreNet files. Checkpoints are dependent observations. Runs are related across model sizes and ablations.
- The five Gemstone architectures each have a long run and a half-learning-rate run. The first eight selected steps match, through approximately 100B tokens. Eight more steps extend the long run to about 350B. Hubble matches the standard 100B and 500B schedules at eight early steps and samples eight more in the 500B run. In paired.csv, differences are B minus A, or 100 × (PPL B / PPL A − 1) for percent change. An altered horizon also changes the learning-rate schedule.
- The script verifies a pinned copy of the WikiText-2 raw validation split, joins the rows with two newlines, and encodes with the relevant tokenizer without extra special tokens. It samples 16 evenly spaced, disjoint windows of 1,025 tokens each. In each window the first 1,024 tokens predict the last 1,024. CPU inference uses float32, causal masking, evaluation mode and no KV cache. Loss is summed negative log likelihood in nats divided by 16,384. Perplexity is exp(loss). This is a fixed validation sample. Different tokenizers can have different units and window boundaries, so compare perplexity within a run.
- For Ettin the primary results use [the authors' BOS convention](https://github.com/JHU-CLSP/ettin-encoder-vs-decoder/blob/main/docs/decoder-eval.md) by replacing the initial unscored token with its BOS token [CLS] (50281). For OpenELM we likewise use the BOS token (1) specified by [Apple](https://huggingface.co/apple/OpenELM-270M). The 16,384 scored labels are unchanged. The extra pass uses exactly the same model revisions, scores the same 16 windows and retains the same spectral fits. This protocol decision followed a check of the evaluation documentation and the anomalous raw-context perplexities. See context_check.csv for both values and no_bos_correlations.csv for the original context control. In checkpoints.csv target_sha identifies the 16 original complete windows, input_target_sha identifies the windows actually used for scoring, and labels_sha where recorded hashes only the scored tokens.
- WeightWatcher 0.9.4 at [8fcfe6d1](https://github.com/CalculatedContent/WeightWatcher/commit/8fcfe6d1b358b790921ea4e2d8050686bf1963d6) uses the accurate SVD in float64. We fit WWFit MLE and Slope-MP separately to each Gram spectrum. A block contributes seven projections, K, Q, V, attention output and the three feed-forward projections. Fused projections are split before fitting. Each full K or Q matrix is a single observation. We exclude embeddings, prediction heads, biases and normalization. The all-projection mean is a transformer-body statistic.
- Each model uses its own tokenizer. Apple checkpoints use the Llama tokenizer with a verified digest and an explicit CoreNet adapter. The original OLMo adapter remaps the original fused weights into the Transformers OLMo decoder. Model source code from checkpoints is never run.

## How the averages work

We compute each method separately for K, Q, pooled K and Q, and all block projections. Arithmetic, geometric and harmonic means weight valid matrices equally. Four additional arithmetic means weight each α by tail fraction (k/M), tail count (k), reciprocal fitted KS distance, or Gram effective rank. Here M is the smaller matrix dimension. Gram effective rank is exp(−Σ pᵢ log pᵢ), where pᵢ is a squared singular value divided by the sum of squared singular values.

The eighth method, ERWAM, uses the historical 36 Shakespeare weights in [scores.py](scores.py). We sort matrices by decreasing Gram effective rank within the selected group, then transfer the fixed weights by percentile-bin overlap to the group's actual size. The same weights apply to both estimators. Direct effective-rank weights (direct_er) are reported separately. No weights were optimized on these models or against their perplexities. We retain α below 2. No checkpoints are removed for poor performance.

## Validation and data files

- checkpoints.csv records model, step, revision, weight and context digests, NLL sums by window, loss, perplexity and depth. For Hugging Face releases revision is the pinned commit, and for Apple it is the URL with a separate file digest.
- matrix_fits.csv.gz includes every attempted fit, the block index, projection role, spectrum size, effective rank, fitted exponent, tail count and fit diagnostics. Empty estimates are unavailable. Means renormalize the eligible weights over valid fits. A partial-coverage mean may change when the set of successful fits changes.
- means.csv contains all 64 summaries per checkpoint, valid counts, total counts and the retained weight mass when computable. correlations.csv gives within-run Spearman ρ. A correlation requires at least five measured checkpoints with finite means and variation. rho_complete requires all fits. rho_mass90 requires at least 90% known weight mass. rho_stable uses the same set of valid matrix positions throughout each run for an estimator. rho_late uses only the second half by sampled step count. Short runs can therefore lack a late correlation.
- summary.csv reports the first, best and last validation scores with ERWAM α, fit coverage and rank correlations. across_runs.csv gives medians and sign counts with one vote per trajectory. by_block.csv contains descriptive K and Q correlations by block. role_diagnostics.csv reports how often α falls below 2 and how far individual fits lie from 2. These are exploratory summaries with correlated comparisons. They cannot identify the causal effect of more tokens or establish a universal α threshold.
- Large tables are gzip-compressed on GitHub. The download bundle in chat includes plain CSVs, the charts, code and archived measurements. The 1B workflow was requeued before execution to put the OpenELM context check ahead of it. The successful run IDs appear in runs.csv.

The paired_windows.csv file checks how much the choice of validation windows matters. For each of 2,048 repetitions we resample the 16 windows with replacement, reuse those counts at every checkpoint and recompute the rank correlation. The 2.5th and 97.5th percentiles measure sensitivity to that validation sample only. They omit uncertainty from training seeds and checkpoint selection.

## Reproduction

The file runs.csv links the Actions executions. On each runner, use Python 3.12, PyTorch 2.9.1 CPU and requirements.txt, and put the pinned WeightWatcher source on PYTHONPATH with WW_REF set as in makeflow.py. From this directory run `python measure.py ettin-decoder-17m 0 1` for a single-model replication. The two integers specify zero-based worker ID and total worker count. To regenerate the plan extract the inventory into survey/ and run `python sample.py`. The pinned plan remains the source for the study.

For an offline verification, extract each collected measurement artifact under raw/ with its own subdirectory. Include the BOS artifacts. The archive/ folder contains those files and the survey. To extract only measurements on a Unix system, run `for tag in small medium bos midlarge apple large; do unzip -oq "archive/$tag.zip" -d "raw/$tag"; done`. Install analysis-requirements.txt, then run the following from this directory.

```sh
python assemble.py raw results
python diagnostic.py raw results
python windows.py results
python plots.py results
python gemstones.py results
python hubble.py results
```

The assembler checks the revision plan, uniqueness of weights per run, target digests, matrix coverage and loss recomputation from individual window sums. Ratio and correlation summaries should be interpreted only after checking fit coverage.
