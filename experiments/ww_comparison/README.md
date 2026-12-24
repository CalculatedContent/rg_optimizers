# Do key and query exponents approach 2?

[Read the plots and results](KQ_study.pdf) · [Layer overview](KQ_layers.png) · [Pythia counterexample](Pythia_cancellation.png) · [All trajectories](KQ_tail.csv)

Open **Alpha_explorer.html** locally in a browser to choose a model, weight rule, K or Q block and horizontal axis. The page contains the data and works offline. The PDF uses paired valid checkpoints for its direct comparison of individual MLE and Slope-MP layer trajectories. The explorer also shows each estimator on all its own valid observations.

## Scope

This comparison covers 92 trajectories in 9 families, 3,404 trained model-steps, 88,577 joint valid matrix-checkpoint pairs and 11,040 average curves. The newer batches contributed 286 of 286 scheduled revisions.

This study reuses measured checkpoints. No model was trained. Exclude initialization (step 0), retain each distinct model-step once, and treat seeds and learning-rate controls as separate runs. Archive counts in coverage.csv include initialization. Invalid fits stay missing. The best checkpoint is the observed minimum of perplexity in that run. All comparisons use actual held-out perplexity. No raw perplexities are pooled across tokenizers, datasets or models.

- **Pico** uses Paloma. The source covers 382 files, including a duplicate save at step 50,000 per size. The 379 distinct steps include three initializations, leaving 376 trained steps.
- **DataDecide** uses WikiText-2 test. There are four corpora (C4, DCLM-Baseline, FineWeb-Edu and FineWeb-Pro), five sizes and three seeds each. Plain FineWeb was unavailable. All 60 runs are retained. Five auxiliary 150M runs extend beyond the reference step 38,157. The matched check trims the observed series at that step. It does not assume identical checkpoints or token counts across models.
- **Pythia** uses WikiText-2 test. The five sizes have 153 post-zero steps each. Pythia's step 1 can share weights with initialization. The inclusion rule uses step > 0. No positive-step weight bytes were repeated in the earlier inventory.
- **Additional trajectories** use WikiText-2 validation with 16 fixed windows of 1,024 prediction targets per run. The checkpoints were sampled and are not every available public revision. The BOS indicator in long_checkpoint.csv identifies a sequence-start token at the beginning of the context. Reference and alternative scores use the same prediction targets. long_sensitivity.csv retains both. OpenELM is supplementary.
- **Gemstones** includes five main runs and five reduced-learning-rate controls. These have different sampling horizons. The figures and KQ_* summaries label the controls separately and omit them from balanced main-family summaries. Unstratified supplemental files with "family" in their names include both as Gemstones, except distance_by_family.csv which separates the controls.

## Main observations

Pico has the clearest joint movement of keys and queries toward 2. Hubble and OpenELM show much stronger movement for queries. In Pythia the pooled statistic can look much stronger than the individual blocks. At step 142,000 of Pythia-31M, just one of twelve Slope-MP fits is within 0.2 of 2. Confidence × k/M yields a mean of 2.002 but an average absolute error of 0.476.

The pooled tail-weighted geometric mean gives a median correlation between distance and perplexity of +0.368 for Slope-MP and +0.344 for MLE. No rule gives a positive family median in every main family, even dropping DataDecide. Treat comparisons among the 20 candidates as exploratory.

A sensitivity check is particularly important for OLMo-2-0425-1B. Step 300 had one valid Slope-MP matrix out of 32. Across all eight snapshots its tail-weighted mean α has ρ = +0.333 with perplexity. The seven later snapshots alone give +1.000. All primary tables include the first snapshot wherever its fits are usable. The 1B detail plot omits that point to show the other seven clearly.

## What counts as progress

Compute Spearman ρ and Kendall τ-b within each trajectory. A positive correlation of α with perplexity means α tends to fall as performance improves. A positive correlation of |α − 2| with perplexity means it tends to approach 2. Below 2 these questions point in opposite directions. “Near” means an absolute deviation of at most 0.2. “Stay” means the layer spends at least 80% of its valid observations in the band. These are descriptive choices. Also inspect ±0.1 and ±0.3 in the data.

For individual layers, pair MLE and Slope-MP on the same valid saves for the given block and role. Require at least five paired observations and variation. Summarize by median across blocks of that role, then median over runs in a group. For near-band fractions, average each eligible layer's share of in-band observations within a run using that estimator's available fits. For persistence, compute the share of eligible layers meeting the 80% criterion. Take the median of those run summaries. Timing comparisons use the first and last max(2, ceil(n/5)) valid saves by step. The trimmed analysis excludes the first such group. These are fractions of observed checkpoints, not fractions of tokens.

For a pooled mean, normalize over valid K and Q fits together before computing the statistic. K and Q can have unequal total weight. Compare **|Σwᵢ αᵢ − 2|** with **Σwᵢ |αᵢ − 2|** under the same arithmetic weights. The first measures the distance of the mean, the second measures the average distance of the underlying matrices. The difference is nonnegative in the order second minus first. A large difference indicates offsetting errors. Weighted distances also reflect changing weights, so a separate control freezes each matrix's normalized weight at its time average over complete checkpoints and compares the same complete saves.

## Twenty candidate rules

Let k count fitted tail eigenvalues, M and N be the smaller and larger dimensions, D the Kolmogorov–Smirnov fit distance, and c = 1/(D + 0.02). Confidence is a fit-quality heuristic. Effective rank r = exp(H) uses entropy H of pⱼ = sⱼ² / Σsᵢ². The earlier archives reconstruct H from the normalized WeightWatcher entropy and log numerical rank, retaining the native epsilon.

| Label | Calculation |
| --- | --- |
| Arithmetic | Equal weights |
| Tail k/N | k/N |
| Tail k/M | k/M |
| Root tail | √(k/N) |
| Inverse KS | 1/D |
| Regularized KS | c |
| Confidence + tail | c k/M |
| Confidence x k/N | c k/N |
| Confidence x sqrt k | c √k |
| Precision proxy | k/(α−1)², an exploratory weighting that mechanically favors smaller exponents |
| Effective rank | r |
| Relative rank | r/M |
| Root rank | √r |
| Confidence x rank | c r |
| ERWAM | Sort by decreasing r before masking invalid fits. Transfer the frozen 36-position Shakespeare weight profile to the current number of matrices by interpolating cumulative mass at equal-quantile boundaries and differencing. |
| RG geometric | exp(mean log α) |
| Shifted geometric | 1 + exp(mean log(α−1)) |
| Tail geometric | exp(weighted mean log α), weights k/N |
| Harmonic | 1 / mean(1/α) |
| Shifted harmonic | 1 + 1 / mean(1/(α−1)) |

The first 15 rows use weighted arithmetic means. The last five combine transformed values. These are candidate summaries, including multiplicative and shifted rules motivated by the RG discussion. They have not been established as RG invariants. Several rules become identical for matrices of the same shape. None of the weights were trained on these perplexities.

## Tables and checks

- **KQ_layers.csv** combines the paired layer comparison with individual-band summaries. **KQ_averages.csv** gives run medians and counts for each group, role, estimator and method. **KQ_robustness.csv** gives equal-family medians, optionally omitting AI2 DataDecide, and the range after dropping one additional family.
- **KQ_tail.csv** shows the three Spearman coefficients for each trajectory, the PPL minimum and its valid matrix statistics. With at least 30 usable checkpoints the low/high columns give central 95% sensitivity ranges from 1,024 draws of overlapping contiguous blocks with length round(√n), sampled with replacement to length n. These are stability checks on a nonstationary trajectory, not independent-replication intervals.
- **means_by_run.csv** covers 20 methods × 3 scopes × 2 estimators per run, with Spearman, Kendall, full-coverage, trimmed and AI2 duration checks. “full” here restricts to checkpoints with all role fits valid. “late” omits the first fifth, using at least two observations for that first segment.
- **weighted_distances.csv** gives the 15 pooled arithmetic rules, both distance definitions, weight concentration, complete-fit and time-fixed-weight controls. weight_shift is the median total variation distance between per-checkpoint weights and the frozen vector. **pooled_checkpoints.csv** contains the tail-weighted decomposition for each step.
- **by_layer.csv.gz** and **points.csv.gz** are the underlying trained-checkpoint fits and curves. **layer_trends.csv** uses all valid observations per estimator. **paired_layers.csv**, **paired_runs.csv** and **paired_family.csv** use joint support. The numerical-boundary check holds block support fixed and removes paired fits whose Slope-MP α lies within 10⁻⁶ of 6.5.
- **long_sensitivity.csv** resamples 16 evaluation windows 2,048 times with common draw indices across steps. It checks the sign stability of tail-weighted α. This differs from resampling training checkpoints. **long_checkpoint.csv** records targets, revisions, weight hashes and losses. **audit.json** records coverage and verification.
- All rates summarize sampled saves. Nearby checkpoints share training history, and the 20 weight choices are correlated. The strongest observed rule is exploratory. The analyses do not identify a causal effect of duration, learning rate or architecture.

## Reproduction

Use Python 3.11 or newer with the listed NumPy, pandas, SciPy and Matplotlib packages. From this directory run `bash run.sh` to build the tables, plots, PDF and offline explorer. The three compact inputs **old.csv.gz**, **pico.csv.gz** and **long.csv.gz** are included. They contain matrix measurements, not model weights. No network, API key, GPU or model download is needed for the default reproduction.

For a separate extraction audit, old.py accepts the two earlier archive ZIPs as positional arguments. pico.py reads the archived Pico inputs in PICO_DIR. long.py reads the ZIPs named in long_archives.csv. These ingestion scripts are optional. Raw model archives and expiring GitHub runner artifacts are not needed to repeat the analysis.

- [Pico source and rank weights](https://github.com/CalculatedContent/rg_optimizers/tree/02c7d2b57be8f8f0564f7600ba2a19aace931a27/data/weightwatcher_ladders/pico/averages)
- [Pythia and first DataDecide archive](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51387379404) and [remaining available DataDecide corpora](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51458107814)
- [Additional model measurements](https://github.com/CalculatedContent/rg_optimizers/tree/experiment/ww-long-ladders-20261223/experiments/ww_long) and the exact contributing Actions runs and archive hashes in long_archives.csv

