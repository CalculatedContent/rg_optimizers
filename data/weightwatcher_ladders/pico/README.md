# Pico key and query spectra

[39 analysis jobs](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51480208062) measured 382 weight snapshots. Each has 12 blocks, two projections and two estimators.
![Matched endpoint](matched.png)

[Per-block estimates](matched.csv) at the last shared step (125,000). Tiny has one additional checkpoint.


![Slope-MP](slope_mp.png)

![MLE](mle.png)

|Model|Estimator|Projection|Valid fits / attempts|Median final α|Blocks trending closer to 2 / measurable|
|---|---|---|---:|---:|---:|
|[medium](./medium_mle.png)|mle|K|1524 / 1524|3.289|5 / 12|
|[medium](./medium_mle.png)|mle|Q|1524 / 1524|2.601|7 / 12|
|[medium](./medium_slope_mp.png)|slope_mp|K|1507 / 1524|2.773|7 / 12|
|[medium](./medium_slope_mp.png)|slope_mp|Q|1507 / 1524|2.110|9 / 12|
|[small](./small_mle.png)|mle|K|1524 / 1524|2.988|7 / 12|
|[small](./small_mle.png)|mle|Q|1524 / 1524|2.473|9 / 12|
|[small](./small_slope_mp.png)|slope_mp|K|1509 / 1524|2.395|9 / 12|
|[small](./small_slope_mp.png)|slope_mp|Q|1507 / 1524|1.977|9 / 12|
|[tiny](./tiny_mle.png)|mle|K|1536 / 1536|2.267|10 / 12|
|[tiny](./tiny_mle.png)|mle|Q|1536 / 1536|2.004|10 / 12|
|[tiny](./tiny_slope_mp.png)|slope_mp|K|1514 / 1536|2.248|9 / 12|
|[tiny](./tiny_slope_mp.png)|slope_mp|Q|1511 / 1536|1.885|6 / 12|

## Reading the results

Each row links to twelve block plots. Blue shows keys and orange shows queries. Each fit uses the full native matrix, with four KV heads and twelve query heads. The smaller K sample size can affect fit quality. No tail weighting is applied.

The trend counts use negative Spearman correlation between step and |α − 2| after initialization. Each model contributes its own full time range. These counts describe direction only. Endpoint medians use valid layers at the last step. Coverage includes both saves at step 50,000. The later training-branch save defines the main series and the alternate is marked with a cross. Invalid fits stay missing in plots and summaries.

## Files

- [trends.csv](trends.csv) has one row per block, role, model and estimator. Early and late windows each span 10,000 steps.
- [checkpoints.csv](checkpoints.csv) records immutable revisions, weight SHA-256 and available author Paloma scores. Scores are step-level metadata and cannot distinguish alternate saves.
- [layers.csv.gz](layers.csv.gz) contains individual measurements and fit flags. Use alpha_valid for analysis.
- [native.jsonl.gz](native.jsonl.gz) contains paired native WeightWatcher metrics including traps, ERG and fit diagnostics.
- [plan.json](plan.json) maps each checkpoint to its source. Identical files at the same step are recorded as aliases. The runners download only safetensors weights and metadata. Raw weights are temporary.

WeightWatcher 0.9.4 at 8fcfe6d1b358b790921ea4e2d8050686bf1963d6 uses the paired protocol from the DataDecide and Pythia ladder. See [analysis code](../../../experiments/ww_pico).
