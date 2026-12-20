# Amazon Ergo-1.0 BF16 attention weights in WeightWatcher

The [CPU run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50672068404) analyzed all 128 key and query projections in Amazon Ergo. Both estimators passed the paired comparison screen for 125 matrices.

[Power-law exponents by block](results/Amazon_Ergo.pdf) · [Query 9 cutoff example](results/Query_9.pdf) · [All 128 records](results/fits.csv) · [Group statistics](results/summary.csv)

The square queries and rectangular keys give different answers. The mean Slope MP query exponent rounds to 2.045 in both local and global attention. Slope MP comes closer to 2 on 63 of 64 queries. The mean key exponent remains much higher at 3.942.

The query result is consistent with the HTSR target for well-trained layers. It offers no direct evidence of overlap recovery in these queries. Slope MP places the onset at or above its fitted bulk edge on all 64 queries, and inside the bulk on 32 of the 61 paired keys.

The estimators select very different spectral ranges. Across queries the median count above the Slope MP threshold is 2,448.5 of 8,192 eigenvalues, compared with 88 for WWFit. WWFit sets the common cutoff on all 64 queries and has lower log–log RMSE, KS and Anderson–Darling discrepancy on those upper observations in every case. The cutoff comes from the same data, so this comparison favors the range WWFit chose. Query 9 illustrates the difference between the two ranges.

## Power-law exponents

The columns show the arithmetic mean and sample standard deviation across matched matrices. The last two columns count estimates in the inclusive interval [1.8, 2.2].

| Projection | Attention | Paired | WWFit (MLE) | Slope MP | WWFit near 2 | Slope MP near 2 |
|---|---|---:|---:|---:|---:|---:|
| K | All | 61/64 | 4.253 ± 0.654 | 3.942 ± 0.775 | 0 | 0 |
| K | Local | 48/48 | 4.209 ± 0.515 | 3.846 ± 0.676 | 0 | 0 |
| K | Global | 13/16 | 4.413 ± 1.030 | 4.294 ± 1.019 | 0 | 0 |
| Q | All | 64/64 | 3.497 ± 0.458 | 2.045 ± 0.177 | 0 | 45 |
| Q | Local | 48/48 | 3.513 ± 0.326 | 2.045 ± 0.190 | 0 | 32 |
| Q | Global | 16/16 | 3.450 ± 0.739 | 2.045 ± 0.133 | 0 | 13 |

## How much of the spectrum enters each estimate?

WWFit k counts eigenvalues at or above its cutoff. Slope MP h counts eigenvalues above or at its estimated bulk-free threshold. Both columns give the median across paired blocks. The overlap column counts fits where the Pareto onset fell inside the fitted MP bulk.

| Projection | Attention | WWFit k | Slope MP h | Overlap | Slope MP closer to 2 |
|---|---|---:|---:|---:|---:|
| K | All | 79 | 179 | 32/61 | 53/61 |
| K | Local | 76 | 185 | 25/48 | 45/48 |
| K | Global | 99 | 161 | 7/13 | 8/13 |
| Q | All | 88 | 2448.5 | 0/64 | 63/64 |
| Q | Local | 76.5 | 2399.5 | 0/48 | 47/48 |
| Q | Global | 125 | 2502 | 0/16 | 16/16 |

## Common upper tail

The last three columns count how often Slope MP had the lower discrepancy over the same upper eigenvalues. This check evaluates the upper tail only. WWFit chooses a cutoff using a KS criterion, and Slope MP fits a mixture over the spectrum, so the comparison cannot identify the true exponent.

| Projection | Attention | Scored | Slope MP lower log–log RMSE | Lower KS | Lower AD |
|---|---|---:|---:|---:|---:|
| K | All | 61 | 41 | 3 | 2 |
| K | Local | 48 | 32 | 1 | 1 |
| K | Global | 13 | 9 | 2 | 1 |
| Q | All | 64 | 0 | 0 | 0 |
| Q | Local | 48 | 0 | 0 | 0 |
| Q | Global | 16 | 0 | 0 | 0 |

## Coverage

* K exclusions by block — 35 (Solver did not converge), 43 (Solver did not converge), 47 (Solver did not converge).
* All 64 Q matrices qualify.

## Scope and checkpoint

[Amazon-FMR/Ergo-bf16](https://huggingface.co/Amazon-FMR/Ergo-bf16/tree/173c7520f36aca27fd694aeb5835c42b1a182827) is a 64-block mixture-of-experts transformer. This study covers its 64 key and 64 query matrices. It excludes values, output projections, embeddings, experts and the language-model head. We measured the stored weights before the model applies QK normalization. We did not run inference or train the model.

The [Ergo implementation](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/ergo/modeling_ergo.py#L212-L239) splits the attention projection into 64 query heads, eight key heads and eight value heads. Each head has 128 coordinates. We obtained the checkpoint index and each shard's safetensors header at the pinned revision. HTTP byte ranges allow the experiment to read only the original fused BF16 tensors. We checked the response bounds, total bytes, dtype, shape and a second 128-byte range across each Q/K boundary. Block manifests record the offsets and SHA-256 digests of the retrieved data. These are per-tensor digests, without a full-shard download.

[analyze_ergo.py](analyze_ergo.py) splits the 10,240 × 8,192 tensor into contiguous Q, K and V rows without changing any entries. It writes each triplet to a temporary safetensors file in its original precision. It resolves module IDs with `describe()` and selects K and Q through the [WeightWatcher 0.9.3 public API](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474).

```python
selected = [ids["K"], ids["Q"]]
mle = watcher.analyze(layers=selected.copy(), pl_package="ww", plot=False)
slope = watcher.analyze(layers=selected.copy(), pl_package="sharp_mp", plot=False)
```

The layer IDs are specific to each temporary triplet. The public `get_ESD(layer=...)` method supplies the squared singular values for diagnostics. Only derived spectra, results and provenance are archived here. Each block uses one independent CPU process. The [workflow](../../.github/workflows/ww-ergo.yml) ran four blocks per job across 16 jobs.

## Reading the comparison

[Global attention](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/ergo/configuration_ergo.py#L118-L123) occurs at zero-based blocks 3, 7, …, 63. The other 48 blocks use local attention. Keys are 1,024 × 8,192 and queries are 8,192 × 8,192. We keep their results separate because the aspect ratios differ.

The WWFit power-law exponent uses the default single cutoff. For Slope MP, t is the fitted onset and k is the posterior tail count. We derive the estimated MP edge a₊ = μ(1 + √q)² from the fitted scale and aspect ratio. We count h eigenvalues at or above u = max(t, a₊). We declare fitted overlap when t < a₊. This flag describes the fitted model and does not establish a true overlap.

Both estimates must succeed, with Slope MP k ≥ 1 and h ≥ 10, for a matrix to enter the paired analysis. The layer file keeps all attempted fits. Missing exponents denote failed fits. We use an unweighted arithmetic mean and the sample standard deviation across the same eligible matrices. The standard deviation describes variation across blocks. It is not a confidence interval.

For each common-tail check we condition both Pareto exponents at the larger of the WWFit cutoff and u. If at least ten values remain, [diagnostics.py](diagnostics.py) evaluates the same observations with both exponents. The reported measures are the Kolmogorov–Smirnov distance, Anderson–Darling statistic and log-survival RMSE at midpoint ranks. Lower values indicate closer agreement on that subset. These are descriptive in-sample comparisons. The true exponents are unknown, so proximity to the HTSR prediction α = 2 alone cannot determine estimator accuracy.

## Reproduce from the saved results

In this directory with NumPy, pandas and Matplotlib installed, run the following commands.

```sh
python report.py
python verify.py
python figure.py
python detail.py
python render_readme.py
```

The [layer file](results/fits.csv) includes per-matrix eligibility, thresholds, tail counts, fit diagnostics and source hashes. The [summary](results/summary.csv) separates local, global and all blocks. The [raw directory](raw) contains per-block WeightWatcher output, the original file map and the saved eigenvalues. To repeat the checkpoint analysis, use the workflow environment and command sequence, then collect the artifact directories under `raw/` before running the reporting scripts.
