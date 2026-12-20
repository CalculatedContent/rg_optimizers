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
