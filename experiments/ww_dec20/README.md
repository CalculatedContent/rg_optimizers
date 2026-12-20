# WeightWatcher on five December 2026 language models

This survey compares WWFit (Pareto MLE with cutoff selection) and Slope MP (joint minimum-distance fit) on 537 text attention matrices. Each row in [fits.csv](results/fits.csv) identifies one matrix. The [paired summaries](results/summary.csv) give mean α, sample SD, median, threshold counts and fit diagnostics by projection. The [plot book](results/WeightWatcher_Five_Models.pdf) shows every block, with the paired comparisons on page 7.

## Selection

We looked for recent public releases through Dec 20, 2026 with at least 20B total parameters, publicly downloadable first-party BF16 weights and permissive weight licenses. We took one checkpoint per family, ranked by announcement date and, where available, time. We excluded community conversions, gated releases and previews without public weights. This is a sample of recent releases we could verify. The screen concerns weights and does not require publication of training data.

| Release | Checkpoint | Weight license | Projections |
|---|---|---|---|
| [Dec 18](https://www.primeintellect.ai/blog/intellect-4) | [INTELLECT-4 284B](https://huggingface.co/PrimeIntellect/INTELLECT-4-BF16) | MIT | 43 each of shared KV, query A and query B |
| [Dec 18](https://research.meta.ai/blog/muse-glimmer-1-5) | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) | Apache 2.0 | 52 keys and 52 queries |
| [Dec 18](https://research.nvidia.com/labs/nemotron/projects/) | [Nemotron-Labs Cascade-3 30B](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) | OpenMDW 1.1 | 6 keys and 6 queries in the 6 attention blocks |
| [Dec 17](https://www.gr.inc/releases/relic) | [Relic-Y2K-20B-Chat](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat) | Apache 2.0 | 50 keys and 50 queries |
| [Dec 17](https://maincode.com/research/matilda-quokka) | [Matilda Quokka 1 40B](https://huggingface.co/Maincode/Matilda-Quokka-1-40B) | Apache 2.0 | 24 full and 72 linear attention blocks, two matrices each |

The [release chronology](https://evalmap.ai/releases/) gives the announcement times on Dec 17. The BF16 variant of INTELLECT-4 uses the family release date. Model sizes refer to total published parameters. The analysis covers attention projections in the text backbone. It excludes vision encoders, feed-forward weights, value-only and output projections, and separate memory or indexing modules.

## What was measured

The [20-job CPU run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50685564126) used [WeightWatcher 0.9.3 from source](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474) and the checkpoint revisions and tensor names in [plan.json](plan.json). Each job read the requested BF16 byte ranges from the original checkpoint shards. It checked names, dtypes, shapes, offsets and byte counts. The archive includes hashes of sources and extracted slices. No publisher model code was executed.

For Quokka we removed the per-head gate from full queries and took contiguous Q and K slices from each linear QKV tensor. The [Qwen3.5 attention layout](https://github.com/huggingface/transformers/blob/810061e9e7a4f93ba6278e33b05e996a84d1a4e8/src/transformers/models/qwen3_5/modeling_qwen3_5.py) specifies these arrangements. Quokka has a relay after block 43. We report the full and linear groups separately. For INTELLECT-4, a shared KV and the two query factors have different roles. They remain separate throughout.

Each block went into a temporary safetensors directory. The runner resolved local layer IDs by name with `watcher.describe()` and made two public API calls per matrix.

```python
watcher = ww.WeightWatcher(model=tmp)
desc = watcher.describe()
layer = int(desc.loc[desc.name == label, "layer_id"].item())
baseline = watcher.analyze(layers=[layer], pl_package="ww", plot=False)
slope = watcher.analyze(layers=[layer], pl_package="sharp_mp", plot=False)
spectrum = watcher.get_ESD(layer=layer)
```

## How to read the comparisons

Each pair uses both estimators on the same matrix. We require a successful WWFit, a converged Slope MP fit with at least one posterior tail member and at least 10 eigenvalues at or above the fitted bulk-free threshold u. For Slope MP the reported onset t is xmin, the upper edge is μ(1 + √q)², and u is the larger of t and the edge. Overlap means t is below the edge. A fitted overlap may contain zero observations. The overlap_count column gives the actual count in the interval from t inclusive to the edge exclusive.

Averages give each eligible matrix equal weight within its role. Keys and queries can have different coverage. Error bars report variation across blocks. Entries hitting the Slope MP parameter bound remain in the averages and are flagged. For INTELLECT-4, 22 of 28 paired query B estimates reach the upper limit of 6.5. The mean for this projection is sensitive to the limit. Every matrix in this survey is rectangular, so the results do not test a prediction specific to square projections.

For each successful pair of fits we compare fixed exponents above the larger of WWFit xmin and Slope MP u. Both use the same conditional Pareto survival (x/c)^(1-α). With at least 10 common observations, we report KS distance, Anderson–Darling discrepancy and log-survival RMSE on midpoint ranks. The summary applies the paired screen first. The common cutoff often comes from WWFit. Both fits and all comparisons reuse the data. These discrepancies describe agreement over a common range. They cannot establish ground-truth accuracy or validate a power law. Closeness to α = 2 is a separate theoretical comparison.

[Overlap comparisons](results/contrast.csv) split eligible pairs by fitted overlap, within model and pooled over matrices. Because Slope MP assigns that label on the same observations, the split is exploratory. The pooled counts give models with more eligible projections more weight. The paired screen also uses Slope MP diagnostics, so the paired summaries apply only to the retained set.

For example, Slope MP brings 48 of 52 Glimmer query estimates closer to 2, yet reduces the common log-survival error on just 3 of 52. WWFit supplies the higher cutoff in all 52 comparisons. It was optimized on that range. For Glimmer keys, Slope MP reduces the common error on 29 of 48 pairs. Inspect the paired counts before comparing these figures.

## Reproduce the analysis

Run these commands from this directory with Python 3.12, NumPy, pandas and Matplotlib. The exact worker environment is in [packages.txt](archive/packages.txt). The compressed archives contain per-block spectra, native CSV results, layer descriptions and provenance. The extraction command verifies each archive by SHA-256. It never downloads model weights.

```sh
python archive.py --extract
python report.py
python verify.py
python contrast.py
python figures.py
```

For a fresh run, follow [the workflow](../../.github/workflows/ww-dec20-five.yml) at [the experiment commit](https://github.com/CalculatedContent/rg_optimizers/commit/776eb736715ee5e8fcfa844e283539cf3d72476d). Merge the job output directories into an empty raw directory. Use `python archive.py --pack` to regenerate and verify the archive. The independent verification checks the aggregate CSV against the original public API outputs, compares each published α as a binary64 float, recomputes the paired screen and common RMSE from spectra and checks all summary means and sample SDs.
