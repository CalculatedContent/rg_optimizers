# WeightWatcher on 30 pretrained checkpoints

[All 30 checkpoints](figures/WeightWatcher_30_Checkpoints.png) · [Qwen and Kimi](figures/Qwen_Kimi.png) · [Layer plots](figures/Alpha_30_Checkpoints.pdf) · [Means, sample SDs and coverage](figures/WeightWatcher_30_Checkpoints.csv)

This comparison uses [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/8a82ea0e8c9e46c3f347499b74e16080ef19e474) to fit WWFit (Pareto maximum likelihood with cutoff selection) and Slope MP (joint MP and Pareto minimum distance) to identical spectra. We extended the [original 17-checkpoint study](ORIGINAL_17.md) with 13 checkpoints. The original measurements remain unchanged.

![Paired key, query and all-matrix means](figures/WeightWatcher_30_Checkpoints.png)

## What changes with scale and attention type?

Both estimators qualified on 51,504 of 70,878 matrices, including 2,099 of 2,197 standalone key and query projections. The averages give each eligible matrix in the displayed group equal weight.

* Slope MP fell closer to the theoretical reference α = 2 on 1,724 of 2,099 K/Q matrices (82.1%). This includes 950 of the 1,169 newly eligible K/Q matrices (81.3%). The corresponding fractions within [1.8, 2.2] across all K/Q were 222/2,099 for Slope MP and 114/2,099 for WWFit.
* Slope MP was closer to 2 on 70 of 71 displayed K/Q group means. For Qwen3.5 9B DeltaNet keys, WWFit averaged 3.151 and Slope MP 3.219 across 18 eligible blocks. The full-attention queries averaged 3.188 and 2.158 across all eight blocks.
* WWFit had lower in-sample log–log RMSE on the common upper tail for 1,851 of 2,098 scorable K/Q pairs. Slope MP had lower error on 247. The common cutoff is the larger of the two thresholds, with at least ten observations required. The fitted exponents remain fixed. One paired projection had too few observations above the common cutoff.
* The mean across eligible matrices was lower for Slope MP in every checkpoint. Expert weights dominate the large mixture-of-experts models. Slope MP landed within 0.00001 of its 6.5 upper bound on 11,699 eligible matrices, including seven K/Q projections. The plots retain these fits.
* The trained spectra have unknown exponents. Agreement with a proposed HTSR reference and descriptive fit on a shared tail address different questions. Neither establishes recovery of the true exponent. The checkpoints are a selected sample and related releases share training history.

![Qwen and Kimi attention types](figures/Qwen_Kimi.png)

## Reading the hybrid checkpoints

* Qwen3.5 and Qwen4 use a packed Q and output gate in the full or sparse attention layers. We separate the two within each head. DeltaNet weights split into contiguous query, key and value projections. The left panels use the main text decoder and separate these layer types. Vision, multi-token prediction auxiliaries, indexer and output gate weights remain outside K/Q. The all-matrix panel includes eligible auxiliary matrices.
* Kimi Linear uses Kimi Delta Attention (KDA) in 20 blocks and multi-head latent attention (MLA) in seven. The MLA queries and compressed KV factors have separate summaries. Moonlight and Kimi MLA have no standalone K estimate.
* The unit of analysis is a stored 2D weight or an unpacked projection. Qwen4 routed experts are unpacked by expert and projection, including separate gate and up matrices. Its partitioned n-gram embedding tables count as stored. The aggregate includes the 2D weights in the checkpoint and these logical projections. Normalization vectors and convolution kernels are outside this scope.
* V-JEPA 2 encoders and predictors have separate K/Q summaries. The all-matrix panel pools both components per checkpoint. Each layer page reports mean ± sample SD across eligible blocks. SD describes layer variation.

## Data and checks

| Batch | Checkpoints | Weight files | Matrices | Paired | Eligible K/Q | Results |
|---|---:|---:|---:|---:|---:|---|
| [Original](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50639345725) | 17 | 58 | 8,546 | 6,275 | 930 / 955 | [Archive](results/) |
| [Scale](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50660375158) | 8 | 137 | 8,014 | 5,670 | 816 / 851 | [Archive](scale_results/) |
| [Qwen and Kimi](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50662808911) | 5 | 73 | 54,318 | 39,559 | 353 / 391 | [Archive](hybrid_results/) |

Each archive includes the immutable model manifest, pinned WeightWatcher source and environment, coverage, per-matrix fits, and squared singular values. See [the original description](ORIGINAL_17.md) for the file schema. Paired fits require finite estimates, Slope MP convergence, at least one posterior tail assignment and at least ten values above its bulk-free threshold. The audit recomputes spectrum hashes, numerical ranks, ordinary MLE scores for eligible untied thresholds, Slope MP thresholds, and eligibility. The two additional checks verify the projection counts and block indices. The hybrid check also verifies the dimensions.

## Reproduce the graphics

From this directory with NumPy, pandas, Matplotlib and PyMuPDF installed, run the following commands.

```sh
python audit.py results
python audit.py scale_results
python scale_check.py scale_results
python audit.py hybrid_results
python check_hybrid.py hybrid_results
python build_report.py figures
```

The original jobs used the [17-checkpoint workflow](../../.github/workflows/ww17-spectra.yml), the [scale workflow](../../.github/workflows/ww25-scale.yml) and the [hybrid workflow](../../.github/workflows/ww30-hybrid.yml). The exact model commits are in revisions.json. To plan individual batches use `python plan.py lock scale` or `python plan.py lock hybrid`. These commands access model metadata. Rebuilding the graphics uses only the archived results.
