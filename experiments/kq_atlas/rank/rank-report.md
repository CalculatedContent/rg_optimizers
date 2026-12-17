# I-JEPA key and query projections after filtering unresolved modes

On the same 128 spectra, Silverstein returned 117 estimates (91.4%) with filtering and 36 (28.1%) before filtering. All 36 previous estimates were exactly unchanged on this CPU. Of 90 formerly rejected spectra, 81 were recovered. Slope-MP initialization failed in all 11 remaining cases.

| I-JEPA | Before | After | Numerical deficiency | Collapse flag | Median fitted α |
|---|---:|---:|---:|---:|---:|
| 1K keys | 13/32 | 30/32 | 18 | 10 | 1.267 |
| 1K queries | 9/32 | 29/32 | 22 | 9 | 1.277 |
| 22K keys | 7/32 | 28/32 | 25 | 10 | 1.233 |
| 22K queries | 7/32 | 30/32 | 25 | 11 | 1.233 |

The two diagnostics answer different questions. Numerical deficiency means at least one eigenvalue at or below 1e-12 times the largest. Across all matrices, 827 of 163,840 modes (0.50%) were removed before Slope-MP initialization and Silverstein optimization. The conditional fit uses the resolved dimension divided by 1,280 for aspect ratio. This is an approximation for a reduced subspace. The fitted CDF applies to that subspace.

The collapse flag is a descriptive heuristic. For squared singular values normalized to unit sum p, the energy effective rank is exp(−sum p log p). The flag marks effective rank at most 128 out of 1,280 on the original spectrum. All 32 K/Q matrices in blocks 0–7 were flagged and none in blocks 24–31. Early median effective ranks were 55.8 (1K) and 52.5 (22K). The snapshots cannot establish loss of rank over training. This measurement concerns spectral energy, not singular-vector component entropy.

## Estimator comparison

Over 117 paired fits on identical filtered inputs, Silverstein moved α closer to two on 67.5% of matrices. Median α was 1.210 for Slope-MP and 1.249 for Silverstein. Only 5/117 (4.3%) for each method lay within 0.1 of two. The median Silverstein range over valid starts was 0.0013, maximum 0.1031. This measures within-run sensitivity only.

For the 84 pairs with both trace-log crossings, the median absolute ERG gap divided by original dimension was 1.88% for Slope-MP and 14.14% for Silverstein. Silverstein reduced the gap in 6.0%. Each uses its own onset and retained count. Silverstein's population-onset ERG is exploratory. Missing gaps are excluded. A successful fit does not validate the tail model.

## Reproduction

[Per-matrix results](JEPA-KQ-rank-results.csv) include SHA-256 digests of the archived ascending float64 eigenvalues. The source spectra are the I-JEPA 1K and 22K arrays in the parent results directory. See the [atlas](../README.md) for provenance. No checkpoint retraining or new SVD was performed.

Run from this directory with Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and pandas 2.2.3. Set OPENBLAS_NUM_THREADS and OMP_NUM_THREADS to 1. Install WeightWatcher from commit 236ea6d992377a4b300a8053ddaaa15387411a47 and run jepa.py then slope_rank.py and summarize.py. The baseline columns are the local 78c4d00 replay of ../fit.py on these spectra. Before regenerating, preserve the supplied CSV as the baseline reference. Blank estimates indicate failed fits. Blank gaps indicate an unavailable crossing or failed fit.
