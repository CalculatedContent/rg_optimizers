# Estimating spectral α from entry randomization distance

The lookup predicts the density exponent of squared singular values. It needs the short dimension M, long dimension N and the mean WeightWatcher rand_distance across entry shuffles. Use an unmodified spectrum and uniform permutations of every matrix entry. The distance is the square root of Jensen–Shannon divergence between sorted spectral masses in natural log units. Use the same preprocessing on every input.

## Use the tables

From this folder run the following example in Python.

```python
from lookup import estimate
print(estimate(128,512,0.36,kind='mixture'))
```

Choose a construction before inspecting the answer. The mixture table assumes a Gaussian bulk and Pareto upper 20%. The pareto table assumes a dense full Pareto spectrum. The localized table assumes a signed diagonal matrix. The helper chooses the closest shape by Euclidean distance in log M and log Q, Q = N/M. It then linearly inverts each segment of the median distance curve. The output records the reference shape. Treat outside and ambiguous as abstentions for practical use. For error accounting, forced predictions return the nearest tabulated α outside support and the mean of crossing roots for ambiguous values. No no-tail detector is implied. Gaussian and Student nulls have no target α and stay outside the calibration set.

- out/forward.csv contains the reference cells including min and max across frames.
- out/inverse.csv gives the inverse grid in 0.005 distance increments. The Python helper uses unrounded distances.
- out/native_role_table.csv and out/qkv_role_table.csv contain optimizer and role specific predictions for Shakespeare. Use only in-range values. The estimator takes the median of the closest three reference distances. The corresponding reference CSVs support exact queries.
- out/native_correction.csv and out/qkv_correction.csv contain the per-layer median, the distance anchor and a role-specific coefficient. Use correction.apply(table, family, layer, distance). It clips distance to the observed range and returns alpha0 + coef times the difference from distance0. The slope pools within-layer centered data by optimizer and role with a 0.0001 ridge term. These deployment tables use all eligible seeds. Never score them on those same seeds.

## Validation

The [full benchmark](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50389136013) supplied 16,044 synthetic cases, including 14,400 labeled spectra, plus 360 native weights and 168 overlapping Q/K/V slices. This work uses [the pinned implementation](https://github.com/CalculatedContent/rg_optimizers/tree/37888c6d98df940ae44d251d0d6fbd130cbb13cd/experiments/random_distance_evaluation). The original report SHA-256 is 8d48a311f90004586bff618926e9f609f9c681928537a9e73fbdd0881502919f.

The 800 new test matrices cover 25 shapes, eight continuous exponent draws per shape and four constructions. The four share frames within each case. Full and partial tails use either midpoint quantiles or independent Pareto samples. The supplied challenge measurements already include six shuffles. For fresh generation put the pinned parent benchmark folder on PYTHONPATH, install its requirements and WeightWatcher at 8a82ea0e8c9e46c3f347499b74e16080ef19e474, then run python challenge.py on Linux with single-threaded BLAS.

To rebuild from the included challenge.csv and raw CSVs, use Python 3.12 with numpy 2.3.5, pandas 2.2.3 and matplotlib 3.10.8.

```bash
python lookup.py
python role.py
python correction.py
python figures.py
```

The repository version expects combined.csv and qkv.csv from the Actions report in raw/ and out/challenge.csv from the new draws. Create raw/ and out/ before fresh generation. The separate downloadable ZIP includes these inputs.

Read out/scores.csv for artificial and uncalibrated transfer results. The suffix strict retains only unique roots. The suffix one uses the first shuffle. The shake lookup holds out all Shakespeare layers together. The family lookup holds out each optimizer or dataset group. The seed_group lookup holds out a seed across optimizers. These empirical alternatives use seven neighbors on log2 M, log2 Q and distance divided by 0.1. Shape controls take the median for the closest shape. Real errors quantify agreement with Slope MP. Require convergence, an interior α and at least two posterior modes. Muon supplied 28 of 72 usable fits, AdamW 87 of 90 and SGDM 90 of 90.

Read out/correction_scores.csv for the matched head-to-head test. Each fold holds out a seed across both AdamW and SGDM. The role table pools depths. The stronger baseline uses each exact layer name and optimizer across the remaining seeds, with at least two valid references. The test covers 175 native matrices and 120 Q/K/V projections separately. Muon's four checkpoints share one seed and cannot support this test. The distance correction was explored after reviewing the baseline. Independent runs are needed to confirm any small gain. The 17-page full benchmark atlas and its tree-regression measurements are separate from this lookup evaluation.
