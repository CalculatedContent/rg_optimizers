# Which Shakespeare layer fits have unusually large KS distances?

At 20,000 updates, strict-six widened 36 of 90 modified AdamW fits. All 36 increased the KS distance, D, and the descriptive quantity D√k, where k counts fitted eigenvalues. The matched controls showed the same pattern. The scales below summarize only the fits that changed; each group includes 18 matrices in five seeds. Each entry is a median of the individual fits.

| Group | Changed | D raw / strict / restored | D√k raw / strict / restored | k raw / strict | Restored D within .01 of raw |
|---|---:|---|---|---|---:|
| Modified AdamW, 20k | 36 | .095 / .143 / .134 | .312 / 1.009 / .981 | 13 / 50 | 7 |
| AdamW, 20k | 52 | .088 / .146 / .144 | .315 / 1.195 / 1.208 | 12.5 / 98.5 | 8 |
| SGDM, 20k | 39 | .087 / .122 / .118 | .325 / 1.149 / 1.129 | 15 / 103 | 9 |
| SGDM, 33k | 42 | .082 / .130 / .125 | .313 / 1.201 / 1.172 | 14 / 95 | 8 |

**A short raw tail can fit within sampling variation while a much wider fit shows curvature.** We generated an i.i.d. Pareto tail under each observed raw fit, anchored its cutoff and the empirical spectrum below it, and repeated the lower-cutoff search. None of the 36 changed modified fits had raw D above this model's 95% reference level. Across all 90 modified fits, 26 crossed that level. All 26 were unchanged by clipping. The MLP outputs in the second and third transformer blocks crossed the level in all five seeds. The largest observed D does not automatically identify the least compatible model because k and the cutoff search both affect the distribution.

**Most widened supports showed larger discrepancies than their own wider Pareto model predicted.** For this comparison we restored every eigenvalue, fixed the broader cutoff proposed by clipping, and estimated a fresh Pareto exponent. Each new simulation reran the full sequence of raw fit, strict clipping, restoration, and intact refit. We compared its final D to the observed restored D. The table also shows a different question: how often a simulated tail at the specified broader cutoff alone exceeded observed D there. Keeping the cutoff fixed removes the algorithm's opportunity to select a shorter tail.

| Group, changed fits only | Observed restored D above 95% reference, full selection repeated | Observed D above 95% reference, broader cutoff fixed |
|---|---:|---:|
| Modified AdamW, 20k | 29/36 | 17/36 |
| AdamW, 20k | 49/52 | 43/52 |
| SGDM, 20k | 38/39 | 25/39 |
| SGDM, 33k | 41/42 | 26/42 |

**Individual layers distinguish two interpretations.** In the first MLP input, modified AdamW's wider, restored fit gave D√k of 1.57–1.74 across the five seeds. Even at the fixed broader cutoff, only 0.01–0.03% of simulated Pareto tails had D at least that large. For the positional embedding in seed 1344, restoration widened the fit from 8 to 48 values while D increased from .1190 to .1222. At the broader cutoff, 14.20% of simulated tails reached that D. Repeating the selector gave 0.38% because that procedure often chose a shorter support. The first MLP input supplies clear evidence against one Pareto slope on the broader support under these assumptions. The positional embedding can support two substantially different ranges with similar absolute D. Neither observation establishes which physical modes a model should treat as extraneous. The comparisons describe layer diagnostics; they do not select the best training checkpoint.

## How the reference distributions work

1. For each archived matrix we used exactly the eligible eigenvalues above WeightWatcher's threshold of 1e−5. The raw fit selects the lower cutoff that minimizes the package's KS distance. The strict-six algorithm tries removing two through six upper eigenvalues and reselects the cutoff after each removal. Its acceptance rule seeks a drop of more than one in α. The underlying weight matrix remains the same.
2. The restored fit returns the removed eigenvalues to the spectrum, keeps the proposed lower cutoff and refits α. Its sample size is therefore the clipped k plus the number removed. Its D cannot beat raw D on this spectrum, since the raw fit already minimized D across all intact cutoffs. The size of the difference describes competitiveness. A narrower D to three decimals can hide very different fitted tail counts.
3. At a fitted threshold u, we held the lower observations, the count k, and the boundary observation u fixed. We drew the remaining k−1 observations independently from the continuous Pareto with the estimated α and support [u, infinity). Conditioning on the minimum gives the corresponding order-statistic simulation. The fixed empirical body prevents a resampled lower bulk from obscuring the specific cutoff comparison. This is a **conditional** bootstrap; it measures variability under each proposed tail given the observed body. It does not resample the network, estimate seed uncertainty, or reproduce eigenvalue correlations.
4. Each hypothetical spectrum went through the full raw/strict/restored pipeline. We recorded Monte Carlo upper-tail fractions as (1 + count of simulated values at least as large)/(1 + 9,999). These are model-conditional reference fractions. Neither D√k nor the usual one-sample KS critical value accounts for fitted α, cutoff selection or correlated eigenvalues. The 5% summaries describe this dataset with no multiple-comparison adjustment. The fitted models and changed-fit subsets come from the same spectra. A high fraction leaves room for low power on short tails. A small fraction does not isolate removable upper modes from a curved or spliced spectrum.
5. Raw-null and intact-null samples coincide when they use identical support. Across four groups of 90 fits the calculation used 529 distinct models and 5,289,471 simulated spectra. The accelerated implementation matched the archived raw and strict values in all 360 observations. A separate check compared 144 observed or simulated statistics vectors against the original WeightWatcher 0.7.7 code. It matched raw, strict and restored D, descriptive D√k, α drop, k, number removed, and D at a fixed cutoff (relative tolerance 1e−8, absolute tolerance 1e−9).

## Reproduce

The [archived trajectory inputs](https://github.com/CalculatedContent/rg_optimizers/tree/b41c5ecddc4f7456e1e9f260bb5c215812d61161/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories) contain spectra.zip and layer_fits.csv. Use Python 3.12, NumPy and pandas with a C99 compiler. From this directory run:

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python ks_bootstrap.py --source /path/to/trajectories
```

The separate package-level check requires WeightWatcher 0.7.7 and the [strict-six adapter](https://github.com/CalculatedContent/rg_optimizers/blob/5c1a6de32c8850a0dfbc255ecfeb9a540816c852/experiments/relative_tail_paper/shakespeare_clip_xmax6/trajectories/single_checkpoint/adapter.py).

```sh
python validate.py --source /path/to/trajectories --adapter-dir /path/to/adapter_directory
```

The calculation took 77.4 seconds with four workers. `fit_ks.csv` holds one row per matrix, seed and checkpoint. Each prefix names the generating model; each suffix `_mc` gives the reference fraction for its named statistic, while `_median` gives the median simulated value. The `*_fixed_D_mc` column holds the generating cutoff fixed. The other `*_mc` columns repeat selection. `group_ks.csv` separates all, changed and unchanged fits. `layer_ks.csv` groups by matrix name. `run.json` gives the random seed, input hashes and runtime.
