# Can Joint Anderson–Darling select cutoffs outside Silverstein?

Joint AD needs a fitted CDF and a scoring region with positive modeled probability. Slope-MP supplies an entire mixture CDF. A Pareto MLE supplies a CDF only above its proposed cutoff. **A candidate MLE cannot predict the lower spectrum.** Its AD terms must either stay within that support or introduce a separate bulk model.

## Results

**Joint AD can help MLE select a cutoff when the bulk overlaps the tail.** It also tends to include extra bulk modes. On 96 paired additive controls, Joint AD at 10%, 20%, 30% reduced mean absolute cutoff error by 16.31 percentage points relative to the unrestricted native fit. The paired 95% interval spans 7.77 to 25.25 points of improvement. A fairer comparison holds the minimum of 10 strict exceedances fixed and scores both methods on the same support. Against that two-sided KS control, the improvement fell to 7.76 points, with a 95% interval from −0.24 to +15.71. The absolute rank error increased by 4.52 modes [1.90, 7.07] and the top-ten held-out KS increased by 0.0187 [0.0019, 0.0356] on 95 supported pairs. A lower onset error can coexist with poorer extrapolation.

![Cutoff error by design, with different axes for MLE and Slope-MP](out/cutoffs.png)

**The native Slope-MP fit was more reliable than the joint rescoring variants on this mixture.** Six-window rescoring had mean absolute onset error of 133.51% and median error of 27.15%. In the sparse design its median was 200.25%. The mixture can fit the very largest ranks by placing the onset much too high. The KS grid reduced mean error by only 0.60 points compared with native Slope-MP [−2.76, 3.92]. The native optimizer and the KS grid both put 75 of 96 cutoffs within 25% of truth.

| Selector | Mean cutoff error | Median cutoff error | Within 25% | Mean absolute α error | Mean absolute rank error |
|---|---:|---:|---:|---:|---:|
| MLE native | 50.04% | 33.16% | 42/96 | 1.277 | 17.80 |
| MLE two-sided KS | 41.49% | 27.22% | 44/96 | 1.071 | 20.08 |
| MLE AD per observation | 44.91% | 37.37% | 38/96 | 1.171 | 17.16 |
| MLE Joint 10/20/30% | 33.73% | 17.54% | 53/96 | 0.989 | 24.60 |
| MLE six windows | 40.46% | 23.57% | 49/96 | 1.016 | 28.52 |
| MLE four windows | 36.81% | 18.28% | 60/96 | 1.027 | 27.69 |
| Slope-MP native | 17.94% | 7.57% | 75/96 | 0.491 | 5.46 |
| Fixed bulk KS | 17.34% | 7.34% | 75/96 | 0.379 | 5.46 |
| Fixed bulk AD | 41.17% | 7.57% | 74/96 | 0.453 | 5.47 |
| Fixed bulk Joint 10/20/30% | 73.71% | 15.86% | 57/96 | 0.641 | 5.49 |
| Fixed bulk six windows | 133.51% | 27.15% | 46/96 | 0.807 | 5.44 |
| Fixed bulk four windows | 128.82% | 20.88% | 54/96 | 0.732 | 5.50 |

**Real matrices reveal sensitivity.** All 16 selectors returned scores on the 1,617 spectra with at least 20 modes. Native Slope-MP reported convergence on 1,585 of those spectra, including 508 of 524 K/Q spectra. We include returned estimates and flag convergence. Six-window rescoring moved the cutoff by at least a factor of two relative to each native baseline for 484 MLE fits (29.9%) and 156 Slope-MP fits (9.6%). The median over all 524 K/Q estimates was 2.789 for native MLE and 1.963 for native Slope-MP. Only 24 (4.6%) and 133 (25.4%), respectively, were within 0.1 of two. The median alone hides the spread. Rescoring on a discrete grid that includes two also changes the chance of landing there. These matrix-level observations share checkpoints and training runs.

## What each rule estimates

We load the 1,768 archived spectra and 128 paired controls from the [parent experiment](../). Each baseline uses the pinned WeightWatcher 0.9.3 implementation. All estimates here apply the numerical threshold of the native Slope-MP fit, retaining values strictly above 10⁻¹² times the maximum eigenvalue. The parent Silverstein grid retained the complete input. See the `without_near_zero` subset for comparisons unaffected by this convention. A numerical threshold alone gives no evidence of structural rank deficiency.

* **MLE_native** calls WWFit, with its inclusive power-law likelihood and left empirical KS selector. For a candidate threshold u and h strict exceedances, the standard WWFit estimate is α = 1 + (h+1)/Σ log(x/u). The numerator counts u. Its native KS includes u. The ten-mode classifiers run only the small-sample WWFit baseline and stay separate. For 51 of these 151 spectra, WWFit first restricted its data using its small-sample penalized score, then selected the KS minimizer without restoring observations. We retain its reported α and u, count all original modes at or above u as rank, and preserve the internal count as `ww_data_len`.
* **MLE rescoring** keeps all candidate WWFit exponents and searches every observed u with h ≥ 10. Score the h strict exceedances only. The fitted CDF at u equals zero so it cannot enter the AD logarithm. KS here uses the two-sided empirical jump distance. AD denotes the AD statistic divided by h. ADraw uses the ordinary statistic. The joint scores use windows defined relative to h so their physical support can vary with u. As a sensitivity check, fixed adds equal conditional scores for the largest 2, 4, 8 observations, all supported at every eligible threshold. No MLE score assigns a probability below its cutoff.
* **Slope_native** calls fit_sharp_mp with the original two starts. Its objective includes survival slopes, CDF error and upper log survival. **Slope rescoring** keeps its estimated effective aspect ratio q and bulk mean μ fixed. This gives a tractable test of whether changing the tail parameters helps. The sample CDF is (1−π)F_MP + πF_Pareto. Each candidate crosses an exponent from [the reduced grid](../panel.py) plus the native fit, a mixture fraction π, and a Pareto onset. Fractions include 1/128, 1/64, 1/32, 1/16, 1/8, 1/4, 3/8, 1/2, 5/8, 3/4, 7/8, 0.9 and the native fraction. Onsets include the complementary sample quantiles for the first eleven fractions and 0.8, 1 and 1.25 times the native onset within WW bounds. Up to 2,184 candidates compete per matrix, including the native solution. These profiles inherit bulk errors and change the loss. They do not refit all five Slope-MP parameters. The rank for truncation counts consecutive top modes with Pareto posterior ≥ 1/2. The separate `posterior` column counts all modes satisfying that criterion. Neither necessarily equals h.
* **Silverstein** estimates a population onset transformed by the sampling process. Direct onset comparisons here use only the additive controls, where the assigned Pareto onset is defined in observed eigenvalue units. The covariance controls let us compare α, rank proxies and prediction. Any onset difference for those controls is a scale discrepancy between distinct estimands.

## Losses and checks

For a sample of n supported observations, the full score is AD/n. Each joint score adds the mean of AD/r over conditional windows containing the largest r observations. Each window uses the model CDF conditioned on exceeding the observation immediately below that window. We round to the nearest rank, retain at least two observations, deduplicate coincident windows, clip CDF logarithms at 10⁻¹² and reject conditional probabilities with survival at the conditioning threshold ≤ 10⁻¹².

| Rule | Windows |
|---|---|
| joint | 10%, 20%, 30% of n |
| dyadic | 1/64 through 1/2 of n, doubling each step |
| drop2 | 1/16, 1/8, 1/4, 1/2 of n |
| weighted | Same as dyadic, weights proportional to r |
| fixed | MLE only, 2, 4, 8 observations |

For MLE, n here equals h. For the mixture it is the entire numerically retained spectrum. The nested windows reuse extreme observations and do not implement disjoint log-eigenvalue bands. Uniform weights per scale need not balance statistical leverage.

The 96 additional controls reproduce the independent MP bulk and Pareto eigenvalues in [the earlier study](../../ad_compare/). There are 32 pairs per design. A square Gaussian Wishart block of size 128−k and unit scale supplies the bulk. We append k Pareto eigenvalues with known α and lower endpoint t. The designs (α, k, t) are (2.5, 32, 6), (2, 16, 1.2) and (2, 6, 1.2). The sparse design has fewer generating tail modes than the MLE rescore minimum. Overlap means that cutoffs and tail membership counts need not coincide. Each paired test sample uses the next independent draw after the training sample. The 128 additional covariance pairs comprise 96 Pareto pairs and 32 no-Pareto controls. These fitting procedures always posit a tail when supported. A fitted exponent on a null matrix gives no evidence for a tail.

See [controls](out/recovery.csv), [paired differences](out/paired.csv), [trained spectra](out/real.csv) and [sensitivity counts](out/changes.csv). Confidence intervals use 10,000 bootstrap resamples of whole simulation pairs within design. No inference across training seeds follows from these intervals. Within 25% of the known onset, α within 0.25 and rank within 4 define descriptive recovery tolerances. The test KS and AD evaluate each fit on its own model support. For cross-model comparisons use only matched pairs with supported `test_top10_KS`, conditional on the 11th largest test eigenvalue. Inspect coverage because some fitted cutoffs exceed that point.

Rows in [out/](out/) are grouped by method in gzip CSVs. The key is `label,method`. Use `suite=real` for trained spectra. A status of ok records a computable estimate. Check `bulk_converged`, `alpha_bound`, grid edges, and short ranks before interpreting one. MLE `rank_edge` flags a full spectrum or at most 11 retained modes. The `near2_count` field reports |α−2| ≤ 0.1. We applied no proximity penalty.

## Replay

From the grid directory, prepare both input JSON files as in the parent study. Add WW_powerlaw.py and constants.py from the same pinned WeightWatcher package to the minimal import folder. Use Python 3.12 and g++.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 powerlaw==2.0.0
export PYTHONPATH="$PWD:$PWD/minimal" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python dyadic/tail/fit.py 2
python dyadic/tail/assess.py
python dyadic/tail/test_fit.py
# Optional figure
python -m pip install matplotlib==3.10.8
python dyadic/tail/plot.py
```

The checks compare the selected C++ scores to NumPy for each fitted matrix. The separate test script checks every candidate on four spectra and verifies agreement with existing native fixtures.
