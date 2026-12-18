# Do the ordered eigenvalues support the proposed cutoff?

**Use the fitted cutoff first, then check its implications for the rank plot.** The [comparison](compare.py) holds each method's threshold fixed. Its 49,392 rows cover 31 variants on 1,617 trained spectra with at least 20 resolved modes, including 524 keys and queries. The [summary](out/summary.csv) separates method coverage, eligibility for the rank check, and availability of the new ERG gap. The test requires at least ten strict exceedances.

## Matched K/Q results

The [matched table](out/matched.csv) restricts the original 392-matrix K/Q atlas to 319 matrices eligible under all eight selected fits. The other 132 K/Q observations enter the wider summary only. Values are medians across these same matrices. Each estimator defines its own threshold, so the observations above those thresholds can differ.

| Method | Fitted α | Rank α | CCDF α | Median absolute rank-α difference | Conditional KS | Absolute old / new ERG gap |
|---|---:|---:|---:|---:|---:|---:|
| Native MLE | 2.708 | 2.741 | 2.679 | 0.233 | 0.102 | 61 / 1 |
| Native Slope-MP | 1.926 | 2.352 | 2.246 | 0.343 | 0.186 | 40 / 4 |
| Silverstein default | 1.919 | 1.913 | 1.750 | 0.154 | 0.355 | 18 / 14 |
| Silverstein full AD start | 1.912 | 1.908 | 1.748 | 0.159 | 0.356 | 19 / 15 |
| Silverstein four-window start | 1.920 | 1.908 | 1.750 | 0.158 | 0.356 | 18 / 15 |
| Silverstein six-window start | 1.920 | 1.913 | 1.754 | 0.155 | 0.354 | 17 / 14 |

Default Silverstein had close agreement with rank α but appreciable conditional KS error. That KS tests a pure sample Pareto law above the chosen threshold. The full Silverstein forward CDF allows bulk overlap and can fit differently. Of the 192 native Slope-MP fits below two, 107 had rank α at or above two. The corresponding count was 16 of 186 for default Silverstein. Only 285 Slope-MP matrices had a defined new ERG crossing. Neither the rank regression nor a small gap establishes an independently known boundary.

## Definitions

- Sort eigenvalues in descending order. Treat only values above 10⁻¹² times the maximum as resolved. For WWFit use the inclusive observed onset. For Slope-MP test above the larger of mixture onset and fitted MP upper edge. Its truncation rank is the contiguous leading posterior prefix. For Silverstein use the empirical eigenvalue at the rank implied by population mass. Retain the model's population onset separately.
- For strict exceedances of threshold t, let h be the count, zᵢ = log(λᵢ/t) and uᵢ = log((i−½)/h), with i starting at one. A Pareto density with exponent α implies a survival slope 1−α. Regress z on u with an intercept to obtain rank α = 1−1/slope. Regress u on z for CCDF α = 1−slope. The two regressions use the same ranks with different residual directions. The conditional MLE is 1+h/Σzᵢ. The native WWFit likelihood includes the threshold itself.
- The log-PDF regression uses 5–24 equal-width log bins, approximately √h, and divides counts by linear bin widths. At least four occupied bins are required. Regression RMSE measures log residuals about the fitted line. The separate fixed-α error uses uᵢ−(1−α)zᵢ. Conditional KS and AD per observation use the fixed exponent and threshold. These scores reuse the fitted data and carry no calibrated p-values.
- Both ERG gaps subtract retained rank k from a trace-log crossing rank. The old scale is the spectrum's arithmetic mean including zeros. The new log scale is log(model onset)+1/(α−1) on resolved modes. Missing crossings remain missing for the new gap. Energy is the fraction of total eigenvalue mass in the top k. Relative Frobenius reconstruction error is the square root of the remainder.

**The MLE gap needs special care.** With the inclusive MLE and onset t = λₖ, the first k log ratios relative to the new scale sum to zero algebraically. The next mode normally produces the first negative prefix. The archived native MLE rows have 1,538 gaps of +1, 78 of zero and one undefined. Recomputing α directly from the unrounded eigenvalues at each saved rank gives 1,613 gaps of +1 and four undefined. Serialization near zero can shift the crossing by a mode. The small gap largely follows from the fitting equation.

## Reproduce

Use the [WeightWatcher 0.9.3 environment and stored inputs](../starts/README.md) from the same revision. Restore the two spectrum JSON files, place the reduced grids in [out](../out/), the [tail fits](../tail/out/), [log-band fits](../logbands/) and [refinements](../starts/full/) in their saved locations, then run from `grid/`.

```sh
python dyadic/rank/compare.py dyadic/starts/full
```

The script checks the two slope conversions on an exact Pareto sequence and the strict-exceedance count before writing [per-method tables](out/) and the [Muon K1 comparison](out/muon_K1.csv). Use the [solver study](../optimizers/full/) to assess sensitivity to optimization at fixed initialization.
