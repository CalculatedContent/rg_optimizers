# Does curvature locate the power-law tail?

**The CCDF gives a more stable candidate than the PDF across bandwidths, but the admissible search interval often sets its location.** On 524 K/Q matrices, the median change in rank across bandwidths was 3.1% of the spectrum for the directly smoothed empirical CCDF and 68.8% for the PDF. At bandwidth 0.24, 317 of 524 CCDF peaks (60.5%) occurred at the first or last eligible grid point. Varying the admissible quantiles moved the CCDF peak by more than 10% of the spectrum on 409 matrices (78.1%). Use curvature to flag a crossover for inspection. These data give little support for automatically adopting it as the cutoff.

![Stability under smoothing versus recovery of known sample cutoffs](out/stability.png)

## Coverage and sensitivity

We verified all spectrum digests across [1,768 original matrices](../), [534 additional MLP matrices](../crossover/additional/) and [160 synthetic controls](../crossover/controls/). These sets have distinct labels and spectrum digests. The 329 trained and 32 control matrices with ten modes lie below the 20-mode minimum. All other 1,973 trained and 128 control matrices returned peaks at all three bandwidths.

The [summary](out/summary.csv) reports the span of the three selected descending ranks divided by matrix mode count. Smaller spans mean greater stability across this bandwidth sweep. The [mask comparison](out/mask_summary.csv) changes quantile limits instead. The [pairwise table](out/comparison.csv) compares the same matrices under each rule.

| Trained group | Eligible | Median PDF span | Median direct CDF span | Median direct CCDF span | Median integrated CCDF span |
|---|---:|---:|---:|---:|---:|
| All | 1,973 | 66.4% | 20.3% | 7.0% | 4.7% |
| Square | 1,135 | 70.3% | 58.6% | 4.7% | 3.1% |
| Rectangular | 838 | 46.9% | 10.5% | 14.2% | 8.6% |
| K/Q | 524 | 68.8% | 43.3% | 3.1% | 2.6% |
| SETOL | 100 | 6.3% | 9.8% | 41.5% | 26.0% |

Shape, model and role overlap. SETOL shows why a pooled comparison can mislead. The PDF is more stable in this group, while all 100 direct CDF peaks lie at search boundaries. Across all 1,973 trained matrices, direct CCDF and CDF ranks differed by a median 66.4% of the spectrum. Direct and integrated CCDF ranks agreed within 10% for 1,909/1,973.

## A boundary can look like a crossover

![Muon L1 K rank of peak absolute curvature under three bandwidths](out/K1.png)

On Muon L1 K, the PDF peak moves from rank 113 to 15 to 35. The direct CCDF peak moves from rank 14 to 15 to 35. Each CCDF choice follows the last eligible sample of the smoothed log spectrum. The peak alone cannot resolve the reported exponent. A maximum of absolute second derivative also need not be an inflection. At bandwidth 0.24, none of 746 direct CCDF peaks with eligible flanks changed curvature sign between those flanks, compared with 303 of 969 PDF peaks.

The [control sweep](out/recovery.csv) adds 96 sample mixtures generated exactly as in [the cutoff study](../tail/). These are separate from the 160 Gaussian and rank-suppressed controls. At bandwidth 0.24, direct CCDF located the observed Pareto onset within 25% in 28/96 cases, PDF in 23/96 and direct CDF in 6/96. Integrated CCDF was stable on 69/96 cases, yet only eight met both stability and onset accuracy tolerances. A stable answer can be systematically misplaced. In all 64 eligible rank-suppressed controls, the PDF peak tracked the imposed 75% rank boundary across bandwidths. Removing unresolved modes changed that peak by more than 10% of the spectrum in every one of those cases. None of those controls contains a Pareto component.

## Protocol and checks

* The [implementation](study.py) follows the [original precision experiment](https://github.com/CalculatedContent/rg_optimizers/blob/2c2455b3178d09864c899ed93db724fd4b8d51bf/experiments/spectral_crossover/precision.py#L32-L65). We place positive eigenvalues on a 256-point natural-log grid and smooth at log widths 0.12, 0.24 and 0.48. After smoothing histogram counts, we subtract log λ from log density to recover the PDF in eigenvalue units. The integrated CDF and CCDF use half the mass of the current grid cell. The direct CDF and CCDF separately interpolate log midpoint empirical probabilities before smoothing.
* For each log curve we maximize absolute second finite difference with respect to log λ within the central 10–90% of positive modes. We require a distance of two bandwidths from the grid ends and density above 10⁻⁶ of the maximum. The signed curvature and local slope remain in the [PDF](out/pdf.csv.gz), [CDF](out/cdf.csv.gz), [CCDF](out/ccdf.csv.gz), [integrated CDF](out/integrated_cdf.csv.gz) and [integrated CCDF](out/integrated_ccdf.csv.gz) tables. A turn checks opposite curvature signs at the nearest grid points one bandwidth to each side, if eligible. The first or last eligible grid index is flagged separately.
* At bandwidth 0.24 we repeated the analysis with 512 grid points, with modes ≤ 10⁻¹² of the maximum removed, and with [central quantile intervals](out/masks.csv.gz) of 5–95%, 10–90% and 20–80%. Doubling the grid changed the rank by more than 10% on 17/1,973 direct CCDF and 271/1,973 PDF scans. The masked interval mattered more. The [check script](calibration.py) also checks scale invariance and the CDF/CCDF exchange under taking reciprocals on random spectra.
* The [archive reconciliation](out/replay.csv.gz) checked 9,540 prior peak ranks. Identical spectrum digests reproduced all 4,572 ranks. Separately diagonalized inputs reproduced 4,876/4,968. All 92 discrepancies involved JEPA. We retained both values. No hand selection or exponent target entered the scan.

From the grid folder after restoring atlas.json and extra.json, install the same NumPy, SciPy, pandas and Matplotlib versions as the surrounding study. No external model downloads are needed.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python dyadic/curvature/study.py 2
python dyadic/curvature/calibration.py
python dyadic/curvature/plot.py
```
