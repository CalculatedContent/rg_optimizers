# Extending the cutoff study to the complete crossover cohort

The extension adds **534 trained MLP spectra** and 160 separate controls.
The existing panel already contained 276 of the 810 MLP matrices in the
crossover archive. Joining the two sets by canonical label gives 2,302 distinct
trained matrix observations. Across all 2,302, 329 ten-mode output layers
support only very short tails. The comparison with at least 20 modes covers
1,973 matrices. The 160 controls never enter those totals.

| Additional data | FC1 | FC2 | FC3 | Total |
|---|---:|---:|---:|---:|
| Fashion-MNIST | 153 | 153 | 153 | 459 |
| SETOL MNIST | 25 | 25 | 25 | 75 |

A label identifies one layer at one checkpoint. Different checkpoints from
one run are dependent. The [source manifest](manifest.csv) includes the
checkpoint mapping, observed size, number of modes above the numerical
threshold and verified spectrum digest. The two [packed input archives](../crossover/)
let the study run without downloading the original weights.

## What changes in the larger study?

Across 1,973 trained matrices with at least 20 modes, the following medians
summarize the fitted layers. The rank fraction and truncated-SVD residual
are dependent. Selecting a larger rank mechanically reduces reconstruction
error. The α columns describe the resulting fits, with no preference for two
in the optimizer.

| Rule | MLE α | MLE retained | MLE residual | Slope-MP α | Slope-MP retained | Slope-MP residual |
|---|---:|---:|---:|---:|---:|---:|
| Native | 2.448 | 22.7% | 49.2% | 2.017 | 24.8% | 41.5% |
| AD | 2.466 | 24.2% | 49.7% | 2.000 | 25.0% | 41.2% |
| Joint 10/20/30% | 2.602 | 20.3% | 50.7% | 2.000 | 26.6% | 40.1% |
| Joint 4 windows | 2.621 | 16.7% | 53.0% | 2.167 | 25.0% | 41.8% |
| Joint 6 windows | 2.735 | 15.6% | 58.0% | 2.475 | 25.0% | 43.1% |

The 524 K/Q observations illustrate why a median can be misleading. Native
Slope-MP gives median α = 1.963, with only 133/524 (25.4%) within 0.1 of two.
The 10/20/30% search gives 171/524 (32.6%). Its discrete α grid contains
exactly two, which can concentrate the count. Across the entire study,
all 120 native Slope-MP ranks below two occurred in Shakespeare Muon
(108/250) or Modern-29M (12/127). An exponent associated with zero or one
retained direction needs an explicit warning.

The table below uses the same 524 K/Q observations for the Silverstein
grid. Full AD and KS both selected median α = 2, yet each put only 41%
of the spectra within 0.25 of two. Their rank selections differed from
those made with the nested windows. A fit at rank zero or one, or at a rank
above the number of resolved modes, remains visible in the summary.

| Silverstein grid criterion | Median α | Within 0.25 of two | Median retained | Median residual | Rank < 2 | Rank above resolved |
|---|---:|---:|---:|---:|---:|---:|
| Full AD | 2.00 | 215 | 62.5% | 11.4% | 10 | 2 |
| Full KS | 2.00 | 215 | 62.5% | 11.4% | 3 | 3 |
| Joint 4 windows | 2.50 | 176 | 37.5% | 20.1% | 15 | 2 |
| Joint 6 windows | 2.50 | 160 | 37.5% | 21.1% | 11 | 0 |
| AD and disjoint ×2 bands | 2.25 | 153 | 62.5% | 13.9% | 13 | 1 |

### How often do continuous starts agree?

Across the 1,973 eligible trained spectra, 1,905 (96.6%) had at least one
accepted Silverstein start, 1,877 had at least two and 1,791 accepted all
five. Among the 1,877 with at least two, 57 showed an α range of one or
more, 93 straddled α = 2 and 290 had a rank range of at least 10% of the
input dimension. In 1,674 spectra the accepted α values lay within 0.1
of one another. **171 of those 1,674 (10.2%) still differed by at least
10% of the matrix dimension in selected rank.** Stable α can mask an
unstable cutoff.

Among the 524 K/Q cases, 514 had an accepted solution and 510 had at
least two. Full AD selection from the accepted solutions gave median α
1.951 with 220 values within 0.25 of two. These are counts on measured
spectra without ground-truth cutoffs. The paired synthetic
[precision control](../distorted/joint/README.md) found sensitivity to
rounding of the initial scale. Here the 534 additional matrices use the
archived grid at 14 significant digits. This study describes the recorded
initializations. It does not establish invariance under scale perturbations.

## What is compared

- The [tail study](../tail/README.md) contributes native WWFit and Slope-MP,
  eight MLE cutoff objectives and six Slope-MP searches. Each replay calls its
  original Python implementation and locally compiles its rank kernels.
  MLE criteria score exceedances above the tested cutoff. Slope-MP search
  retains its fitted bulk and changes the tail parameters. An AD value on
  a fitted subset and full-spectrum AD describe different comparisons.
- The Silverstein population grid uses 13,300 candidates on the raw sample
  spectrum and the original aspect ratio. It reports full KS, full AD,
  10/20/30% Joint AD, six and four logarithmic windows, and six windows
  weighted by their sizes. The [logarithmic eigenvalue study](../logbands/)
  adds three disjoint band widths combined with AD. For these additional
  spectra only we also report each count loss in isolation. All available
  grid winners, including simple-model alternatives, are rescored in NumPy.
  The reported rank equals round(m times the population tail fraction).
- Continuous [Silverstein starts](../starts/) use the same 0.9.3 solver and
  CDF objective. Each named center denotes a separate single-center fit.
  An optional default fit runs the library's full local search. A method with
  no completed start file is outside that local comparison.
- Screening and refinement treat zero modes differently by design. The grid
  preserves the entire raw spectrum, including unresolved modes. The
  continuous solver removes values at or below 10⁻¹² times the largest
  eigenvalue and adjusts the aspect ratio. It scales a raw grid seed using
  its original fraction before fitting. MLE and Slope-MP follow their own
  resolved-spectrum paths. The archives have no ties in any resolved spectrum.

## Negative controls

For each of ten shapes and eight seeds, a Gaussian matrix is paired with a
version retaining the largest floor(3m/4) singular values. The remaining
modes are zero up to reconstruction roundoff. The [control loader](../crossover/controls/)
verifies all 160 spectra. The 80 suppressed matrices lose exactly 5,712 modes
at the resolution threshold in total. Filtering their spectra leaves a
sample deliberately selected for its large singular values. A retained subset
need not follow an unconditioned Gaussian model of smaller dimension.

A raw Pareto win means lower loss than both the single-atom MP and two-atom
competitors. This rule has no complexity adjustment. A valid return from
the continuous estimator means the numerical criteria passed. Neither event
constitutes a calibrated test of the existence of a power law.

The [matched controls](paired_nulls.csv) preserve the upper three quarters
of each spectrum to relative L2 discrepancy below 2.1 × 10⁻¹⁵. At the 64
eligible pairs, all nine MLE variants selected the same rank and α to 10⁻⁸.
Native Slope-MP changed α by at least one in 30/64 pairs. Most fitted tails
were negligible. The native Slope-MP rank was zero on 48 Gaussian and 51
suppressed spectra, and one on 13 and 11 more, respectively. The median
absolute change in α of 0.937 therefore gives little evidence of a physical
tail change. The input geometry and removal of the bulk changed by design.

The full KS grid illustrates an extreme ambiguity. In all 64 eligible
suppressed controls the removed mass imposed a KS floor of 0.25. Both
the best Pareto and best alternative attained 0.25, and the set of
solutions within 5% of the minimum extended from α = 1.1 to α = 6.5.
The selected α = 1.1 was a grid tie. In every pair the selected α moved
by at least one, even though the upper eigenvalues were unchanged. By
comparison, the 4-window and 6-window fits changed α by at least one in
1/64 and 3/64 pairs. All three disjoint count losses used alone preserved
α and rank in every pair. The paired design tests sensitivity to the
lower spectrum and has no underlying Pareto target.

All five single centers returned Silverstein results on all 356 eligible
additional trained matrices. On the 64 eligible Gaussian controls,
Slope-MP returned 30 fits, MLE 35, AD 31, four windows 35 and six windows
36. The union accepted 40/64. No center yielded an accepted result on any
of the 64 rank-suppressed controls. A refusal may reflect convergence,
support, or an implied rank below two. The aggregate refusal code does
not isolate a numerical defect.

## Files and measurement conventions

`tail_*.csv.gz`, `grid.csv.gz`, `bands.csv.gz` and `start_*.csv.gz` are keyed
by label and method. Method names in the grid files omit the prefix
`grid_`. The corresponding prefix for a continuous start in the summary
is `WW_`. Each complete method file preserves unsuccessful rows with status.
`extended_groups.csv` summarizes trained and null cohorts separately. Its
group-level model rows require at least 20 input modes. The `additional`
row includes all 534 additional trained matrices.

`diagnostics_*.csv.gz` add the two ERG gaps, exact relative Frobenius residual
and fraction of squared singular values retained, plus rank-order, CCDF and
PDF regressions. Each uses the same [threshold protocol](../rank/compare.py).
The column `origin` denotes the fitted cutoff. For MLE the empirical threshold
equals the onset. For Slope-MP the tail diagnostic uses the larger of the fitted
onset and the MP upper edge. For Silverstein the onset belongs to the
population model and the empirical threshold comes from the selected rank.
Insufficient support leaves diagnostics blank. None of these measurements
requires or estimates a task loss.

The optional combined analysis merges only methods available on all 2,302
trained spectra. It preserves failures and excludes null controls.
`all_labels.csv.gz` identifies the full panel. The wide `all_*_alpha`,
`all_*_rank` and `all_*_residual_F` files contain one row per label for each
method family. `all_groups.csv` reports both complete and size-restricted
cohorts. For rank r and descending eigenvalues λ, the exact relative
Frobenius residual is √(discarded energy / total energy). At fixed r all methods have
the same SVD residual for a given spectrum. A lower residual may simply reflect
a higher retained rank.

The continuous comparison uses five single starts on every spectrum. The
four pooled choices select among accepted solutions using full AD, the
four- or six-window score, or the conditional KS score on the upper tenth.
Ties use solver cost and then method name, matching the [primary
comparison](../starts/compare.py). These are post-fit selections on the
same sample. The local comparison excludes the library's optional multistart
default because the five single centers have common coverage across both
cohorts. The [continuous summary](WW_groups.csv) records rejected starts
in the denominator. The [sensitivity table](WW_sensitivity.csv) conditions
spans and ratios on at least two accepted starts. The per-label
`all_WW_*` and `null_WW_*` files separate the 2,302 trained spectra from
the 160 additional controls. The population onset and empirical cutoff
appear separately as `onset` and `xmin`. The `source` files identify which
of the five centers won each pooled comparison.

## Reproduce

Use the same pinned WeightWatcher sources and dependencies as the
[continuous start comparison](../starts/). Run in `grid/` on Linux.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH=".:..:dyadic:${PYTHONPATH}"
g++ -O3 -std=c++17 -ffp-contract=off -shared -fPIC dyadic/bisect.cpp -o dyadic/wwsteps.so
python -Bu dyadic/extended/run_extra.py grid 2
python -Bu dyadic/extended/run_extra.py tail 2
python -Bu dyadic/extended/run_extra.py starts 2 --default
python -Bu dyadic/extended/summary.py
python -Bu dyadic/extended/null_pairs.py
```

On separate workers append `--shard i --shards 8` to the starts command
for i = 0 through 7. Combine the eight sets of start files before running
the summary. Use `--methods slope mle` to run these two starts independently
before the grid becomes available. To resume a partial local run with the same
settings add `--resume`. For the full panel, once the main study inputs,
tail and grid results, and logarithmic-band fits are present, append
`--combine` to the summary command. After this command and the five original
start files in `dyadic/starts/full/` are complete, run
`python -Bu dyadic/extended/join_starts.py` for the joint comparison.
