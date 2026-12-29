# Does Joint AD over the top 10%, 20% and 30% help Silverstein?

This matched extension reruns one additional WeightWatcher 0.9.3
single-center fit on every [paired overlap control](../README.md). Each
matrix first receives a population model from the stored grid. The score
`joint` adds to full AD the mean of three conditional AD losses on the largest 13,
26 and 38 sample eigenvalues. The four-window score `drop2` instead uses
8, 16, 32 and 64. The conditional terms use the normalization in the parent
experiment. The solver then refits α, tail fraction, scale and onset ratio
using its usual CDF loss. The grid objectives affect initialization only.

A cutoff hit requires a valid solution with population onset between 0.9
and 1.5, inclusive. The true onset is 1.2. A failed or rejected start counts
as a miss. The additional three-part test also requires α within 0.25 of two
and rank within four of six. The curved controls have a local slope of two
at onset and no constant global exponent. MP-only controls have no tail and
are excluded from both hit rates.

## Matched cutoff recovery

![Matched changes in cutoff accuracy, threshold sensitivity and precision effects](matched.png)

The primary comparison uses full float64 initial scales. Each row is
a separate single-start fit. The same 16 independent random draws underlie
all three shapes and four positive scenarios. Each shape contributes
64 positives. The last row pools 192 positives.

| Q | AD hits | Four-window hits | 10/20/30% hits | Four minus AD, pp (95% CI) | 10/20/30% minus AD, pp (95% CI) |
|---|---:|---:|---:|---:|---:|
| 1 | 37 | 42 | 48 | +7.8 (−7.8, +25.0) | +17.2 (+3.1, +34.4) |
| 1.25 | 39 | 30 | 46 | −14.1 (−37.5, +9.4) | +10.9 (−4.7, +29.7) |
| 3 | 56 | 39 | 43 | −26.6 (−45.3, −10.9) | −20.3 (−42.2, +1.6) |
| All | 132 | 111 | 137 | −10.9 (−25.5, +4.2) | +2.6 (−8.3, +14.1) |

We resampled the 16 paired seed clusters 10,000 times, preserving all
scenarios and shapes within each seed. Intervals are the 2.5th and 97.5th
percentiles of the resampled differences. They are exploratory and
unadjusted for comparisons across scores, shapes and thresholds. In the
[paired table](paired.csv), the contrast of two binary rates is in
percentage points. Means for binary outcomes are fractions. A tie includes
both hits and both misses. Continuous contrasts use pairs with both values
available. Rejected fits remain in the denominator of hit rates. A test
spectrum is a fresh matrix from the same generating family and seed cluster.

The mixed results across shapes limit the interpretation of the pooled
+2.6 points. Full AD gave the lowest mean absolute percentage error of the
three centers in the pooled sample (42.7%, versus 54.2% with Joint and
58.9% with four windows). Joint gave the most three-part hits (40/192,
versus 26 for AD and 28 for four windows). In pure MP controls the three
centers returned valid fits on 30, 28 and 26 of 48 matrices, respectively.
A numerical return alone cannot establish that a tail exists.

## Square controls

At Q = 1 the 17.19 percentage point gain over full AD came from 13 gains,
two losses and 49 ties. Thirty-five of the ties were hits and 14 were
misses. Six seed clusters improved, one worsened and nine tied. The
gain over four windows was 9.38 points (95% interval −1.56 to +21.88).

The [tolerance comparison](tolerance.csv) matters. Reducing the tolerance
from ±25% to ±20% reduced the Joint advantage from 11 to seven additional
hits. Its point estimate stayed positive at every tested tolerance between
10% and 50%, but the paired 95% interval included zero at four of the
seven tolerances. The gain at ±25% was positive in all four scenarios,
including the exact Pareto case with ten hits versus eight.

Joint AD's median absolute onset error was lower (17.1% versus 19.4%),
while its mean absolute error was higher (58.9% versus 55.6%). The
distribution has large misses. The three-part test passed for 13/64
Joint starts, 5/64 AD starts and 10/64 four-window starts. On the 16
pure MP controls the same centers yielded eleven, eleven and nine accepted
fits respectively.

A better cutoff hit rate need not recover the six true directions. Mean
projection F1 for the selected square-matrix subspace was 0.352 with
10/20/30%, 0.340 with AD, and 0.338 with four windows. The Joint-minus-AD
difference was +0.013, with a paired 95% interval from −0.002 to +0.031.
Keeping exactly six sample modes gave F1 = 0.437. The Joint and full AD
refinements kept 23.2 and 28.6 directions on average. See the
[directional protocol](../README.md#directional-check-and-coordinate-control)
for the overlap, entropy, participation ratio and rotation controls.

## Sensitivity to storing the initial scale

We also ran all 240 Joint starts from the archived CSV grid, which stores
14 significant digits. The original AD and four-window runs consumed
unrounded in-memory scales. Two of seven identical displayed Joint and
four-window centers at Q = 1.25 yielded different hit decisions, prompting
a check at full precision.

The full-precision replay recovers the exact index and scale offset of
each winner from the saved grid, computes the unrounded scale from the
forward CDF and regenerates its training loss. We require that each
recovered scale round back to its archived value and that equal grid
centers give identical acceptance and hit outcomes across methods.
The [precision comparison](serialization.csv) holds every other input
fixed. A change of at most 4.66 × 10⁻¹⁴ in relative initial scale moved
the fitted α by at least 0.1 in 26/190 pairs accepted in both runs.
Four moved by at least one, all square. Fifteen changed their selected
rank by more than four. Four of 192 positive cases changed cutoff-hit
status. The pooled count was 137 hits at full precision and 139 from the
shorter CSV. One positive and two null starts changed acceptance.

This comparison documents sensitivity of the continuous reconstruction
to an initial value. It does not isolate the source of the sensitivity
inside the solver. Record starts with round-trip precision, keep the grid
winner alongside the refinement and flag solutions that move substantially
under small perturbations.

## Reproduction and files

From the parent study's grid directory with the same pinned dependencies,
`dyadic/wwsteps.so`, `distorted/grid_*.csv.gz` and `distorted/refined.csv.gz`
available, run the following. The full-precision replay computes any missing
forward CDFs in memory.

```sh
export PYTHONPATH=".:..:dyadic:${PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -Bu dyadic/distorted/joint/full_precision.py --workers 2
python -Bu dyadic/distorted/joint/compare_joint.py --full
python -Bu dyadic/distorted/joint/sensitivity.py --full
python -Bu dyadic/distorted/joint/directional.py --full
python -Bu dyadic/distorted/joint/run_joint.py --workers 2
python -Bu dyadic/distorted/joint/compare_joint.py
python -Bu dyadic/distorted/joint/serialization.py
python -Bu dyadic/distorted/joint/figure.py  # requires matplotlib
```

The `full_128`, `full_160` and `full_384` directories hold the unrounded
seeds (17 significant digits) and fit records. The corresponding unprefixed
numeric directories contain the archived-scale fits. The top-level
`results.csv`, `paired.csv` and `matched.csv.gz` report the primary comparison,
and `rounded_*` files repeat it with archived Joint scales. The
`seed_counts.csv`, `scenarios.csv` and `tolerance.csv` files show sensitivity
by seed, distortion and criterion. `projection.csv` and
`directional_contrasts.csv` summarize the per-fit `vectors.csv.gz`.
