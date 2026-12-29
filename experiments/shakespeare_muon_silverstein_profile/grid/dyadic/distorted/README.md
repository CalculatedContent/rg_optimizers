# Fresh overlap controls under bulk jitter and tail curvature

This experiment asks whether a cutoff rule survives a small departure from its
assumed population model. It shares random draws across nearby worlds to
separate a response to distortion from differences in the draw. It uses a
separate random stream from the larger matrix screen.

## Which criterion finds the onset?

The grid separates three targets that a single score can conflate. Full KS
minimized mean absolute percentage error of the population onset. Full AD
produced the most cutoffs within 25% of truth and the most simultaneous hits
for onset, exponent and count. Six-window Joint AD estimated the count most
accurately while missing the onset in many matrices.

| Grid score | Mean onset error | Onset hits | Joint hits | Mean count error | MP-only Pareto wins |
|---|---:|---:|---:|---:|---:|
| Full KS | 28.1% | 139 | 26 | 33.65 | 16 |
| Full AD | 37.4% | 143 | 65 | 11.41 | 9 |
| Joint 10%, 20%, 30% | 56.9% | 141 | 64 | 5.29 | 7 |
| Four windows | 69.5% | 101 | 29 | 5.18 | 6 |
| Six windows | 125.6% | 67 | 19 | 4.11 | 12 |
| AD + 2× bins | 335.3% | 38 | 1 | 10.44 | 6 |
| 2× bins alone | 398.0% | 29 | 0 | 7.61 | 3 |

The tables pool 192 positive cases and 48 MP controls, from **16 independent
seed clusters**. Confidence intervals must preserve those clusters. The
KS-minus-AD difference in mean absolute error was −9.2 percentage points
(95% paired interval −26.7 to +5.8). The four-window difference versus AD
was +32.1 points (+13.9 to +52.2). These outcomes concern a thin tail in
strong bulk overlap, with its true onset ratio and count both off the grid.

Shape changed which grid rule found the onset. At Q = 1, the 10/20/30% score
hit 49 of 64 onsets against 42 for full AD. At Q = 3 those counts were 38
and 57. Even with the same generating variances and shared Gaussian columns,
the full AD rank moved by more than four between Q = 1 and Q = 3 in 35/64
cases. Within each shape, switching from exact to both distortions together
moved the AD rank by more than four in 9/48 pairs.

## Which center survives continuous refinement?

![Resolution and cutoff recovery by solver and aspect ratio](recovery.png)

The full AD center returned 192/192 positive fits, with 132 onset hits.
The gain versus a single Slope-MP center was 6.8 percentage points, with a
paired 95% interval of −2.6 to +16.7. The four-window center gave the most
onset hits among the five continuous starts **for square matrices** (42/64).
At Q = 3 the AD center led with 56/64, compared with 39/64 for four windows.

| Single CDF center | Resolved | Onset hits | Joint hits | Median onset error | MP-only returns |
|---|---:|---:|---:|---:|---:|
| Slope-MP | 189 | 119 | 27 | 17.3% | 22 |
| Full AD | 192 | 132 | 26 | 17.0% | 28 |
| Four windows | 190 | 111 | 28 | 18.8% | 26 |
| Six windows | 191 | 103 | 15 | 20.8% | 31 |
| AD + 2× bins | 190 | 60 | 3 | 113.9% | 25 |

Refinement helped some centers and harmed others. The six-window grid moved
from 67 to 103 onset hits (+18.8 points, paired interval +6.8 to +33.3).
The AD grid moved from 143 to 132 onset hits. On the simultaneous criterion
it fell from 65 to 26 (−20.3 points, paired interval −33.9 to −7.8).
Off-grid truth is important here. With true count six, a grid count of either
three or eight qualifies for the joint hit. A continuous fit can move past
that tolerance in pursuit of a better CDF residual. Keep initial and refined
solutions separately available for diagnosis. A return on a pure MP matrix
is a warning about interpretation. The library's numerical validity checks
alone do not establish that a tail is present.

## Paired design

For each seed, generate two independent 128 × 384 standard Gaussian arrays.
Use one array to estimate parameters and the other to measure out-of-sample
CDF discrepancy. For each array, take the first N columns for N = 128, 160
and 384, and divide by √N. The three aspect ratios Q = N/128 are 1, 1.25 and 3.
Multiply rows by the square root of their population eigenvalues and diagonalize
WWᵀ. Every comparison within a replicate shares the relevant Gaussian draws,
bulk uniforms and tail exponentials. No matrix rescaling or spectral truncation
precedes scoring.

In each positive control, 122 bulk variances surround scale 1 and six tail
variances start at 1.2. The design fixes the **population** cutoff and count.
The smallest of the six realized tail variances almost surely exceeds 1.2.
The observed eigenvalues after mixing have no known sharp rank boundary.

| Condition | Bulk variances | Six tail variances |
|---|---|---|
| exact | All 1 | 1.2 exp(E), E standard exponential, giving density exponent 2 |
| jitter | Independent Uniform(0.95, 1.05) | Same as exact |
| curve | All 1 | 1.2 exp(L), with L + 0.04 L² = E |
| both | Same as jitter | Same as curve |
| MP | All 128 variances equal to 1 | No tail |

The curved law has survival exp(−L − 0.04 L²) in log excess L. Its local
survival slope at onset retains the Pareto value. It has **no single global
Pareto exponent**. Errors relative to two in curve and both measure departure
from the undistorted reference. The count and generating onset remain defined.
MP controls have no α or tail cutoff.

## Fitting and validation

Each training spectrum receives 13,300 shape/scale combinations on the same
reduced grid as [the paired spectrum study](../README.md). The known onset
ratio 1.2 and count 6 are off this grid. Shape search can trade one parameter
against another. No objective favors proximity to α = 2.

- KS uses the whole CDF and AD uses full Anderson–Darling per observation.
- joint, dyadic, drop2 and weighted add conditional AD per observation over
  fixed rank windows. The windows are 13/26/38, 2/4/8/16/32/64, 8/16/32/64
  and the six windows weighted by their lengths, respectively.
- log_sqrt2, log_2 and log_4 add [disjoint, equal-width log eigenvalue bins](../logbands/README.md)
  to full AD. pure_sqrt2, pure_2 and pure_4 score the count term alone,
  discarding within-bin locations and lower-half shape. They probe how much
  information the bands alone retain.
- Each method selects the best Pareto and compares against MP or two atoms.
  Every available winning score is rechecked using NumPy. An unsupported
  competing CDF is excluded from comparisons. Raw wins involve no model
  complexity adjustment.
- Five single-center runs then fit the original WeightWatcher 0.9.3 continuous
  CDF objective using [the same single-start implementation](../starts/start.py).
  slope uses the built-in Slope-MP center. AD, dyadic, drop2 and log_2 use
  their grid winner. The selection objective does not carry over into refinement.
  The optimizer receives no generating parameters. It can refuse a result. The
  independent test array never enters fitting or selection.

## Reading the files

- `grid_N.csv.gz` and `refined.csv.gz` give all individual rows. Onset is the
  population scale times onset ratio. Rank is the rounded implied population
  count. The empirical xmin is the observed eigenvalue at that descending rank.
- `recovery.csv` reports mean and median absolute percent error of onset, mean
  absolute deviations of α from 2 and rank from 6, and test KS and AD. These
  metrics use resolved fits. A hit requires onset within 25% of 1.2. A joint
  hit additionally requires α within 0.25 of 2 and rank within four of 6.
  A refusal scores no hit. The factor-two column counts resolved fits with
  onset ≤ 0.6 or ≥ 2.4.
- `nulls.csv` separates MP controls. A numerical return and a win over a
  non-Pareto competitor are distinct outcomes. Neither yields a calibrated
  false positive rate.
- `stability.csv` counts matched changes from exact to each distortion, and
  across shape pairs. Onset ratios and parameter changes require both fits.
- `paired.csv` gives method minus reference differences. Hit differences are
  percentage points with failed fits retained. Continuous differences require
  both fits. Intervals resample **seed clusters** 10,000 times, preserving
  dependence across shape and distortion. Interpret them descriptively given
  the number of objectives, the small number of independent seeds and the
  deliberately narrow generating family.

## Directional check and coordinate control

The six generating directions are known in these simulations. For the top
r left singular vectors, let T be the sum of squared overlaps with the final
six coordinate axes. Projection recall is T/6, precision T/r and their
harmonic mean 2T/(6+r). A random rank-r subspace has expected recall r/128.
The count-six reference fixes r = 6, while the oracle chooses r after seeing
the true directions and only bounds what prefix selection can achieve.
Neither oracle enters fitting.

The files `vector_*.csv.gz` and `projection.csv` include energy retained in
those six directions, total retained energy and relative Frobenius error of the
truncated SVD. Left and right singular vectors are eigenvectors of the two
sample Gram matrices. For each vector, probabilities are squared entries.
We report Shannon entropy divided by log dimension and the participation ratio
divided by dimension. Both are averaged across retained vectors, with separate
boundary values. A paired random orthogonal left rotation preserves all
eigenvalues and overlaps with the corresponding rotated generating directions.
We check this equality numerically before comparing coordinate-dependent
entropy and participation ratios. Only resolved fits enter the method averages.

Even if the sample truncation retained exactly six modes, it recovered
only part of the known subspace. The contrast between the last two columns
isolates a coordinate effect under a fixed spectrum and fixed overlap.

| Q | Mean overlap at six | Energy retained along six directions | Mean left entropy | After rotation |
|---|---:|---:|---:|---:|
| 1 | 43.7% | 79.1% | 0.620 | 0.854 |
| 1.25 | 46.6% | 80.0% | 0.595 | 0.853 |
| 3 | 59.4% | 85.0% | 0.476 | 0.850 |

The six-window grid averaged 6.95 retained directions and projection F1
0.458. Full AD averaged 16.34 and 0.409, and full KS averaged 38.67 and
0.333. The true-count reference scored 0.499. Selecting the best rank after
inspecting the generating directions scored 0.545 at a mean rank of 3.92.
These synthetic outcomes illustrate how directional recovery, energy retention
and population-onset accuracy can favor different cutoffs. The right singular
basis is unchanged by the left rotation.

## Reproduce

Start in `grid/` with the pinned WeightWatcher modules and dependencies used
for the [start comparison](../starts/README.md). No weight files are needed.
Run on Linux. The accelerated 52-step float64 bisection must agree bitwise
with direct NumPy forward solves at selected shapes before fitting.

```sh
export PYTHONPATH=".:..:dyadic:${PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
g++ -O3 -std=c++17 -fPIC -shared -ffp-contract=off dyadic/bisect.cpp -o dyadic/wwsteps.so
python dyadic/distorted/experiment.py --workers 2 --reps 16
python dyadic/distorted/summarize.py
python dyadic/distorted/vectors.py
python dyadic/distorted/plot.py  # also requires matplotlib
```

Increase `--reps` to 64 to extend the same seeded design. Each repetition
includes 15 training spectra and 15 fresh test spectra, with 12 grid objectives
and five continuous solves per training spectrum. Summary files belong to the
replicate count indicated in those files. Expanded runs include the original
seeds and are not independent replications of the first 16.
