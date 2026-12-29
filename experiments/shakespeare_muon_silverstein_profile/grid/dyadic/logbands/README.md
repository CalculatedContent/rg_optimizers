# Equal weighting across logarithmic eigenvalue intervals

The physical scale in this comparison is the eigenvalue λ. A logarithmic grid on
tail percentages instead picks ranks and repeatedly scores the largest modes.
These two designs probe different hypotheses. For a pure Pareto survival curve,
rank and λ have an affine relation on log axes, but the slope depends on the
unknown exponent. The bulk and the crossover can break that relation.

## What the experiment found

**The logarithmic count term is useful for testing sensitivity. In this experiment it made the inferred cutoff less reliable.**
On the common reduced grid, all 1,768 trained spectra and 128 synthetic controls
reproduced the reference full AD fit. The three new objectives used disjoint
eigenvalue intervals. The results below keep their grid resolution fixed.

![Cutoff recovery on random Pareto controls and sensitivity of trained matrices](spacing.png)

| Reduced grid | Mean absolute onset error | Median error | Within 25% of true onset | Mean held-out KS | Pareto wins on 32 nulls |
|---|---:|---:|---:|---:|---:|
| Full AD | 17.7% | 19.6% | 37/48 | 0.0266 | 5 |
| AD + √2× | 71.2% | 19.9% | 32/48 | 0.0273 | 6 |
| AD + 2× | 81.9% | 20.2% | 30/48 | 0.0279 | 4 |
| AD + 4× | 75.0% | 20.6% | 28/48 | 0.0288 | 5 |

The first four numerical columns use randomly sampled Pareto populations.
The largest misses come from bulk–tail overlap. Across its 16 random controls
with α = 2, six population tail components and true onset 1.2, full AD
averaged 21.2% absolute error. The added bands raised it to 184–215%.
In `rnd:overlap:5`, every log-band fit picked one implied component and the
largest onset ratio. Two estimated α = 1.9 even though both estimated
onsets exceeded 20. **An exponent close to 2 can accompany a badly misplaced
cutoff.** The independent test KS also favored full AD on average across all
48 random controls. In contrast, the 2× count term reduced mean absolute
population-count error from 5.52 to 2.52. Good count recovery and accurate
onset recovery answer different questions.

Changing the spacing from √2× to 4× moved the population onset by at least a
factor of two on 319/1,617 (19.7%) larger matrices, including 109/524 (20.8%)
K/Q matrices. Absolute changes in α reached one on 195/1,617 (12.1%) and
44/524 (8.4%), respectively. Of the 767 spectra where both Pareto fits beat
their alternatives and stayed off all grid boundaries, 134 (17.5%) still
shifted onset by at least a factor of two. The 524 K/Q spectra yielded 215,
166, 153 and 128 fits within 0.25 of α = 2 in table order. These are descriptive
frequencies over correlated checkpoints, layers and seeds. Neither proximity to
two nor agreement between spacings establishes the true cutoff.

### Dense-grid check

On the same 48 random controls, increasing the search to 253,000 combinations
per spectrum preserved the ordering of the mean cutoff errors. Full AD gave
20.5% versus 78.4%, 93.0% and 82.4% for √2×, 2× and 4× bands.
The 2× rule improved the count error from 5.38 to 2.69 components and
improved the joint hit count from 16 to 20. Its mean cutoff error still
rose by 72.5 percentage points, with a paired 95% interval of 21.5 to 148.2
points. In the random overlap design alone, median cutoff error rose from
21.2% to 149.5%. Evaluating only count accuracy or the median over all
designs would hide these failures.

For the [Muon final K1 spectrum](dense_muon.csv.gz), all four dense objectives
chose α = 6.5 at the grid ceiling, onset ratio 20 at the upper boundary,
and 122 implied population components out of 128. All four also gave a lower
loss to the two-atom alternative. The boundary optimum does not establish a
power-law exponent. See [dense recovery](dense_recovery.csv) and
[dense null controls](dense_nulls.csv) for the paired results.

## What varies

This experiment holds the underlying Silverstein solver and grid fixed. It adds a
disjoint upper-spectrum count discrepancy to the full Anderson–Darling (AD)
criterion. This is a proposed loss for equal weighting of logarithmic intervals.
It has no distribution-free AD p-value and RG theory alone does not determine
the loss, anchoring point or weighting coefficient.

For each spectrum of size n, anchor the first edge at its median m. Set
bⱼ = m × rʲ. Try r = √2, 2, and 4 independently. Stop at the first edge reaching
the observed maximum. Use intervals (bⱼ, bⱼ₊₁] plus one overflow interval to
infinity. Retain intervals with zero observations. The same edges apply to every
candidate for this spectrum, regardless of its predicted cutoff. The lower
half still enters full AD. This median anchor is a scoring convention only.
It never fixes the fitted power-law onset.

For each of B intervals, count Oⱼ observed eigenvalues. Under the candidate
sample CDF F, Eⱼ = n [F(bⱼ₊₁) − F(bⱼ)]. The candidate receives the score

    J = A²_full / n + (4 / (n B)) Σⱼ [√(Oⱼ + 3/8) − √(Eⱼ + 3/8)]².

The square-root transform approximately stabilizes count variance in a
Poisson reference calculation and stays finite for empty intervals. The factor
of four and division by n give the band average order 1/n for that reference,
the same order as A²_full/n for iid data. Eigenvalues can be strongly dependent.
No independence claim or i.i.d. significance test enters the analysis.
Disjoint intervals avoid repeated inclusion in the count term. The full AD term
still uses every eigenvalue, so the two terms are dependent.

## Grid and interpretation

Each of 1,768 spectra and 128 training-control spectra receives four fits.
The fourth fit minimizes full AD alone. Each fit scores the same subset from
[`panel.py`](../panel.py), with 11 exponents, 9 population fractions, 5 onset
ratios and 25 log-scale offsets, plus MP and two-atom alternatives. Each
spectrum sees 13,300 model and scale combinations. We use the WeightWatcher
0.9.3 forward CDF in [`bank.py`](../../bank.py). No initialization or preference
for α = 2 enters the search. Every winning Pareto and competing score is
recomputed in NumPy. A separate K1 check recomputes all four profile minima
over 25 scales for each of 532 shapes. It checks scale invariance under 8×
rescaling of the eigenvalues.

The reported onset is the **population** scale times the Pareto onset ratio.
The implied population count k = n times the mixture fraction can be fractional.
Neither quantity gives the exact observed sample cutoff or retained SVD rank.
A raw Pareto win over MP and two atoms carries no complexity adjustment.
A wide near-minimum profile, a grid boundary or a competing win weighs against
a unique exponent. Small layers with ten modes are exploratory throughout.

## Reproduce

Start in the parent `grid/` folder, with WeightWatcher and the two verified input
JSON files prepared as in the [main experiment](../README.md). Python, NumPy,
pandas and a C++17 compiler are required. Missing forward CDFs are built
automatically. The argument is the worker count.

```bash
export PYTHONPATH=.:..:dyadic:${PYTHONPATH}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python dyadic/logbands/study.py 2
python dyadic/logbands/check.py
python dyadic/logbands/summary.py
python dyadic/logbands/package.py
```

For the plot, install matplotlib and run `python dyadic/logbands/plot.py`.
For the additional dense experiment, prepare the complete square CDF bank with
`python bank.py 2` if absent, then run `python dyadic/logbands/dense.py 2` after
the main script. The `dense_*` files cover only the eight Muon final examples
and the 128 controls, with 4,600 shapes and 55 scale choices per shape.

## Files

- [fits.csv.gz](fits.csv.gz) and [controls.csv.gz](controls.csv.gz) carry one row per spectrum and objective. Join on label. The edge flag covers α, population fraction, ratio or offset at either grid limit. The near range profiles α over shapes within 5% of the best Pareto score. It is descriptive.
- The `bins_*.csv.gz` files give observed and expected counts, boundaries and score contributions at every winning Pareto fit. Band count includes overflow. Empty finite interval count excludes overflow.
- [recovery.csv](recovery.csv) compares 16 independent pairs per design in each of two suites. Cutoff hits are within 25% of the population onset. Joint hits additionally require absolute α error ≤ 0.25 and count error ≤ 4. The mean delta compares absolute percentage error with the matched full AD fit, in percentage points. The 95% interval uses 10,000 paired bootstrap draws stratified by design. Test KS and AD use a fresh matrix generated under the same design. These are spectrum discrepancies.
- [nulls.csv](nulls.csv) counts raw Pareto wins for 16 MP and 16 two-atom controls. [groups.csv](groups.csv) and [sensitivity.csv](sensitivity.csv) separate the 151 ten-mode classifiers. Model-specific rows and K/Q summaries exclude these classifiers. [check.csv](check.csv) gives the independent numerical check.
