# Does Anderson–Darling improve cutoff selection in WWFit and Slope MP?

**Ordinary AD selected short tails in WWFit.** With free cutoff selection, five of eight Muon matrices had fewer than ten strict exceedances under AD. On L1 K, AD selected the largest seven eigenvalues above 23.586 and α = 10.150. The native WWFit KS rule used ten above 22.318 and α = 9.074. Applying the same minimum of ten to both selectors eliminates that difference. With a minimum of eleven, KS and AD diverge again.

This local CPU experiment uses the eight [spectra](../spectra.json) from the final Shakespeare Muon-control checkpoint (seed 1340, step 547250, blocks 0–3) and [WeightWatcher 0.9.3](https://github.com/CalculatedContent/WeightWatcher/tree/a1672e7d831eb473f03b016faa554cee8cbd3a55). The AD variants are research code. No production estimator changed. AD denotes Anderson–Darling. A separate sensitivity check restricts candidate cutoffs to at least the 80th percentile, recorded as p80plus.

![Cutoff comparison in 96 controls and one trained matrix](comparison.png)

## Trained matrices

Each entry gives a fitted PDF exponent. WWFit compares the same candidate set with at least ten strict exceedances. The MP fits use the two original starting vectors. Each α was estimated from the data.

| Matrix | WWFit KS | WWFit AD | WWFit AD/h | Slope MP | Slope MP with AD | MP + Pareto, AD only |
|---|---:|---:|---:|---:|---:|---:|
| K0 | 6.162 | 6.162 | 6.162 | 1.744 | 1.764 | 1.675 |
| K1 | 9.074 | 9.074 | 9.074 | 1.153 | 1.550 | 6.334 |
| K2 | 6.586 | 6.860 | 6.860 | 1.281 | 1.110 | 6.313 |
| K3 | 5.172 | 5.636 | 5.636 | 3.042 | 3.206 | 3.150 |
| Q0 | 2.028 | 4.418 | 1.866 | 1.904 | 1.927 | 1.839 |
| Q1 | 7.618 | 7.618 | 7.618 | 1.418 | 1.225 | 6.500 |
| Q2 | 5.785 | 8.604 | 4.691 | 6.500 | 6.500 | 6.111 |
| Q3 | 7.727 | 7.727 | 7.727 | 6.500 | 6.500 | 3.921 |

MP values near 6.5 are at or close to the search ceiling. Numerical convergence does not establish tail identification. On K1 the Slope MP + AD onset moved from 20.917 to 0.000129 when allowed eleven starts, and α moved from 1.550 to 1.165. Both fits gave a contiguous posterior tail of one mode. AD alone moved from 6.334 to 1.202 with extra starts. The onset can lie below the smallest eigenvalue while most mass remains in the MP component. On Q0, ordinary AD reduced the MLE tail from 37 to 10 strict exceedances, whereas per-point AD chose 47. The sample onset and posterior component assignment are different quantities.

## Cutoff accuracy on known spectra

Generate 32 independent spectra for each (α, Pareto count, onset) of (2.5,32,6), (2,16,1.2) and (2,6,1.2). Combine k independent Pareto eigenvalues with the eigenvalues of a square Gaussian Wishart bulk of dimension 128−k and unit scale. The bulk and Pareto samples are independent. The same spectra are passed to every rule. This matches an additive mixture of sample spectra, unlike the [Silverstein population experiment](../README.md). The sparse design has fewer than ten generating tail modes. Overlap allows bulk modes above the true onset. WWFit's minimum of ten can disadvantage it here. Conclusions apply to the simulated settings and cannot give the true tail of a real matrix.

| Selector | Mean absolute cutoff error | Cutoff within 25% | Mean absolute α error |
|---|---:|---:|---:|
| WWFit KS | 47.26% | 43/96 | 1.149 |
| WWFit two-sided KS on strict exceedances | 41.49% | 44/96 | 1.071 |
| WWFit AD | 69.66% | 24/96 | 1.458 |
| WWFit AD/h | 44.91% | 38/96 | 1.171 |
| Slope MP | 17.94% | 75/96 | 0.491 |
| Slope MP with AD | 18.21% | 76/96 | 0.469 |
| MP + Pareto, AD only | 17.52% | 80/96 | 0.412 |

Ordinary AD increased WWFit's mean absolute percentage cutoff error by 22.4 percentage points (paired 95% interval +15.8 to +29.3). Dividing AD by h reduced error by 2.35 points (−9.52 to +3.95). Replacing the Slope MP CDF term changed cutoff error by +0.27 points (−1.25 to +2.06). Fitting the mixture solely by AD reduced mean absolute exponent error by 16.1%, but its cutoff change was −0.42 points (−2.90 to +2.26). The intervals use 10,000 paired bootstrap draws of whole spectra within each design. The 25% tolerance is descriptive. No inference across real training seeds is possible.

## Method and reproducibility

* [WWFit](mle.py) retains the original inclusive MLE for each observed lower endpoint u. If h samples exceed u, the numerator of α−1 is h+1. Native KS uses the WWFit left empirical CDF. Ordinary AD, AD/h and a two-sided KS control score only the h strict exceedances because the fitted Pareto CDF is zero at u. The observed u always remains part of the original MLE fit. Dividing by h changes rankings across cutoffs. All eight unrestricted native results reproduce the atlas. [All cutoff choices](mle.csv).
* [MP ablations](mp_ad.py) reproduce the public Slope MP estimates before changing the loss. The original objective combines a CDF residual with log-survival slopes and upper log survival. For AD + slope, replace only that CDF term with the exact normalized AD discrepancy up to an additive constant and a scale factor chosen to match the original quadratic curvature at CDF 0.5. With midranks u and model CDF p, AD/n differs from 2 mean KL(Bernoulli(u) || Bernoulli(p)) by a data-independent constant. Invert the solver's soft L1 transformation for that term. Clip CDF logarithms at 1e−12 and 1−1e−12. The AD-only variant removes slope and log-survival terms. All use the same free effective aspect ratio, scale, exponent, onset and mixture weight. The first two starts reproduce WW's search, with eleven total starts for the separate sensitivity analysis. [Winners](mp.csv) and [attempts](starts.csv). Compare AD and KS across objectives, not raw solver costs.
* [Optional MLE + MP hybrid](hybrid.py) takes each observed threshold with h ≥ 10 and the associated WWFit α. For each pair, search 121 bulk scales and a discrete weight grid at square aspect ratio. Score the full mixture by KS and AD. On K1 full AD picks the smallest observed eigenvalue, α = 1.109, and a 4% Pareto weight. The conditional MLE attributes all exceedances to the tail even when the fitted mixture assigns most of them to the bulk, so the hybrid is exploratory. [Hybrid results](hybrid.csv).
* [Control generator](controls.py), [individual trials](controls.csv), [summary by design](control_summary.csv), [paired differences](paired.csv), [verification and plot](audit.py). Simulation comparisons use two starts and include returned bound hits. All simulated MP fits in the summary converged.

Run in this directory with Python 3.12 and a clean environment.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8 powerlaw==2.0.0
git clone --filter=blob:none --no-checkout https://github.com/CalculatedContent/WeightWatcher.git ../source
git -C ../source checkout a1672e7d831eb473f03b016faa554cee8cbd3a55 -- weightwatcher
mkdir -p ../minimal/weightwatcher
cp ../source/weightwatcher/{WW_sharp_mp,WW_fit_backends,WW_powerlaw,constants}.py ../minimal/weightwatcher/
touch ../minimal/weightwatcher/__init__.py
export PYTHONPATH="$PWD/../minimal" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python mle.py
python mp_ad.py
python hybrid.py
python controls.py
python audit.py
```
