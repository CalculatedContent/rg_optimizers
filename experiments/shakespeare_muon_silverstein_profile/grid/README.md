# Where does the tail begin? A Silverstein grid search on Muon K and Q

**The choice of distance changes which part of the spectrum the fit calls a tail.** For Muon L1 K, full KS chooses a Pareto component with 122 of 128 population modes and hits the α ceiling. A criterion that adds upper-tail Anderson–Darling (AD) selects a single mode and α = 1.90. Both explanations are fragile. The grid yields no defensible point estimate for this matrix.

This research experiment uses the patched WeightWatcher 0.9.3 [forward solver](https://github.com/CalculatedContent/WeightWatcher/blob/a1672e7d831eb473f03b016faa554cee8cbd3a55/weightwatcher/WW_silverstein.py). It changes no WeightWatcher defaults. The eight [frozen spectra](spectra.json) are ascending squared singular values of the final 128 × 128 Tiny Shakespeare Muon-control K/Q matrices, seed 1340, step 547250, zero-based blocks. They match the [atlas](https://github.com/CalculatedContent/rg_optimizers/blob/experiment/kq-atlas-093/experiments/kq_atlas/results/Muon-control.jsonl) and the extracted checkpoint. The eight matrices share one training run. They cannot establish an optimizer effect.

## Find the onset and exponent together

Write the population covariance distribution as a point mass at scale s with weight 1 − k/128 and a Pareto component with weight k/128, lower endpoint t = sr and density proportional to λ^(−α) above t. The Silverstein map predicts the sample CDF F. For each criterion, minimize over **all four** parameters (α, k, r, s). Every exponent competes. No term rewards closeness to two. Slope MP supplies the separate production baseline, with no restriction around it in this search.

* [bank.py](bank.py) evaluates 21 α values from 1.10 to 6.50, 21 counts from 1 to 127 and 10 onset ratios from 1 to 20. It uses the CPU forward map, 52 float64 bisections, the WW 130-node stratified tail quadrature and 2,048 bulk knots. Solve each dimensionless shape once and use F(x/s) for scale.
* [search.py](search.py) varies log scale over 55 offsets from −1.6 to 1.6 about the model-to-data median match, with extra resolution around zero. Each spectrum gets **242,550 Pareto candidates** plus 10,450 alternatives, including pure MP and two covariance point masses. Both alternatives lack a Pareto tail. Rank candidates separately by each score. Keep the smallest score per family and profile out all other parameters at each α. The 5% profile band describes sensitivity and carries no confidence level. Grid order breaks exact ties.
* An observed cutoff has a different meaning. For a sample-only check, [baselines.py](baselines.py) scans every observed threshold u with h strict exceedances, computes α = 1 + h / Σ log(x/u) above u, and chooses u by conditional KS, AD or AD/h. This excludes the threshold itself. On K1, changing minimum h from 10 to 11 moves the KS choice from (u = 22.318, h = 10, α = 8.340) to (15.487, 25, 4.295). An inclusive WW MLE convention gives a different result. The Silverstein population count k need not equal h. The k-th largest eigenvalue in [winners.csv](results/winners.csv) is a rank proxy only.

### Five losses on the same candidates

Let D be the two-sided KS supremum at both sides of every empirical jump. Let A be the Anderson–Darling statistic divided by sample size. For each h in {13, 26, 39}, condition on the same h largest observations for all candidates, taking the next lower eigenvalue as u. Use (F(x) − F(u))/(1 − F(u)) above u. This prevents a candidate from improving its score merely by changing the scoring window. Each of the three windows is a diagnostic, independent of the candidate's proposed onset.

| Rule | Loss minimized |
|---|---|
| Full KS | D on all 128 eigenvalues |
| Full AD | A on all 128 eigenvalues |
| Tail KS | Mean conditional D over the three windows |
| Balanced KS | Half of full D plus half the mean of conditional D multiplied by √(h/128) |
| Joint AD | Full A plus the mean conditional A |

AD gives extra weight to CDF errors near both ends. The balanced KS weights address the differing sample sizes heuristically. The overlapping windows reuse data. AD logs use CDF clipping at 10⁻¹² and 1 − 10⁻¹². Tail scores are infinite for a window with predicted survival ≤ 10⁻¹². Full scores remain eligible. No iid p-values are used. The reference windows, weights, grid limits, tolerances and controls are exploratory choices.

## L1 K under five losses

![K1 full CDF residuals and log-log rank curves](results/K1_fits.png)

| Selector | Pareto α | k | Population onset t | Full KS | Mean tail KS | Best family by selector |
|---|---:|---:|---:|---:|---:|---|
| Full KS | 6.50 | 122 | 6.668 | .02008 | .11474 | Two atoms |
| Full AD | 6.50 | 122 | 6.690 | .02128 | .11650 | Two atoms |
| Tail KS | 6.50 | 1 | 7.924 | .03107 | .08689 | Two atoms, near tie with MP |
| Balanced KS | 6.50 | 127 | 6.384 | .02469 | .09963 | Two atoms |
| Joint AD | 1.90 | 1 | 8.167 | .03018 | .09059 | Pareto |

The two-atom solution has **16.2% lower full KS** than the best Pareto candidate (.01682 vs .02008). Its scale ratio also reaches the search limit of 20. At continuous scale, full KS still favors two atoms (.01620 vs .01978). A raw win on one observed matrix does not identify the true covariance distribution.

![Profile loss and selected mass for every exponent](results/K1_profiles.png)

The joint AD profile puts α = 2 just **0.052%** above the best loss, with α = 6.5 only **0.61%** above it. Raising minimum k to 2, as in the WW acceptance rule, moves the grid minimum to α = 2.75 (+0.25% loss). Raising it to 10 gives α = 5 (+2.02%). With windows 14/28/42, the two-atom model beats the Pareto grid even under joint AD. This is weak identification of the tail fraction and exponent.

The [historical fits](results/historical.csv) also reverse order. Switching from α = 1.962 to 6.5 lowers full KS by 16.7%. Switching back lowers mean tail KS by 9.2%. The [original replay](https://github.com/CalculatedContent/rg_optimizers/tree/experiment/kq-atlas-093/experiments/kq_atlas/muon_l1k) used a different scoring window. The earlier fixed-α profiles also used different windows. All comparisons here use common inputs and scores.

## Does the starting point survive a free fit?

[restart.py](restart.py) runs each grid winner as an explicit single starting vector for the public WW CDF fit with α free. This step changes the objective to WW's robust CDF loss. It tests initialization sensitivity separately from grid selection. The five starts can coincide. Each column below shows the grid-selected Pareto α before refinement. Upper-bound hits and single-mode fits are diagnostic.

| Matrix | Full KS | Full AD | Tail KS | Balanced KS | Joint AD | Single-start WW outcomes |
|---|---:|---:|---:|---:|---:|---|
| K0 | 2.0 | 2.0 | 6.5 | 2.0 | 5.0 | All five converge to 1.8377–1.8405, k = 84 |
| K1 | 6.5 | 6.5 | 6.5 | 6.5 | 1.9 | Three rejected, one 6.4995, one 1.1595 |
| K2 | 6.5 | 6.0 | 6.5 | 6.5 | 3.0 | Three rejected, two above 6.49 |
| K3 | 6.5 | 6.5 | 6.0 | 5.5 | 1.8 | Three rejected, two above 6.49 |
| Q0 | 2.1 | 2.1 | 4.0 | 2.5 | 3.5 | All five converge to 1.980–1.986, k = 82 |
| Q1 | 6.5 | 6.5 | 6.0 | 6.5 | 6.5 | Four rejected, one 6.49994 |
| Q2 | 6.5 | 6.5 | 6.0 | 6.5 | 6.5 | All rejected |
| Q3 | 6.5 | 6.5 | 6.5 | 6.5 | 6.5 | All rejected |

[Free-fit records](results/restart.csv) show 23 of 40 attempts unresolved by WW. Six more land within 0.01 of the upper bound, a descriptive warning. On K1, the joint AD start reaches α = 1.159 with a population onset of 130.56, well above the observed maximum of 31.74. [Production defaults](results/baselines.csv) start at Slope MP in all eight cases and return K0 = 1.841, Q0 = 1.987 and Q1 = 6.49997. Five are unresolved. Q1 barely clears the software's bound check.

## Which distance recovers a known cutoff?

For each design, generate 16 independent training and test **pairs** of square Gaussian matrices with column variances τ/128. Score only on the training matrix for selection. Test the resulting fit on a fresh matrix from the same design. The three Pareto designs have unit bulk scale and (α, k, t) equal to (2.5, 32, 6) for clear separation, (3.25, 29, 4.7) off the grid, and (2, 6, 1.2) for bulk overlap. Each suite has 48 pairs. The first uses fixed Pareto midpoint quantiles for τ. The second draws k independent Pareto values anew for each matrix. An additional 32 pairs have pure MP or two-atom covariance (32 upper atoms at 6). All simulations use the same grid as the real data.

| Rule | Mean absolute onset error, midpoint / random | Mean absolute α error, midpoint / random | α within 0.25, midpoint / random | Pareto beats both alternatives on nulls |
|---|---:|---:|---:|---:|
| Full KS | 16.0% / 21.3% | .994 / 1.455 | 18 / 18 | 5 of 32 |
| Full AD | 15.3% / 20.5% | .283 / .758 | 31 / 18 | 4 of 32 |
| Tail KS | 20.1% / 35.4% | .499 / 1.008 | 27 / 16 | 7 of 32 |
| Balanced KS | 18.0% / 36.2% | .754 / 1.004 | 17 / 20 | 5 of 32 |
| Joint AD | 19.7% / 27.0% | .210 / .804 | 37 / 19 | 3 of 32 |

![Midpoint controls and model comparison on nulls](results/controls.png)

Full AD reduced mean absolute exponent error relative to full KS by **71.5%** on midpoint spectra and **47.9%** on random tails. The mean onset advantage was much smaller. For random tails, full AD minus KS was −0.84 percentage points with a paired bootstrap 95% interval of −8.68 to +6.32 points. Joint AD recovered α within 0.25 on 37/48 midpoint spectra and 19/48 random spectra. The rare large errors matter. On the off-grid midpoint design, tail KS recovered α within 0.25 on 10/16 versus 1/16 for full AD.

For a simultaneous hit we required |Δα| ≤ .25, |Δk| ≤ 4 and relative onset error ≤ 25%. Joint AD had 33/48 midpoint hits versus 16/48 for full KS. On random tails the counts were 15/48 and 18/48 respectively. These descriptive tolerances were chosen for the comparison. The [paired bootstrap](results/paired.csv) uses 10,000 resamples of whole matrix pairs within design, preserving pairing across methods. It does not measure uncertainty across real training seeds. Raw family wins use no complexity penalty. They are not calibrated hypothesis tests.

**Recommendation.** Use full AD as a candidate selector alongside full KS, then examine conditional scores and the profiled range of k and α. Full AD kept mean held-out full KS close to the full KS selector (.02513 vs .02510 on random tails). Joint AD helps expose disagreement, but can fit the upper spectrum with very few modes. Retain unresolved outcomes when boundary solutions, alternative covariance models and flat profiles make a point estimate unjustified. No score demonstrated a decisive improvement in onset recovery.

## Reproduction

The [Actions workflow run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50212667794) replays the primary grid, controls, sensitivity analyses and baselines. The tables and plots here were generated locally. Run these commands from this directory with Python 3.12 in a clean environment for the full study, including the added random-tail stress test and single-start restarts.

```bash
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8 pytest
git clone --filter=blob:none --no-checkout https://github.com/CalculatedContent/WeightWatcher.git source
git -C source checkout a1672e7d831eb473f03b016faa554cee8cbd3a55 -- weightwatcher
mkdir -p minimal/weightwatcher
cp source/weightwatcher/WW_{silverstein,sharp_mp,fit_backends}.py minimal/weightwatcher/
touch minimal/weightwatcher/__init__.py
export PYTHONPATH="$PWD/minimal" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m pytest -q test_search.py
python bank.py 4
python search.py 4
python validate.py
python baselines.py
python restart.py 4
python window_check.py
python random_tail.py 4
python paired.py
python analysis.py
```

[Profiles](results/profiles.csv) · [Scale bisection](results/continuous_scale.csv) · [Count restrictions](results/sensitivity.csv) · [Window perturbations](results/K1_windows.csv) · [Conditional scores](results/windows.csv) · [Simulation summary](results/recovery.csv) · [Midpoint draws](results/controls.csv) · [Random draws](results/random_tail.csv)

For the continuous-scale check, each candidate's positive and negative KS deviations move in opposite directions with log scale. Bisect their crossing for 36 iterations. This changes the full-KS α for Q0 from 2.1 to 2.5, while the K1 optimum remains at 6.5. The search is exhaustive over the declared finite grid only. The cached CDFs and scale-minimized score array can be regenerated and are omitted from Git.
