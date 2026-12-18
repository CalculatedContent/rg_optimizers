# Muon final-checkpoint Silverstein identification study

This isolated **research prototype**, not a WeightWatcher release, uses the exact final Tiny Shakespeare Muon-control checkpoint: seed 1340, 547,250 updates, GitHub Actions artifact 16168360253 from run 48003391297. All eight 128x128 K/Q spectra were verified against the existing K/Q atlas. It tests the cutoff problem rather than forcing alpha toward two.

## Methods

1. Compute paired left/right vector entropy, participation ratio and localization relative to 4,096 dimension-matched Gaussian-sphere vectors. Count modes flagged on either side; set an empirical top-k cutoff and calculate a fixed-cutoff MLE. Do not infer that localized modes are necessarily in an ECS. The OR rule is not a calibrated joint 5% test and is basis dependent.
2. For Silverstein, profile fixed alpha, optimize all three remaining population parameters from independent cutoff, low-fraction and high-fraction starts. Fit with a whole-spectrum Anderson–Darling discrepancy plus the mean conditional Anderson–Darling discrepancy across **the same predeclared windows for every candidate**. Each AD statistic is divided by the number of observations. The windows are anchored to the vector-derived tentative cutoff and vary around it, rather than always using the top 10%. If fewer than ten modes are flagged, use exploratory rank windows and label the absent vector estimate.
3. Evaluate on a denser Silverstein forward grid and report all attempts, including nonconvergence, rank collapse, boundary outcomes, full/conditional KS and log-survival RMSE. Compare a point-mass covariance and two-point-mass covariance (no Pareto tail) on the identical score. Profiles at alpha above 6.5 are exploratory, not a proposed public range. AD is a discrepancy, **not an iid p-value**; the matrix eigenvalues are correlated. No score by itself proves a power-law tail.

## Local K1 results

- 27 localized modes (union of either side/three metrics) give the tentative ECS fraction 0.21094 and fixed-cutoff sample alpha 4.15588; only 7 of the flagged modes are among the 27 leading eigenvalues. Entropy alone counts 17, alpha 5.34354. Strict paired entropy counts zero.
- The prior 1.962 solution is numerically fragile. Explicit seeds (alpha 4.156, k27), (3.979,k28), (4.891,k19) all reached the ceiling in the current forward solver. The new ERG normalization uses an initial fitted exponent and onset; deriving it from the same MLE cutoff is a consistency check, not independent corroboration.
- With shared tentative windows k19, k27 and k28, historical alpha1.962 and alpha6.5 have normalized joint AD 0.021624 and 0.018796. A two-point covariance has 0.012261. 
- 81 nuisance/profile fits identify a nearly flat free-fraction profile from alpha1.5 to 4.5 (joint AD approximately 0.01148–0.01159), but free fitted ranks are only 1–7. Holding the candidate fraction at 27/128 gives substantially poorer scores and favors a steep/no-Pareto covariance over alpha2. These finite searches include budget-limited fits; they establish neither a global optimum nor a valid exponent.
- A deterministic positive control sampled from the Silverstein CDF with alpha2.5, fraction0.25, onset ratio6 recovered alpha2.5 and k32, with joint AD0.001745; the best alpha3 fit had 0.005044. This is a correctly specified quantile sanity check, not finite-sample validation.
- A finite 128x128 Gaussian-Wishart predictive energy score (256 pairs, same random seeds across competitors; log1p quantile features with equal full and top27 weights) favored the historical two-atom model (0.01770) over historical alpha1.962 (0.24106), alpha6.5 (0.03019), and the plain MP fit (0.02351). The best free-fraction alpha3 alternative is close (0.01859) but selects only two modes. The Monte Carlo errors are simulation errors only, not sampling confidence intervals.

**Interpretation:** K1 is unresolved. Neither an approximate alpha of two nor a large number near the upper bound is a scientifically defensible estimate here. A model with no Pareto population can reproduce the spectrum; candidate fractions and exponents are not identified. This does not establish that Muon generally lacks heavy tails.

## Run

Use the pinned WeightWatcher source commit a1672e7d831eb473f03b016faa554cee8cbd3a55 for the research prototype. The Actions workflow downloads the verified existing checkpoint and runs the profile for every final K/Q matrix, plus a positive control. No training is performed. The artifact contains the vector candidates, every fit (including failures), and dependency / source identities.

Do not merge or ship a new default selection rule solely on the strength of K1; assess the matrix suite and synthetic positive and negative controls first.
