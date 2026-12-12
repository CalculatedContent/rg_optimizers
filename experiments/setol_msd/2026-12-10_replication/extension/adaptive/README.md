# Can the Marchenko–Pastur bulk locate the tail?

This exploratory study tests a sharp spectral boundary. It uses spectra alone. No ERG gap, activation, score or label influences the cutoff. It follows the mechanism sensitivity seen in the first simulations. The three candidate bulk families intentionally include the three sharp generators. The draws are fresh, but this is a favorable model comparison.

## Design

The short and long matrix dimensions are M and N. A candidate top k leaves B = M − k smaller modes. The search requires k ≥ 4 and B ≥ floor(M/4), so it cannot recover a shorter tail or a narrower residual bulk. The eigenvalues are squared singular values. Divide each candidate lower prefix by its empirical mean. Search over the following three laws.

- **same** uses an MP law with shape M/N. This describes B dimensions with the long dimension reduced in proportion.
- **ambient** uses B/N, retaining all N samples.
- **censored** uses the bottom B/M fraction of MP at M/N, as if the highest k values had been replaced. For shape c, parameterize λ = 1 + c − 2√c cos θ. The MP probability below the boundary is p = B/M. The conditional mean on that prefix is (θ − sin θ cos θ)/(πp). Multiplying the normalized observations by this conditional mean and dividing the MP CDF by p puts all three cases on the same scale.

The lower-only candidate k_lower minimizes ordinary two-sided KS over that search. It is a descriptive distance. Eigenvalues from the same matrix are dependent. The separate pure-white screen rejects a forced tail when the complete mean-normalized spectrum is within the empirical 95% MP discrepancy from 399 independent white Gaussian matrices of the same dimensions. Boundaries use order statistic 380. This screen sets k_lower, k_fixed and k_joint to zero in compatible cases. The unconstrained ranks in low_forced and k_forced remain available for diagnostics.

For the separate k_joint comparison, add the squared bulk discrepancy in units of 0.5 log(B)/B and the squared upper Pareto discrepancy in units of 0.7/√k, then minimize. This heuristic reflects rigid MP eigenvalue counts and noisier independent upper order statistics. The units are trial choices. k_fixed restricts the lower-only search to the same-aspect law. The upper Pareto fit at rank k has excess sum S = Σ log(λᵢ/λₖ). The corrected slope alpha_lower = 1 + (k − 2)/S is unbiased for a fixed sample of k independent unbounded Pareto draws using its sample minimum. Selection on the spectrum, smooth crossover and correlated eigenvalues can invalidate that guarantee. alpha_joint is the uncorrected MLE, and alpha_bias_corrected applies the same correction at the joint rank.

## Evidence

Each synthetic design uses 25 replicates at each shape, planted fraction and exponent. Shapes are 128 × 128 and 300 × 784. The planted counts are 10, 30 and 60, rescaled proportionately for 300. Density exponents are 1.6, 2 and 2.75. Each sharp case samples B background eigenvalues from one of the three real Gaussian covariance models, then adds k independent Pareto draws whose support begins exactly at the last background value. This produces a sharp onset with no extra gap. The smooth case multiplies k row variances by Pareto draws before sampling. Its observed eigenvalues have no planted cutoff. The white controls have neither tail nor exponent.

- On 1,350 sharp trials the average absolute rank errors are 36.95 for WW, 2.67 for the three-family lower fit and 8.05 for the joint criterion. The lower estimator is within two modes in 923 trials versus 246 for WW. Searching the background alone is effective when one of the families is correct.
- On 200 separate white trials, 193 return zero after the null screen. Fifteen smooth covariance cases also return zero. White compatibility cannot exclude weak signal.
- An off-model check scales rows of the same-aspect white bulk by lognormal factors. At standard deviation 0.2 for the log of the population variance, absolute rank errors average 4.15 and 10.49 for square and rectangular cases. At 0.5 they rise to 19.66 and 45.97. This is a large loss of accuracy for an estimator targeted at white background spectra.
- On the trained layers near two, median absolute gaps to ERG were 31, 4.5, 17 and 96 for SGDM 20k, AdamW 20k, SGDM 100k and MNIST FC1. WW had gaps of 12, 16, 17 and 9. Trained matrices have no known true onset. The comparison does not establish that ERG estimates ground truth.

## Uncertainty and the conditional estimator

The lower_span diagnostic is the range of ranks with lower KS within one empirical CDF step of the best value, including disconnected alternatives. The analogous span column uses one unit of joint cost. Neither is a confidence interval. guard.py calibrates the 97.5th percentiles of B × KS_bulk / log(B) and √k × KS_tail on the first 12 sharp replicates per design cell. The screen requires both bounds, a nonzero rank and a lower span no larger than half the fitted rank. Changing the tolerances changes acceptance. This exploratory screen was designed after inspecting aggregate simulation results. The separate mismatch column is a loose joint-fit diagnostic, independent of this screen.

Among the remaining 702 sharp draws, 312 pass. Just 25 of 450 smooth draws and none of 200 white controls pass. All five near-two MNIST FC1 spectra fail the body check. Even a pass does not guarantee a useful cutoff. A diagnostic hybrid uses the corrected lower slope for passes and the MSD fourth-order slope otherwise, only where a population exponent is known to exist. On the 702 sharp draws its error is 0.192 versus 0.223 for MSD alone. On smooth data the change is negligible (0.357 versus 0.358). It is slightly worse on the strongest row heterogeneity. A white-compatible spectrum should carry an abstention flag. The synthetic hybrid comparison deliberately keeps the fallback value on weak known-signal cases for complete paired coverage.

## Files and reproduction

Use Python 3.12 with NumPy, SciPy and pandas as in the parent experiment. Keep this directory under extension/ with the mnist/scan.py and weightwatcher_msd.py modules in the replication tree. The trained comparison also needs runs/*/{esd.npz,ranks.csv} and the original mnist/results directory. The package tables can be read without rerunning.

~~~bash
python calibration.py
python adaptive.py
python stress.py
python trained.py
python guard.py
python check.py
~~~

The compressed trial tables have one row per matrix. summary.csv, by_size.csv and stress_summary.csv give paired comparisons. Alpha MAE columns omit screened-out slopes and have different coverage. paired.csv provides the valid counts and comparison of the exploratory hybrid. trained.csv and trained_guard.csv join on cohort, seed, learning rate where applicable, and layer name. The 420 trained projections comprise 360 character-model projections and 60 MNIST matrices. Fractions of accepted spectra have no implication for downstream accuracy or generalization.
