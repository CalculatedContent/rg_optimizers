# Appendix draft: spectral crossover and fixed-cutoff rank consistency

**Status: protocol, not experimental conclusions.** The first replay pins
WeightWatcher master at c39842e9f95d61a4585a013ccb1b243221d076d6
(PRs 410–411); PR 412 is evaluated separately once its precision change is
available. Preserve the original estimator paper text until replay results
have been checked.

## Fixed-cutoff rank check

Let the positive eigenvalues of a weight correlation matrix be ordered
\(\lambda_{(1)}\ge\cdots\ge\lambda_{(M)}\). For an ideal Pareto density
\(\rho(\lambda)\propto\lambda^{-\alpha}\) with \(\alpha>1\), integration
gives \(\Pr(\Lambda\ge \lambda)\propto\lambda^{1-\alpha}\).
Consequently \(\lambda_{(r)}\propto r^{-\beta}\), where
\(\beta=1/(\alpha-1)\). In particular, \(\alpha=2\) corresponds to
\(\beta=1\). At each method's *existing empirical cutoff*, estimate the
rank slope by regressing \(\log\lambda_{(r)}\) against \(\log(r-1/2)\),
with the cutoff included and nonpositive modes excluded. Do not change
the cutoff or select a preferred alpha. Report the number of retained
modes, \(\hat\beta,\ 1+1/\hat\beta\), log-space RMSE, R-squared and the
IQR of local rank slopes. Fewer than eight modes are flagged rather than
fitted. Rank regression is a different fitting procedure, not independent
sample evidence; its finite-order statistics are correlated. In
Silverstein fits the population exponent must not be identified with the
empirical rank exponent in a finite, overlapping spectrum. A difference
is descriptive, not a rejection test. Compare against the implied sample
CDF in a subsequent calibration.

## Crossover and shape

A change of local logarithmic PDF or survival slope may signal the
transition between random bulk and correlated tail. On a uniform
log-eigenvalue grid estimate the log-coordinate density, transform it
back to density per eigenvalue (including the Jacobian), and calculate
log-slope and curvature. Compare a smoothed survival curve, with
predeclared log-bandwidths 0.12, 0.24 and 0.48, and retain the strongest
absolute curvature candidate away from endpoints. An independently
constructed empirical CCDF derivative and sustained-slope plateau check
remain required in the next stage; the integrated smoothed density is
not an independent curve. Compare their locations to the fixed estimator
cutoffs and MP upper edge. A curvature peak is not a proof of a tail
onset, especially under bulk-tail overlap.

For the MP law, \(q=M/N\le1\), the lower edge is proportional to
\((1-\sqrt q)^2\). At \(q=1\) it reaches zero and the continuous density
has an inverse-square-root hard-edge singularity. This lower-spectrum
feature is not itself a heavy *upper* tail. Broad rank ranges, finite
size, normalization, and overlapping components may bias apparent upper
tail slopes; isolate shape effects using matched Gaussian and
population-spiked/Pareto controls. Record numerical rank at the existing
relative tolerance, energy entropy rank and 99% energy rank separately.
Do not equate an effective-rank deficit with literal algebraic rank loss.
Possible links to interpolation/double descent are hypotheses; identifying
double descent would require a model-capacity/sample-size sweep and
held-out error measurements, not a single weight spectrum.

## Vector and trap validation

Compute left and right entropy only from recovered original matrices,
with checkpoint identity and eigenvalue agreement checked against
archived spectra. A Haar-vector entropy benchmark gives a descriptive
screen; the initial offset of 0.15 nats below the Haar mean is not a
calibrated significance test. Calibrate its false positives with
dimension-specific null samples and account for dependent directions.
Report low-entropy recall at the fixed cutoff and the low-entropy modes
outside it. Low entropy does not necessarily imply useful correlations.

Use the existing WeightWatcher correlation-trap procedure on centered
entry permutations where supported. For stability, inverse-permute each
candidate rank-one *matrix* back to original coordinates before matching
candidate contributions across independent permutations. Entry
permutations cannot in general be inverted on a left/right vector
separately. Compare reconstructed contributions by normalized Frobenius
overlap and original singular-subspace projections; use a subspace
comparison for near-degenerate modes. Distinguish reproducible trap
structure from evidence of harm, which requires ablation and functional
evaluation. Missing weights are not negative trap results.

Report results by family, seed/checkpoint, matrix shape, and alpha
stratum, with explicit attempted/resolved denominators. Do not optimize
any cutoff or threshold toward alpha=2. Keep benchmark artifacts separate
from production code and the earlier paper replay.
