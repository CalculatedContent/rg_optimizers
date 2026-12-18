# Paired cutoff refits with WeightWatcher 0.9.3

This rerun uses CPU float64 from [13301de9](https://github.com/CalculatedContent/WeightWatcher/tree/13301de90abbefe97aafc47989fe060d699aea3b). The release number alone does not identify the precision patch. The five estimator files are unmodified and checked by Git blob ID. The data come from [the frozen spectrum archive](https://github.com/CalculatedContent/rg_optimizers/tree/9e3a78f2df21251d6e21cf2a6bdeba5cda758c56/experiments/silverstein_stability/paper092). Only input spectra, identities, seeds and the reference null specification are read. All observed cutoffs and exponents are recomputed. We require each historical null to reproduce its specified cutoff and exponent before resampling.

## Design

Each matrix contributes 360 draws, with the exact paired seed and sampling order from the original paper. There are 837 matrices in the first study, with 12 VGG, 75 verified peak-accuracy SETOL, 360 Fashion-MNIST and 130 per Shakespeare optimizer. The Modern-29M study uses all 43 matrices at validation minimum, plus the last key and query at each of the train and test minima. This makes 884 spectra and 318,240 draws. Modern-29M uses the original WWFit and Thamm MLE cutoff searches. The other cohorts use the historical Thamm MLE. All groups fit Slope MP and Silverstein.

For each draw the historical MLE supplies a resampled empirical bulk and continuous Pareto tail. Each method with an eligible observed statistic reselects its cutoff and refits from scratch on the same simulated eigenvalues. Slope MP tests above the larger of the fitted Pareto onset and the upper MP edge. Its reconstruction count uses posterior membership. Silverstein uses the default Slope MP initializer, bounded local starts, CDF optimization, and common upper-decile selection. Its tested sample tail consists of the leading modes implied by the population fraction. We record the seed exponent, winning starting value, final exponent, population onset, empirical cutoff, number of valid starts and failures where available. An unresolved boundary is a failure. The upper-decile selection KS, the model CDF KS and the testing KS are separate statistics.

The shared scoring rule is the two-sided conditional KS after conditioning on the smallest tested observation and omitting it from the empirical CDF. A joint fit with fewer than ten tested modes is unavailable. Failed refits contribute the interval [(1+h)/(B+1), (1+h+b)/(B+1)], with h exceedances and b failures. A pass requires the lower bound to reach 0.05. The common generator tests compatibility with the historical semiparametric reference. A non-rejection cannot establish the true cutoff or population exponent. Eigenvalue dependence is lost under independent resampling.

The VGG sensitivity study is separate. It refits the historical xmax-normalized MLE and Slope MP for 12 layers, full and with one largest eigenvalue dropped, on 7 independent 360-draw batches per panel. The Slope MP fitted exponent is held unchanged when conditioning its reported CDF on xmax. There are 60,480 shared sensitivity draws. Slope MP uses the resolved shape after trimming. The 360-draw primary VGG comparison is the one that includes Silverstein.

## Verification and artifacts

In the workflow, the smoke test verifies all 884 spectrum hashes and historical MLE parameters. It fits four controls including one 10-mode output and reruns one paired draw each. The 16 observed jobs produce the `boot093-primary` artifact after validation. Each of 192 refit jobs writes 3 waves of 120 draws. The first two have separate intermediate checkpoint artifacts. The full `boot093-refits-*` artifacts contain all three files, the SHA-256 digest for each sampled spectrum, and the shard-level table. The collector validates all replicate indices, active methods and sample digests before producing `boot093-final`. Its summary is conditional on all estimators producing eligible observed tests within the corresponding study. Consult coverage.csv for the full denominators. The separate 24 VGG jobs produce `boot093-sensitivity-summary`.

For a local smoke test in this directory, use Linux x64, Python 3.12, curl and a C compiler.

```sh
python -m pip install numpy==2.3.5 scipy==1.17.0 pandas==2.2.3 matplotlib==3.10.8 powerlaw==1.5
python prepare.py
python runner.py smoke --out test
```

To replay shard 0 after downloading `boot093-primary` into `inputs/`, run the following commands. Reuse completed wave files from the same run in `results/` if recovering from interruption. Exact numerical and Monte Carlo results can vary across CPU and BLAS implementations.

```sh
python runner.py draw --index 0 --wave 0
python runner.py draw --index 0 --wave 1
python runner.py draw --index 0 --wave 2
```

The final collector uses `python runner.py collect` when the 192 complete shard artifacts and `observed.csv` have been extracted into `inputs/`. The VGG sensitivity collector uses `python runner.py sensitivity-pool` with all 24 historical artifacts there.
