# Modern-29M cutoff and population case studies

The script takes the original positive eigenvalues at the minimum recorded validation perplexity (step 43,452), trained with AdamW, seed 42. No original fit or bootstrap output is an input. The two matrix choices and count thresholds come from the original case-study design. We use the exact estimator files from WeightWatcher 0.9.3 commit 13301de90abbefe97aafc47989fe060d699aea3b, including the float64 precision patch. The replay checks five source blob identities and the SHA-256 of spectra.npz.

From the paper directory, with the pinned checkout installed, run

    python analysis/case/replay.py analysis/data
    python analysis/case/grid_check.py
    python analysis/case/plots.py figures

The scripts require Python 3.12, NumPy 2.3.5, SciPy 1.17.0, pandas and matplotlib. Use the pinned estimator sources rather than a wheel with the same version string from a different revision. If your spectra.npz is in another folder, substitute that directory for analysis/data. The validation input lives at https://github.com/CalculatedContent/rg_optimizers/tree/828c3bb5c0c876b88aced93019ec807213276300/experiments/wiki103_29m_sharp_mp/ww091/adamw_full_seed42/results/step-00043452

- results.csv distinguishes a model onset, an observed diagnostic threshold, the lowest value included in the test, the number tested and the number retained. The separate KS on each method’s own window tests a direct Pareto slope. Silverstein’s full CDF uses its sample prediction. Empirical probabilities use midpoint ranks.
- counts.csv shows expected numbers strictly above the original thresholds under each fitted sample law. The WWFit count is conditional on the observed number above its threshold. The other methods predict counts from their complete fitted CDFs.
- starting_points.csv compares the 0.9.3 default to a single start at its center and to changing only the alpha center to 2.4. Other seed coordinates come from the Slope MP fit for all variants. The upper-decile conditional KS is the in-sample selection criterion. It differs from each method’s direct Pareto test KS.
- profile.csv repeats the 0.9.3 search with each proposed exponent fixed, using seven starts for the remaining parameters and the same held-constant upper-decile window for comparisons. rmse_sensitivity.csv is a separate analysis. It retains three starts and plain least-squares CDF error from the earlier research protocol, now using the 0.9.3 forward solver. The new fit, a generic 25% tail and a 50% tail at the median provide the three starts. Never interpret this sensitivity analysis as the production objective.
- The two base CSVs contain 24 log bins and average densities from the curves. Their _cdf.csv companions contain the measured eigenvalues with empirical and predicted probabilities, without binning.

The analysis does not estimate a ground-truth population exponent from these trained weights. The 360-draw bootstrap is computed by the separate bootstrap workflow.

The Silverstein sample CDF returned by the fit uses 40 midpoint quantiles. Its upper-decile selection score uses a separate dyadically stratified integration grid with 130 tail quantiles and 2,048 bulk grid points. grid_check.py recomputes the latter on each full spectrum with the *same* fitted parameters, confirms its conditional KS against the recorded selection score, and reports the sensitivity of predicted extreme counts. Zero mass at an extreme under a finite grid does not establish a finite endpoint for the assumed Pareto distribution.
