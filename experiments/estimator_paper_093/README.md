# Finding the cutoff in neural weight spectra

This directory contains the new WeightWatcher 0.9.3 experiments. All estimator runs target CalculatedContent/WeightWatcher at 13301de90abbefe97aafc47989fe060d699aea3b. This is the float64 precision fix merged in #412. The version string alone does not identify the numerical solver.

Training checkpoints, data and seeds are held fixed. Prior fit outputs are excluded from the new estimators. Retain all failures and boundary statuses in coverage denominators. The population fit starts from the Slope MP joint fit and may change the exponent and the population onset. It does not use a post-hoc Hill estimate at the upper edge.

The stages job tests every block of Modern-29M at step 43452, seed 42. It fits the default, a single start, a change to the alpha center alone and a fit with alpha held fixed. Selection scores are in-sample. No author website updates, package releases or changes to model weights are involved.
