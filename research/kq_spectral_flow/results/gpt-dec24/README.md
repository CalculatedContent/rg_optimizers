# GPT decoder audit · run 51640663504

12 repositories, 77 distinct checkpoint file hashes, 154 verified result CSVs. Archive contains original job ZIPs including metadata, CSVs, pickles and environment records. Reassemble split archives with `cat 11.zip.part* > 11.zip` and likewise for 12. Verify with `sha256sum -c SHA256SUMS`. Run analyze.py then plot.py with Python, pandas, numpy and matplotlib. Job number maps to the job column.

GPT77.csv has 4 scopes per snapshot and estimator. All covers the matrices measured by WeightWatcher. KQ pools K and Q. Only numbered steps are used for training plots. Do not interpret seeds, optimizer controls, language variants, final or best files as a time sequence. These artifacts provide no aligned evaluation loss or perplexity.

For each estimator, valid means successful finite positive alpha. Tail weights use num_pl_spikes / num_evals. paired_tail restricts each estimator to the same successful matrices within a checkpoint and scope, with estimator-specific weights. Other means use each fit's own valid rows. sqrt_k uses the square root of num_pl_spikes. Effective rank weights are reconstructed as matrix_rank raised to normalized matrix entropy. Traps sum available nonnegative counts independently of fit success. Do not add across estimators. ERG is the median reported ERG_gap among valid fits. Bound flags are included in successful fits and counted separately. Raw failures are retained in the archives.

Of 4624 matrix observations, 4087 paired fits succeeded. Slope-MP errors included 324 solver failures, 189 insufficient posterior-selected tails and 24 eigenvalue input errors. All 24 MLE failures overlap the last group. Paired coverage varies with step. No performance optimum follows from alpha alone.
