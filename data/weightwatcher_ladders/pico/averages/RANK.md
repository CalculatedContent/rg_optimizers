# Pico pooled key and query weighting

[All trained steps](Pico_rank_trained.png) · [Low perplexity detail](Pico_rank_best.png) · [Direct rank sensitivity](Pico_rank_direct.png) · [Means](Pico_KQ_weighting.csv) · [Statistics](Pico_rank_stats.csv)

The comparison uses identical valid fits for each estimator, from the 12 K and 12 Q projections at each checkpoint. The archive contains 382 snapshot files. Correlations use 376 trained model-steps, dropping step zero and counting the repeat at 50k once per model. No smoothing or re-fitting to Paloma scores was used.

- **Tail** uses normalized k/N. All reproduced means agree with the earlier saved series to numerical precision.
- **ERWAM** uses descending Gram effective rank. The pinned WeightWatcher 0.9.4 entropy is the entropy of normalized squared singular values divided by log(numerical rank), with a small numerical epsilon. We invert that normalization and exponentiate, retaining native numerical precision. Rank the 24 matrices before excluding invalid fits. Transfer the original 36 Shakespeare rank weights to 24 by interpolating cumulative mass at the 24 equal-quantile boundaries and differencing. This is a transfer assumption. No weights were optimized on Pico.
- **Direct** weights each matrix in proportion to its Gram effective rank, as a sensitivity check. All methods renormalize over valid fits.

In the stats file rho_all measures Spearman correlation of the mean with perplexity. rho_dist_all uses the absolute distance of the mean from 2. full24 restricts to complete fits and late starts at step 10,000. These repeated measurements describe trajectories, not independent samples. The minimum-perplexity checkpoint is selected separately for each size. It has 24 fits for both estimators in all three models.

Tail weighting gives higher rho_all than transferred ERWAM for all six comparisons. At minimum perplexity, tail is closer to 2 in five of six. Tiny Slope-MP is the exception, at 1.876 tail, 2.018 ERWAM and 2.003 direct. Neither method consistently targets 2 across sizes.

Reproduce with [compare.py](compare.py) from this directory. The 36 source weights, transferred weights and per-matrix ranks are in [Shakespeare_rank_weights.csv](Shakespeare_rank_weights.csv), [Pico_rank_weights.csv](Pico_rank_weights.csv) and [Pico_rank_audit.csv.gz](Pico_rank_audit.csv.gz).
