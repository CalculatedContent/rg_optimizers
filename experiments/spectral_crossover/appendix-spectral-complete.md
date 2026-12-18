# Appendix N — bulk–tail crossover and cutoff validation (spectral replay complete)
December 17, 2026. Supplement to the December 16 estimator paper; main text unchanged. Trap replay pending.

## Estimands and protocol
The central estimation problem is locating the tail onset. Conditional on a threshold t, Pareto MLE is 1 + k/sum(log(lambda_i/t)). Slope MP estimates a sample component onset, pure-tail threshold max(t_E,a_+), and posterior membership separately. Silverstein initializes its population covariance fit from Slope MP, then optimizes population exponent, onset, bulk scale and tail mass. Rank regression at each existing empirical threshold fits log(lambda_(r)) = intercept - beta log(r-1/2), with sample alpha_rank = 1+1/beta. This is not a population exponent. No cutoff or exponent is optimized to force agreement with alpha=2.

The square MP density has a hard edge at zero, rho(x) proportional to x^(-1/2), not a heavy upper tail. Its local density exponent reaches two at x=3 mu. PDF and independent CCDF curvature can therefore identify candidate transitions, but even a pure MP upper edge generates curvature. Rank suppression may change effective aspect ratio and apparent crossover; its relationship to double descent is a hypothesis requiring a separate capacity/sample-size and generalization sweep.

## Audited results
All 39 jobs (37 shards, recovery, aggregate) succeeded in [50200473872](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50200473872). Downloaded aggregate [17184974868](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50200473872/artifacts/17184974868) and audited all 4,086 rows, keyed by shard/case/method. WeightWatcher pin a1672e7d831eb473f03b016faa554cee8cbd3a55 includes merged PRs 410–412.

| Cohort | Attempted | MLE | Slope MP | Silverstein | Matched |
|---|---:|---:|---:|---:|---:|
| MNIST |90|90|60|60|60|
| Fashion-MNIST |720|720|480|480|480|
| AdamW |80|80|80|80|72|
| SGDM |80|80|80|80|74|
| Muon |80|80|79|59|45|
| Modern-29M K/Q |24|24|24|24|24|
| JEPA 1K |64|64|57|59|57|
| JEPA 22K |64|64|56|57|54|
| Gaussian |80|80|63|41|0|
| Rank-suppressed |80|80|64|0|0|
| Total |1362|1362|1043|940|866|

Matched: status ok, finite rank alpha, tested_k >=10, interior fit for each method. Among 358 square cases with Slope MP alpha<2, 200 (55.9%) cross two under rank regression at its pure-tail threshold; 70/162 (43.2%) rectangular cases do so. Cohort and geometry are confounded. Median PDF versus independent CCDF crossover rank span over bandwidths 0.12,0.24,0.48: 68.4% versus 9.4% of full rank (866 matched cases). Stability is not accuracy.

| Cohort | N | Slope MP alpha | Rank sample alpha | Silverstein population alpha | Rank sample alpha |
|---|---:|---:|---:|---:|---:|
| SETOL |60|2.220|2.776|2.072|2.631|
| Fashion |480|1.904|2.102|1.850|1.951|
| JEPA 1K |57|1.211|1.834|1.275|1.482|
| JEPA 22K |54|1.208|1.820|1.235|1.428|
| Modern-29M |24|2.537|2.694|2.380|2.132|

Median absolute old/new ERG gaps across the 866 matched cases: MLE 52/1, Slope MP 52/2, Silverstein 28/12. MLE geometric gap follows the likelihood identity, not independent validation. The 16 rank-suppressed MLE alpha<2 cases all have 7 resolved modes and a 10-mode test with numerical-null cutoff near 1e-32; all are ineligible for a ten-resolved-mode test. Gaussian-null Slope MP has 11 estimates below two, but none tests more than two modes. Silverstein returns zero fits on 80 rank-suppressed controls. Neither near-two nor below-two alpha alone proves a heavy tail.

## Vector evidence
MNIST pooled low-entropy left/right recall: MLE 64.4%/80.2%, Slope MP 56.4%/72.1%, Silverstein 59.1%/75.8%. These are native-rank selections, not equal-rank comparisons. Actual weights available except Modern-29M. The old 6,690 trap calls failed parameter validation and cannot be interpreted. The corrected [smoke](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50211554674) passed 30/30, including both rectangular and square injected spikes. Two archived and two Gaussian controls produced no detections in five permutations each. Both spiked matrices produced one detection per permutation. This validates the caller, not stable original-basis trap identity or predictive harm.

The [trap-only replay](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50212633612) uses the same frozen matrix loaders and does not redo estimator fits. Its aggregation checks all 6,690 calls and archives per-matrix CSVs and plots in the experiment branch. No production changes or retraining. Full trap results and raw Modern-29M recovery remain outstanding.
