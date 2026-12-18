# Final spectral crossover and correlation-trap audit — 2026-12-17

## Provenance and scope
WeightWatcher 0.9.3 master a1672e7d831eb473f03b016faa554cee8cbd3a55, PRs 410–412 merged. Spectral replay [50200473872](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50200473872) (39 jobs); corrected trap replay [50212633612](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50212633612) (37 jobs). All passed. Durable results committed by the latter workflow (push 6e425ae..da3a35b) to results/093, with [complete archive 17189578671](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50212633612/artifacts/17189578671). Original weights unchanged; no production edits or retraining. Modern-29M raw weights unavailable; 24 spectra analyzed but excluded from actual-weight tests. The historical paper remains unchanged.

## Cutoff estimates
The central problem is determining where the power-law tail begins. At a fixed empirical cutoff, likelihood and rank regression estimate a sample exponent; the Slope MP component onset, pure-tail threshold and posterior membership are distinct. Silverstein initializes its population covariance fit from Slope MP, then refits alpha, onset, mass and scale. Its final population exponent is not a sample exponent. Rank regression estimates alpha_rank=1+1/beta at existing empirical cutoffs without imposing alpha=2. See appendix-spectral-complete.md for spectral method details.

Of 1,362 matrix observations (4,086 attempts), MLE returned 1,362, Slope MP 1,043 (76.6%), and Silverstein 940 (69.0%). Matched interior fits with >=10 tested modes and finite rank exponent: 866. The 302 insufficient-mode spectra include 270 classifier output matrices and 32 null controls. All 866 matched Silverstein fits record init_raw; 34 (3.9%) change by at least 0.5 in absolute alpha from the raw Slope MP initializer. Median raw initial alpha 1.9373, final population alpha 1.8794; median alpha_spread 0.00344 (as recorded by solver). These are conditional on matched eligibility.

| Cohort | Observations | MLE | Slope MP | Silverstein | Matched |
|---|---:|---:|---:|---:|---:|
| SETOL MNIST |90|90|60|60|60|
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

Among Slope MP alpha<2 on matched matrices, rank regression at the pure-tail threshold crosses two for 200/358 square (55.9%) and 70/162 rectangular (43.2%). Geometry and cohort are confounded. Median PDF vs independent CCDF crossover rank span across three bandwidths is 68.4% vs 9.4% of full rank. Stability is not accuracy. Median absolute old/new ERG gaps 52/1 (MLE), 52/2 (Slope MP), 28/12 (Silverstein); fixed-cutoff MLE identity makes its agreement non-independent. Sixteen rank-suppressed MLE fits near alpha=1.017 include numerical-null modes at ~1e-32 (7 resolved of 10 nominal). No Gaussian Slope MP fit tests more than two modes. Silverstein resolves none of 80 rank-suppressed nulls. Square MP density has a lower hard edge x^(-1/2); its upper edge can mimic a local Pareto slope. Double descent is a hypothesis requiring generalization vs capacity or sample size, not a measured result.

## Actual-weight localization
Pooled native-rank low-entropy recall (% left/right) on matched eligible matrix observations (dimension-specific Gaussian fifth percentile). No equal-rank or predictive-utility interpretation.

| Cohort | N | MLE | Slope MP | Silverstein |
|---|---:|---:|---:|---:|
| MNIST |60|64.4/80.2|56.4/72.1|59.1/75.8|
| Fashion-MNIST |480|60.3/66.2|51.5/64.6|59.3/74.0|
| AdamW |72|25.7/26.1|42.3/36.9|55.6/55.0|
| SGDM |74|39.6/36.7|52.9/33.9|59.8/48.7|
| Muon |45|39.0/26.6|46.2/31.8|65.7/71.9|
| JEPA 1K |57|21.8/31.8|55.4/56.7|68.1/71.8|
| JEPA 22K |54|20.5/21.1|56.8/59.1|68.4/72.6|
| Pooled |842|31.0/36.4|54.8/59.7|65.9/72.5|

## Trap detector and permutation stability
Five independent entry permutations per actual weight matrix. For each shuffled rank-one candidate, invert the permutation, take thin SVD and compare original-coordinate leading left/right singular vectors. All original 6,690 calls failed parameter bounds and are superseded, not zero detections. Corrected smoke tests passed 30/30, including injected spikes and rectangular controls. Corrected full replay succeeded on all 6,690 calls (1,338 matrix observations).

| Cohort | Calls | Calls with detections | Candidates |
|---|---:|---:|---:|
| Fashion |3600|1660|1667|
| SETOL |450|25|25|
| Shakespeare |1200|0|0|
| JEPA |640|0|0|
| Gaussian and rank-suppressed null |800|0|0|
| Total |6690|1685|1692|

Audit of all 6,768 rows of results/093/trap_matches.csv, one directed comparison per candidate against each other permutation. 396 had no candidate in the other permutation (zero overlap); 6,372 had a candidate. The nearest original mode index agrees 1,288 times (19.0%). Median squared left/right overlap 0.0044227236/0.0022094184; only 8/6,768 (0.118%) have both >=0.5; none both >=0.9. The original-basis candidate's leading SVD energy fraction has median 0.01616; median squared mass against selected original singular mode is 0.05073 left, 0.04312 right. These observations cover 377 matrix observations with detections. Fashion: 6,668 comparisons, medians 0.004445/0.002285, 8 both >=0.5, 0 both >=0.9. MNIST: 100 comparisons, medians 0.002956/0.000403, no same-mode comparisons or both >=0.5. These descriptive thresholds are not a calibrated significance test; directed comparisons are dependent.

**Conclusion:** repeated detections do not establish a stable original-basis vector. The tested detector does not provide robust single-vector identity under the tested permutations. Degenerate singular subspaces may require projector-based tests; benign/non-benign classification requires separate functional evidence. No trap inferred from spectra alone, and no claim that zero detections prove absence. No claims about Modern-29M trap identity. The archived replay is complete for recoverable inputs.
