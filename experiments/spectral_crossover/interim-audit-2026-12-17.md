# Precision-corrected crossover campaign: interim audit (December 17, 2026)

Source: run [50200473872](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50200473872); experiment 2c2455b3178d09864c899ed93db724fd4b8d51bf; WW master a1672e7d831eb473f03b016faa554cee8cbd3a55 (PRs 410–412 merged). Audited 12 output archives: Modern 17184346764; SETOL 17184926102, 17183764810, 17183609043, 17184795813, 17184862537, 17184113674; Fashion 17185480700, 17184946512, 17185017127, 17185625745, 17184462360. Both SHA manifests checked in each archive. This is a partial cohort, not a final paper result.

474 matrices, 1422 attempts, 324 matched matrices after requiring successful interior fits, at least ten tested modes and finite rank exponent for each estimator. 150 ten-mode output matrices cannot support either joint fit (by design). Median absolute differences below compare rank-derived sample exponent at each method's own test cutoff with fitted exponent, not accuracy against a known truth.

| Cohort | Matched | MLE median abs difference | Slope MP | Silverstein population vs sample rank |
|---|---:|---:|---:|---:|
| SETOL | 60 | .140 | .463 | .681 |
| Fashion-MNIST (five of ten archive shards) | 240 | .085 | .194 | .175 |
| Modern-29M K/Q | 24 | .124 | .196 | .288 |

All 24 Modern K/Q fits per method returned. The block 3 key at validation min moves from Slope MP 5.688 to Silverstein population 2.084; rank regression on the latter's 91 sample modes gives 2.251. Final checkpoint: 5.634 -> 2.082, rank 2.250. Different cutoff windows and estimands; this does not establish a true population exponent.

Across 324 spectra with curvature results at all three bandwidths, the median within-matrix range of candidate crossover rank was 169 (PDF) and 44 (independent empirical CCDF). At bandwidth .24 the median absolute difference between the two candidates was 51 modes. The strongest-curvature heuristic is not yet a validated tail selector; central-region search and bandwidth sensitivity matter.

Low-entropy recall can be computed on 450 actual weight matrices; Modern archive lacks weights. Joint fit coverage excludes output matrices. On matched SETOL hidden layers, pooled left/right recovery is 982/1525 and 1422/1772 MLE, 860/1525 and 1277/1772 Slope MP, 902/1525 and 1343/1772 Silverstein. These are descriptive, not functional validation or trap classifications.

## Trap failure and correction

All 2250 recorded permutation detector calls (450 matrices x 5 seeds) failed parameter validation despite successful workflow jobs. The experiment passed max_evals=100000 while WW defaults max_N=50000. No trap was validated. The new experiment-only trap_replay.py changes the caller cap to 50000 and uses explicit raw artifact SVD indices, validates permutation bijections and checks reconstruction back in the original basis. A separate smoke workflow tests 2 archived matrices and square/rectangular Gaussian and injected-spike controls. Do not repeat estimator fits; run the trap-only loader after the smoke gate passes. Existing precision replay remains active; no production changes or retraining.

Remaining: complete active precision jobs, aggregate coverage including nulls, full trap-only replay after gate, save verified results and update Appendix N. Modern raw weights are not in the archived input. Double descent remains a hypothesis requiring training/performance evidence; rank suppression controls test spectral geometry only.
