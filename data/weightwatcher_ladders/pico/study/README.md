# Pico attention spectra and Paloma perplexity

The [analysis run](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51484906728) used all 382 snapshots from the [original manifest](../plan.json). Each model has 12 blocks. The three extra saves at 50k repeat the native α values. They remain in the archive. For plots and summaries we use the later save once per step and exclude initialization (376 trained model-step pairs).

The x axis is the checkpoint author’s pico-paloma-tinsy perplexity, on a logarithmic scale. Diamonds mark the lowest observed perplexity for each model. The y axis is a single matrix fit. Each block has its own vertical scale. Missing estimates stay missing. Models are compared within their own trajectories. Serially correlated checkpoint counts are descriptive.

| size | step | paloma |
|---|---|---|
| medium | 124000 | 30.075 |
| small | 125000 | 42.243 |
| tiny | 126000 | 135.977 |

## Native projections

![Keys](K_slope_mp.png)
![Queries](Q_slope_mp.png)

[MLE keys](K_mle.png) · [MLE queries](Q_mle.png) · [Late keys](K_slope_mp_late.png) · [Late queries](Q_slope_mp_late.png) · [All measurements](native_ppl.csv.gz) · [Block statistics](layer_trends.csv)

Best median is the median across blocks at the lowest perplexity. Rho is the median of per-block Spearman correlations between α and perplexity. Closer counts blocks with positive rank correlation between |α − 2| and perplexity. Late closer repeats that test from step 10,000 onward. A positive coefficient measures a tendency toward 2 as perplexity falls, without requiring monotonicity or convergence.

| size | role | estimator | best_median | rho | closer | late_closer | blocks |
|---|---|---|---|---|---|---|---|
| medium | K | mle | 3.270 | -0.336 | 5 | 3 | 12 |
| medium | K | slope_mp | 2.773 | 0.585 | 7 | 7 | 12 |
| medium | Q | mle | 2.600 | 0.256 | 7 | 7 | 12 |
| medium | Q | slope_mp | 2.106 | 0.897 | 9 | 9 | 12 |
| small | K | mle | 2.988 | 0.211 | 7 | 6 | 12 |
| small | K | slope_mp | 2.395 | 0.632 | 9 | 9 | 12 |
| small | Q | mle | 2.473 | 0.674 | 9 | 8 | 12 |
| small | Q | slope_mp | 1.977 | 0.869 | 9 | 8 | 12 |
| tiny | K | mle | 2.267 | 0.604 | 9 | 8 | 12 |
| tiny | K | slope_mp | 2.248 | 0.757 | 9 | 9 | 12 |
| tiny | Q | mle | 2.004 | 0.630 | 10 | 7 | 12 |
| tiny | Q | slope_mp | 1.885 | 0.899 | 6 | 6 | 12 |

## Correlation traps

Each entry counts block-step observations conditional on a valid native fit. A trap event means at least one WW randomized-spectrum spike. Both estimators share the same trap measurement. Empty strata are omitted. Sparse events and shared training history limit interpretation.

| size | role | estimator | below_two | matrices | with_traps | frequency | total |
|---|---|---|---|---|---|---|---|
| medium | K | mle | False | 1253 | 0 | 0.000 | 0 |
| medium | K | mle | True | 247 | 0 | 0.000 | 0 |
| medium | K | slope_mp | False | 1249 | 0 | 0.000 | 0 |
| medium | K | slope_mp | True | 244 | 0 | 0.000 | 0 |
| medium | Q | mle | False | 1449 | 0 | 0.000 | 0 |
| medium | Q | mle | True | 51 | 0 | 0.000 | 0 |
| medium | Q | slope_mp | False | 1181 | 0 | 0.000 | 0 |
| medium | Q | slope_mp | True | 313 | 0 | 0.000 | 0 |
| small | K | mle | False | 1292 | 0 | 0.000 | 0 |
| small | K | mle | True | 208 | 0 | 0.000 | 0 |
| small | K | slope_mp | False | 1426 | 0 | 0.000 | 0 |
| small | K | slope_mp | True | 70 | 0 | 0.000 | 0 |
| small | Q | mle | False | 1176 | 0 | 0.000 | 0 |
| small | Q | mle | True | 324 | 0 | 0.000 | 0 |
| small | Q | slope_mp | False | 917 | 0 | 0.000 | 0 |
| small | Q | slope_mp | True | 577 | 0 | 0.000 | 0 |
| tiny | K | mle | False | 1197 | 131 | 0.109 | 183 |
| tiny | K | mle | True | 315 | 57 | 0.181 | 79 |
| tiny | K | slope_mp | False | 1227 | 149 | 0.121 | 212 |
| tiny | K | slope_mp | True | 275 | 39 | 0.142 | 50 |
| tiny | Q | mle | False | 970 | 8 | 0.008 | 8 |
| tiny | Q | mle | True | 542 | 15 | 0.028 | 15 |
| tiny | Q | slope_mp | False | 742 | 3 | 0.004 | 3 |
| tiny | Q | slope_mp | True | 757 | 20 | 0.026 | 20 |

[By block](traps_by_block.csv)

## Estimator agreement

Paired differences use Slope-MP minus MLE on identical block-steps with two valid fits. Agreement measures whether both fall on the same side of the strict α < 2 threshold.

| size | role | n | median_delta | median_abs_delta | agreement |
|---|---|---|---|---|---|
| medium | K | 1493 | -0.113 | 0.175 | 0.991 |
| medium | Q | 1494 | -0.398 | 0.398 | 0.825 |
| small | K | 1496 | -0.096 | 0.315 | 0.878 |
| small | Q | 1494 | -0.322 | 0.322 | 0.813 |
| tiny | K | 1502 | -0.054 | 0.103 | 0.844 |
| tiny | Q | 1499 | -0.137 | 0.140 | 0.839 |

[By block](estimators_by_block.csv) · [All pairs](estimator_pairs.csv.gz)

## Geometry control

For each of four KV groups, select query head 0, 1 or 2 within that group. Stacking corresponding selections produces three disjoint query matrices with the same dimensions as K. Compare K to the median of all three valid α estimates. Require both native fits and all three subfits. Gaps are K minus Q at the same block and checkpoint. Negative absolute change means the gap shrank. Subselection also changes correlations, so this cannot isolate shape causally.

| size | estimator | n | median_gap | matched_gap | median_abs_change | fraction_narrower |
|---|---|---|---|---|---|---|
| medium | mle | 1500 | 0.381 | 0.139 | -0.116 | 0.806 |
| medium | slope_mp | 1487 | 0.527 | 0.144 | -0.295 | 0.832 |
| small | mle | 1500 | 0.252 | 0.137 | -0.032 | 0.598 |
| small | slope_mp | 1490 | 0.531 | 0.175 | -0.298 | 0.903 |
| tiny | mle | 1512 | 0.097 | 0.092 | 0.007 | 0.476 |
| tiny | slope_mp | 1479 | 0.320 | 0.053 | -0.167 | 0.885 |

[At the best checkpoint](geometry_best.csv) · [By block](geometry_by_block.csv) · [Paired rows](geometry_pairs.csv.gz) · [Controlled Q](Matched_slope_mp.png)

## Grouped-query products

The [implementation check](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51484805047) confirms three adjacent queries share one key. Using input-by-output weights, each static product is W_Q,h W_K,floor(h/3)ᵀ divided by √d for head width d. With PyTorch storage this is q.T @ k / √d. This is the position-neutral bilinear operator before softmax. It excludes token activations and relative rotary phases.

We evaluate every head and also the sum of 12 products, equivalent to the expanded weight product with each key repeated three times. The sum is a diagnostic. Actual attention uses separate head scores. QR reduction yields the exact nonzero singular values and excludes structural null modes. We checked against direct SVD on the first block of the first snapshot of each batch. Slope-MP uses the square reduced core as a reference, so product α is exploratory and has a different spectral null from raw weights. Tiny has eight modes per head, below the Slope-MP minimum of 12. Its individual MLE fits also have very little data. The sums have 32, 128 and 256 modes.

| size | role | estimator | best_median | rho | closer | late_closer | blocks |
|---|---|---|---|---|---|---|---|
| medium | Sum | mle | 1.942 | 0.236 | 4 | 4 | 12 |
| medium | Sum | slope_mp | 1.655 | 0.692 | 3 | 3 | 12 |
| small | Sum | mle | 1.752 | 0.739 | 2 | 1 | 12 |
| small | Sum | slope_mp | 1.562 | 0.656 | 3 | 3 | 12 |
| tiny | Sum | mle | 1.548 | 0.538 | 0 | 0 | 12 |
| tiny | Sum | slope_mp | 1.671 | 0.447 | 2 | 1 | 12 |

[Summed Slope-MP](Sum_slope_mp.png) · [Summed MLE](Sum_mle.png) · [Head statistics](head_trends.csv) · [Coverage](fit_coverage.csv) · [Product and control fits](products_and_controls.csv.gz) · [Squared singular values and diagnostics](spectra.jsonl.gz)

The [scripts](../../../../experiments/ww_pico) pin WeightWatcher 0.9.4. The weight downloads were temporary and checked against the original SHA-256 values. No training was performed.
