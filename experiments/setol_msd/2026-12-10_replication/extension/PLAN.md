# Cutoff comparison, frozen before evaluating further checkpoints

Reference models are the five SGDM endpoints at 20,000 steps. The optimizer comparison uses the corresponding five archived AdamW endpoints. The time comparison uses the five longer SGDM runs. Seed labels and text are shared. The latter two comparisons are transfers, not new independent seeds. All models use the original 90/5/5 character split. Only the final 5% will score interventions. No tuning or changing weights on this split. The original upstream project may have evaluated the full models there.

## Primary test

Retain the original WW clipping decisions. For n observations fitted after clipping, use the same one-sided-at-each-jump WW empirical KS discrepancy D. Compare minimizing D, D+1/(2n) and D+1/n. The proposed primary diagnostic is the half-jump rule. This penalizes short fits by half an empirical CDF step. It is a regularizer, without a significance interpretation. Also check minimum rank 20, exact two-sided KS and the independent ERG count. Ties favor longer fits. Select no models by outcome.

1. For all 24 projections, and separately for those within 0.10 of 2 under the previously defined MSD fourth-order estimate, report retained ranks, absolute ERG differences and changes in slopes. Gaps are never used in these fits. On new simulations with known onset and exponent, report separate errors in both. 
2. For each checkpoint, jointly truncate all near-two projections according to each rule. Also score all eight Q and K projections as a group regardless of exponent. Primary measure is mean forward KL from the original to the truncated predictive distribution in nats per target. Report changed top-1 decisions, accuracy difference and change in cross-entropy. 
3. Equal-budget control for all eight Q/K matrices. Methods receive the same total number of singular modes as the original WW selection, apportioned proportionally to their proposed ranks by the largest-remainder rule. Include uniform allocation. Compare ranking methods to allocating by squared singular values and layer-normalized squared singular values. A method that only benefits from retaining more modes provides no evidence of superior allocation.

## Additional controls

Inspect short fits and sensitivity to representation in attention. Compare the SVD of the per-head Q-transpose-K score operators under matched factor counts. This separate exploratory analysis cannot establish a causal mechanism or a universal rank. Keep all reported failures and record any discrepancies with the plan.
