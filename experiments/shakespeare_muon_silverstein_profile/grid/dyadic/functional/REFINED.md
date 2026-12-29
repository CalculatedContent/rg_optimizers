# Which starting points preserve predictions?

The initial intervention plan contains the original grid and pilot refinements. This follow-up includes all six attempted Silverstein refinements and four pooled choices across the 240 Shakespeare atlas K/Q spectra. We used the same checkpoints and split panels as [the broader study](README.md).

## What the 1,025 distinct edits showed

![Retained rank and test preservation by fitting rule](refined.png)

The grid preserved predictions most often. Slope-MP met the same tolerance at half rank or less most often. The default fit and the four pooled alternatives returned similar ranks when both returned a solution. All nine additional successes of the four-window pool occurred on matrices where the default declined a fit.

| Rank source | Returned | Both panels within ±5% | Both within ±5% at rank ≤64 | Mean rank |
|---|---:|---:|---:|---:|
| MLE | 240 | 158 (65.8%) | 145 | 24.0 |
| Slope-MP | 240 | 204 (85.0%) | 204 | 30.8 |
| Full AD grid | 240 | 230 (95.8%) | 92 | 68.2 |
| WW Silverstein default | 220 | 216 (90.0%) | 105 | 65.4 |
| Single full AD start | 221 | 220 (91.7%) | 102 | 68.6 |
| Single four-window start | 220 | 218 (90.8%) | 105 | 66.1 |
| Single six-window start | 219 | 216 (90.0%) | 105 | 65.8 |
| Five starts scored by four-window Joint AD | 230 | 225 (93.8%) | 104 | 68.0 |
| Five starts scored by six-window Joint AD | 230 | 225 (93.8%) | 105 | 67.1 |
| Five starts scored by full AD | 230 | 225 (93.8%) | 104 | 67.7 |
| Five starts scored by tail KS | 230 | 225 (93.8%) | 105 | 67.6 |

**The gain came from trying multiple starts.** On 202 of 220 common resolutions, the four-window pool and the default kept exactly the same rank. Across the remaining 18, the pool reduced absolute test-loss distortion on 10 and increased it on eight. Six previously refused cases had hit the α bound, two had no acceptable start, and one had failed Slope-MP initialization. All nine newly successful cases came from Muon. They increased coverage and the count of predictions meeting tolerance. On the 211 common resolutions across all methods, both default and four-window pooling met tolerance on 210. The study provides no clear reason to prefer logarithmic ranks over full AD or tail KS as a post-fit selector.

**The optimizer mattered.** Slope-MP preserved perplexity on every one of the 160 AdamW and SGDM edits, retaining averages of 37.4 and 31.5 modes, respectively. On Muon the count fell to 44/80. The grid met tolerance on 70/80 Muon observations, the default on 56/80 and the four-window pool on 65/80. At the half-rank budget the same counts were 3, 1 and 1. These are successful edits at the proposed rank. A high-rank solution may be rejected by the budget even if truncation to a smaller, untested rank would have worked. Preservation by itself therefore cannot validate the location of a tail cutoff. See [all cohorts](refined_summary.csv).

**The validation-best checkpoints change the interpretation of α.** The WW default median α was 1.960 for AdamW and 1.954 for SGDM at their validation-best checkpoints, versus 2.143 and 2.622 at the long-run final states. At validation-best, 14/40 and 18/40 were within 0.1 of two. Muon resolved 34/40 at validation-best, with median 3.092 and just one near two. Its finals resolved 26/40 with median 2.288. The [stage breakdown](stages.csv) includes keys and queries separately. Run `python dyadic/functional/stages.py` to reproduce it from the native MLE, native Slope-MP and grid files plus the replay. The grid contains a node at 2.0, so counting nearby estimates also measures grid resolution.

## Protocol

We replayed 30 states, each containing four K and four Q projections. Each optimizer contributes five validation-best and five final states. AdamW and SGDM use five seeds each. The five Muon schedules share seed 1340. Every fit uses the same frozen spectra as the [initialization study](../starts/). The [plan](refined_plan.csv.gz) preserves refusals, ranks and the source of every pooled choice. Native MLE, native Slope-MP and the reduced-grid full AD candidate serve as comparison ranks. Their α values are in the source studies. This table carries α only for the refined solutions.

Each intervention replaces one projection with its leading k singular components. The remaining weights retain their original values. We calculate one set of predictions per distinct matrix and rank. We sample 32 validation blocks and 32 test blocks without replacement using fixed seeds 934231 and 934232, respectively. The two sets contain 2,048 next-character targets each. Every model and intervention uses the same blocks, and we compare a modified model to its unmodified baseline for exactly those blocks. The [separate K1 sweep](K1.csv) uses both complete splits.

We count a rank as preserving perplexity when the absolute relative change stays within 5% on **both** panels. We also count stricter successes that meet this criterion using at most half the original rank. Neither threshold is fitted. The reports distinguish all 240 observations, the 211 on which every solver returned a rank, and pairwise comparisons. Failures never count toward preservation. Rank means and distortions describe successful fits only. The matched rows in [paired comparisons](refined_pairs.csv) compare signed rank differences and absolute changes in test NLL. No fit uses a test score for selection.

## Reproduce

From the parent `grid/` directory, first restore the verified spectra as described in the [setup instructions](README.md). Fetches require read access to the pinned Actions artifacts. Run the supplied plan with

```bash
export OPENBLAS_NUM_THREADS=1
python dyadic/functional/refined.py 3
python dyadic/functional/summarize_refined.py
python dyadic/functional/plot_refined.py
```

The optional second argument to `refined.py` regenerates the plan from a full six-initialization CSV containing all 240 Shakespeare atlas labels. The WW version and optimization protocol are specified in [starts](../starts/README.md). The [replay](refined_replay.csv.gz) records one row per intervention. Join using `(label,rank)` and keep failed fits as missing. To verify overlap with the large workflow, extract its shard artifacts under a directory and call `python dyadic/functional/compare_shards.py /path/to/shards`.

## Can localization predict the effect of truncation?

The additional vector features did not consistently predict damage. They reduced mean absolute log error by 2.3% for AdamW but increased it by 0.9% for SGDM and by 3.6% on the Muon transfer test. Overall, adding the features moved log error from 0.6256 to 0.6344, a 1.4% increase. They helped 112 of 240 matrices. This exploratory test concerns a small set of vector summaries at the selected ranks. It leaves open their value in detecting localization transitions near individual modes.

[vector_check.py](vector_check.py) tests an additional use for singular-vector metrics. The response is log₁₀(|Δ NLL| + 10⁻⁶), where Δ NLL compares the edited and unmodified checkpoint in nats per character. We train on changes in the validation panel and score predictions of the corresponding test-panel changes on different seeds. We fit a standardized ridge regression with penalty 0.01. We weight each observation inversely by the number of tested ranks for its matrix. The score averages absolute log error first over ranks within each matrix, then over matrices.

The baseline uses the fraction of rank retained, log₁₀ of omitted energy fraction floored at 10⁻¹², projection type, block index and checkpoint stage. The second regression adds average normalized entropy, normalized participation ratio and maximum coordinate mass, each for both sides of the SVD and for kept and omitted modes. We exclude ranks zero and 128 because one set is empty. The regressions share the same rows and penalty.

AdamW and SGDM each use five folds. Each fold holds out one seed across all projections, ranks and checkpoints of its optimizer. The Muon experiment is a separate transfer test. Muon uses only one seed, so we train on AdamW and SGDM from the four other seeds and hold out all five Muon schedules at once. [Scores](vector_gain.csv) and [per-intervention predictions](vector_predictions.csv.gz) can be regenerated by running `python dyadic/functional/vector_check.py`. These regressions evaluate prediction of truncation damage, independently of the question of whether α is identifiable.
