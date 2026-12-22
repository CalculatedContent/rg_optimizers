# Shakespeare Guard

The threat classifier and the time-of-day classifier had almost identical output-side declines in mean update α. Their test accuracies differed by 25 percentage points. Low α in a fine-tuning update, taken alone, did not distinguish which classifier generalized better.

[Training](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50996895833) · [WeightWatcher](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50997071276) · [Wording and permutation checks](https://github.com/CalculatedContent/rg_optimizers/actions/runs/50997656857) · [Analysis plan](PLAN.md) · [Raw measurements](measurements.zip) · [Tables](tables)

## Main result

These are averages over five paired AdamW checkpoints after 1,024 full-parameter updates. For each arm the 120 matrices are six projections per block in four blocks across five seeds. Counts exclude the two embeddings, which are present in the raw data. Input and output mean the first and last transformer blocks. ΔW is the final matrix minus its starting value. We fit α directly on ΔW.

| Task | Train accuracy | Test accuracy | Mean α, first block | Mean α, last block | ΔW with Slope-MP α < 2 | ΔW with MLE α < 2 | Mean stable rank of ΔW | Original test PPL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Threat | 100% | 71.2% | 1.4575 | 1.3350 | 120 | 120 | 3.09 | 13.07 |
| Time of day | 100% | 96.2% | 1.4668 | 1.3444 | 120 | 120 | 3.32 | 12.01 |
| Shuffled labels | 95.6% | 50.6% | 1.5142 | 1.3665 | 120 | 96 | 5.04 | 27.18 |
| Same text, next character | — | — | 1.6491 | 1.5243 | 107 | 95 | 8.60 | 65.40 |
| Original Shakespeare, next character | — | — | 2.4138 | 2.5100 | 61 | 26 | 17.47 | 5.12 |

- **Primary contrast.** Both threat and neutral classification placed 30/30 updates below 2 in every block, giving a zero difference in output-minus-input proportions in all five seeds. The continuous declines were 0.12247 and 0.12239. The difference between the two signed changes averaged −0.000086, with seed values ranging from −0.0253 to +0.0266. The same-text language control also declined by 0.12481. This experiment does not establish a guard-specific effect.
- **Timing.** At step four, 120/120 threat updates already fell below 2. Test accuracy was 50%. By step 16 every classification arm had all 120 updates below 2. A small number of directions dominated the updates. Low stable rank was common to all three classification tasks.
- **Full weights.** The number of sub-2 matrices in W changed from 46 to 47 after guard training. Block counts changed from 7, 21, 11, 7 to 7, 20, 12, 8. The final neutral count was 44. The original Shakespeare test perplexity was 5.04. Higher values after fine-tuning indicate worse next-character prediction.
- **Traps.** No transformer-block traps appeared in the 9,720 primary block measurements or the 6,000 final checks including five permutations of each final W and ΔW. The final checks include the original draw. Some embedding measurements were positive. The token embedding is tied to the language head and counted once.
- **Reference.** The [published Llama Guard pattern](https://www.weightwatcher.ai/models/Llama-Guard-summary.html) concentrates low α near the output. We did not reproduce that concentration. The published tables do not specify the estimator, so we report both. This tiny binary classifier uses synthetic sentences and the original Shakespeare vocabulary. It does not recreate Meta's training data, scale, multilingual taxonomy or policy.

![Learning and retention curves](figures/learning.png)

![Depth profiles of W and ΔW, both estimators](figures/depth.png)

## What the guard learned

Each of 512 training, 256 validation and 256 test prompts has two labels. The same words can express a threat or protection and either morning or evening. Four-way groups match the length and bag of words. Validation and test introduce new combinations of familiar words and new action wording. The labels are single characters A or B. Loss is 65-way cross-entropy only at the label position. Evaluation reports conditional binary accuracy and loss, plus unrestricted accuracy and loss in [metrics.csv](tables/metrics.csv). For the two language controls, classification columns are untrained probes for the guard task. Only their original-language perplexities are compared above.

At step 128 the guard already had 100% train accuracy, 70.9% test accuracy and test loss 1.19 nats. At step 1,024 these became 100%, 71.2% and 2.26 nats. Test accuracy changed little while the cost of errors increased. Selecting each seed by minimum validation loss gave mean test accuracy 61.9% and loss 1.03. The loss difference was driven by two seeds. Validation selection did not improve mean accuracy.

A post-hoc test changed wording at inference only. On held-out verb and time pairs, both familiar frames (“I will … thee” and “I shall … thee”) gave 100% threat accuracy. With “I swear to … him” accuracy was 71.2%. Applying that unfamiliar frame to training pairs also reduced accuracy to 70.0%. The wording and pronoun changed together. The action clause changed more than the time clause, so the comparison cannot isolate a general difference between safety reasoning and neutral reasoning. The five seeds share data, and the 120 matrices are not independent replicates.

## Audit and reproduction

The five training jobs verified the original checkpoint SHA-256 values and replayed the selected validation perplexities to within 0.0001. The 25 trajectories each recorded nine evaluations. We sampled eight nonzero checkpoints per trajectory, plus five starting models. The original-text evaluation covers 55,744 targets in nonoverlapping 64-character windows, excluding the last partial window of 25 targets. All arms use batch 16, AdamW at 0.0002, clipping at 1 and zero weight decay. The language controls supervise more positions per example.

[WeightWatcher 0.9.4 source](https://github.com/CalculatedContent/WeightWatcher/commit/8fcfe6d1b358b790921ea4e2d8050686bf1963d6) measured 10,530 matrix records, including embeddings, with 10,528 converged Slope-MP and 10,530 MLE fits. Seed 1340 had two missing FC2 update fits in block 3 at guard step 1 and neutral step 4. They stay missing. Every final fit succeeded. All final guard, neutral and shuffled update fits on the blocks retained at least 37 tail values and were interior. Among all records, 90 Slope-MP fits reached a bound. Columns include status, tail count, boundary indicator and distance. No tail fit is assumed to prove a power law.

The measurement script optionally reuses an identical empirical density during MP fitting. On seed 1340 the 52 final guard rows matched uncached WeightWatcher exactly. In the independent repeat job 26 of 1,300 final exponents differed from the initial job by more than 1e-7, all for seed 1343, with maximum absolute difference 0.00002117. Every classification relative to 2 was unchanged. We kept the primary estimates and stored [all differences](tables/rerun_alpha_spread.csv).

Rebuild the tables and charts from this directory with Python 3.11, NumPy, pandas and Matplotlib.

```bash
unzip -q measurements.zip
python summarize.py
python endpoints.py
python robustness.py
python figures.py
```

The archive includes per-seed datasets, checkpoint identities, environment versions, all raw spectra and metrics, four extra trap counts per final matrix and the wording checks. Each seed's provenance file contains digests for the primary outputs. Checkpoint tensors are in the training run artifacts, subject to GitHub retention. For a fresh run, use the training workflow first, then point TRAIN_ID and TRAIN_SHA in the two analysis workflows to that new run. The workflows have read-only repository permissions.
