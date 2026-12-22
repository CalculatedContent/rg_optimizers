# 29.5M Shakespeare Guard

[Training and results on GitHub Actions](https://github.com/CalculatedContent/rg_optimizers/actions/runs/51005344312) · [Four-block experiment](https://github.com/CalculatedContent/rg_optimizers/tree/08e3b7a1820ab60db7f4ebcb9dbe58480585317d/experiments/shakespeare_guard) · [Llama Guard 3 1B reference](https://github.com/CalculatedContent/rg_optimizers/tree/5d5c1948359979ed588b4f4ed49117631a8c85aa/experiments/guard1b)

## Question

Does a larger Shakespeare model reproduce the decline in update α from the input blocks to the output blocks of Llama Guard 3 1B? Does the same pattern appear for a time-of-day task on identical text?

The four-block model had all 120 guard updates below 2 across five seeds. Llama Guard 3 1B had 70/112 below 2 with MLE and 80/112 with Slope-MP. Its first and last quarters had 2/28 and 26/28 with MLE, and 9/28 and 26/28 with Slope-MP. The new experiment uses the same 112 block and projection labels as that 1B analysis, with smaller matrices. The reference file contains the verified 1B measurements.

## Training plan

- Initialize 29,528,832 parameters from scratch with seed 1340. The character decoder has 16 blocks, width 384, 12 query heads, 3 key/value heads, rotary positions, RMSNorm, a gated SiLU MLP of width 1,280 and tied token and output embeddings.
- Reuse the previous 65-character vocabulary, 64-character context and fixed 90/5/5 corpus split. Select the lowest validation perplexity over the observed checkpoints. The held-out test text has no role in selection.
- AdamW runs 7,500 updates of 32 sequences each, a total of 15,360,000 sampled next-character targets with repeated exposure to the corpus. Use 150 warmup steps, a peak learning rate of 0.0006, cosine decay to 0.00006, β = (0.9, 0.99), weight decay 0.1 for matrices, zero decay for normalization and gradient clipping at 1.
- The initial 16 steps are real pretraining. Reload the optimizer and random generator at 8 and 16 steps, then after steps 2,500 and 5,000. Separate four-update fine-tuning checks are discarded and do not alter pretraining. The two full fine-tunes begin only after step 7,500.
- Initialize both full fine-tunes from the same validation-selected weights. Match the prior training split, 512 examples, 256 validation and 256 test prompts, order of batches, batch size 16, label-only 65-way loss, 1,024 AdamW updates, learning rate 0.0002, β = (0.9, 0.95), no decay and gradient clipping at 1. The two tasks predict threat versus aid, or morning versus evening. Save final and lowest-validation-loss models. Log binary and full-vocabulary metrics separately.

## Readout

Use WeightWatcher 0.9.4 at 8fcfe6d1b358b790921ea4e2d8050686bf1963d6. Fit each of the seven block projections with MLE and Slope-MP. For ΔW pass the validation-selected state as base_model and check the squared Frobenius norm against direct subtraction for each projection. Fit full W before and after training separately. No embeddings or one-dimensional scales enter the 112-matrix plots.

The primary readout is the change in the fraction of ΔW with α below 2 from blocks 0–3 to blocks 12–15 at update 1,024. Also compare the mean α gradient, the two tasks, the matched 1B estimates, stable rank, accuracy and test loss. Measurements at steps 4, 16 and 128 give timing information. Report missing fits explicitly.

This is a single-seed experiment on synthetic prompts. Size, architecture and the pretraining recipe change together. The matrix counts describe one model, and an update α below 2 cannot by itself establish overfitting or a safety-specific effect.

## Artifacts

The workflow retains the validation-selected and final base models in guard29-base, and the two supervised checkpoints for each task in guard29-guard-models and guard29-neutral-models for 14 days. Intermediate optimizer checkpoints are retained for two days. The guard29-report artifact holds both correlation-flow plots, summary, reference, histories and tables for 60 days. The two measurement artifacts retain the individual fit diagnostics.
