# Hyperparameter rationale and published evidence

Research was checked on 2026-12-04. The settings below are hypotheses to test, not results from this campaign.

## What the directly relevant evidence says

1. **Batch size is a major part of the Adam–SGD gap.** Srećković, Geiping and Orvieto's *Is your batch size the problem? Revisiting the Adam-SGD gap in language modeling* reports that tuned SGDM can approach Adam in small-batch transformer training; its conclusions emphasize jointly tuning batch size, momentum and clipping. This motivates searching batch 16 and 64 and treating the earlier batch-512 run as a separate control, rather than carrying that large batch forward as the only recipe. The paper is a workshop study and does not establish that these exact values are optimal for our stock GPT-2 run. [Paper](https://openreview.net/pdf/93ee2011969d06f3290cbb3e8f19e485567fae51.pdf)

2. **Small batches are worth testing on FineWeb.** *Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful* evaluates GPT-2 (124M) on FineWeb and reports that smaller batches improve optimizer robustness at matched token budgets. Its main large-model evidence includes vanilla SGD matching an AdamW baseline, while GPT-2 includes optimizer-specific LR tuning. The paper argues for using the smallest batch that maximizes throughput, not blindly accumulating gradients to a large global batch. It does not prescribe our exact 16/64 sequence batches. [arXiv:2507.07101](https://arxiv.org/abs/2507.07101)

3. **High learning rates may need clipping.** *Revisiting the Adam-SGD Gap in LLM Pre-Training: The Role of Large Effective Learning Rates* attributes much of SGD's deficit to insufficient effective update size and shows that clipping can stabilize large-LR SGD. Its large-scale result uses specialized layer-wise and output-layer clipping, so it is not evidence that unmodified global-norm-clipped SGDM will reach AdamW's result. Our search tests LR through 1.0 at fixed global norm clip 1.0. If that search remains far behind, a separately versioned follow-up can test the paper's clipping method without mixing it into the plain-SGDM comparison. [arXiv:2605.17787](https://arxiv.org/abs/2605.17787)

4. **Spectral clipping is a promising later branch, not this baseline.** A recent GPT-2 124M/FineWeb study reports an improvement for SGDM from spectral clipping. That changes the gradient update and adds matrix-spectrum work, so it should be evaluated as a second experiment after this plain-SGDM run, with the same benchmark contract. [arXiv:2605.11838](https://arxiv.org/abs/2605.11838)

5. **The target must match the benchmark contract.** The Modded-NanoGPT speedrun describes the 3.28 FineWeb validation cross-entropy target as following the GPT-2 replication in llm.c. It also reports that later speedrun systems change the architecture/optimizer, so those speed records are context rather than direct evidence for stock-architecture SGDM. [Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt)

## Prespecified search

| Factor | Values | Reason |
|---|---|---|
| Global batch | 16, 64 sequences × 1,024 tokens | Small-batch literature; both must pass TPU/XLA utilization checks |
| Momentum | 0, 0.9, 0.98 | Includes vanilla SGD, conventional momentum, and the prior high-momentum proposal |
| Peak LR | 0.01, 0.03, 0.1, 0.3, 1.0 | Log-like spread covering prior 0.3/1.0 trials and low-rate controls |
| Weight decay | 0; historical control 3e-5 | Keeps the primary search clean; paper evidence favors properly tuned optimizer/batch comparisons |
| Schedule | 10% linear warmup, then cosine decay to zero | Common warmup/cooldown shape; held fixed so the finite search can isolate LR, momentum and batch |
| Gradient clipping | Global norm 1.0 | Fixed stability guard; specialized spectral/output-token clipping remains a follow-up |

The 31-run screen compares endpoints at equal token budgets on a disjoint tuning window. The 20 small-batch settings with positive momentum can advance. The other 11 runs supply the vanilla SGD and historical SGDM comparisons. Four finalists are rerun from the same seed and data prefix at a longer equal horizon, then one is trained with the official validation window. All logged validation losses and WeightWatcher results remain attached to exact configs and checkpoint hashes. The finite, single-seed search can miss a better setting; the report will say "best tested," not "best possible."

## Expected risk

The previous full-budget SGDM run used batch 512, LR 0.3, momentum 0.9, and weight decay 3e-5; it completed 10.255B tokens but reported validation perplexity 37.19. This is a valuable control, but its large batch is exactly a setting the cited small-batch work flags as potentially unfavorable. The later layer-specific-LR run was stopped at step 8,390 and cannot establish final validation performance. Neither result is mixed into the new candidate ranking.
