# Hyperparameter rationale and published evidence

Research was checked on 2026-12-04. The settings below are hypotheses to test, not results from this campaign.

## Evidence used for the December grid

The first trial follows the most closely matched plain-SGDM result we found. Yukhimchuk et al., Table 4, report peak LR 0.0704 with global norm clipping at 2.18 for GPT-2 124M on FineWeb. Their Bayesian sweep targeted training loss, used a cap of 50 trials and fixed momentum at 0.90. Their implementation calls native PyTorch SGD with its default zero dampening and Nesterov disabled, matching our momentum convention. Their config targets 128 sequences of 1,024 tokens, zero decay, 2B tokens and 200 warmup updates with cosine decay. Their actual batch rounds up to a multiple of the distributed microbatch. Our first trial uses exactly 128 sequences and transfers the nominal warmup fraction, 200/15,259, to each horizon. The 10.255B-token benchmark perplexity must be measured here. [Paper, Table 4](https://arxiv.org/html/2605.11838v1) · [Training configuration](https://github.com/katcinskiy/spectral-clipping/blob/cc7712701097d561b6af600cd6fc2eecf7bba71c/experiments/gpt2_fineweb/configs/config.yaml) · [Optimizer](https://github.com/katcinskiy/spectral-clipping/blob/cc7712701097d561b6af600cd6fc2eecf7bba71c/experiments/gpt2_fineweb/utils.py) · [Sweep objective](https://github.com/katcinskiy/spectral-clipping/blob/cc7712701097d561b6af600cd6fc2eecf7bba71c/experiments/gpt2_fineweb/sweeps/sweep_sgdm_norm.yaml)

The grid tests three batches at two learning rates and two positive momenta. Batch 128 is the published target. Batches 64 and 32 test smaller updates in tokens at the same training budget. Srećković et al. report a batch-64 result with momentum 0.98 on a different Transformer and study the effect of batch size on FineWeb. LR 0.30 comes from our completed batch-512 run, which reached PPL 37.19. The 512-sequence recipe also enters the same tuning comparison and can advance. The twelve crossed settings let us compare batch size while holding momentum and peak LR fixed. [Srećković et al., Appendix B and Table 1](https://arxiv.org/pdf/2506.12543) · [Previous GPT-2 SGDM configuration](../stock_gpt2_sgd_momentum/README.md)

Four matched trials separately change clipping, coupled matrix decay, warmup duration or cooldown shape. The clipping and decay alternatives come from our October recipe. The 5% warmup followed by cosine decay comes from the small-batch study's pretraining settings. The warmup–stable–decay trial holds LR flat after warmup and spends the final 20% of updates on cosine decay. These comparisons estimate each change at the first recipe only. The grade is held-out validation perplexity. WeightWatcher metrics remain diagnostic. [Small-batch study, Appendix A.2](https://arxiv.org/html/2507.07101v3) · [WSD schedule study](https://arxiv.org/abs/2410.05192)

## Background for the original December sweep

1. **Batch size is a major part of the Adam–SGD gap.** Srećković, Geiping and Orvieto's *Is your batch size the problem? Revisiting the Adam-SGD gap in language modeling* reports that tuned SGDM can approach Adam in small-batch transformer training; its conclusions emphasize jointly tuning batch size, momentum and clipping. This motivates searching batch 16 and 64 and treating the earlier batch-512 run as a separate control, rather than carrying that large batch forward as the only recipe. The paper is a workshop study and does not establish that these exact values are optimal for our stock GPT-2 run. [Paper](https://openreview.net/pdf/93ee2011969d06f3290cbb3e8f19e485567fae51.pdf)

2. **Small batches are worth testing on FineWeb.** *Small Batch Size Training for Language Models: When Vanilla SGD Works, and Why Gradient Accumulation Is Wasteful* evaluates GPT-2 (124M) on FineWeb and reports that smaller batches improve optimizer robustness at matched token budgets. Its main large-model evidence includes vanilla SGD matching an AdamW baseline, while GPT-2 includes optimizer-specific LR tuning. The paper argues for using the smallest batch that maximizes throughput, not blindly accumulating gradients to a large global batch. It does not prescribe our exact 16/64 sequence batches. [arXiv:2507.07101](https://arxiv.org/abs/2507.07101)

3. **High learning rates may need clipping.** *Revisiting the Adam-SGD Gap in LLM Pre-Training: The Role of Large Effective Learning Rates* attributes much of SGD's deficit to insufficient effective update size and shows that clipping can stabilize large-LR SGD. Its large-scale result uses specialized layer-wise and output-layer clipping, so it is not evidence that unmodified global-norm-clipped SGDM will reach AdamW's result. Our search tests LR through 1.0 at fixed global norm clip 1.0. If that search remains far behind, a separately versioned follow-up can test the paper's clipping method without mixing it into the plain-SGDM comparison. [arXiv:2605.17787](https://arxiv.org/abs/2605.17787)

4. **Spectral clipping is a promising later branch, not this baseline.** A recent GPT-2 124M/FineWeb study reports an improvement for SGDM from spectral clipping. That changes the gradient update and adds matrix-spectrum work, so it should be evaluated as a second experiment after this plain-SGDM run, with the same benchmark contract. [arXiv:2605.11838](https://arxiv.org/abs/2605.11838)

5. **The target must match the benchmark contract.** The Modded-NanoGPT speedrun describes the 3.28 FineWeb validation cross-entropy target as following the GPT-2 replication in llm.c. It also reports that later speedrun systems change the architecture/optimizer, so those speed records are context rather than direct evidence for stock-architecture SGDM. [Modded-NanoGPT](https://github.com/KellerJordan/modded-nanogpt)

## Original 31-trial search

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
