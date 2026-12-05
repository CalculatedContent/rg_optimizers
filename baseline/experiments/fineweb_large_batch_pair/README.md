# FineWeb GPT-2 small · AdamW and SGDM

Train from seed 42 for **10,255,073,280 tokens per optimizer**. The two independent runs share a stock, tied-embedding GPT-2 small model, initialization, GPT-2 tokenizer, contiguous FineWeb training stream, context 1,024 and a fixed official validation prefix of 10,485,760 tokens. Each run starts from step zero on its own eight-chip v5e VM. The pinned corpus contains 10,255,324,043 training tokens. The last 250,763 tokens fall outside the common whole-update budget.

| Setting | AdamW | SGDM |
|---|---:|---:|
| Global sequences per update | 512 | 128 |
| Tokens per update | 524,288 | 131,072 |
| Physical microbatch per chip | 8 sequences | 8 sequences |
| Gradient accumulation | 8 | 2 |
| Updates | 19,560 | 78,240 |
| Peak LR | 0.0006 | 0.0704 |
| Momentum settings | β₁ 0.9, β₂ 0.95, ε 1e−8 | momentum 0.9 |
| Global gradient norm clip | 1.0 | 2.18 |
| Weight decay | 0.1 on matrices and embeddings | 0 |
| Linear warmup updates | 700 | 200 |

Both schedules decay to zero with a cosine after warmup and continue through the full budget. AdamW uses decoupled decay. SGDM uses conventional unnormalized PyTorch momentum. The different batch sizes make this a comparison of two published training recipes. A single seed describes the trajectory of each recipe.

Karpathy's 124M script specifies 524,288 tokens/update, LR 0.0006, decay 0.1 and 700 warmup updates. The historical llm.c entry in the NanoGPT speedrun records 19,560 updates. The FineWeb SGDM sweep reports LR 0.0704 and clip 2.18 for norm-clipped SGDM. The accompanying configuration uses batch 128, momentum 0.9 and 200 warmup updates over a 2B-token horizon. This pair extends the SGDM cosine horizon to 10.255B tokens. Its best LR and clip at this longer horizon remain empirical questions.

- [llm.c 124M training recipe](https://github.com/karpathy/llm.c/blob/7ecd8906afe6ed7a2b2cdb731c042f26d525b820/scripts/run_gpt2_124M.sh)
- [October 13 llm.c speedrun record](https://github.com/KellerJordan/modded-nanogpt/tree/master/records/track_1_short/2024-10-13_llmc)
- [SGDM sweep, Table 4](https://arxiv.org/html/2605.11838v1) and [author configuration](https://github.com/katcinskiy/spectral-clipping/blob/cc7712701097d561b6af600cd6fc2eecf7bba71c/experiments/gpt2_fineweb/configs/config.yaml)

## Run from Google Cloud Shell

Use the signed-in project account in Cloud Shell. Keep the checkout on the same commit through startup, resume and publication. A filtered checkout avoids downloading the repository's experiment history.

```bash
cd "$HOME"
git clone --depth=1 --filter=blob:none --sparse --branch fineweb-large-batch-adamw-sgdm-20261206 https://github.com/CalculatedContent/rg_optimizers.git rg-fineweb-pair
cd rg-fineweb-pair
git sparse-checkout set baseline/experiments/fineweb_large_batch_pair baseline/experiments/stock_gpt2_sgdm_december_20261204
cd baseline/experiments/fineweb_large_batch_pair
bash cloud.sh plan
bash cloud.sh queue
bash cloud.sh status
```

The queue command requests two independent 120-hour Flex-start machines in project `tpu-builders-504820`, zone `us-west4-a`. The run clock starts when Google allocates a machine. Each TPU has its own labeled 256 GB persistent disk. A node may become available before its partner. When both queues show `ACTIVE`, run the following.

```bash
bash cloud.sh start
bash cloud.sh status
```

To start just the first available machine, use `bash cloud.sh start adamw` or `bash cloud.sh start sgdm`. The script stages the committed source, initializes the dedicated volume, verifies the dataset, and detaches setup and training. Repeating start on an active run reports the existing supervisor. An interrupted run resumes its verified checkpoint on its original disk and commit. A replacement lease needs the same named disk reattached to the corresponding node. Status shows trainer throughput, checkpoint progress and the observer queue.

Preflight checks eight addressable and eight global TPU chips, causal flash-attention outputs and gradients, and steady-state XLA graph reuse with changing learning rates. Each physical batch contains 64 sequences sharded over eight chips. Model and optimizer states use FP32 with BF16 compute. Throughput and memory headroom need measurement on the allocated v5e hosts. Finishing in 120 hours requires about 23,739 training tokens per wall-clock second including setup, evaluation and diagnostics.

## Alpha flow and results

The CPU observer fits WeightWatcher on immutable weights at initialization, 65,536,000 tokens, 131,072,000 tokens, every 262,144,000 tokens thereafter and the final checkpoint. That gives 43 aligned observations under uninterrupted training. The observer runs with two CPU threads, randomized controls and ERG enabled. Training can run four snapshots ahead. Every measurement carries validation perplexity at those exact weights. The training log also records the update's minibatch NLL at every nonzero spectral step. Its exponential gives minibatch perplexity.

Use `fixed_alpha_k_over_M_transformer` to compare the 72 transformer matrices across training. `fixed_alpha_k_over_M_all` includes the two embeddings. Both columns use the arithmetic mean of clipped exponents with weight `k / min(rows, columns)`, where k counts eigenvalues within that same clipped fit. The adjacent count columns report fit coverage. Each layer's raw fit, clipped fit, tail count and native diagnostics are preserved.

Checkpoints, observer snapshots, metrics and logs live on each VM's dedicated disk under `/mnt/disks/rg-data/fineweb-pair/runs/<optimizer>`. Publish from the same Cloud Shell checkout using a GitHub account with repository write access. Use this command during training and again after both diagnostic queues drain.

```bash
bash cloud.sh publish
```

Publication writes verified scientific exports to `CalculatedContent/rg_optimizers` on branch `fineweb-large-batch-results-20261206`, under `baseline/experiments/fineweb_large_batch_pair/results/pair-20261206/runs/{adamw,sgdm}`. Each published checkpoint includes per-layer data and a summary. The final export also includes the aggregate CSVs and training/validation log. If a VM's lease ends first, reattach its persistent disk and run publication after recovery.
