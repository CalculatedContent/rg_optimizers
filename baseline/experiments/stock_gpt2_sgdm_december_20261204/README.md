# December 2026 NanoGPT optimization runs

We are tuning SGD with momentum on stock GPT-2 Small (124,439,808 parameters) trained on GPT-2-tokenized FineWeb. The primary result is the finalist’s validation perplexity after **10,255,073,280 training tokens**. The stock AdamW reference target is **3.28 nats/token (PPL 26.58)** on the first 10,485,760 validation targets. Compare intermediate checkpoints at equal training-token counts. [AdamW reference recipe](../../gpt2_small/muon_speedrun/BENCHMARK.md)

## December grid and launch

The first trial uses batch 128, peak LR 0.0704, momentum 0.90, global gradient clip 2.18 and zero weight decay. Table 4 of the GPT-2/FineWeb spectral clipping study reports this LR and clipping threshold for ordinary SGDM. The authors' experiment code supplies the momentum and target batch. The December TPU experiment measures validation perplexity for this recipe and its alternatives. [Research and implementation details](HYPERPARAMETERS_AND_LITERATURE.md)

| Screen group | Settings varied | Runs |
|---|---|---:|
| All combinations | Global batch 32, 64, 128 × peak LR 0.0704, 0.30 × momentum 0.90, 0.98 | 12 |
| One change to the first trial | Clip 1.0, matrix decay 3e-5, 5% warmup, or a plateau followed by a final 20% cosine decay | 4 |
| Previous local recipe | Batch 512, LR 0.30, momentum 0.90, clip 1, matrix decay 3e-5, warmup 700/19,560 | 1 |

Each screen trains on the same 134,217,728-token prefix with seed 42. Up to two eligible recipes restart from initialization and train on 2,013,265,920 tokens each. At both stages, the lowest endpoint NLL on the same disjoint 1,048,576-token tuning window determines promotion. The winner starts fresh for the full 10,255,073,280-token run and uses the official benchmark validation window. All 17 recipes can qualify. A single seed ranks these recipes within this experiment.

From the checkout on the prepared TPU:

```bash
exp=baseline/experiments/stock_gpt2_sgdm_december_20261204
bash "$exp/setup_tpu.sh" grid
```

Use `grid plan` to print the actual trial configurations without launching training and `grid status` to inspect the active recipe and saved optimizer step. [TPU and storage setup](TPU_SETUP.md)

## Training and WeightWatcher outputs

WeightWatcher measures 72 transformer matrices (Q, K, V, O and both MLP matrices in each block) plus both embeddings with `ERG=True` and `randomize=True`. The live worker uses CPU SVD while PyTorch/XLA trains on the eight TPU chips. The environment pins the TPU-capable WeightWatcher source revision from [PR #403](https://github.com/CalculatedContent/WeightWatcher/pull/403).

The screen captures initialization, 67,108,864 tokens and the endpoint. Refinement captures initialization, every 268,435,456 tokens and the endpoint. The full run captures initialization, every 131,072,000 tokens and the endpoint, or **2,000 updates at batch 64**. The full schedule has **80 snapshots** including initialization and the final partial interval.

Metrics and checkpoint files live under `/mnt/disks/rg-data/gpt2small/stock_gpt2_sgdm_december_20261204/`. Each run records validation NLL, perplexity, token accuracy, learning rate, throughput and the per-matrix raw and clipped fits. [December results index](results/README.md)
