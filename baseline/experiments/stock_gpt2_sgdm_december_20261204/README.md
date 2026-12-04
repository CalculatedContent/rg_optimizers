# December 2026 NanoGPT optimization runs

We are tuning SGD with momentum on stock GPT-2 Small (124,439,808 parameters) trained on GPT-2-tokenized FineWeb. The primary result is the finalist’s validation perplexity after **10,255,073,280 training tokens**. The stock AdamW reference target is **3.28 nats/token (PPL 26.58)** on the first 10,485,760 validation targets. Compare intermediate checkpoints at equal training-token counts. [AdamW reference recipe](../../gpt2_small/muon_speedrun/BENCHMARK.md)

## Which runs advance

| Screen group | Global sequences × context 1,024 | Momentum | Peak learning rates | Runs |
|---|---|---|---|---:|
| SGDM candidates | 16 or 64 | 0.90 or 0.98 | 0.01, 0.03, 0.10, 0.30, 1.0 | 20 |
| Plain SGD comparison | 16 or 64 | 0 | Same five rates | 10 |
| Historical SGDM control | 512 | 0.90 | 0.30 | 1 |

All runs start from seed 42 and use global gradient norm clipping at 1.0. The small-batch grid uses zero weight decay, 10% linear warmup and cosine decay to zero. The batch-512 control uses matrix weight decay 3e-5 and a warmup fraction of 700/19,560. [Tuning rationale](HYPERPARAMETERS_AND_LITERATURE.md)

The screen trains each setting for 134,217,728 tokens. Up to four qualifying SGDM candidates advance to fresh 1,073,741,824-token runs. The lowest endpoint NLL on a separate 1,048,576-token tuning window selects the full-budget finalist. That finalist starts fresh and finishes the full budget even if it crosses the target early. The first crossing is recorded separately. The existing optional extended stage starts a fresh 2× horizon if the full-run endpoint misses the target. Report that result with its own token count. Use `run_speedrun.py start --max-full-budget-multiplier 1` to select the single-budget policy when creating a campaign.

## Training and WeightWatcher outputs

Start from the repository root. The plan command works before a TPU or data disk is available.

```bash
exp=baseline/experiments/stock_gpt2_sgdm_december_20261204
bash "$exp/setup_tpu.sh" plan
```

On a single-host eight-chip TPU with the results disk mounted, use `bash "$exp/setup_tpu.sh" start`. Use `status` to inspect the most recent campaign and `resume` to continue that same campaign. Each new start creates a separate campaign ID. [TPU and storage setup](TPU_SETUP.md)

WeightWatcher measures 72 transformer matrices (Q, K, V, O and both MLP matrices in each block) plus both embeddings with `ERG=True` and `randomize=True`. The live worker uses CPU SVD while PyTorch/XLA trains on the eight TPU chips. The environment pins the TPU-capable WeightWatcher source revision from [PR #403](https://github.com/CalculatedContent/WeightWatcher/pull/403).

The screen captures initialization, 67,108,864 tokens and the endpoint. Refinement and full runs capture initialization, every 131,072,000 tokens and the endpoint. In the full run this interval is **8,000 updates at batch 16** or **2,000 at batch 64**. The full schedule has **80 snapshots** including initialization and the final partial interval.

Metrics and checkpoint files live under `/mnt/disks/rg-data/gpt2small/stock_gpt2_sgdm_december_20261204/`. Each run records validation NLL, perplexity, token accuracy, learning rate, throughput and the per-matrix raw and clipped fits. [December results index](results/README.md)
