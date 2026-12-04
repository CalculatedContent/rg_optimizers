# December 2026 stock GPT-2/FineWeb SGDM campaign

**Status (2026-12-04): prepared in GitHub; not launched.** No TPU, data disk, or Google Cloud credentials are available in the current workspace, so there are no new training results yet.

This dated folder is a self-contained copy of the prior stock-model training and measurement harness, with a wider SGDM tuning search and its own work/results paths. The earlier source implementation and its detailed protocol notes remain at [stock_gpt2_sgdm_tpu](../stock_gpt2_sgdm_tpu/README.md). This folder's source is deliberately versioned separately so new results cannot be confused with earlier runs.

## Goal and comparison

Train the **stock GPT-2 Small (124M)** architecture on the pinned FineWeb 10B token stream with plain SGD plus momentum. Match the official AdamW comparison on the same model, tokenization, training-token budget, and validation prefix. The target is validation NLL ≤ **3.28 nats/token**, equivalent to perplexity ≤ **26.58**. This is a benchmark target, not a result or a promise that SGDM will reach it.

Each full finalist gets up to **10,255,073,280 training tokens**. A single fixed 10,485,760-token validation window is used for benchmark comparison. Screen/refine runs use a disjoint validation window so the official benchmark window does not drive candidate selection.

## Search

The screen has **31 candidates**: a 5 × 3 × 2 grid over peak LR {0.01, 0.03, 0.1, 0.3, 1.0}, momentum {0, 0.9, 0.98}, and global batch {16, 64} sequences at context 1,024, plus the prior 512-sequence SGDM recipe as a control. All candidates use the same initialization seed, data order, 10% warmup, cosine cooldown, global norm clipping at 1.0, and zero weight decay except the historical control. The historical control keeps its prior LR 0.3, momentum 0.9, weight decay 3e-5, and warmup.

The automatic campaign promotes four of the 30 small-batch candidates after the 134M-token screen, then one finalist after a 1.074B-token refinement. The batch-512 historical control is measured and ranked for reference but cannot be promoted. The finalist then runs fresh to the full horizon. It can make one fresh, doubled-horizon attempt if the first full-budget run misses the target. It reports the best tested result; this single-seed finite search does not establish a global optimum. The proposed total is approximately **39.2B training tokens** if the extended run is needed.

## WeightWatcher cadence and outputs

The training process saves an immutable CPU checkpoint at each scheduled snapshot. A separate CPU worker analyzes it with **WeightWatcher 0.7.7**, `ERG=True`, `randomize=True`, and the campaign's pinned fit settings. The worker tracks the six attention/MLP matrices per transformer block plus the two embedding matrices, including raw and clipped α, D, ERG and fit diagnostics. It writes native JSON plus CSV summaries and publishes incremental metrics to the dated results prefix. It does not run WeightWatcher on the TPU.

Snapshots are spaced by **131,072,000 training tokens**, plus the initial and final checkpoints. That is about 8,000 updates for batch 16, and 2,000 updates for batch 64. Every snapshot must be measured or explicitly recorded as failed before the campaign can claim complete diagnostics.

## Source and runtime pins

The harness currently pins PyTorch/XLA 2.6.0, Python 3.10–3.12, and WeightWatcher 0.7.7. WeightWatcher 0.7.7 is the latest PyPI release found for this preparation date. The TPU runtime is a reproduction pin that has not been updated to the current PyTorch TPU stack; see [TPU_SETUP.md](TPU_SETUP.md). Do not read these pins as evidence that training ran or that the code has been certified on a newer TPU generation.

## Quick start on a prepared TPU VM

From the repository root on a single-host 8-chip TPU VM with the persistent results disk mounted at `/mnt/disks/rg-data`:

```bash
bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh plan
bash baseline/experiments/stock_gpt2_sgdm_december_20261204/setup_tpu.sh start
```

The script requires at least 100 GiB free on the persistent mount. The default production launcher installs the pinned dependencies into a new isolated environment, downloads/validates the FineWeb cache, runs hardware preflight, then starts the detached campaign. Use `status` or `resume` after reconnecting. It does not allocate a TPU.

Results are written locally under `/mnt/disks/rg-data/gpt2small/stock_gpt2_sgdm_december_20261204` and published to `sgdm-december-20261204-results` at `baseline/experiments/stock_gpt2_sgdm_december_20261204/results/<campaign-id>/`.

See [HYPERPARAMETERS_AND_LITERATURE.md](HYPERPARAMETERS_AND_LITERATURE.md) for evidence and limitations, and [TPU_SETUP.md](TPU_SETUP.md) for hardware/storage/runtime choice and the wall-clock estimate.
